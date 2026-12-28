"""Opt-in operational stationarity provenance; never a fresh native pose."""
import copy
import hashlib
import json
from pathlib import Path
import time
from raum.ports.api import ActionKind
from raum.ports.realtime_protocol import StateRef

POLICY = 'motion_gated_after_planning_v1'
FORMAT = 'raum_stationary_hold_v1'


class CertificateUnavailable(RuntimeError):
    """An intact old certificate is normally revoked or expired."""


class StationaryGate:
    def __init__(self, condition, record, episode_id, output_dir):
        self.condition, self.record = condition, record
        self.episode_id = episode_id
        self.root = Path(output_dir) / 'stationary-publications'
        self.root.mkdir()
        self.requests, self.commands, self.proofs = {}, {}, {}
        self.anchors = {}
        self.validations = {}
        self.latest_generation = None
        self.last_delivered_sequence = -1
        self.validated_anchor = None
        self.planning_entered = False
        self.pin = None
        self.active = False
        self.host_revision = 0
        self.last_feedback_id = -1
        self.terminal = None
        self.context = None
        self.wrappers = {}

    def invalidate(self, reason):
        if self.active:
            self.record(dict(event='motion_gate_exit', reason=reason,
                native_revision=self.pin['native_state_ref']['revision']))
        self.active = False

    def delivered(self, packet):
        with self.condition:
            generation = packet['motion_generation']
            if packet['sequence'] != self.last_delivered_sequence+1 or packet['controller_anchor_id'] in self.anchors:
                raise ValueError('motion-gate delivered sensor sequence/anchor identity conflict')
            self.last_delivered_sequence = packet['sequence']
            if self.latest_generation is not None and generation != self.latest_generation:
                self.invalidate('delivered_motion_generation_changed')
            self.latest_generation = generation
            if len(self.anchors) >= 12000:
                raise ValueError('motion-gate delivered-anchor bound exceeded')
            self.anchors[packet['controller_anchor_id']] = {k:packet[k] for k in
                ('sequence','measurement_time_s','motion_generation','availability_monotonic_s')}
            self.record(dict(event='motion_sensor_delivered',sequence=packet['sequence'],
                controller_anchor_id=packet['controller_anchor_id'],measurement_time_s=packet['measurement_time_s'],
                motion_generation=generation,availability_monotonic_s=packet['availability_monotonic_s'],
                delivered_monotonic_s=time.monotonic()))

    def validated(self, packet):
        with self.condition:
            if self.anchors.get(packet['controller_anchor_id']) != {k:packet[k] for k in
                    ('sequence','measurement_time_s','motion_generation','availability_monotonic_s')}:
                raise ValueError('validated stationary anchor was not actually delivered')
            self.validated_anchor = dict(controller_anchor_id=packet['controller_anchor_id'],
                measurement_time_s=packet['measurement_time_s'], motion_generation=packet['motion_generation'],
                sequence=packet['sequence'], availability_monotonic_s=packet['availability_monotonic_s'],
                validated_monotonic_s=time.monotonic())
            self.validations[packet['controller_anchor_id']] = copy.deepcopy(self.validated_anchor)

    def register_request(self, request):
        if request['request_id'] in self.requests:
            raise ValueError('duplicate motion-gate request identity')
        if len(self.requests) >= 512:
            raise ValueError('motion-gate request inventory bound exceeded')
        self.requests[request['request_id']] = copy.deepcopy(request)

    def issue(self, request, action):
        if action.kind not in (ActionKind.MOVE_TO, ActionKind.TRAJECTORY):
            return
        with self.condition:
            self.invalidate('unresolved_movement_proposal')
            self.commands[request['request_id']] = dict(request_id=request['request_id'], command_id=None,
                action=action.to_dict(), accepted=False, started=False, terminal=None,
                issued_monotonic_s=time.monotonic())
            self.record(dict(event='movement_proposed', movement=copy.deepcopy(self.commands[request['request_id']])))

    def feedback(self, feedback):
        with self.condition:
            request_id = feedback['request_id']
            if feedback['event'] != 'episode_ended':
                request = self.requests.get(request_id)
                if request is None or feedback['source_ref'] != dict(anchor_id=request['anchor_id'],
                        reference_time_s=request['reference_time_s'], state_ref=request['state_ref']):
                    raise ValueError('motion-gate feedback has foreign request/source identity')
            self.last_feedback_id = feedback['feedback_id']
            command = self.commands.get(request_id)
            if command is None:
                if feedback['event'] == 'episode_ended':
                    self.invalidate('episode_ended')
                self.record(dict(event='motion_feedback_processed',feedback=copy.deepcopy(feedback),
                    last_feedback_id=self.last_feedback_id,movement_request=False,
                    terminal_boundary=copy.deepcopy(self.terminal),unresolved_motion_requests=self.unresolved()))
                return
            event, cid = feedback['event'], feedback['command_id']
            if command['terminal'] is not None:
                raise ValueError('movement feedback follows terminal state')
            if command['command_id'] is not None and cid != command['command_id']:
                raise ValueError('movement command identity changed')
            if event == 'command_accepted':
                if command['accepted']:
                    raise ValueError('movement accepted twice')
                command.update(accepted=True, command_id=cid)
                self.invalidate('movement_accepted')
            elif event in ('command_started', 'waypoint_reached'):
                if not command['accepted']:
                    raise ValueError('movement started/waypoint without acceptance')
                command['started'] = True
                self.invalidate('movement_started_or_waypoint')
            elif event in ('command_completed', 'command_expired', 'command_rejected'):
                if event != 'command_rejected' and not command['accepted']:
                    raise ValueError('movement terminal lacks accepted command')
                command['terminal'] = copy.deepcopy(feedback)
                if event != 'command_rejected' or command['started']:
                    if self.terminal is not None and feedback['episode_time_s'] < self.terminal['episode_time_s']:
                        raise ValueError('movement terminal boundary regressed')
                    self.terminal = dict(feedback_id=feedback['feedback_id'], command_id=cid,
                        episode_time_s=feedback['episode_time_s'], event=event)
            else:
                raise ValueError('unsupported movement feedback event')
            self.record(dict(event='movement_feedback', feedback=copy.deepcopy(feedback), movement=copy.deepcopy(command)))
            self.record(dict(event='motion_feedback_processed',feedback=copy.deepcopy(feedback),
                last_feedback_id=self.last_feedback_id,movement_request=True,
                terminal_boundary=copy.deepcopy(self.terminal),unresolved_motion_requests=self.unresolved()))

    def unresolved(self):
        return [rid for rid,c in self.commands.items() if c['terminal'] is None]

    def native(self, proof):
        with self.condition:
            origin = proof['native_pose_origin']
            actual = self.anchors.get(origin['anchor_id'])
            if origin['source_id'] is not None and (actual is None or actual['sequence'] != origin['sequence']
                    or actual['measurement_time_s'] != origin['time_s'] or actual['motion_generation'] != origin['motion_generation']):
                raise ValueError('native pose origin has no exact delivered controller anchor')
            revision = proof['native_state_ref']['revision']
            if revision in self.proofs and self.proofs[revision] != proof:
                raise ValueError('immutable native proof changed')
            if len(self.proofs) >= 1200 and revision not in self.proofs:
                raise ValueError('native proof inventory bound exceeded')
            self.proofs[revision] = copy.deepcopy(proof)
            if self.active:
                self.record(dict(event='inflight_native_completion_archived', native_revision=revision,
                    pinned_native_revision=self.pin['native_state_ref']['revision'], geometry_substituted=False))

    def qualified(self, proof, anchor, now):
        evidence, origin = proof['native_evidence'], proof['native_pose_origin']
        return (self.planning_entered and not self.unresolved() and anchor is not None
            and anchor == self.validations.get(anchor['controller_anchor_id'])
            and evidence['metric_initialized'] is True and evidence['finite_state_status'] is True
            and evidence['inertial_ba_steps'] > 0
            and origin['source_id'] is not None and origin['time_s'] is not None
            and origin['motion_generation'] == anchor['motion_generation'] == self.latest_generation
            and (self.terminal is None or origin['time_s'] >= self.terminal['episode_time_s'])
            and 0 <= now-self.context['epoch_monotonic_s']-anchor['measurement_time_s'] <= 2.
            and now < self.context['deadline_monotonic_s'])

    def planning_entry(self, proof):
        with self.condition:
            self.planning_entered = True
            self.record(dict(event='native_planning_entry', native_revision=proof['native_state_ref']['revision']))
            if not self.active and self.qualified(proof, self.validated_anchor, time.monotonic()):
                self.pin = copy.deepcopy(proof)
                self.active = True
                self.record(dict(event='motion_gate_enter', native_revision=self.pin['native_state_ref']['revision'],
                    geometry_signature=self.pin['native_geometry_signature'], terminal_boundary=copy.deepcopy(self.terminal)))

    def request(self):
        with self.condition:
            if self.active and not self.qualified(self.pin, self.validated_anchor, time.monotonic()):
                self.invalidate('stationary_proof_expired_or_invalid')
            mode = 'stationary_hold' if self.active else 'tracking'
            evidence = dict(policy=POLICY, planning_entered=self.planning_entered,
                terminal_boundary=copy.deepcopy(self.terminal), last_feedback_id=self.last_feedback_id,
                unresolved_motion_requests=self.unresolved(), confirmation_anchor=copy.deepcopy(self.validated_anchor))
            return dict(schema='raum_motion_gate_request_v1', mode=mode,
                native_pin=dict(state_ref=copy.deepcopy(self.pin['native_state_ref']),
                    manifest_sha256=self.pin['native_manifest_sha256']) if self.active else None,
                control_evidence=evidence)

    def publish(self, fresh_proof, anchor, consumed, ledger_boundary):
        with self.condition:
            now = time.monotonic()
            hold = self.active and self.qualified(self.pin, self.validated_anchor, now)
            if self.active and not hold:
                self.invalidate('confirmation_not_qualified')
            if hold:
                proof, confirmation, kind = self.pin, self.validated_anchor, 'stationary_hold'
            else:
                if fresh_proof is None:
                    return None
                proof, confirmation, kind = fresh_proof, anchor, 'fresh_native'
            if self.host_revision >= 10000:
                raise ValueError('derived publication inventory bound exceeded')
            self.host_revision += 1
            wrapper = dict(schema=FORMAT, policy=POLICY, kind=kind, episode_id=self.episode_id,
                host_revision=self.host_revision, **copy.deepcopy(proof),
                confirmation_anchor=copy.deepcopy(confirmation), terminal_boundary=copy.deepcopy(self.terminal),
                command_ledger_boundary=dict(last_feedback_id=self.last_feedback_id,
                    issued_motion_count=len(self.commands), unresolved_motion_requests=self.unresolved()),
                ledger_boundary=copy.deepcopy(ledger_boundary), derivation_completed_monotonic_s=now,
                validity_basis='operational_stationary_model' if hold else 'strict_native_pose', native_recomputed=not hold)
            self.validate(wrapper, now, creating=True)
            path = self.root / ('%08d.json' % self.host_revision)
            data = json.dumps(wrapper, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            with path.open('xb') as stream:stream.write(data)
            self.wrappers[self.host_revision] = copy.deepcopy(wrapper)
            published = time.monotonic()
            watermark = confirmation['measurement_time_s'] if hold else proof['native_state_ref']['source_watermark_s']
            state = StateRef(self.host_revision, watermark, now, published, str(path)).to_dict()
            result = dict(state_ref=state, planning_anchor={k:confirmation[k] for k in
                ('controller_anchor_id','measurement_time_s','motion_generation')}, consumed_sensor_sequence=consumed,
                payload_format=FORMAT, payload_sha256=hashlib.sha256(data).hexdigest(),
                ready_for_planning=bool(proof['native_evidence']['metric_initialized'] and
                    proof['native_evidence']['finite_state_status'] and proof['native_evidence']['inertial_ba_steps'] > 0
                    and proof['native_pose_origin']['source_id'] is not None))
            self.record(dict(event='derived_state_published', publication=result, wrapper=wrapper))
            return result

    def validate(self, wrapper, now, *, creating=False):
        fields = {'schema','policy','kind','episode_id','host_revision','native_state_ref','native_manifest_sha256',
            'native_geometry_signature','native_pose_origin','native_evidence','confirmation_anchor','terminal_boundary',
            'command_ledger_boundary','ledger_boundary','derivation_completed_monotonic_s','validity_basis','native_recomputed'}
        if (set(wrapper) != fields or wrapper['schema'] != FORMAT or wrapper['policy'] != POLICY or wrapper['episode_id'] != self.episode_id
                or wrapper['native_state_ref'] != self.proofs[wrapper['native_state_ref']['revision']]['native_state_ref']):
            raise ValueError('stationary wrapper provenance mismatch')
        if not creating and self.wrappers.get(wrapper['host_revision']) != wrapper:
            raise ValueError('immutable stationary wrapper differs from original publication')
        proof = {key:wrapper[key] for key in self.proofs[wrapper['native_state_ref']['revision']]}
        if proof != self.proofs[wrapper['native_state_ref']['revision']]:
            raise ValueError('stationary wrapper immutable native evidence changed')
        StateRef.from_dict(wrapper['native_state_ref'])
        confirmation = wrapper['confirmation_anchor']
        if confirmation != self.validations.get(confirmation['controller_anchor_id']):
            raise ValueError('stationary wrapper confirmation is not an actual validated packet')
        if (confirmation['availability_monotonic_s'] > wrapper['derivation_completed_monotonic_s']
                or confirmation['validated_monotonic_s'] > wrapper['derivation_completed_monotonic_s']
                or wrapper['derivation_completed_monotonic_s'] > now):
            raise ValueError('stationary wrapper confirmation chronology invalid')
        if wrapper['kind'] == 'stationary_hold':
            if wrapper['native_recomputed'] is not False or wrapper['validity_basis'] != 'operational_stationary_model':
                raise ValueError('invalid stationary wrapper derivation semantics')
            if (not self.active or proof != self.pin or wrapper['terminal_boundary'] != self.terminal
                    or wrapper['command_ledger_boundary']['unresolved_motion_requests']
                    or not self.qualified(proof, confirmation, now)):
                raise CertificateUnavailable('stationary certificate revoked or expired')
        elif wrapper['kind'] != 'fresh_native' or wrapper['native_recomputed'] is not True:
            raise ValueError('invalid derived publication kind')
        return proof

    def unwrap(self, path, expected_sha256):
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError('stationary wrapper escaped owned root')
        data = path.read_bytes()
        if len(data) > 1024*1024 or hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError('stationary wrapper size/hash mismatch')
        wrapper = json.loads(data)
        with self.condition:self.validate(wrapper, time.monotonic())
        return wrapper
