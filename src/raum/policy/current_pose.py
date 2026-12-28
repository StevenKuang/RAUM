"""Named causal IMU-current-pose variant of the actual-wall room method.

Geometry and visual observation credit remain native. A completed native state
may supply a separately authenticated positive-interval IMU pose before the next
blocking ingest. This module grants no extra source age or action lifetime.
"""
import copy
import json
from dataclasses import replace
from pathlib import Path
import threading
import time

import numpy as np

from raum.planning.base_planner import HARNESS_UNUSED
from raum.policy.room import TracedJointClient, RoomSensorConsumer, RoomPlanner, RaumRoomAgent
from raum.perception.current_pose import CompositePoseStore, archive_composite_store, shared_composite_root, CompositeHandoff, is_validated_composite, ReceivedInputHasher, FrontendPoseAbstained


NAME = 'raum-room-current-pose'


class CurrentPoseClient(TracedJointClient):
    def __init__(self, *args, **options):
        if options.get('kinematic_export_policy', 'completed_inertial_base_v1') != 'completed_inertial_base_v1':
            raise ValueError('current-pose variant requires completed inertial export')
        options['kinematic_export_policy'] = 'completed_inertial_base_v1'
        super().__init__(*args, **options)


class CurrentPoseConsumer(RoomSensorConsumer):
    client_class = CurrentPoseClient

    def __init__(self, config, record):
        super().__init__(config, record)
        try:
            policy = config.get('persistence_policy', 'per_publication')
            native_policy = getattr(self.client, 'persistence_policy', 'per_publication')
            if policy != 'per_publication' and (
                    getattr(self.client, 'initialized', False) is not True or native_policy != policy):
                raise ValueError('host persistence requires the initialized native persistence acknowledgement')
            store_root = Path(config['output_dir']) / 'current_pose'
            shared = config.get('composite_store_policy', 'disk_v1') == 'shared_memory_v1'
            self._composite_archive = store_root if shared else None
            self.composite_store = CompositePoseStore(
                store_root, config['episode_id'],
                self.store, config['initial_calibration'], self.client.native_pid,
                create=True, frontend_phase_policy=config.get('frontend_phase_policy', 'final_only_v1'),
                persistence_policy=policy,
                inventory_root=shared_composite_root(config['episode_id']) if shared else None)
            if shared:
                self.record(dict(event='composite_store_shared_memory', schema='raum_composite_store_shared_memory_v1',
                    episode_id=config['episode_id'], store_root=str(store_root),
                    live_inventory_root=str(self.composite_store.inventory_root),
                    archived_at='consumer close (archive_composite_store into the store root); the launcher releases an unarchived root'))
            if policy != 'per_publication':
                self.record(dict(event='host_publication_persistence_negotiated',
                    schema='raum_host_publication_persistence_v1', episode_id=config['episode_id'],
                    native_pid=self.client.native_pid, requested_policy=policy,
                    native_acknowledged_policy=native_policy,
                    native_acknowledgement_basis='successful JointNativeWorkerClient init negotiation',
                    host_effective_policy=self.composite_store.persistence_policy,
                    publication_visibility='flushed immutable bytes authenticated by readback',
                    crash_durability='requires successful post-reap full checkpoint',
                    file_and_directory_fsync='deferred to post-reap full checkpoint'))
        except BaseException:
            self.client.close()
            raise

        self._source_witnesses = {}
        self._input_hasher = ReceivedInputHasher()
        self._last_validated_monotonic_s = None
        self._received_proof = None
        self._completed_native_snapshot = None
        self.publication_sink = self.admission_provider = None

    def close(self, *, deadline_monotonic_s=None):
        try:
            return super().close(deadline_monotonic_s=deadline_monotonic_s)
        finally:
            archive = getattr(self, '_composite_archive', None)
            store = getattr(self, 'composite_store', None)
            if archive is not None and store is not None and not (store.inventory_root / 'ARCHIVED').exists():
                receipt = archive_composite_store(store.inventory_root, archive)
                self.record(dict(event='composite_store_archived', **receipt))

    def _validate_sensor(self, packet):
        sensor, frames, additions = super()._validate_sensor(packet)
        validated = time.monotonic()
        if sensor.rgb_ref:
            sid = 'stream:%06d' % (self.rgb_count - 1)
            source = self.sources[sid]
            self._source_witnesses[sid] = dict(
                source_id=sid, time=source['time'], source_index=source['source_index'],
                sequence=source['sequence'], anchor=source['anchor'].to_dict(),
                rgb_path=source['rgb_path'], rgb_sha256=source['rgb_sha256'],
                source_packet=sensor.to_dict(), validated_monotonic_s=validated)
        self._last_validated_monotonic_s = validated
        return sensor, frames, additions

    def _seal_received(self, sensor):
        sources = list(self._source_witnesses.values())
        rows = np.asarray(self.rows, dtype='<f8').reshape(-1, 7)
        context = dict(episode_id=self.config['episode_id'],
            epoch_monotonic_s=self.context['epoch_monotonic_s'],
            deadline_monotonic_s=self.context['deadline_monotonic_s'],
            consumed_packet=sensor.to_dict(), validated_monotonic_s=self._last_validated_monotonic_s,
            **self._input_hasher(sources, rows))
        self._received_proof = self.composite_store.register_validated_input(context, sources, rows,
            **({'frontend_pose_prefixes': True} if getattr(self, '_frontend_pose_enabled', False) else {}))

    def _before_native_ingest(self, sensor, frames, deadline_monotonic_s):
        self._seal_received(sensor)
        if getattr(self, '_frontend_pose_enabled', False):
            self._frontend_pose_batch = self._received_proof, copy.deepcopy(self.admission_provider()), deadline_monotonic_s
        if self._completed_native_snapshot is None or self.admission_provider is None:
            return
        witness = self.admission_provider()
        if witness is None:
            return
        def check_cancel():
            self._check_scheduling_deadline(deadline_monotonic_s)
            if self.admission_provider() != witness:
                raise RuntimeError('current-pose admission was revoked before native submission')
        check_cancel()
        choice = self.composite_store.select_prediction_target(self._completed_native_snapshot, self._received_proof)
        if choice is None:
            self.record(dict(event='current_pose_prediction_abstained',
                consumed_sensor_sequence=sensor.sequence, native_revision=self._completed_native_snapshot.revision,
                reason=self.composite_store.abstentions[-1]['reason']))
            return check_cancel
        source, interval, global_start = choice
        publication, pin = self.composite_store.publish_prediction(
            self._completed_native_snapshot, source, self._received_proof, interval,
            global_row_start=global_start, check_cancel=check_cancel)
        check_cancel()
        if self.publication_sink is None:
            raise RuntimeError('current-pose publication requires its actual host callback')
        if getattr(self, 'snapshot_sink', None) is not None:
            self.snapshot_sink(publication, pin)
        self.record(dict(event='current_pose_prediction_prepared_before_ingest',
            host_revision=pin.host_revision, native_revision=pin.geometry_snapshot.revision,
            target_source_id=pin.pose_context['source_id'], target_time_s=pin.pose_context['time_s'],
            admission_witness=copy.deepcopy(witness), publication=publication))
        # The callback runs now; this publication is never returned after RPC.
        self.publication_sink(publication)
        check_cancel()
        return check_cancel

    def _reactive_commit(self, reference):
        """Reactive-layer S3: forward the composite-authenticated frontend commit to the reactive-depth child
        (``reactive_commit_sink`` is set only by the frame-bank variants; O(1), never raises into the native path)."""
        sink = getattr(self, 'reactive_commit_sink', None)
        if sink is None:
            return
        try:
            sink(reference, getattr(self.composite_store, 'last_frontend_commit', None))
        except Exception as error:
            self.record(dict(event='reactive_commit_sink_failed', error=repr(error)))

    def _frontend_pose_sink(self, reference):
        if getattr(self, '_frontend_phase_policy', 'final_only_v1') != 'final_only_v1':
            return self._frontend_phase_sink(reference)
        self._owner()
        if (not getattr(self, '_frontend_pose_enabled', False) or self.client._pending is None
                or self.client._pending[1] != 'ingest_joint'):
            raise RuntimeError('frontend pose delivery outside enabled direct ingest')
        proof, witness, deadline = self._frontend_pose_batch
        if proof is not self._received_proof:
            raise RuntimeError('frontend pose sealed input changed during native call')
        received = time.monotonic(); forwarded = False
        def check():
            if time.monotonic() >= deadline: raise FrontendPoseAbstained('expired')
            if witness is None: raise FrontendPoseAbstained('no_admission')
            if self.admission_provider() != witness: raise FrontendPoseAbstained('admission_changed')
        try:
            check()
            publication, pin = self.composite_store.publish_frontend_pose(
                self._completed_native_snapshot, reference, proof, check_cancel=check)
            check()
            if self.publication_sink is None: raise RuntimeError('frontend pose requires actual publication sink')
            if getattr(self, 'snapshot_sink', None) is not None: self.snapshot_sink(publication, pin)
            self.publication_sink(publication); forwarded = True
            self._reactive_commit(reference)
            self.record(dict(event='frontend_pose_commit_forwarded', commit_reference=copy.deepcopy(reference),
                received_monotonic_s=received, forwarded_monotonic_s=time.monotonic(), publication=publication,
                pose_commit_revision=pin.pose_context['pose_commit_revision'],
                geometry_native_revision=pin.geometry_snapshot.revision, target_joint_revision=pin.pose_context['target_joint_revision']))
            check()
            return dict(status='forwarded')
        except FrontendPoseAbstained as error:
            self.record(dict(event='frontend_pose_commit_abstained', reason=error.args[0],
                commit_reference=copy.deepcopy(reference), callback_invoked=forwarded))
            return dict(status='abstained', reason=error.args[0])

    def _early_frontend_admission(self):
        """The existing post-bootstrap witness, checked before any early copy."""
        self._owner()
        if (not getattr(self, '_frontend_pose_enabled', False) or self.client._pending is None
                or self.client._pending[1] != 'ingest_joint'):
            raise RuntimeError('early frontend admission outside enabled direct ingest')
        proof, witness, deadline = self._frontend_pose_batch
        if proof is not self._received_proof:
            raise RuntimeError('early frontend sealed input changed during native call')
        return bool(witness is not None and time.monotonic() < deadline
            and self.admission_provider() == witness)

    def _frontend_phase_sink(self, reference):
        """Explicit phase variant; probe creates no host wrapper or READY pin."""
        self._owner()
        if (not getattr(self, '_frontend_pose_enabled', False) or self.client._pending is None
                or self.client._pending[1] != 'ingest_joint'):
            raise RuntimeError('frontend phase delivery outside enabled direct ingest')
        proof, witness, deadline = self._frontend_pose_batch
        if proof is not self._received_proof:
            raise RuntimeError('frontend phase sealed input changed during native call')
        received = time.monotonic()
        event = dict(event='frontend_phase_observation', policy=self._frontend_phase_policy,
            boundary=None, reference=copy.deepcopy(reference), received_monotonic_s=received,
            authenticated_completed_monotonic_s=None, forwarded_monotonic_s=None,
            outcome='failed', reason=None)
        forwarded = False
        def check():
            if time.monotonic() >= deadline: raise FrontendPoseAbstained('expired')
            if witness is None: raise FrontendPoseAbstained('no_admission')
            if self.admission_provider() != witness: raise FrontendPoseAbstained('admission_changed')
        try:
            check()
            # Routing only. The same immutable validator authenticates every byte
            # and owned path below before either branch grants any authority.
            path = Path(reference['path'])
            if path.stat().st_size > 16384: raise ValueError('frontend phase commit exceeds bound')
            event['boundary'] = json.loads(path.read_bytes())['boundary']
            if (event['boundary'] == 'first_vi_phase_complete_before_culling'
                    and self._frontend_phase_policy == 'first_vi_phase_probe_v1'):
                _, authenticated = self.composite_store.authenticate_frontend_capture(
                    self._completed_native_snapshot, reference, proof, check_cancel=check)
                event.update(outcome='validated_capture', authenticated_completed_monotonic_s=authenticated)
                return dict(status='validated_capture')
            publication, pin, authenticated = self.composite_store.publish_frontend_pose(
                self._completed_native_snapshot, reference, proof, check_cancel=check,
                return_authentication=True)
            event['authenticated_completed_monotonic_s'] = authenticated
            check()
            if self.publication_sink is None: raise RuntimeError('frontend phase requires actual publication sink')
            if getattr(self, 'snapshot_sink', None) is not None: self.snapshot_sink(publication, pin)
            self.publication_sink(publication); forwarded = True
            self._reactive_commit(reference)
            completed = time.monotonic()
            event.update(outcome='forwarded', forwarded_monotonic_s=completed,
                host_revision=pin.host_revision, payload_sha256=publication['payload_sha256'])
            self.record(dict(event='frontend_pose_commit_forwarded', commit_reference=copy.deepcopy(reference),
                received_monotonic_s=received, forwarded_monotonic_s=completed, publication=publication,
                pose_commit_revision=pin.pose_context['pose_commit_revision'],
                geometry_native_revision=pin.geometry_snapshot.revision, target_joint_revision=pin.pose_context['target_joint_revision']))
            check()
            return dict(status='forwarded')
        except FrontendPoseAbstained as error:
            event.update(outcome='skipped', reason=error.args[0], callback_invoked=forwarded)
            return dict(status='abstained', reason=error.args[0])
        except BaseException as error:
            event['reason'] = type(error).__name__+': '+str(error)
            raise
        finally:
            self.record(event)

    def _finalize_native_publication(self, publication, snapshot, sensor):
        if self._received_proof is None:
            raise RuntimeError('native composite publication lacks validated received input')
        result = self.composite_store.publish_native(snapshot, publication, self._received_proof,
            check_cancel=lambda: self._check_scheduling_deadline(getattr(self, '_batch_watchdog_deadline', None)))
        self._completed_native_snapshot = snapshot
        self.record(dict(event='current_pose_native_composite_prepared',
            native_state_ref=copy.deepcopy(publication['state_ref']),
            native_manifest_sha256=snapshot.manifest_sha256,
            native_geometry_signature=snapshot.geometry_signature,
            composite_publication=copy.deepcopy(result[0]),
            pose_kind=result[1].pose_context['kind']))
        return result


class CurrentPosePlanner(RoomPlanner):
    def _accept_planning_revision(self, snapshot, accepted, now, commands):
        pin = self.current_pose_pin_provider()
        independent_surface = getattr(self, 'independent_map_sources', False)
        if (not is_validated_composite(pin) or not independent_surface and pin.geometry_snapshot is not snapshot
                or self._evidence.current_pose_time_s != pin.pose_context['time_s']):
            raise RuntimeError('planner current-pose/native/map identity mismatch')
        return self.accept_composite_revision(pin, accepted, now, commands,
            **(dict(surface_snapshot=snapshot) if independent_surface else {}))


class RaumCurrentPoseAgent(RaumRoomAgent):
    consumer_class = CurrentPoseConsumer
    room_planner_type = CurrentPosePlanner

    def __init__(self, **options):
        default_capacity = object()
        capacity = options.pop('snapshot_handoff_max_bytes', default_capacity)
        if capacity is not default_capacity and (type(capacity) is not int or not 0 < capacity <= 8*1024**3):
            raise ValueError('snapshot_handoff_max_bytes must be a positive integer no greater than 8 GiB')
        options.setdefault('rgb_queue_policy', 'latest_after_metric_init_v1')
        options.setdefault('room_runtime_policy', 'causal_room_runtime_v1')
        options.setdefault('max_execution_prefix_s', 1.5)
        options.setdefault('planner_timing_policy', 'roi_timing_graph_keys_v1')
        if options['rgb_queue_policy'] != 'latest_after_metric_init_v1' or options.get('motion_policy', 'none') != 'none':
            raise ValueError('current-pose variant requires declared latest RGB queue and ungated native backend')
        super().__init__(**options)
        if capacity is default_capacity:
            capacity = (128 if self.config.get('gaussian_surface', False) else 32)*1024*1024
        bounds = dict(max_bytes=capacity)
        self.pending_snapshot_handoff = CompositeHandoff(self.config['episode_id'], **bounds)
        self.snapshot_handoff = CompositeHandoff(self.config['episode_id'], **bounds)
        self._current_pose_admission = self._active_pose_pin = self._composite_reader = None

    def info(self):
        return replace(super().info(), name=NAME + '-' + self.config['bootstrap_policy'] + self._planning_volume_info_suffix())

    def _configure_consumer(self, consumer):
        consumer.publication_sink = self._published
        consumer.admission_provider = self._prediction_admission
        self._composite_root = str(consumer.composite_store.root)
        inventory_root = getattr(consumer.composite_store, 'inventory_root', None)  # None: the store root (disk_v1)
        self._composite_inventory_root = None if inventory_root is None else str(inventory_root)
        self._composite_native_pid = consumer.client.native_pid

    def _prediction_admission(self):
        with self.condition:
            if self.stop or self.error:
                return None
            return copy.deepcopy(self._current_pose_admission)

    def _observe_plan_publication(self, publication, request):
        # Common plan has already checked its exact registered publication and
        # request anchor/current motion generation/source age under this lock.
        pin = self.snapshot_handoff.lookup(publication)
        if (self._current_pose_admission is None and pin is not None
                and is_validated_composite(pin) and pin.pose_context['kind'] == 'retained_native'):
            self._current_pose_admission = dict(host_revision=pin.host_revision,
                native_revision=pin.geometry_snapshot.revision,
                manifest_sha256=pin.manifest_sha256, request_id=request['request_id'],
                source_time_s=request['reference_time_s'], motion_generation=request['motion_generation'])

    def _resolve_planning_snapshot(self, state, publication, snapshot_pin):
        self._active_pose_pin = None
        if self._composite_reader is None:
            self._composite_reader = CompositePoseStore(
                self._composite_root, self.config['episode_id'], self.planner_store,
                self.config['initial_calibration'], self._composite_native_pid,
                frontend_phase_policy=self.config.get('frontend_phase_policy', 'final_only_v1'),
                **({} if getattr(self, '_composite_inventory_root', None) is None
                   else dict(inventory_root=self._composite_inventory_root)))
        # publication is the exact self.publications copy authenticated by the
        # original plan/request gates. The loader authenticates operands only.
        pin = snapshot_pin if snapshot_pin is not None else self._composite_reader.load(publication,
            check_cancel=lambda: self.maps._check_deadline(self._planning_deadline(self._room_active_request), 'current_pose_load'))
        if not is_validated_composite(pin):
            raise ValueError('current-pose plan requires its independent authenticated pin')
        if pin.host_revision != state.revision or pin.manifest_sha256 != publication['payload_sha256']:
            raise ValueError('current-pose request changed exact host pin')
        self._active_pose_pin = pin
        return pin.geometry_snapshot, None

    def _update_planning_map(self, snapshot, deadline_monotonic_s):
        pin = self._active_pose_pin
        if pin is None or pin.geometry_snapshot is not snapshot:
            raise RuntimeError('current-pose map update lost its exact request pin')
        return self.maps.update_composite(pin, deadline_monotonic_s=deadline_monotonic_s)

    def planner_class(self, **options):
        planner = super().planner_class(**options)
        planner.current_pose_pin_provider = self._committed_pose_pin
        return planner

    def _committed_pose_pin(self):
        if threading.get_ident() != self.planner_owner or self.maps.current_pose_pin is not self._active_pose_pin:
            raise RuntimeError('current-pose map/planner owner changed its pinned request')
        request = self._room_active_request
        if request is None or request['state_ref']['revision'] != self._active_pose_pin.host_revision:
            raise RuntimeError('current-pose map pin differs from active request')
        return self._active_pose_pin

    def plan(self, observation, *, state_ref, request):
        self._active_pose_pin = None
        try:
            return super().plan(observation, state_ref=state_ref, request=request)
        finally:
            self._active_pose_pin = None


def build(options):
    options = dict(options)
    if options.pop('input_mode', 'minimal') != 'minimal':
        raise ValueError('current-pose method requires minimal causal sensor inputs')
    for key in HARNESS_UNUSED:
        options.pop(key, None)
    return RaumCurrentPoseAgent(**options)


build.activebench_factory_inputs = {'schema': 'activebench_factory_inputs_v1', 'requires': []}
