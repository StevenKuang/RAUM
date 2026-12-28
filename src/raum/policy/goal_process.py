"""Goal production in a separate process (opt-in `goal_process: true`).

The host keeps native ingest, publication, its own Gaussian cache and fast
admission. This child owns a second Gaussian cache and the slow goal-catalog
planner, so catalog CPU work no longer shares the host interpreter lock with
native perception. Every operand is re-opened from the host's immutable disk
publications with the original validators; no GPU state crosses the boundary.
Goal sets carry no action authority: the host re-admits them on a fresh pose.

Protocol: JSON lines. Host -> child on stdin; child -> host on a duplicate of the
original stdout (fd 1 is redirected to stderr so library prints cannot corrupt it).

admission_owner planner_process_v1 (PLAN stage C) adds a dedicated pipe pair: the host
forwards each decision request ('decision', at most one in flight) and the child's decision
thread admits it with its own CPU GoalAdmissionPlanner on the committed map revision of its
newest goal set ('decision_reply'). Offers and goal sets never queue ahead of a decision.
"""
from collections import OrderedDict
import copy
import json
import mmap
import os
import subprocess
import sys
import threading
import time

import numpy as np

from raum.planning.goal_protocol import GoalSet, GoalWorker, ProposalJob


SCHEMA = 'raum_goal_process_v1'
DECISION_SCHEMA = 'raum_planner_decision_v1'
# Small child events forwarded into the host journal; full catalogs and cache
# receipts stay in the child journal.
FORWARDED_EVENTS = ('goal_producer_trigger', 'goal_proposal_begin', 'goal_proposal_end')
# planner_process_v1: decision pins kept by the child decision thread (request + local pins).
DECISION_PINS = 4
# Decision priority bounds: a parked build/catalog/producer thread waits at most this long per
# decision (a stuck decision cannot stall them), and a catalog never parks into its last second.
DECISION_YIELD_MAX_S = 2.
CATALOG_YIELD_RESERVE_S = 1.
# A decision announced (signal page) whose thread does not begin it within this time is not waited for.
DECISION_START_WAIT_S = .5
DECISION_SIGNAL_BYTES = 8
# Offer producer: an unsettled offer (a build or catalog in progress, the minimum interval) is retried
# when that build or catalog completes (or the interval elapses); this bounds a missed wake-up.
PRODUCER_RETRY_FALLBACK_S = .5
# Builder events after which a sequential wait may make progress (recorded after the builder's state
# change); a finished catalog is awaited on the goal worker's own condition.
BUILDER_COMPLETION_EVENTS = ('gaussian_cache_completed', 'gaussian_cache_cancelled', 'gaussian_cache_failed')
# Unsettled outcomes that are counted into the next journaled producer receipt instead of journaled
# (and forwarded to the host) one row each.
COUNTED_PRODUCER_OUTCOMES = ('sequential_wait', 'throttled_min_interval', 'pacing_wait')
# goal_first_v1 build pacing (option goal_build_pacing). interval_v1: the next build starts as soon as
# the previous build's catalogs are done. event_v1: it starts only when a trigger holds (new keyframes,
# camera motion since the last build's source, or a missing or expiring published goal set; a changed
# coordinate generation, across which keyframe poses do not compare, also triggers) and at least
# goal_build_min_interval_s after the previous build start. goal_min_interval_s still spaces catalogs.
GOAL_BUILD_PACINGS = ('interval_v1', 'event_v1')
# goal_build_pacing_eval_s: the keyframe and motion triggers read the offered pin; while waiting, the
# newest offer's pin is loaded (and cached as any offer pin) at most this often or after a goal-set
# publication. The expiry and coordinate-generation triggers read no pin. 0: every offer.
GOAL_BUILD_PACING_DEFAULTS = dict(goal_build_min_interval_s=2., goal_build_min_new_keyframes=3,
    goal_build_min_move_m=.5, goal_build_min_turn_deg=30., goal_build_expiry_margin_s=3., goal_build_pacing_eval_s=.5)
# Inclusive (low, high) bounds; the motion thresholds must be positive.
_PACING_BOUNDS = dict(goal_build_min_interval_s=(0., 30.), goal_build_min_new_keyframes=(1, 4096),
    goal_build_min_move_m=(1e-3, 100.), goal_build_min_turn_deg=(1e-3, 180.), goal_build_expiry_margin_s=(0., 8.),
    goal_build_pacing_eval_s=(0., 10.))


def validate_build_pacing(pacing, parameters, *, goal_score_lifetime_s=2.):
    """The normalized event_v1 parameters ({} for interval_v1); the one rule for host and child."""
    if pacing not in GOAL_BUILD_PACINGS:
        raise ValueError('goal_build_pacing must be one of ' + ', '.join(GOAL_BUILD_PACINGS))
    unknown = sorted(set(parameters) - set(GOAL_BUILD_PACING_DEFAULTS))
    if unknown:
        raise ValueError('unknown goal build pacing options: ' + ', '.join(unknown))
    if pacing == 'interval_v1':
        if parameters:
            raise ValueError('goal_build_* options require goal_build_pacing event_v1: ' + ', '.join(sorted(parameters)))
        return {}
    values = dict(GOAL_BUILD_PACING_DEFAULTS, **parameters)
    for name, value in values.items():
        low, high = _PACING_BOUNDS[name]
        if name == 'goal_build_min_new_keyframes':
            if type(value) is not int or not low <= value <= high:
                raise ValueError('%s must be an integer in [%d, %d]' % (name, low, high))
            continue
        if type(value) not in (int, float) or not np.isfinite(value) or not low <= value <= high:
            raise ValueError('%s must be a finite number in [%g, %g]' % (name, low, high))
        values[name] = float(value)
    if values['goal_build_expiry_margin_s'] >= goal_score_lifetime_s:
        # Every goal set would trigger at once: a fixed build interval in disguise.
        raise ValueError('goal_build_expiry_margin_s must be below goal_score_lifetime_s')
    return values


def _rotation_deg(a, b):
    """The rotation angle (deg) between the rotation blocks of two 4x4 poses."""
    relative = np.asarray(a, dtype=float)[:3, :3].T @ np.asarray(b, dtype=float)[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.) / 2., -1., 1.))))


def build_pacing_triggers(parameters, last, *, gauge, goal_set_expires_monotonic_s, now, keyframe_ids=None,
                          T_world_camera=None):
    """event_v1 measurements and the triggers that hold for a newest offered state.

    ``last`` is the previous build start (None before the first): its source keyframe ids, gauge
    identity and camera pose. The state-only inputs are ``gauge``, the offered state's coordinate
    generation, and ``goal_set_expires_monotonic_s``, the published goal set's expiry (None without
    one). ``keyframe_ids`` and ``T_world_camera`` (the offered pin's geometry snapshot and estimated
    camera pose) add the keyframe and motion triggers when given; None leaves them unmeasured.
    Triggers in a fixed order; empty: no build."""
    measured = dict(new_keyframes=None, move_m=None, turn_deg=None, goal_set_expires_in_s=None,
                    since_last_build_s=None, last_build_native_revision=None)
    triggers = []
    same_gauge = last is not None and tuple(last['gauge']) == tuple(gauge)
    if keyframe_ids is not None:
        measured['new_keyframes'] = len(keyframe_ids) if last is None else len(set(keyframe_ids) - last['keyframe_ids'])
    if last is not None:
        measured.update(since_last_build_s=now - last['started_monotonic_s'], last_build_native_revision=last['native_revision'])
        if same_gauge and T_world_camera is not None:  # poses of another coordinate generation do not compare
            previous, current = np.asarray(last['T_world_camera'], dtype=float), np.asarray(T_world_camera, dtype=float)
            measured.update(move_m=float(np.linalg.norm(current[:3, 3] - previous[:3, 3])),
                            turn_deg=_rotation_deg(previous, current))
    if measured['new_keyframes'] is not None and measured['new_keyframes'] >= parameters['goal_build_min_new_keyframes']:
        triggers.append('new_keyframes')
    if measured['move_m'] is not None and measured['move_m'] >= parameters['goal_build_min_move_m']:
        triggers.append('camera_move')
    if measured['turn_deg'] is not None and measured['turn_deg'] >= parameters['goal_build_min_turn_deg']:
        triggers.append('camera_turn')
    if goal_set_expires_monotonic_s is None:
        triggers.append('no_goal_set')
    else:
        measured['goal_set_expires_in_s'] = goal_set_expires_monotonic_s - now
        if measured['goal_set_expires_in_s'] <= parameters['goal_build_expiry_margin_s']:
            triggers.append('goal_set_expiring')
    if last is not None and not same_gauge:
        triggers.append('gauge_changed')
    return triggers, measured


def monitor_sweep(feed, samples, radius_m, escape='none'):
    """The execution monitor's judgement on the evidence grid: the executing route's samples (planner-frame
    positions, as the admission swept them) against the grid as it stands; brake at the first sample whose body
    sphere meets an occupied cell. Pure function of the feed's current grid (the ring has been swept before).
    ``escape`` leave_v1 (option admission_escape): the admission's own rule for a first sample inside the swept
    radius (EvidenceGrid.sweep_leaving, without the need to reach a passing sample inside this window), so the
    monitor does not brake a command that is leaving, nor one beside which evidence has just appeared while its
    route leads away; it still brakes a route that comes nearer."""
    pts = np.asarray(samples, float).reshape(-1, 3)
    grid = feed.grid
    leaving = None
    if escape == 'leave_v1':
        first, leaving = grid.sweep_leaving(pts, float(radius_m), need_clear=False)
    else:
        first = grid.sweep(pts, float(radius_m))
    along = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))) if len(pts) > 1 else np.zeros(1)
    out = dict(brake=first is not None, first_index=first, samples=int(len(pts)), radius_m=float(radius_m),
               clear_m=float(along[-1] if first is None else along[max(first - 1, 0)]), grid=grid.counts(),
               aligned=feed.T_planner_odo is not None)
    if leaving is not None:
        out['leave'] = leaving
    return out


def encode(message):
    return json.dumps(message, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'


def map_kwargs_digest(kwargs):
    """Comparable form of a map's evidence constructor options.

    renderability is excluded: an admission-only host cache deliberately omits the
    renderability views that the goal process builds."""
    value = {key: (np.asarray(item).tolist() if isinstance(item, np.ndarray) else item)
             for key, item in kwargs.items() if key != 'renderability'}
    return json.loads(json.dumps(value, sort_keys=True, default=str))


class RemoteGoalSets:
    """Host side: the child process with the GoalWorker read/stop/close contract."""
    def __init__(self, *, record, fail, clock=time.monotonic, on_graph_absent=None, on_map_committed=None,
                 on_map_build_started=None, decisions=False):
        self.record, self.fail, self.clock = record, fail, clock
        # planner_process_v1: decision requests and replies on their own pipe pair.
        if type(decisions) is not bool:
            raise ValueError('decisions must be an explicit boolean')
        self.decisions = decisions
        # goal_first_v1: the host holds the pin of each goal map build and builds its admission
        # cache for each committed goal map revision.
        self.on_map_committed, self.on_map_build_started = on_map_committed, on_map_build_started
        # Goal catalogs run here in the child, so their camera-outside-graph streak
        # (graph_reentry's trigger) is forwarded to the host after each catalog.
        self.on_graph_absent = on_graph_absent
        self.condition = threading.Condition()
        self.pending = None  # Mailbox replacement happens in the child.
        self.completed = None
        self.last_failure = self.close_failure = None
        self.stopped = False
        self.process = self.reader = None
        self.received = self.offers = 0
        self.ready_monotonic_s = None
        self.child_map_kwargs = None
        self.closed_receipt = None
        self._write_lock = threading.Lock()
        # Offers go through a one-slot mailbox and a sender thread: a blocking pipe write
        # (the child busy with a catalog) must not stall the caller, the native owner thread.
        self._mailbox = None
        self._sender = None
        self.offers_replaced = 0
        if decisions:
            self._decision_out = self._decision_in = self._decision_signal = None
            self._decision_reader = self._decision_sender = None
            self._decision_mailbox = None  # (seq, message): at most one unsent decision
            self._decision_seq = 0
            self._decision_replies = {}
            self._decision_sent = {}
            self._decision_abandoned = set()
            self._decision_channel_closed = False
            self.decision_counts = dict(sent=0, replied=0, timeouts=0, late=0, replaced_unsent=0, child_exited=0)

    def start(self, init, *, stderr_path, command=None):
        command = command or [sys.executable, '-m', 'raum.policy.goal_process']
        stderr = open(stderr_path, 'ab')
        child_fds = ()
        try:
            # The child shares the GPU with native perception: fragmentation-tolerant
            # segments let its released cache blocks return to the device.
            env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            if self.decisions:
                request_read, request_write = os.pipe()
                reply_read, reply_write = os.pipe()
                # Shared 8-byte page: the newest sent decision sequence number. Child check points
                # read it with no system call, so a pending decision is seen before the child's
                # decision thread has even been scheduled to read its pipe.
                signal_fd = os.memfd_create('raum-decision-signal')
                os.ftruncate(signal_fd, DECISION_SIGNAL_BYTES)
                self._decision_signal = mmap.mmap(signal_fd, DECISION_SIGNAL_BYTES)
                child_fds = (request_read, reply_write, signal_fd)
                try:
                    self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=stderr, env=env, pass_fds=child_fds)
                except BaseException:
                    os.close(request_write)
                    os.close(reply_read)
                    raise
                self._decision_out = os.fdopen(request_write, 'wb')
                self._decision_in = os.fdopen(reply_read, 'rb')
            else:
                self.process = subprocess.Popen(command,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=env)
        finally:
            stderr.close()
            for fd in child_fds:  # the child's ends live only in the child
                os.close(fd)
        self.reader = threading.Thread(target=self._read, name='goal-process-reader', daemon=True)
        self.reader.start()
        if self.decisions:
            self._decision_reader = threading.Thread(target=self._read_decisions,
                name='goal-process-decision-reader', daemon=True)
            self._decision_reader.start()
            init = dict(init, decision_fds=list(child_fds[:2]), decision_signal_fd=child_fds[2],
                        decision_schema=DECISION_SCHEMA)
        self.send(dict(init, type='init', schema=SCHEMA))
        return self.process.pid

    # planner_process_v1 decisions -------------------------------------------

    def decide(self, message, *, wait_until_monotonic_s):
        """Send one decision request and wait for its reply until `wait_until_monotonic_s`.

        Returns dict(outcome=reply|timeout|stopped|child_exited, decision_seq, reply, ...).
        A request that is not answered in time is abandoned: its reply, if any, is recorded as
        late and never returned. Only the newest unsent request is ever written."""
        if not self.decisions:
            raise RuntimeError('goal process was started without a decision channel')
        with self.condition:
            self._decision_seq += 1
            seq = self._decision_seq
            queued = self.clock()
            result = dict(decision_seq=seq, queued_monotonic_s=queued, reply=None)
            if self.stopped:
                result.update(outcome='stopped', returned_monotonic_s=self.clock())
                return result
            if self._decision_mailbox is not None:
                self._decision_abandoned.add(self._decision_mailbox[0])
                self.decision_counts['replaced_unsent'] += 1
            self._decision_mailbox = (seq, dict(message, type='decision', schema=DECISION_SCHEMA,
                decision_seq=seq, host_queued_monotonic_s=queued))
            if self._decision_sender is None:
                self._decision_sender = threading.Thread(target=self._send_decisions,
                    name='goal-process-decision-sender', daemon=True)
                self._decision_sender.start()
            self.condition.notify_all()
            while True:
                if seq in self._decision_replies:
                    result.update(outcome='reply', reply=self._decision_replies.pop(seq))
                    self.decision_counts['replied'] += 1
                    break
                exited = self.process is None or self.process.poll() is not None
                if self._decision_channel_closed or self.close_failure is not None or exited:
                    result['outcome'] = 'child_exited'
                    self.decision_counts['child_exited'] += 1
                    break
                if self.stopped:
                    result['outcome'] = 'stopped'
                    break
                remaining = wait_until_monotonic_s - self.clock()
                if remaining <= 0:
                    result['outcome'] = 'timeout'
                    self.decision_counts['timeouts'] += 1
                    break
                self.condition.wait(timeout=min(remaining, .05))
            if result['outcome'] != 'reply':
                self._decision_abandoned.add(seq)
                if self._decision_mailbox is not None and self._decision_mailbox[0] == seq:
                    self._decision_mailbox = None  # never sent: nothing will answer it
            result['sent_monotonic_s'] = self._decision_sent.pop(seq, None)
            # Bounded bookkeeping: older sequence numbers can no longer be waited on.
            self._decision_abandoned = {value for value in self._decision_abandoned if value > seq - 64}
            self._decision_sent = {key: value for key, value in self._decision_sent.items() if key > seq - 64}
            result['returned_monotonic_s'] = self.clock()
        return result

    def _send_decisions(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopped or self._decision_channel_closed
                    or self._decision_mailbox is not None)
                if self.stopped or self._decision_channel_closed:
                    return
                (seq, message), self._decision_mailbox = self._decision_mailbox, None
                # Stamped before the write so a fast reply never finds it missing.
                sent = self._decision_sent[seq] = self.clock()
                self.decision_counts['sent'] += 1
            line = encode(dict(message, host_sent_monotonic_s=sent)).encode()
            try:
                # Announce the decision (only one actually written), then write it.
                self._decision_signal[:DECISION_SIGNAL_BYTES] = seq.to_bytes(DECISION_SIGNAL_BYTES, 'little')
                self._decision_out.write(line)
                self._decision_out.flush()
            except (BrokenPipeError, OSError, ValueError):
                with self.condition:
                    self._decision_channel_closed = True
                    self.condition.notify_all()
                return

    def _read_decisions(self):
        try:
            for line in self._decision_in:
                message = json.loads(line)
                if message.get('type') != 'decision_reply' or type(message.get('decision_seq')) is not int:
                    raise ValueError('unexpected message on the decision channel')
                message['host_received_monotonic_s'] = self.clock()
                seq = message['decision_seq']
                with self.condition:
                    late = seq in self._decision_abandoned or seq > self._decision_seq
                    if late:
                        self.decision_counts['late'] += 1
                    else:
                        self._decision_replies[seq] = message
                    self.condition.notify_all()
                if late:
                    self.record(dict(event='planner_decision_late_reply', decision_seq=seq,
                        request_id=message.get('request_id'), status=message.get('status'),
                        host_sent_monotonic_s=message.get('host_sent_monotonic_s'),
                        child_received_monotonic_s=message.get('child_received_monotonic_s'),
                        child_completed_monotonic_s=message.get('child_completed_monotonic_s'),
                        host_received_monotonic_s=message['host_received_monotonic_s']))
        except Exception as error:
            with self.condition:
                stopped = self.stopped
                if self.close_failure is None:
                    self.close_failure = dict(type=type(error).__name__, message=str(error))
            if not stopped:
                self.fail('goal process decision channel failure: ' + str(error))
        finally:
            with self.condition:
                self._decision_channel_closed = True
                self.condition.notify_all()

    def send(self, message):
        line = encode(message).encode()
        with self._write_lock:
            if self.process is None or self.process.poll() is not None:
                return False
            try:
                self.process.stdin.write(line)
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                return False
        return True

    def offer(self, message):
        """Queue the newest offer for the sender thread; an unsent older offer is replaced
        (the child acts only on its newest offer)."""
        with self.condition:
            if self.stopped:
                return False
            self.offers_replaced += self._mailbox is not None
            self._mailbox = message
            self.offers += 1
            if self._sender is None:
                self._sender = threading.Thread(target=self._send_offers, name='goal-process-sender', daemon=True)
                self._sender.start()
            self.condition.notify_all()
        return True

    def _send_offers(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopped or self._mailbox is not None)
                if self.stopped:
                    return
                message, self._mailbox = self._mailbox, None
            self.send(dict(message, type='offer'))

    def _read(self):
        try:
            for line in self.process.stdout:
                message = json.loads(line)
                kind = message.get('type')
                if kind == 'goal_set':
                    batch = GoalSet(message['job_id'], tuple(message['dependency_identity']),
                        tuple(message['input_identity']), message['created_monotonic_s'],
                        message['completed_monotonic_s'], message['expires_monotonic_s'],
                        message['payload_json'].encode())
                    with self.condition:
                        if not self.stopped:
                            self.completed = batch
                            self.received += 1
                    self.record(dict(event='goal_set_received', job_id=batch.job_id,
                        completed_monotonic_s=batch.completed_monotonic_s,
                        received_monotonic_s=self.clock(), expires_monotonic_s=batch.expires_monotonic_s,
                        dependency_identity=list(batch.dependency_identity)))
                elif kind == 'record':
                    row = dict(message['row'], goal_process=True)
                    # The host journal stamps its own receipt time.
                    row['child_monotonic_s'] = row.pop('monotonic_s', None)
                    self.record(row)
                elif kind == 'ready':
                    self.ready_monotonic_s = message['monotonic_s']
                    self.child_map_kwargs = message['map_kwargs']
                    self.record(dict(event='goal_process_ready', child_pid=self.process.pid,
                        setup_wall_s=message['setup_wall_s'], ready_monotonic_s=message['monotonic_s']))
                elif kind == 'map_build_started':
                    if self.on_map_build_started is not None:
                        self.on_map_build_started(message['state_ref'])
                elif kind == 'map_committed':
                    if self.on_map_committed is not None:
                        self.on_map_committed(message['state_ref'], message['native_revision'])
                elif kind == 'graph_absent_streak':
                    if self.on_graph_absent is not None:
                        self.on_graph_absent(int(message['value']))
                elif kind == 'last_failure':
                    with self.condition:
                        self.last_failure = message['failure']
                elif kind == 'failure':
                    with self.condition:
                        self.close_failure = message['failure']
                    self.record(dict(event='goal_process_failure', **message['failure']))
                    self.fail('goal process failure: ' + message['failure']['message'])
                elif kind == 'closed':
                    self.closed_receipt = message['receipt']
        except Exception as error:
            with self.condition:
                self.close_failure = dict(type=type(error).__name__, message=str(error))
            self.fail('goal process protocol failure: ' + str(error))
            return
        with self.condition:
            stopped = self.stopped
        if not stopped:
            self.fail('goal process exited unexpectedly (exit %s)' % self.process.poll())

    def read(self, dependency_identity, *, map_policy='exact_map_v1'):
        with self.condition:
            value = self.completed
        return None if value is None else value.read(dependency_identity, self.clock(), map_policy=map_policy)

    def submit(self, job):
        raise RuntimeError('goal process produces its own jobs from ready offers')

    def stop_admission(self):
        with self.condition:
            if self.stopped:
                return
            self.stopped = True
            self._mailbox = None
            if self.decisions and self._decision_mailbox is not None:
                self._decision_abandoned.add(self._decision_mailbox[0])
                self._decision_mailbox = None
            self.condition.notify_all()
        self.send(dict(type='stop'))

    def _close_decision_requests(self, deadline_monotonic_s):
        """End of the decision request stream: the child's decision thread reads EOF and exits."""
        sender = self._decision_sender
        if sender is not None:
            sender.join(max(0., min(1., deadline_monotonic_s - self.clock())))
        if self._decision_out is not None:
            try:
                self._decision_out.close()
            except OSError:
                pass

    def close(self, deadline_monotonic_s):
        self.stop_admission()
        if self.process is None:
            return dict(clean_exit=True, process_started=False)
        if self.decisions:
            self._close_decision_requests(deadline_monotonic_s)
        self.send(dict(type='close', deadline_monotonic_s=deadline_monotonic_s))
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            code = self.process.wait(timeout=max(.1, deadline_monotonic_s - self.clock()))
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise TimeoutError('goal process did not exit before the cleanup deadline')
        if self.reader is not None:
            self.reader.join(max(0., deadline_monotonic_s - self.clock()))
        if self.decisions and self._decision_reader is not None:
            self._decision_reader.join(max(0., deadline_monotonic_s - self.clock()))
        receipt = dict(clean_exit=code == 0 and self.closed_receipt is not None, exit_code=code,
            child_pid=self.process.pid, offers_sent=self.offers, offers_replaced_unsent=self.offers_replaced,
            goal_sets_received=self.received,
            child_receipt=self.closed_receipt, last_failure=self.last_failure,
            close_failure=self.close_failure)
        if self.decisions:
            with self.condition:
                receipt['decisions'] = dict(self.decision_counts)
        if not receipt['clean_exit']:
            raise RuntimeError('goal process did not close cleanly: %s' % json.dumps(receipt, default=str))
        return receipt


def _agent_functions():
    from raum.policy.goal_actions import RaumGoalActionAgent
    from raum.policy.room import RaumRoomAgent
    from raum.policy.unified import RaumUnifiedAgent
    return dict(
        _planning_volume_options=RaumGoalActionAgent._planning_volume_options,
        _compute_goal_job=RaumGoalActionAgent._compute_goal_job,
        _check_goal_context=RaumGoalActionAgent._check_goal_context,
        _finalize_goal_job=RaumGoalActionAgent._finalize_goal_job,
        _close_goal_owner=RaumGoalActionAgent._close_goal_owner,
        _select_local_observation=RaumUnifiedAgent._select_local_observation,
        _materialize_local_observation=RaumUnifiedAgent._materialize_local_observation,
        _prepare_declared_grid=RaumRoomAgent._prepare_declared_grid)


class ChildGoalOwner:
    """The agent's own goal-job functions, bound to child-owned operands."""
    MAX_PINS = 16

    def __init__(self, out):
        self._out = out
        self._out_lock = threading.Lock()
        self.condition = threading.Condition()
        self.stop = False
        self.error = None
        self.context = None
        self.maps = None
        self._offer = None
        self._offer_sequence = 0
        self._attempted = None
        self._pins = OrderedDict()
        self._journal = None
        self._goal_slow_planner = None
        self._goal_sequence = 0
        self._goal_last_submission = None
        self._latest_native_identity = None
        self.goal_production_policy = 'ready_state_v1'
        # Offer retry: builder completion wake-ups (counted under self.condition), the reason the
        # last attempt was unsettled, and the counted unsettled outcomes since the last journaled
        # producer receipt (skipped_attempts on that receipt).
        self._producer_wakeups = 0
        self._retry_state = None
        self._skipped_attempts = {}
        # Build pacing (setup binds the option): event_v1 parameters, the previous build start's
        # source keyframe ids / gauge / camera pose, and published goal sets (a pacing wait's wake-up).
        self.goal_build_pacing = 'interval_v1'
        self._build_pacing = {}
        self._build_pacing_last = None
        self._build_pacing_eval = None  # the last pin evaluation: monotonic time, goal sets seen then
        self._pacing_counts = dict(state=0, pin=0)  # trigger evaluations since the last build start
        self._goal_set_publications = 0
        for name, function in _agent_functions().items():
            setattr(self, name, function.__get__(self))
        # planner_process_v1 decision state (unused by the default host_v1 admission owner).
        self._decision_lock = threading.Lock()
        self._decision_maps = OrderedDict()  # submitted goal job id -> its committed map tuple
        self._decision_basis = None  # (GoalSet, committed map tuple) of the newest published goal set
        self._decision_ready = False
        self._decision_pins = OrderedDict()
        self._decision_rows = self._decision_state = None
        self._decision_owner_planner = self._decision_agent = self._decision_thread = None
        self._decision_in = self._decision_out = None
        self._decision_out_lock = threading.Lock()
        self.decision_counts = dict(handled=0, completed=0, cache_pending=0, errors=0, expired=0, stopped=0)
        # Decision priority: while a decision is being handled, the build, catalog and offer
        # producer threads park at their check points (_decision_yield).
        self._priority = threading.Condition()
        self._decision_active_seq = None
        self._yield_entered = {}  # role -> monotonic time its thread parked (for the active decision)
        self._yield_acc = {}  # role -> seconds parked during the active decision
        self._yielded_for = {}  # role -> decision seq it last parked for (once per decision)
        self.yield_totals = {}  # role -> dict(seconds, waits, capped)

    def send(self, message):
        with self._out_lock:
            self._out.write(encode(message))
            self._out.flush()

    def _record(self, row):
        row = dict(row)
        row.setdefault('monotonic_s', time.monotonic())
        if row.get('event') == 'gaussian_cache_completed':
            # Release blocks of superseded caches so the host's native estimator,
            # not this child's allocator, keeps the shared device memory.
            import torch
            row['cuda_reserved_before_release_bytes'] = torch.cuda.memory_reserved()
            torch.cuda.empty_cache()
            row.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                cuda_reserved_bytes=torch.cuda.memory_reserved(),
                cuda_max_allocated_bytes=torch.cuda.max_memory_allocated())
        if self._journal is not None:
            self._journal.write(json.dumps(row, sort_keys=True, default=str) + '\n')
            self._journal.flush()
        if row.get('event') in BUILDER_COMPLETION_EVENTS:
            # The builder has already left its building state: an offer waiting on that build
            # (produce: sequential_wait / sequential_build_started / compatible_cache_pending) retries now.
            with self.condition:
                self._producer_wakeups += 1
                self.condition.notify_all()
        if row.get('event') in FORWARDED_EVENTS:
            self.send(dict(type='record', row=json.loads(json.dumps(row, default=str))))
        if (row.get('event') == 'gaussian_cache_completed' and row.get('admitted')
                and getattr(self, 'goal_map_sync', 'host_first_v1') == 'goal_first_v1'):
            state_ref = self._offered_states.get(row.get('map_native_revision'))
            if state_ref is not None:
                self.send(dict(type='map_committed', state_ref=state_ref, native_revision=row['map_native_revision']))
        if row.get('event') == 'goal_catalog_result':
            self.send(dict(type='graph_absent_streak', value=int(getattr(self, '_graph_absent_streak', 0))))
        if row.get('event') == 'goal_proposal_end':
            if row.get('success') and row.get('admitted'):
                self._send_goal_set()
                if self.goal_build_pacing == 'event_v1':
                    # A new expiry: a producer in a pacing wait re-evaluates its triggers.
                    with self.condition:
                        self._goal_set_publications += 1
                        self.condition.notify_all()
            elif not row.get('success'):
                self.send(dict(type='last_failure', failure=self.worker.last_failure))
            if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
                self._settle_decision_basis(row)

    def _fail(self, reason):
        with self.condition:
            if self.error is not None:
                return
            self.error = str(reason)
            self.condition.notify_all()
        self._record(dict(event='terminal_failure', error=self.error))
        self.send(dict(type='failure', failure=dict(type='GoalProcessFailure', message=self.error)))

    def _send_goal_set(self):
        batch = self.worker.completed
        self.send(dict(type='goal_set', job_id=batch.job_id,
            dependency_identity=list(batch.dependency_identity),
            input_identity=json.loads(json.dumps(list(batch.input_identity), default=str)),
            created_monotonic_s=batch.created_monotonic_s, completed_monotonic_s=batch.completed_monotonic_s,
            expires_monotonic_s=batch.expires_monotonic_s, payload_json=batch.payload_json.decode()))

    # Setup ---------------------------------------------------------------

    def setup(self, init):
        started = time.monotonic()
        self.init = init
        self.config = dict(init['config'])
        for key, value in init['goal_options'].items():
            setattr(self, key, value)
        from raum.planning.operational_volume import normalize_planning_volume
        self.planning_volume_m = normalize_planning_volume(init['goal_options'].get('planning_volume_m'))
        admission = init['goal_options'].get('goal_admission_policy', 'compare3_v1')
        from raum.planning.goal_actions import GOAL_ADMISSION_POLICIES
        if admission not in GOAL_ADMISSION_POLICIES:
            raise ValueError('unsupported child goal_admission_policy')
        self.goal_admission_policy = admission
        focus = init['goal_options'].get('global_room_focus', 'legacy5_v1')
        if focus not in ('legacy5_v1', 'uniform_v1') or (
                focus == 'uniform_v1' and init['goal_options'].get('goal_candidates') != 'global'):
            raise ValueError('unsupported child global_room_focus/candidate combination')
        self.start_allowance_policy = init['goal_options'].get('start_allowance_policy', 'native_v1')
        if self.start_allowance_policy not in ('native_v1', 'current_cell_v1'):
            raise ValueError('unsupported child start_allowance_policy')
        if self.start_allowance_policy != 'native_v1':
            self._start_allowance_role = 'goal_process'
            self._start_allowance_sink = self._record
        self.goal_score_lifetime_s = init['goal_options'].get('goal_score_lifetime_s', 2.)
        self.goal_map_sync = init['goal_options'].get('goal_map_sync', 'host_first_v1')
        if self.goal_map_sync not in ('host_first_v1', 'goal_first_v1'):
            raise ValueError('unsupported child goal_map_sync')
        self.admission_owner = init['goal_options'].get('admission_owner', 'host_v1')
        if self.admission_owner not in ('host_v1', 'planner_process_v1'):
            raise ValueError('unsupported child admission_owner')
        self.goal_build_pacing = init['goal_options'].get('goal_build_pacing', 'interval_v1')
        self._build_pacing = validate_build_pacing(self.goal_build_pacing,
            {name: value for name, value in init['goal_options'].items() if name.startswith('goal_build_')
             and name != 'goal_build_pacing'}, goal_score_lifetime_s=self.goal_score_lifetime_s)
        if self.goal_build_pacing != 'interval_v1' and self.goal_map_sync != 'goal_first_v1':
            raise ValueError('child goal_build_pacing event_v1 requires goal_first_v1')
        if self.admission_owner == 'planner_process_v1':
            admission, fds = init.get('admission'), init.get('decision_fds')
            if self.goal_map_sync != 'goal_first_v1':
                raise ValueError('child planner_process_v1 admission requires goal_first_v1')
            if (not isinstance(admission, dict) or admission.get('schema') != 'raum_planner_admission_v1'
                    or not isinstance(fds, list) or len(fds) != 2 or any(type(fd) is not int for fd in fds)):
                raise ValueError('child planner_process_v1 admission requires its planner options and decision channel')
            if admission['planner_options'].get('device') != 'cpu':
                raise ValueError('child planner_process_v1 admission must run on CPU operands')
        self._offered_states = OrderedDict()  # native revision -> publication state_ref (goal_first_v1)
        self._catalog_map_revision = None
        self.planner_owner = threading.get_ident()
        self.planner_timing_policy = init['planner_timing_policy']
        os.makedirs(init['output_dir'], exist_ok=True)
        self._journal = open(os.path.join(init['output_dir'], 'events.jsonl'), 'a')
        if not os.path.isabs(self.config['repo_root']):
            raise ValueError('goal process requires an absolute R3CON root')
        root = str(os.path.realpath(self.config['repo_root']))
        if root not in sys.path:
            sys.path.insert(0, root)
        os.chdir(init['cwd'])
        import torch
        probe = torch.zeros(1, device=self.config['device'])
        probe.add_(1.)
        self._prepare_declared_grid(root)
        from raum.planning.gaussian_map import GaussianRoomMap
        from raum.policy.joint import VOLUME
        # planner_process_v1: the builder also prepares the CPU operands admission reads, so the
        # decision thread never copies a CUDA tensor (gaussian_map.cpu_admission_evidence).
        self.maps = GaussianRoomMap(repo_root=self.config['repo_root'], volume=self.planning_volume_m,
            device=self.config['device'], variant=self.config['variant'],
            prepared_graph_key_table=self.prepared_graph_key_table,
            cpu_admission_operands=getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1',
            record=self._record, **init['map_options'])
        self._keyframe_depths = None
        self._evidence_feed = None
        if (init.get('admission') or {}).get('planner_options', {}).get('local_safety_source') == 'body_sweep_v1':
            # evidence grid (2026-11-08): one occupancy grid with evidence; the planner sweeps the body along it
            from raum.planning.evidence_feed import EvidenceFeed
            self._evidence_feed = EvidenceFeed(self.planning_volume_m, device=self.config['device'], record=self._record,
                                              fast_free_backoff_m=init['admission']['planner_options'].get('fast_free_backoff_m'))
            self.maps.evidence_feed = self._evidence_feed
            # admission_escape: the execution monitor reads the admission's rule (monitor_sweep)
            self._admission_escape = init['admission']['planner_options'].get('admission_escape', 'none')
        if init['map_options'].get('ray_depth_source') == 'moge_frames_v1':
            # S6: the planning map's rays from the harvested MoGe frames (every decision's pinned bank)
            from raum.reactive.keyframe_depths import KeyframeDepthArchive
            self._keyframe_depths = KeyframeDepthArchive(level=int(init['map_options'].get('ray_depth_level', 3)))
            self.maps.ray_depth_provider = self._keyframe_depths.lookup
        self.worker = GoalWorker(self._compute_goal_job, record=self._record,
            close_owner=self._close_goal_owner, finalize=self._finalize_goal_job,
            goal_score_lifetime_s=self.goal_score_lifetime_s)
        if self.admission_owner == 'planner_process_v1':
            self._decision_in = os.fdopen(init['decision_fds'][0], 'rb')
            self._decision_out = os.fdopen(init['decision_fds'][1], 'wb')
            signal = init.get('decision_signal_fd')
            if signal is not None:
                self._decision_signal = mmap.mmap(signal, DECISION_SIGNAL_BYTES, access=mmap.ACCESS_READ)
                os.close(signal)
            # Decisions take priority: the map builder and the goal catalogs park at their check points.
            self.maps._yield_point = self._decision_yield
            self._catalog_yield_point = self._decision_yield
        setup_row = dict(event='goal_process_setup', pid=os.getpid(), wall_s=time.monotonic()-started)
        if self.goal_build_pacing != 'interval_v1':
            setup_row['goal_build_pacing'] = dict(self._build_pacing, policy=self.goal_build_pacing)
        self._record(setup_row)
        self.send(dict(type='ready', monotonic_s=time.monotonic(), setup_wall_s=time.monotonic()-started,
            map_kwargs=map_kwargs_digest(self.maps._kwargs)))

    def _planning_map_options(self):
        return dict(self.init['map_options'])

    def begin(self, context):
        from types import SimpleNamespace
        from raum.perception.current_pose import CompositePoseStore
        from raum.perception.joint_state import JointStateStore
        self.context = dict(epoch_monotonic_s=context['epoch_monotonic_s'],
            deadline_monotonic_s=context['deadline_monotonic_s'])
        self.planner = SimpleNamespace(**context['planner_rates'])
        # The host's goal heading band (pitch_range_v2), known only after the embodiment.
        self.camera_pitch_range_deg = context.get('camera_pitch_range_deg')
        self.maps.bind_episode_deadline(context['deadline_monotonic_s'])
        if context['safety_margin_m'] is not None:
            self.maps.set_safety_margin(context['safety_margin_m'],
                                        kernel_policy=context.get('safety_kernel_policy', 'ceil_v1'))
        # The host's surface deferral (init goal_options.defer_surface, from RAUM_DEFER_SURFACE):
        # a deferred surface is materialized and validated by its first real reader, the map builder
        # (the snapshot's lazy surface); the decision thread reads only ids, metadata and components.
        defer_surface = bool(getattr(self, 'defer_surface', False))
        self.native_store = JointStateStore(context['joint_state_root'], self.config['episode_id'],
            depth_validity_policy=self.config['depth_validity_policy'],
            gaussian_surface=self.config.get('gaussian_surface', False),
            content_audit_policy=self.config.get('content_audit_policy', 'full'), defer_surface=defer_surface)
        self.reader = CompositePoseStore(context['composite_root'], self.config['episode_id'],
            self.native_store, self.config['initial_calibration'], context['native_pid'],
            frontend_phase_policy=self.config.get('frontend_phase_policy', 'final_only_v1'),
            **_inventory_kwargs(context))
        expected = context['host_map_kwargs']
        actual = map_kwargs_digest(self.maps._kwargs)
        if actual != expected:
            raise ValueError('goal process map options differ from the host map: %s vs %s' % (actual, expected))
        self._record(dict(event='goal_process_context', context=context))
        if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
            if context.get('pitch_range_rad') is None:
                raise ValueError('planner-process admission requires the declared attitude pitch range')
            # The decision thread's own stores and pins: never shared with the offer producer.
            self._decision_native_store = JointStateStore(context['joint_state_root'], self.config['episode_id'],
                depth_validity_policy=self.config['depth_validity_policy'],
                gaussian_surface=self.config.get('gaussian_surface', False),
                content_audit_policy=self.config.get('content_audit_policy', 'full'), defer_surface=defer_surface)
            self._decision_reader = CompositePoseStore(context['composite_root'], self.config['episode_id'],
                self._decision_native_store, self.config['initial_calibration'], context['native_pid'],
                frontend_phase_policy=self.config.get('frontend_phase_policy', 'final_only_v1'),
                **_inventory_kwargs(context))
            self._decision_rates = dict(context['planner_rates'])
            self._decision_agent = _DecisionAgent(self, self.init['admission']['agent_options'],
                                                  context['pitch_range_rad'], context.get('body_radius_m'))
            with self.condition:
                self._decision_ready = True
                self.condition.notify_all()

    # Production ------------------------------------------------------------

    def _pin(self, publication):
        key = (publication['state_ref']['revision'], publication['payload_sha256'])
        pin = self._pins.get(key)
        if pin is None:
            if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
                # Offer pin loads give way to a pending decision between source checks.
                pin = self.reader.load(publication, check_cancel=lambda: self._decision_yield('producer'))
            else:
                pin = self.reader.load(publication)
            self._pins[key] = pin
            while len(self._pins) > self.MAX_PINS:
                self._pins.popitem(last=False)
        else:
            self._pins.move_to_end(key)
        return pin

    def receive_offer(self, message):
        with self.condition:
            self._offer = message
            self._offer_sequence += 1
            self.condition.notify_all()

    def produce(self, offer):
        """The host producer's steps after its own cache read, on child operands."""
        from raum.policy.goal_actions import dependency_identity
        from raum.planning.gaussian_map import gauge_identity
        started = time.monotonic()
        receipt = dict(event='goal_producer_trigger', production_policy='goal_process_v1',
            trigger_kind='ready_publication_offer', host_revision=offer['publication']['state_ref']['revision'],
            host_offered_monotonic_s=offer['offered_monotonic_s'], child_started_monotonic_s=started,
            host_cache_native_revision=offer['cache_source']['revision'], submitted=False, job_id=None,
            result_reason='not_submitted')
        try:
            if self.stop or self.error or started >= self.context['deadline_monotonic_s']:
                receipt['result_reason'] = 'stopped_or_episode_expired'
                return
            sequential = self.goal_map_sync == 'goal_first_v1'
            if sequential:
                # Build, then that map's catalogs, then the next build: no build beside a catalog.
                with self.worker.condition:
                    catalog_busy = self.worker.pending is not None or self.worker.running is not None
                with self.maps._condition:
                    building = self.maps._building is not None or self.maps._pending is not None
                    complete = self.maps._complete
                if catalog_busy or building:
                    receipt['result_reason'] = 'sequential_wait'
                    receipt['_retry'] = dict(catalog_busy=catalog_busy, building=building)
                    return False
                new_map = complete is not None and complete[0].revision != self._catalog_map_revision
            # event_v1: the next build waits for a pacing trigger (_pacing_wait).
            paced = sequential and self.goal_build_pacing == 'event_v1'
            latest = offer['latest_native_identity']
            with self.condition:
                self._latest_native_identity = (latest[0], tuple(latest[1]))
            if paced and not new_map and (self._pacing_interval_wait(receipt) or self._pacing_wait(receipt, offer)):
                return False
            pin = self._pin(offer['publication'])  # a pin the pacing evaluation loaded is reused here
            source_ref = offer['cache_source']
            source = self.native_store.load(source_ref['manifest_path'], expected_sha256=source_ref['manifest_sha256'])
            if source.revision != source_ref['revision']:
                raise ValueError('offered cache source revision mismatch')
            with self.maps._condition:
                if self.maps._failure is not None:
                    raise RuntimeError('Gaussian cache builder failed') from self.maps._failure
                if not sequential or not new_map:
                    offered = self.maps._offer_locked(source)
                    if sequential and offered['queued']:
                        self._offered_states[source.revision] = copy.deepcopy(offer['publication']['state_ref'])
                        while len(self._offered_states) > self.MAX_PINS:
                            self._offered_states.popitem(last=False)
                        self.send(dict(type='map_build_started', state_ref=self._offered_states[source.revision]))
                else:
                    offered = dict(queued=False, reason='catalog_before_next_build')
            if paced and offered['queued']:
                self._pacing_build_started(source, pin)
            receipt['map_offer_reason'] = offered['reason']
            if sequential and not new_map:
                receipt['result_reason'] = 'sequential_build_started'
                return False  # retried: catalogs follow once this build completes
            completed = self.maps.completed_context(pin)
            receipt['cache_read_monotonic_s'] = time.monotonic()
            if completed is None:
                if sequential:  # e.g. a new coordinate generation: build the newest publication
                    if paced and (self._pacing_interval_wait(receipt) or self._pacing_wait(receipt, offer)):
                        return False
                    with self.maps._condition:
                        offered = self.maps._offer_locked(source)
                    receipt['map_offer_reason'] = offered['reason']
                    if offered['queued']:
                        self._offered_states[source.revision] = copy.deepcopy(offer['publication']['state_ref'])
                        self.send(dict(type='map_build_started', state_ref=self._offered_states[source.revision]))
                        if paced:
                            self._pacing_build_started(source, pin)
                receipt['result_reason'] = 'compatible_cache_pending'
                return False
            source, evidence, accepted, build = completed
            receipt.update(cache_native_revision=source.revision,
                cache_completed_monotonic_s=build['completed_monotonic_s'])
            position = np.asarray(pin.pose_context['T_world_camera'], dtype=float)[:3, 3]
            last = self._goal_last_submission
            interval = getattr(self, 'goal_min_interval_s', 0.)
            if interval and last is not None and started - last[1] < interval:
                receipt['result_reason'] = 'throttled_min_interval'
                receipt['_retry'] = dict(remaining_s=max(0., last[1] + interval - started))
                return False
            if (getattr(self, 'continuous_motion', False) and last is not None and last[0] == source.revision
                    and started - last[1] < 1. and np.linalg.norm(position - last[2]) < .15):
                receipt['result_reason'] = 'throttled_same_map_and_pose'
                return True
            pins = tuple(self._pin(p) for p in offer['local_candidates'])
            if all(candidate is not pin for candidate in pins):
                pins = (*pins, pin)
            kind, local_pin, local_source = selected = self._select_local_observation(pins, gauge_identity(source))
            local_identity = (kind, local_pin.host_revision, local_pin.manifest_sha256,
                local_source['source_id'], float(local_source['time_s']),
                local_source.get('target_joint_revision', local_pin.geometry_snapshot.revision),
                local_source.get('commit_revision'))
            identity = dependency_identity(source, evidence)
            created = time.monotonic()
            deadline = min(created + self.goal_job_deadline_s, self.context['deadline_monotonic_s'])
            if created >= deadline:
                receipt['result_reason'] = 'episode_expired_before_goal_submission'
                return True
            self._goal_sequence += 1
            job_id = 'goal-%06d' % self._goal_sequence
            feedback, generation = tuple(offer['feedback']), offer['feedback_generation']
            payload = dict(completed=completed, pin=pin, selected_local=selected,
                feedback=feedback, production_policy='ready_state_v1')
            job = ProposalJob(job_id, identity, (*identity, pin.host_revision, local_identity, generation),
                created, deadline, self.context['deadline_monotonic_s'], payload)
            retain = getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1'
            if retain:
                # planner_process_v1: decisions admit on this job's own map once its goals publish.
                with self._decision_lock:
                    self._decision_maps[job_id] = completed
                    while len(self._decision_maps) > 3:
                        self._decision_maps.popitem(last=False)
            with self.worker.condition:
                replaced = self.worker.pending
                submitted = self.worker.submit(job)
            if retain and not submitted:
                with self._decision_lock:
                    self._decision_maps.pop(job_id, None)
            if submitted:
                self._goal_last_submission = (source.revision, started, position)
                self._catalog_map_revision = source.revision
            receipt.update(submitted=submitted, job_id=job_id, original_job_deadline_monotonic_s=deadline,
                local_identity=list(local_identity), feedback_generation=generation,
                replaced_job_id=replaced.job_id if submitted and replaced is not None else None,
                result_reason='queued' if submitted else 'duplicate_or_stopped')
            return True
        except Exception as error:
            receipt.update(result_reason='producer_integrity_failure',
                error=dict(type=type(error).__name__, message=str(error)))
            self._fail('goal process producer integrity failure: ' + type(error).__name__ + ': ' + str(error))
            return True
        finally:
            receipt['child_wall_s'] = time.monotonic() - started
            self._record_producer_receipt(receipt)

    # event_v1 build pacing (goal_first_v1 only; never consulted under interval_v1) -------------

    def _pacing_interval_wait(self, receipt):
        """The previous build started less than goal_build_min_interval_s ago: wait (no pin load)."""
        last = self._build_pacing_last
        if last is None:
            return False
        remaining = last['started_monotonic_s'] + self._build_pacing['goal_build_min_interval_s'] - time.monotonic()
        if remaining <= 0.:
            return False
        receipt['result_reason'] = 'pacing_wait'
        receipt['_retry'] = dict(remaining_s=remaining, goal_sets_seen=self._goal_set_publications,
                                 waiting_for='min_interval')
        return True

    def _pacing_wait(self, receipt, offer):
        """The event_v1 trigger gate for the newest offer. Read without a pin: the expiry of the goal
        set this process last published (the goal worker's completed set) and the offer's coordinate
        generation (latest_native_identity; the host forwards only publications of that generation).
        Read from the offered pin, loaded at most every goal_build_pacing_eval_s, after a goal-set
        publication, or when a state trigger already holds (the build needs the pin then): the
        keyframe source ids of its geometry snapshot and its estimated camera pose (pose_context
        T_world_camera). A loaded pin stays cached for the build. Without a trigger: wait for a newer
        offer, a goal-set publication, this offer's due evaluation or the expiry margin. A started
        build's receipt records every trigger and measurement."""
        from raum.planning.gaussian_map import gauge_identity
        now = time.monotonic()
        seen = self._goal_set_publications  # before the expiry read: a later publication wakes the wait
        with self.worker.condition:
            batch = self.worker.completed
        expires = None if batch is None else batch.expires_monotonic_s
        parameters, last, counts = self._build_pacing, self._build_pacing_last, self._pacing_counts
        triggers, measured = build_pacing_triggers(parameters, last, gauge=tuple(offer['latest_native_identity'][1]),
                                                   goal_set_expires_monotonic_s=expires, now=now)
        counts['state'] += 1
        evaluation = self._build_pacing_eval
        due = (bool(triggers) or evaluation is None or evaluation['goal_sets_seen'] != seen
               or now - evaluation['monotonic_s'] >= parameters['goal_build_pacing_eval_s'])
        if due:
            pin = self._pin(offer['publication'])
            snapshot = pin.geometry_snapshot
            triggers, measured = build_pacing_triggers(parameters, last, gauge=gauge_identity(snapshot),
                goal_set_expires_monotonic_s=expires, now=now,
                keyframe_ids=[record['source_id'] for record in snapshot.keyframes],
                T_world_camera=pin.pose_context['T_world_camera'])
            counts['pin'] += 1
            self._build_pacing_eval = dict(monotonic_s=now, goal_sets_seen=seen)
        if triggers:
            receipt.update(pacing_trigger=triggers[0], pacing=dict(measured, triggers=triggers,
                                                                   evaluations_since_last_build=dict(counts)))
            return False
        # Wake at the expiry margin; an offer not evaluated also when its evaluation becomes due.
        remaining = measured['goal_set_expires_in_s'] - parameters['goal_build_expiry_margin_s']
        if not due:
            remaining = min(remaining, evaluation['monotonic_s'] + parameters['goal_build_pacing_eval_s'] - now)
        receipt['result_reason'] = 'pacing_wait'
        receipt['_retry'] = dict(goal_sets_seen=seen, waiting_for='trigger', pin_evaluated=due,
                                 remaining_s=max(0., remaining))
        return True

    def _pacing_build_started(self, source, pin):
        """The reference of the next pacing evaluation: the source just queued for the builder."""
        from raum.planning.gaussian_map import gauge_identity
        self._build_pacing_last = dict(started_monotonic_s=time.monotonic(), native_revision=source.revision,
            keyframe_ids=frozenset(record['source_id'] for record in source.keyframes), gauge=gauge_identity(source),
            T_world_camera=np.array(pin.pose_context['T_world_camera'], dtype=float))
        self._build_pacing_eval = None
        self._pacing_counts = dict(state=0, pin=0)

    def _record_producer_receipt(self, receipt):
        """Journal a producer attempt. The unsettled outcomes that only wait for a build, a catalog
        or the minimum interval (COUNTED_PRODUCER_OUTCOMES) are counted into the next journaled
        receipt's ``skipped_attempts`` instead of journaled (and forwarded) one row each."""
        reason = receipt.get('result_reason')
        retry = receipt.pop('_retry', None)
        with self.condition:
            self._retry_state = None if retry is None else dict(retry, reason=reason)
            if reason in COUNTED_PRODUCER_OUTCOMES and receipt.get('error') is None:
                counts = self._skipped_attempts
                counts[reason] = counts.get(reason, 0) + 1
                counts['last_child_started_monotonic_s'] = receipt.get('child_started_monotonic_s')
                counts.setdefault('first_child_started_monotonic_s', receipt.get('child_started_monotonic_s'))
                return
            skipped, self._skipped_attempts = self._skipped_attempts, {}
        if skipped:
            receipt['skipped_attempts'] = skipped
        self._record(receipt)

    def _wait_unsettled(self, sequence):
        """Wait, after an unsettled attempt on offer `sequence`, until it may make progress: the
        catalog it waits for ends (the goal worker's condition), the build it waits for completes
        (builder completion wake-up), the minimum interval elapses, or a newer offer, stop or error
        arrives; never longer than PRODUCER_RETRY_FALLBACK_S. The producer holds no lock while it
        waits on the worker's condition (the worker records its end before clearing `running`)."""
        with self.condition:
            state = self._retry_state
            seen = self._producer_wakeups
            if state is None:
                self.condition.wait(timeout=.05)  # unsettled for an unrecorded reason: as before
                return
            if state['reason'] == 'throttled_min_interval':
                self.condition.wait_for(lambda: self.stop or self.error is not None or self._offer_sequence != sequence,
                                        timeout=min(PRODUCER_RETRY_FALLBACK_S, state['remaining_s']))
                return
            if state['reason'] == 'pacing_wait':
                # event_v1: re-evaluated on a newer offer, a goal-set publication, the minimum build
                # interval or the expiry margin (remaining_s), at least every PRODUCER_RETRY_FALLBACK_S.
                published = state['goal_sets_seen']
                self.condition.wait_for(lambda: self.stop or self.error is not None or self._offer_sequence != sequence
                                        or self._goal_set_publications != published,
                                        timeout=min(PRODUCER_RETRY_FALLBACK_S, state['remaining_s']))
                return
            catalog_busy = state.get('catalog_busy', False)
            if not catalog_busy:
                self.condition.wait_for(lambda: self.stop or self.error is not None
                                        or self._offer_sequence != sequence or self._producer_wakeups != seen,
                                        timeout=PRODUCER_RETRY_FALLBACK_S)
                return
        worker = self.worker
        with worker.condition:
            worker.condition.wait_for(lambda: self.stop or self.error is not None
                                      or (worker.running is None and worker.pending is None),
                                      timeout=PRODUCER_RETRY_FALLBACK_S)

    def run(self):
        """Process the newest offer; retry it while only its cache is pending."""
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stop or self.error is not None
                    or (self._offer is not None and self._attempted != self._offer_sequence), timeout=.1)
                if self.stop or self.error is not None:
                    return
                offer, sequence = self._offer, self._offer_sequence
            if offer is None or self.context is None:
                continue
            settled = self.produce(offer)
            with self.condition:
                if settled is not False:
                    self._attempted = sequence
                    continue
                retry = not self.stop and self.error is None and self._offer_sequence == sequence
            if retry:
                # Unsettled (build, catalog or interval pending): retry when that completes or a
                # newer offer arrives (_wait_unsettled); the newest offer is always the one acted on.
                self._wait_unsettled(sequence)

    # planner_process_v1 decisions -------------------------------------------

    def _settle_decision_basis(self, row):
        """A goal job ended: its published goal set and the map it was computed on become the
        decision basis together; a failed or abstained job's map is released."""
        job_id = row.get('job_id')
        with self._decision_lock:
            completed = self._decision_maps.pop(job_id, None)
            batch = self.worker.completed
            promote = (row.get('success') and row.get('admitted') and completed is not None
                       and batch is not None and batch.job_id == job_id)
        if not promote:
            return
        from raum.policy.goal_actions import dependency_identity
        if tuple(batch.dependency_identity) != tuple(dependency_identity(completed[0], completed[1])):
            self._fail('planner decision basis: goal set and retained map identities differ')
            return
        with self._decision_lock:
            self._decision_basis = (batch, completed)
        self._record(dict(event='planner_decision_basis', job_id=job_id, map_native_revision=completed[0].revision,
            goal_completed_monotonic_s=batch.completed_monotonic_s, goal_expires_monotonic_s=batch.expires_monotonic_s))

    def start_decisions(self):
        self._decision_thread = threading.Thread(target=self._run_decisions, name='goal-process-decisions', daemon=True)
        self._decision_thread.start()

    def _run_decisions(self):
        self._decision_thread_ident = threading.get_ident()
        try:
            # Blocking line reads: a decision is handled the moment it arrives (no polling).
            for line in self._decision_in:
                message = json.loads(line)
                if message.get('type') != 'decision' or message.get('schema') != DECISION_SCHEMA:
                    raise ValueError('unexpected message on the decision channel')
                self.handle_decision(message)
        except BrokenPipeError:
            with self.condition:
                stopped = self.stop
            if not stopped:
                self._fail('planner decision reply channel closed by the host')
        except Exception as error:
            self._fail('planner decision channel failure: ' + type(error).__name__ + ': ' + str(error))
        finally:
            self.wake_parked()

    def _decision_record(self, row):
        row = dict(row, planner_process_decision=True)
        row.setdefault('monotonic_s', time.monotonic())
        self._record(row)
        rows = self._decision_rows
        if rows is not None:
            rows.append(row)

    # Decision priority ---------------------------------------------------------

    def _decision_begin(self, seq=None):
        """From arrival until the reply is written, the other child threads park at check points."""
        with self._priority:
            if type(seq) is int:
                self._decision_last_begun = max(getattr(self, '_decision_last_begun', 0), seq)
            self._priority_token = getattr(self, '_priority_token', 0) + 1
            self._decision_active_seq = self._priority_token
            now = time.monotonic()
            self._yield_acc = {}
            for role in self._yield_entered:  # still parked from the previous decision
                self._yield_entered[role] = now
            self._priority.notify_all()  # threads waiting for this decision to start

    def _decision_input_pending(self):
        """The host announced a decision this child has not begun: its thread may not yet have
        been scheduled to read it (it needs the interpreter lock that busy threads hold).

        A plain memory read of the shared signal page. A system call here (e.g. select) would
        release and immediately retake the interpreter lock at every check point, and such
        voluntary releases starve the very thread waiting for it."""
        signal = getattr(self, '_decision_signal', None)
        if signal is None:
            return False
        announced = int.from_bytes(signal[:DECISION_SIGNAL_BYTES], 'little')
        return announced > getattr(self, '_decision_last_begun', 0)

    def _decision_yielded(self):
        """Seconds each role has been parked during the active decision, up to now."""
        with self._priority:
            now = time.monotonic()
            acc = dict(self._yield_acc)
            for role, entered in self._yield_entered.items():
                acc[role] = acc.get(role, 0.) + now - entered
        return {role: round(value, 6) for role, value in sorted(acc.items())}

    def _decision_end(self):
        with self._priority:
            now = time.monotonic()
            for role, entered in self._yield_entered.items():
                self._yield_acc[role] = self._yield_acc.get(role, 0.) + now - entered
                self._yield_entered[role] = now
            self._decision_active_seq = None
            self._priority.notify_all()

    def _decision_yield(self, role, deadline_monotonic_s=None):
        """A check point of the build, catalog or offer-producer thread.

        While a decision is pending (announced, not yet begun) or being handled, park until it
        completes, at most DECISION_YIELD_MAX_S and (catalogs) never into the last
        CATALOG_YIELD_RESERVE_S of the catalog's own deadline. Each thread parks at most once per
        decision. No lock is held by the caller here; parked threads hold no lock the decision
        thread needs."""
        if (self.stop or self.error is not None
                or threading.get_ident() == getattr(self, '_decision_thread_ident', None)):
            return  # stopping, failed, or the decision thread itself
        if self._decision_active_seq is None and not self._decision_input_pending():
            return  # nothing pending: the common path is two attribute reads and a memory read
        started = time.monotonic()
        limit = started + DECISION_YIELD_MAX_S
        if deadline_monotonic_s is not None:
            limit = min(limit, deadline_monotonic_s - CATALOG_YIELD_RESERVE_S)
        if limit <= started:
            return
        with self._priority:
            token = self._decision_active_seq
            if token is None:
                # Arrived, not yet read: let the decision thread take the lock and begin it.
                until = min(limit, started + DECISION_START_WAIT_S)
                while self._decision_active_seq is None and not self.stop:
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        break
                    self._priority.wait(timeout=remaining)
                token = self._decision_active_seq
                if token is None:
                    total = self.yield_totals.setdefault(role, dict(seconds=0., waits=0, capped=0))
                    total['seconds'] += time.monotonic() - started
                    total['unstarted'] = total.get('unstarted', 0) + 1
                    return
            if self._yielded_for.get(role) == token:
                return
            self._yielded_for[role] = token
            # Credited to this decision from the check point on, including any wait for its start.
            self._yield_entered[role] = started
            while self._decision_active_seq == token and not self.stop:
                remaining = limit - time.monotonic()
                if remaining <= 0:
                    break
                self._priority.wait(timeout=remaining)
            now = time.monotonic()
            entered = self._yield_entered.pop(role, now)
            capped = self._decision_active_seq == token
            if capped:  # bound reached while the decision is still active
                self._yield_acc[role] = self._yield_acc.get(role, 0.) + now - entered
            total = self.yield_totals.setdefault(role, dict(seconds=0., waits=0, capped=0))
            total['seconds'] += now - started
            total['waits'] += 1
            total['capped'] += int(capped)

    def handle_decision(self, message):
        """Admit one forwarded request; every outcome, including an exception, is a reply."""
        received = time.monotonic()
        self._decision_begin(message.get('decision_seq'))
        try:
            self._handle_decision(message, received)
        finally:
            self._decision_end()

    def _handle_decision(self, message, received):
        request = message.get('request') or {}
        reply = dict(type='decision_reply', schema=DECISION_SCHEMA, decision_seq=message.get('decision_seq'),
            request_id=request.get('request_id'), host_queued_monotonic_s=message.get('host_queued_monotonic_s'),
            host_sent_monotonic_s=message.get('host_sent_monotonic_s'), child_received_monotonic_s=received)
        rows = []
        self._decision_rows = rows
        self._decision_pin_sources = []
        try:
            reply.update(self._monitor(message) if message.get('kind') == 'monitor' else self._decide(message))
        except Exception as error:
            import traceback
            # the host re-raises the class and message; the traceback (planner process) is diagnostics only
            reply.update(status='error', error=dict(type=type(error).__name__, message=str(error),
                                                    traceback=traceback.format_exc()[-4000:]))
        finally:
            self._decision_rows = self._decision_state = None
        reply['child_completed_monotonic_s'] = time.monotonic()
        reply['timing'] = dict(reply.get('timing') or {}, yielded_s=self._decision_yielded(),
                               pin_sources=list(self._decision_pin_sources))
        status = reply.get('status')
        with self._decision_lock:
            self.decision_counts['handled'] += 1
            key = 'errors' if status == 'error' else status
            if key in self.decision_counts:
                self.decision_counts[key] += 1
        self._record(dict(event='planner_decision_handled', decision_seq=reply['decision_seq'],
            request_id=reply['request_id'], status=status, reason=reply.get('reason'), error=reply.get('error'),
            host_queued_monotonic_s=reply['host_queued_monotonic_s'], host_sent_monotonic_s=reply['host_sent_monotonic_s'],
            child_received_monotonic_s=received, child_started_monotonic_s=reply.get('child_started_monotonic_s'),
            child_completed_monotonic_s=reply['child_completed_monotonic_s'],
            action_deadline_monotonic_s=message.get('action_deadline_monotonic_s'),
            goal_map=reply.get('goal_map'), same_revision=reply.get('same_revision'), timing=reply.get('timing'),
            yielded_s=reply['timing']['yielded_s']))
        reply['records'] = [_plain_json(row) for row in rows]
        try:
            line = encode(reply)
        except (TypeError, ValueError) as error:
            line = encode({key: reply[key] for key in ('type', 'schema', 'decision_seq', 'request_id',
                'host_queued_monotonic_s', 'host_sent_monotonic_s', 'child_received_monotonic_s',
                'child_completed_monotonic_s')} | dict(status='error', records=[],
                error=dict(type=type(error).__name__, message='decision reply is not JSON data: ' + str(error))))
        with self._decision_out_lock:
            self._decision_out.write(line.encode())
            self._decision_out.flush()

    def _monitor(self, message):
        """execution_monitor evidence_grid_v1: sweep the executing route's samples (planner frame, the same points
        the admission swept) on the evidence grid as it stands now, after taking the fast frames published since the
        last decision; no planning, no pin. Reply status 'monitor' with brake / first_index."""
        feed = getattr(self, '_evidence_feed', None)
        if feed is None:
            return dict(status='monitor', brake=False, reason='no_evidence_feed')
        sweep = getattr(self.maps, 'ray_depth_sweep', None)
        swept = None
        if sweep is not None:
            try:
                swept = sweep()
            except Exception as error:            # the ring sweep failing is reported, the sweep still runs
                swept = 'failed:' + type(error).__name__
        return dict(status='monitor', swept_frames=swept,
                    **monitor_sweep(feed, message['samples'], float(message['radius_m']),
                                    escape=getattr(self, '_admission_escape', 'none')))

    def _decide(self, message):
        from raum.planning.evidence import validate_se3
        from raum.planning.gaussian_map import compatible_completed, request_evidence
        request = message['request']
        deadline = float(message['action_deadline_monotonic_s'])
        latest = message.get('latest_native_identity')
        with self.condition:
            self.condition.wait_for(lambda: self._decision_ready or self.stop or self.error is not None,
                                    timeout=max(0., deadline - time.monotonic()))
            stopped, ready = self.stop or self.error is not None, self._decision_ready
            if latest is not None and (self._latest_native_identity is None
                                       or latest[0] >= self._latest_native_identity[0]):
                self._latest_native_identity = (latest[0], tuple(latest[1]))
        if stopped:
            return dict(status='stopped')
        if not ready:
            return dict(status='cache_pending', reason='goal_process_context_not_received')
        if time.monotonic() >= deadline:
            return dict(status='expired')
        loading = time.monotonic()
        publication = message['publication']
        if publication['state_ref'] != request['state_ref']:
            raise ValueError('planner decision publication differs from its request')
        pin = self._decision_pin(publication)
        if (pin.host_revision != request['state_ref']['revision'] or pin.manifest_sha256 != publication['payload_sha256']
                or pin.episode_id != self.config['episode_id']):
            raise ValueError('planner decision request changed exact host pin')
        local = message.get('local')
        local_pin = None if local is None else self._decision_pin(local['publication'])
        pins_wall_s = time.monotonic() - loading
        with self.maps._condition:
            if self.maps._failure is not None:
                raise RuntimeError('Gaussian cache builder failed') from self.maps._failure
            wanted, newest = self.maps._wanted_gauge, self.maps._complete
        with self._decision_lock:
            basis = self._decision_basis
        if basis is not None:
            # The committed revision the newest goal set came from, whatever was built since.
            goal_set, retained = basis
            completed = compatible_completed(retained, pin, wanted)
            if completed is None:
                return dict(status='cache_pending', reason='goal_map_incompatible_with_request_pin',
                            goal_map=self._goal_map_receipt(retained, goal_set))
        else:
            goal_set, completed = None, compatible_completed(newest, pin, wanted)
            if completed is None:
                return dict(status='cache_pending', reason='no_goal_set_and_no_compatible_map')
        source, evidence, accepted, build = completed
        # The request's pose view of the committed cache (as GaussianRoomMap.update_composite builds it).
        view = request_evidence(evidence)
        view.current_pose = validate_se3(evidence.gravity_transform) @ validate_se3(pin.pose_context['T_world_camera'])
        view.current_pose_time_s = float(pin.pose_context['time_s'])
        view.diagnostics = copy.deepcopy(evidence.diagnostics)
        self._decision_state = dict(snapshot=source, evidence=view, accepted=accepted, request=copy.deepcopy(request),
            pin=pin, local_pins=(pin,) if local_pin is None or local_pin is pin else (pin, local_pin))
        agent = self._decision_agent
        agent._goal_worker = _GoalSetReader(goal_set, self.worker.last_failure)
        agent._goal_refusals = tuple(record.encode() for record in message.get('refusal_records', ()))
        if agent.stop_memory != 'none':
            agent._stop_records = tuple(record.encode() for record in message.get('stop_records', ()))
        if agent.goal_set_aside != 'none':
            agent._goal_own_ends = tuple(record.encode() for record in message.get('own_end_records', ()))
        agent._room_active_request = copy.deepcopy(request)
        motion = message.get('motion_state')
        if agent.continuous_motion:
            current = (motion or {}).get('current')
            agent._motion_current = None if current is None else dict(current, started_s=float(current['started_s']),
                gravity=np.array(validate_se3(current['gravity'])), gauge=tuple(current['gauge']))
            agent._motion_latency = list((motion or {}).get('latency') or [])
            agent._motion_plans = {}
        agent._issued_direction = {}
        planner = self._decision_planner()
        if 'command_horizon_s' in message:
            # command_horizon refusal_aimd_v1: this decision's command cap is the host's refusal-adaptive horizon (or
            # the configured command_cap_s when that is smaller); planning/command_horizon.py.
            from raum.planning.command_horizon import combined_cap
            configured = self.init['admission']['planner_options'].get('command_cap_s')
            planner.command_cap_s = combined_cap(configured, message['command_horizon_s'])
        self._reactive_decision(planner, message.get('reactive'), request)
        started = time.monotonic()
        planner._evidence = view
        planner._metric_initialized = True
        planner._act_deadline_monotonic_s = deadline
        planner._act_deadline_context = message.get('decision_context')
        planner._deadline_last_check_s = None
        planner._diagnostics = {}
        planner.last_catalog = None
        planner._ensure_planner()
        planner._check_recovery_deadline('joint_planner_setup_completed')
        if self.init['admission']['agent_options'].get('rotation_rate_lag', 'none') == 'pose_age_v1':
            # rotation_rate_lag pose_age_v1: this decision's route is timed with turn rates scaled by how old its
            # estimated state is now (policy/rotation_cap.lag_scale); the rates of the handshake are kept aside
            from raum.policy.rotation_lag import lag_scale
            from raum.ports.motion import AgentMotionModel
            age = time.monotonic() - self.context['epoch_monotonic_s'] - float(request['reference_time_s'])
            scale, rates = lag_scale(age), self._decision_rates
            planner.yaw_rate, planner.pitch_rate = rates['yaw_rate'] * scale, rates['pitch_rate'] * scale
            planner.motion = AgentMotionModel(planner.speed, planner.yaw_rate, planner.pitch_rate)
            self._decision_record(dict(event='rotation_rate_lag', policy='pose_age_v1', request_id=request['request_id'],
                                       state_age_s=age, scale=scale, yaw_rate_rad_s=planner.yaw_rate))
        action = planner._plan(request['reference_time_s'])
        planner._sync()
        planned = time.monotonic()
        catalog = planner.last_catalog
        same = None
        if catalog is not None and 'goal_dependency_identity' in catalog:
            same = catalog['goal_dependency_identity'] == catalog.get('admission_dependency_identity')
        guarded = planner._guarded_selected_reply
        receipt = build
        map_diagnostics = _plain_json(dict(status='completed', committed=True, mode='planner_process_goal_map',
            map_native_revision=source.revision, began_monotonic_s=receipt.get('began_monotonic_s'),
            completed_monotonic_s=receipt.get('completed_monotonic_s'), map_source_time_s=receipt.get('map_source_time_s'),
            surface_revision=receipt.get('surface_revision'), gauge_identity=receipt.get('gauge_identity'),
            host_pose_revision=pin.host_revision, request_native_revision=pin.geometry_snapshot.revision,
            effective_pose_time_s=pin.pose_context['time_s'],
            map_cache_age_s=max(0., started - receipt['completed_monotonic_s']),
            input_watermark_s=source.metadata['input_watermark_s'],
            newest_complete_native_revision=None if newest is None else newest[0].revision,
            goal_job_id=None if goal_set is None else goal_set.job_id))
        return dict(status='completed', action=action.to_dict(), catalog=catalog,
            gravity_transform=validate_se3(view.gravity_transform).tolist() if agent.continuous_motion else None,
            guarded_selected_reply=None if guarded is None else guarded.decode(),
            planner_diagnostics=_plain_json(planner.decision_diagnostics()), map_diagnostics=map_diagnostics,
            goal_map=self._goal_map_receipt(completed, goal_set), same_revision=same,
            child_started_monotonic_s=started,
            timing=dict(pin_load_wall_s=pins_wall_s, admission_wall_s=planned - started))

    @staticmethod
    def _goal_map_receipt(completed, goal_set):
        from raum.planning.gaussian_map import gauge_identity
        source, build = completed[0], completed[3]
        return dict(native_revision=source.revision, gauge=list(gauge_identity(source)),
            completed_monotonic_s=build.get('completed_monotonic_s'),
            goal_job_id=None if goal_set is None else goal_set.job_id,
            goal_completed_monotonic_s=None if goal_set is None else goal_set.completed_monotonic_s,
            goal_expires_monotonic_s=None if goal_set is None else goal_set.expires_monotonic_s)

    def _decision_pin(self, publication):
        from raum.perception.current_pose import is_validated_composite
        key = (publication['state_ref']['revision'], publication['payload_sha256'])
        pin, source = self._decision_pins.get(key), 'decision_cache'
        if pin is None:
            # A pin the offer producer already authenticated is the same immutable object kind
            # (read-only lookup; the producer alone mutates its cache).
            pin, source = self._pins.get(key), 'producer_cache'
            if pin is None:
                pin, source = self._decision_reader.load(publication), 'loaded'
            if not is_validated_composite(pin):
                raise ValueError('planner decision requires an authenticated composite pin')
            self._decision_pins[key] = pin
            while len(self._decision_pins) > DECISION_PINS:
                self._decision_pins.popitem(last=False)
        else:
            self._decision_pins.move_to_end(key)
        sources = getattr(self, '_decision_pin_sources', None)
        if sources is not None:
            sources.append(source)
        return pin

    def _decision_context(self):
        """GoalAdmissionPlanner context_provider: the active decision's pinned operands."""
        state = self._decision_state
        if state is None:
            raise RuntimeError('room context requires one active pinned planner request')
        return (state['snapshot'], state['evidence'], state['accepted'],
                time.monotonic() - self.context['epoch_monotonic_s'], [], copy.deepcopy(state['request']))

    def _decision_pose_pin(self):
        state = self._decision_state
        if state is None:
            raise RuntimeError('planner decision lost its pinned request')
        return state['pin']

    def _reactive_decision(self, planner, reactive, request):
        """Reactive-layer S3: pin exactly the bank the host's decision pin names (contract.pin_bank, validated,
        never a newer slot) and hand it to the planner's frame-bank admission. A refused pin leaves no view, so
        every row is refused as layer_unavailable (no bank, no permission)."""
        planner._reactive_view = planner._reactive_anchor_id = planner._reactive_executing = None
        planner._reactive_pin_receipt = None
        if reactive is None:
            return
        from raum.reactive import contract as RC
        from raum.reactive import layer as RL
        from raum.reactive.planner_bridge import DecisionBanks
        banks = getattr(self, '_reactive_banks', None)
        if banks is None:
            embodiment = reactive.get('embodiment')
            # body radius + contact from the episode embodiment, gyro noise from the calibration; without an
            # embodiment the labelled synthetic fallbacks (recorded in every receipt's setup_source)
            overrides = dict(reactive.get('layer_overrides') or {})
            params = (RL.LayerParams.from_setup(calibration=self.config['initial_calibration'], embodiment=embodiment,
                                                **overrides)
                      if embodiment is not None else RL.LayerParams(**overrides))
            banks = self._reactive_banks = DecisionBanks(ring_path=reactive['ring_path'],
                                                         expectation=reactive['expectation'], params=params,
                                                         memory=bool(reactive.get('memory', True)))
            if self._keyframe_depths is not None or self._evidence_feed is not None:
                # S6: the map builder sweeps the ring before each rebuild (frames published between admissions);
                # the evidence feed's fast lane takes the same frames
                archive, feed = self._keyframe_depths, self._evidence_feed

                def consume(frames, archive=archive, feed=feed):
                    n = archive.harvest(frames) if archive is not None else 0
                    if feed is not None:
                        feed.harvest_fast(frames)
                    return n

                def sweep(banks=banks, archive=archive, feed=feed):
                    added = banks.sweep(consume, consumption_monotonic_s=time.monotonic())
                    if added:
                        self._decision_record(dict(event='keyframe_depths_swept', swept=added,
                                                   archived=None if archive is None else len(archive),
                                                   feed=None if feed is None else feed.receipt(),
                                                   counts=dict(banks.counts)))
                    return added
                self.maps.ray_depth_sweep = sweep
        started = time.monotonic()
        try:
            view = banks.pin(reactive['pin'], consumption_monotonic_s=started)
        except RC.ReactiveContractError as error:
            planner._reactive_pin_receipt = dict(refused=error.code, detail=str(error)[:200],
                                                 wall_s=time.monotonic() - started)
            self._decision_record(dict(event='reactive_pin_refused', request_id=request.get('request_id'),
                                       code=error.code, detail=str(error)[:200]))
            return
        planner._reactive_view = view
        if self._evidence_feed is not None:
            self._evidence_feed.harvest_fast(view.pinned.frames)
            planner.evidence_grid = self._evidence_feed.grid
            planner._evidence_feed = self._evidence_feed
        if self._keyframe_depths is not None:
            added = self._keyframe_depths.harvest(view.pinned.frames)
            if added:
                self._decision_record(dict(event='keyframe_depths_harvested', request_id=request.get('request_id'),
                                           added=added, archived=len(self._keyframe_depths),
                                           counts=dict(self._keyframe_depths.counts)))
        planner._reactive_anchor_id = request.get('anchor_id')
        planner._reactive_executing = reactive.get('executing')
        planner._reactive_pin_receipt = dict(view.receipt(), wall_s=time.monotonic() - started)

    def _decision_local_observation(self, evidence):
        """The host's _fresh_local_observation on the forwarded request and local-depth pins."""
        from raum.planning.gaussian_map import gauge_identity
        started = time.monotonic()
        state = self._decision_state
        committed = state['snapshot']
        gauge = gauge_identity(committed)
        if gauge_identity(state['pin'].geometry_snapshot) != gauge:
            raise ValueError('active local-depth/map coordinate generation mismatch')
        selected = self._select_local_observation(state['local_pins'], gauge)
        return self._materialize_local_observation(evidence, committed, selected,
            preparation_started_monotonic_s=started)

    def _decision_planner(self):
        """The host's admission planner class and construction, owned by the decision thread."""
        planner = self._decision_owner_planner
        if planner is not None:
            return planner
        from raum.policy.goal_actions import GoalAdmissionPlanner
        from raum.ports.motion import AgentMotionModel
        planner = GoalAdmissionPlanner(context_provider=self._decision_context, trace_sink=self._decision_record,
                                       **self.init['admission']['planner_options'])
        if self.planner_timing_policy in ('roi_timing_navigation_prepared_v1', 'roi_timing_graph_keys_v1'):
            planner._grid_cache = self.prepared_grid_cache
        if self.planner_timing_policy == 'roi_timing_graph_keys_v1':
            planner._graph_key_table = self.prepared_graph_key_table
        if self.config.get('gaussian_surface', False):
            planner.independent_map_sources = True
            planner.local_observation_provider = self._decision_local_observation
        planner.current_pose_pin_provider = self._decision_pose_pin
        if self.init['admission']['agent_options']['start_allowance_policy'] != 'native_v1':
            planner._start_allowance_role = 'fast_admission'
            planner._start_allowance_sink = self._decision_record
        planner.goal_agent = self._decision_agent
        # The host planner's motion limits after the embodiment handshake (_apply_motion_limits).
        rates = self._decision_rates
        planner.speed, planner.yaw_rate, planner.pitch_rate = rates['speed'], rates['yaw_rate'], rates['pitch_rate']
        planner.motion = AgentMotionModel(planner.speed, planner.yaw_rate, planner.pitch_rate)
        self._decision_owner_planner = planner
        return planner

    def wake_parked(self):
        """Stop/close: parked build, catalog and producer threads resume at once."""
        with self._priority:
            self._priority.notify_all()

    def close(self, deadline):
        with self.condition:
            self.stop = True
            self.condition.notify_all()
        self.wake_parked()
        self.worker.stop_admission()
        self.maps.stop_admission()
        receipt = dict(goal_owner=self.worker.close(deadline), map=self.maps.close(deadline))
        with self.condition:
            skipped, self._skipped_attempts = self._skipped_attempts, {}
        if skipped:
            receipt['producer_skipped_attempts'] = skipped  # counted since the last journaled producer receipt
        decisions_joined = True
        if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
            thread = self._decision_thread
            if thread is not None:
                thread.join(max(0., deadline - time.monotonic()))
                decisions_joined = not thread.is_alive()
            if decisions_joined and self._decision_owner_planner is not None:
                self._decision_owner_planner.close()
            with self._decision_lock:
                self._decision_basis = None
                self._decision_maps.clear()
                receipt['decisions'] = dict(self.decision_counts, thread_joined=decisions_joined)
            with self._priority:
                receipt['decision_priority'] = {role: dict(total, seconds=round(total['seconds'], 6))
                                                for role, total in sorted(self.yield_totals.items())}
        self._record(dict(event='goal_process_closed', **receipt))
        if not decisions_joined:
            raise TimeoutError('planner decision thread did not join before the cleanup deadline')
        return receipt


class _GoalSetReader:
    """The host's goal-worker read on the decision basis: the goal set of the admitted map only."""
    def __init__(self, goal_set, last_failure=None):
        self.goal_set, self.last_failure = goal_set, last_failure

    def read(self, dependency_identity, *, map_policy='exact_map_v1'):
        if self.goal_set is None:
            return None
        return self.goal_set.read(dependency_identity, time.monotonic(), map_policy=map_policy)


def _inventory_kwargs(context):
    """The composite store's received-input inventory root when the host keeps it apart (composite_store_policy
    shared_memory_v1); nothing otherwise, so the inherited reader construction is unchanged."""
    root = context.get('composite_inventory_root')
    return {} if root is None else dict(inventory_root=root)


class _DecisionAgent:
    """The host agent fields GoalAdmissionPlanner._plan/_plan_action read, on child state.

    The agent's own methods are bound here (no second copy of the admission code). Phase 1
    rejects the host-owned motion and recovery state, so those branches see their defaults."""
    CONSTANTS = ('IDLE_TURN_RAD', 'IDLE_TURN_STEPS', 'CONTACT_STREAK', 'CONTACT_BACKOFF_M', 'LOCKUP_STREAK', 'LOCKUP_V2_REASONS',
                 'LOCKUP_ESCAPE_M', 'LOCKUP_NEAR_M', 'REENTRY_STREAK', 'REENTRY_STEP_M', 'REENTRY_RADIUS_M',
                 'REENTRY_BAND_M', 'ARC_TURN_CHECK_SAMPLES')
    # _idle_action's arc_turn_v1 helpers run here too (M4-arc attempt01: the goal process lacked them).
    METHODS = ('_contact_backoff', '_lockup_escape', '_graph_reentry', '_idle_action', '_note_lockup',
               '_check_goal_context', '_motion_start', '_arc_turn_waypoints', '_arc_turn_free')

    def __init__(self, owner, options, pitch_range_rad, body_radius_m=None):
        from raum.policy.goal_actions import RaumGoalActionAgent as Agent
        self._owner = owner
        self._declared_body_radius_m = body_radius_m  # the episode's embodiment (arc_turn_v1's circle)
        self.goal_production_policy = 'ready_state_v1'
        self.goal_map_policy = options['goal_map_policy']
        self.goal_refusal_memory = options['goal_refusal_memory']
        self.attitude_guard = options['attitude_guard']
        self.idle_policy = options['idle_policy']
        # the host's idle rest and rotation-rate cap (_idle_action; absent in older payloads: none)
        self.idle_rest_s = float(options.get('idle_rest_s', 0.))
        self.rotation_rate_cap_rad_s = options.get('rotation_rate_cap_rad_s')
        self.idle_turn_capture = options.get('idle_turn_capture', 'all')
        self.pitch_range_rad = tuple(float(value) for value in pitch_range_rad)
        self.graph_reentry = 'none'
        # lockup_escape_v1 / v2 (planner side): the boxed-in escape; other recoveries need host state.
        self.contact_recovery = (options.get('contact_recovery', 'none')
                                 if str(options.get('contact_recovery', 'none')).startswith('lockup_escape') else 'none')
        # D2 (2026-11-05): continuous motion's take-over prediction runs here on the motion state
        # the host forwards with each decision (_motion_current, _motion_latency); the host owns it.
        self.continuous_motion = bool(options.get('continuous_motion', False))
        self.motion_accel = float(options.get('motion_accel', .5))
        self.motion_max_speed = options.get('motion_max_speed')
        self.forward_heading = options.get('forward_heading', 'legacy_v1')
        self.turn_policy = options.get('turn_policy', 'sliced_v1')
        self.motion_horizon_s = float(options.get('motion_horizon_s', 1.8))
        self._motion_current, self._motion_latency, self._motion_predicted_at = None, [], None
        self._contact_streak, self._contact_direction = 0, None
        self._lockup_streak = self._graph_absent_streak = 0
        self._issued_direction, self._motion_plans = {}, {}
        self._goal_refusals = ()
        # stop_memory ahead_v1: the host's stop records forwarded with each decision (absent in older payloads: none)
        self.stop_memory = options.get('stop_memory', 'none')
        self._stop_records = ()
        # goal_set_aside own_end_v1: the host's own-end records forwarded with each decision (absent in older payloads)
        self.goal_set_aside = options.get('goal_set_aside', 'none')
        self._goal_own_ends = ()
        self._goal_worker = _GoalSetReader(None)
        self._room_active_request = None
        for name in self.CONSTANTS:
            setattr(self, name, getattr(Agent, name))
        for name in self.METHODS:
            setattr(self, name, getattr(Agent, name).__get__(self))

    condition = property(lambda self: self._owner.condition)
    stop = property(lambda self: self._owner.stop)
    error = property(lambda self: self._owner.error)
    context = property(lambda self: self._owner.context)
    config = property(lambda self: self._owner.config)
    _latest_native_identity = property(lambda self: self._owner._latest_native_identity)

    def _record(self, row):
        self._owner._decision_record(row)


def _plain_json(value):
    """Diagnostic rows as JSON data; nonfinite diagnostics become null."""
    def plain(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        return str(item)
    def clean(item):
        if isinstance(item, float) and not np.isfinite(item):
            return None
        if isinstance(item, dict):
            return {key: clean(child) for key, child in item.items()}
        if isinstance(item, list):
            return [clean(child) for child in item]
        return item
    return clean(json.loads(json.dumps(value, default=plain)))


def main():
    out = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)
    owner = ChildGoalOwner(out)
    lines = sys.stdin
    try:
        owner.setup(json.loads(lines.readline()))
        producer = threading.Thread(target=owner.run, name='goal-process-producer', daemon=True)
        producer.start()
        if getattr(owner, 'admission_owner', 'host_v1') == 'planner_process_v1':
            owner.start_decisions()
        deadline = time.monotonic() + 4.
        for line in lines:
            message = json.loads(line)
            kind = message['type']
            if kind == 'context':
                owner.begin(message)
            elif kind == 'offer':
                owner.receive_offer(message)
            elif kind == 'stop':
                with owner.condition:
                    owner.stop = True
                    owner.condition.notify_all()
                owner.wake_parked()
            elif kind == 'close':
                deadline = message['deadline_monotonic_s']
                break
        producer.join(max(0., deadline - time.monotonic()))
        receipt = owner.close(deadline)
        owner.send(dict(type='closed', receipt=json.loads(json.dumps(receipt, default=str))))
    except BaseException as error:
        try:
            owner.send(dict(type='failure', failure=dict(type=type(error).__name__, message=str(error))))
        finally:
            raise


if __name__ == '__main__':
    main()
