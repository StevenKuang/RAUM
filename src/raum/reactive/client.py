"""Host side of the reactive-depth stream.

``ReactiveClient`` lives in the method process. It spawns the child (``reactive.stream_process``) with the
absolute venv interpreter, forwards offers, commit references and plan references through one lossless
FIFO (a deque drained by a sender thread into the child's stdin), and reads the child's immutable slots.

Contract for the integrating owner (policy/joint.py, policy/current_pose.py, policy/goal_actions.py,
policy/unified.py; the parent integrates, this module edits none of them):
- ``spawn(settings)`` in ``prepare_planning``: the child loads MoGe-2 with its guards and runs 3 warm-ups;
  blocking until 'ready' (charged to setup). Returns the setup event.
- ``begin_episode(...)`` from the joint ``begin_episode``: binds the epoch, deadline, calibration and the
  commit root; maps the ring and verdict slot read-only.
- ``offer(packet)`` in ``enqueue_sensor`` AFTER the joint's own validation succeeded, once per packet, in
  order: O(1) (a deque append under a lock), never blocks, never raises. RGB numbering follows joint.py
  ('stream:%06d' of the RGB count). Overflow of the bounded FIFO sets ``failed_backpressure`` (counted;
  later offers are refused) and returns False. No per-frame I/O happens on the caller's thread.
  Rerun-1 fixes (review S4, S5):
  - the RGB index advances only for an offer that was queued (a refused offer never shifts the numbering);
  - ordering is guaranteed instead of refused: from ``spawn`` until ``begin_episode`` sends its control
    message, offers, commits and plans are held in a bounded pre-episode buffer (same ``max_pending`` bound,
    overflow = ``failed_backpressure``); ``begin_episode`` enqueues its control message and then the buffer,
    in order, under one lock, and admits further offers immediately (the FIFO places them behind the
    begin message, so the child's first offer is always sequence 0);
  - the offer record is built and its mutable parts copied at offer time (``_snapshot``: IMU rows to a new
    float64 array, intrinsics / IMU calibration dicts copied), so a packet the caller mutates or reuses after
    ``offer`` returns cannot change what is sent; the sender thread only encodes. ``offer_s`` (p50 / p90)
    in the stats measures the caller-thread cost.
- ``commit(reference, record)`` after ``publication_sink`` succeeded (composite-authenticated commits only).
- ``plan_started(...)`` on command_started of a registered plan; ``plan_ended(...)`` on its end or hover hold.
- ``read_verdict()`` / ``verdict_status(...)`` / ``read_head()`` / ``decision_pin()``: O(1) seqlock reads.
- ``stats_due(now)``: an aggregated ``reactive_offer_stats`` record at most every 1 s (the caller logs it).
- ``cancel(reason)`` in ``cancel_streaming`` (signal only), ``close(deadline)`` in ``close_planning``: the child
  drains, writes close.json, archives ring.bin / verdict.bin and unlinks /dev/shm; the client verifies and
  salvages a leftover shared-memory directory if the child died.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from raum.reactive import contract as C
from raum.reactive.stream_process import CONTROL_SCHEMA, EVENT_SCHEMA

SHM_ROOT = Path('/dev/shm/raum-joint-state')
SRC_ROOT = Path(__file__).resolve().parents[2]
STATS_SCHEMA = 'raum_reactive_offer_stats_v1'
STATES = ('idle', 'spawning', 'ready', 'episode', 'failed_backpressure', 'failed', 'child_exited', 'cancelled',
          'closing', 'closed')
PRE_EPISODE_STATES = ('spawning', 'ready')     # offers / commits / plans are buffered in order (S4)


def _snapshot(value):
    """A private copy of the mutable containers of a wire value (dicts, lists, tuples, arrays); immutable
    scalars are shared. Never raises for JSON-like values."""
    kind = type(value)
    if kind is dict:
        return {k: _snapshot(v) for k, v in value.items()}
    if kind is list or kind is tuple:
        return [_snapshot(v) for v in value]
    if kind is np.ndarray:
        return value.copy()
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    return value


def _snapshot_imu(samples):
    """IMU rows as a fresh float64 array (one C-level copy, ~2 us for 10 rows); anything that is not a numeric
    N x 7 table is copied structurally and left for the child to reject."""
    if samples is None:
        return None
    try:
        rows = np.array(samples, dtype=np.float64)
    except (TypeError, ValueError):
        return _snapshot(samples)
    return rows if rows.ndim == 2 or rows.size == 0 else _snapshot(samples)


def snapshot_offer_record(packet, *, episode_id, rgb_index, host_ack_monotonic_s):
    """S5: the offer record exactly as ``make_offer_record`` builds it, with every container that still
    references the caller's packet replaced by a private copy (IMU rows, intrinsics, IMU calibration)."""
    record = C.make_offer_record(packet, episode_id=episode_id, rgb_index=rgb_index,
                                 host_ack_monotonic_s=host_ack_monotonic_s)
    record['imu_samples'] = _snapshot_imu(record['imu_samples'])
    privileges = record['privileges']
    privileges['intrinsics'] = _snapshot(privileges['intrinsics'])
    privileges['imu_calibration'] = _snapshot(privileges['imu_calibration'])
    return record


def _quantiles(values):
    if not values:
        return dict(n=0, p50=None, p90=None, max=None)
    array = np.asarray(values, dtype=np.float64)
    return dict(n=int(array.size), p50=float(np.percentile(array, 50)), p90=float(np.percentile(array, 90)),
                max=float(array.max()))


class ReactiveClientError(RuntimeError):
    pass


class ReactiveClient:
    def __init__(self, *, episode_id, receipt_dir, record=None, clock=time.monotonic, max_pending=256,
                 shm_root=SHM_ROOT, python=None, command=None, stats_period_s=1.0):
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError('episode_id is required')
        receipt_dir = Path(receipt_dir)
        if not receipt_dir.is_absolute():
            raise ValueError('receipt_dir must be absolute')
        python = sys.executable if python is None else python
        # Preserve the venv entry path: absolute, not symlink-resolved.
        if not os.path.isabs(python):
            raise ValueError('the child interpreter must be an absolute path')
        if type(max_pending) is not int or max_pending < 8:
            raise ValueError('max_pending must be an integer >= 8')
        self.episode_id, self.receipt_dir, self.python = episode_id, receipt_dir, python
        self.shm_dir = Path(shm_root) / episode_id / 'reactive'
        self.record, self.clock, self.max_pending = record, clock, max_pending
        self.command = command or [python, '-m', 'raum.reactive.stream_process']
        self.stats_period_s = stats_period_s
        self._cond = threading.Condition()
        self._flush_lock = threading.Lock()
        self._state_flusher = None
        self._state_wakeup = threading.Event()
        self._queue = deque()
        self._pre_episode = deque()  # S4: offers / commits / plans held in order until begin_episode is sent
        # C2: the host's own forwarding log (commit revision -> host_forwarded_monotonic_s of every commit it
        # queued), shipped with each decision pin as the consumer's forwarding evidence.
        self._forwarded = OrderedDict()
        self._state = 'idle'
        self._admitting = False
        self._rgb_index = 0
        self._state_events = deque()
        self._events = {}            # type -> latest child event
        self._event_log = deque(maxlen=256)
        self.process = self._sender = self._reader = self._stdin = None
        self.ring = self.verdict = None
        self.setup_event = self.episode_event = self.closed_receipt = None
        self.failure = None
        self.counts = dict(offered=0, enqueued=0, sent=0, refused_not_admitting=0, refused_backpressure=0,
                           offer_internal_error=0, commits=0, commit_errors=0, plans=0, plan_errors=0,
                           plan_ends=0, bytes_sent=0, send_errors=0, verdict_reads=0, verdict_read_errors=0,
                           head_reads=0, encode_errors=0, buffered_pre_episode=0, released_pre_episode=0,
                           table_reads=0, table_read_errors=0)
        self.max_queue_depth = 0
        self.max_pre_episode_depth = 0
        self._offer_s = deque(maxlen=2048)      # caller-thread cost of offer() (snapshot + append)
        self._encode_s = deque(maxlen=2048)
        self._write_s = deque(maxlen=2048)
        self._lag_s = deque(maxlen=2048)
        self._next_stats = None
        self._last_stats_counts = None

    # -- state ------------------------------------------------------------------------------------
    @property
    def state(self):
        return self._state

    def _set_state(self, state, reason=None):
        """Caller holds self._cond. The record is written later by the state flusher thread (no I/O here)."""
        if state == self._state:
            return
        previous, self._state = self._state, state
        self._state_events.append(dict(event='reactive_stream_state', state=state, previous=previous, reason=reason,
                                       monotonic_s=self.clock()))
        self._state_wakeup.set()       # the flusher waits on its own event, never on _cond (see _state_loop)
        self._cond.notify_all()

    def _flush_state_events(self):
        """Emit queued state records in order (one flusher at a time, so records never interleave)."""
        with self._flush_lock:
            with self._cond:
                events = list(self._state_events)
                self._state_events.clear()
            for event in events:
                self._emit_record(event)

    def _start_state_flusher(self):
        """A daemon thread that emits state records as they appear: the sender may be blocked writing to a
        stalled child, and offer() never does I/O, so neither can be relied on to log failed_backpressure."""
        if self._state_flusher is None:
            self._state_flusher = threading.Thread(target=self._state_loop, name='reactive-client-state', daemon=True)
            self._state_flusher.start()

    def _state_loop(self):
        # Its own wake-up event: sharing _cond with the sender would let an offer's notify() wake this thread
        # instead of the sender, delaying that offer by a packet period (measured in the CPU dry run: offer -> child
        # p90 103 ms before this fix).
        while True:
            self._state_wakeup.wait(0.5)
            self._state_wakeup.clear()
            self._flush_state_events()
            with self._cond:
                if self._state == 'closed' and not self._state_events:
                    return

    def _emit_record(self, record):
        if self.record is not None:
            try:
                self.record(record)
            except Exception:
                pass

    # -- lifecycle --------------------------------------------------------------------------------
    def spawn(self, settings, *, stderr_path=None, timeout_s=180.):
        """Start the child and complete its setup (load, guards, warm-ups). Blocks until 'ready'."""
        with self._cond:
            if self._state != 'idle':
                raise ReactiveClientError('spawn called twice')
            self._set_state('spawning', 'prepare_planning')
        self.receipt_dir.mkdir(parents=True, exist_ok=True)
        stderr_path = Path(stderr_path) if stderr_path is not None else self.receipt_dir / 'stderr.log'
        env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join([str(SRC_ROOT)] + [p for p in env.get('PYTHONPATH', '').split(os.pathsep)
                                                               if p and p != str(SRC_ROOT)])
        spawned = self.clock()
        with open(stderr_path, 'ab') as stderr:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                            env=env, close_fds=True)
        self._stdin = self.process.stdin
        self._start_state_flusher()
        self._reader = threading.Thread(target=self._read_events, name='reactive-client-reader', daemon=True)
        self._reader.start()
        self._sender = threading.Thread(target=self._send_loop, name='reactive-client-sender', daemon=True)
        self._sender.start()
        message = dict(settings, schema=CONTROL_SCHEMA, type='setup', episode_id=self.episode_id,
                       receipt_dir=str(self.receipt_dir), shm_dir=str(self.shm_dir), host_spawn_monotonic_s=spawned)
        self._enqueue_control(message)
        event = self._wait_event('ready', timeout_s)
        with self._cond:
            self.setup_event = event
            self._set_state('ready', 'child_setup_completed')
        self._flush_state_events()
        self._emit_record(dict(event='reactive_stream_setup', child_pid=self.process.pid, python=self.python,
                               spawn_to_ready_s=self.clock() - spawned, setup=event))
        return event

    def begin_episode(self, *, epoch_monotonic_s, deadline_monotonic_s, calibration_ids, camera_intrinsics,
                      initial_calibration, max_duration_s, commit_root, rgb_timing_policy=None,
                      depth_validity_policy='strict_positive_v1', require_local_commits=False, embodiment=None,
                      timeout_s=10.):
        with self._cond:
            if self._state != 'ready':
                raise ReactiveClientError('begin_episode requires a ready child (state %s)' % self._state)
        message = dict(schema=CONTROL_SCHEMA, type='begin_episode', episode_id=self.episode_id,
                       epoch_monotonic_s=epoch_monotonic_s, deadline_monotonic_s=deadline_monotonic_s,
                       calibration_ids=sorted(calibration_ids), camera_intrinsics=camera_intrinsics,
                       initial_calibration=initial_calibration, max_duration_s=max_duration_s,
                       rgb_timing_policy=rgb_timing_policy, commit_root=str(commit_root),
                       depth_validity_policy=depth_validity_policy, require_local_commits=require_local_commits,
                       embodiment=embodiment, host_sent_monotonic_s=self.clock())
        # S4: the begin message, then every offer / commit / plan buffered since spawn, in order, under one lock;
        # from here on new items are admitted directly (the FIFO keeps them behind the begin message, which the
        # child processes synchronously before reading the next line).
        with self._cond:
            if self._state != 'ready':
                raise ReactiveClientError('begin_episode requires a ready child (state %s)' % self._state)
            self._queue.append(('message', message))
            released = len(self._pre_episode)
            self._queue.extend(self._pre_episode)
            self._pre_episode.clear()
            self.counts['released_pre_episode'] += released
            self.max_queue_depth = max(self.max_queue_depth, len(self._queue))
            self._admitting = True
            self._cond.notify_all()
        try:
            event = self._wait_event('episode_ready', timeout_s)
            self.ring = C.ReactiveRing.open_file(event['ring_path'])
            self.verdict = C.VerdictSlot.open_file(event['verdict_path'])
            if self.ring.identity['stream_instance_id'] != event['stream_instance_id']:
                raise ReactiveClientError('ring instance differs from the child instance')
            intrinsics_px = initial_calibration['intrinsics_px']
            size = (camera_intrinsics['width'], camera_intrinsics['height'])
            expected = C.prepared_intrinsics(intrinsics_px, image_size=size)
            if not np.allclose(expected, event['prepared_intrinsics'], rtol=0, atol=1e-9):
                raise ReactiveClientError('child prepared intrinsics differ from the host computation')
        except BaseException as error:
            self._fail('failed', 'begin_episode: %s' % error)
            raise
        with self._cond:
            self.episode_event = event
            self._epoch = epoch_monotonic_s
            if self._state == 'ready':
                self._set_state('episode', 'begin_episode')
        self._flush_state_events()
        return event

    def expectation(self):
        """The consumers' independent expectation (episode, instance, epoch, setup receipt, intrinsics)."""
        event = self.episode_event
        if event is None:
            raise ReactiveClientError('no episode')
        return C.expectation_from_setup(event['setup_identity'], episode_id=self.episode_id,
                                        epoch_monotonic_s=self._epoch,
                                        prepared_intrinsics=tuple(event['prepared_intrinsics']))

    # -- producer API (host threads) --------------------------------------------------------------
    def _target_locked(self):
        """Caller holds self._cond: the deque an item goes to now (the FIFO, the pre-episode buffer) or None."""
        if self._admitting:
            return self._queue
        if self._state in PRE_EPISODE_STATES:
            return self._pre_episode
        return None

    def _append_locked(self, target, item):
        """Caller holds self._cond. False (and failed_backpressure) when the bounded deque is full."""
        if len(target) >= self.max_pending:
            self._admitting = False
            self._discard_pre_episode_locked()
            self._set_state('failed_backpressure', 'fifo_overflow_%d' % self.max_pending)
            return False
        target.append(item)
        if target is self._queue:
            self.max_queue_depth = max(self.max_queue_depth, len(target))
            self._cond.notify()
        else:
            self.counts['buffered_pre_episode'] += 1
            self.max_pre_episode_depth = max(self.max_pre_episode_depth, len(target))
        return True

    def offer(self, packet, *, rgb_index=None, host_ack_monotonic_s=None):
        """O(1) in the stream length, never blocks, never raises. Returns True when the offer was queued (or
        buffered before begin_episode). The RGB index advances only for a queued offer (S4); the record is
        built and its mutable parts copied here (S5), the sender thread only encodes it."""
        started = time.perf_counter()
        try:
            ack = self.clock() if host_ack_monotonic_s is None else host_ack_monotonic_s
            # The copy is taken outside the lock (the sender thread never waits for it); only the RGB index is
            # assigned under the lock, together with the append, so numbering and FIFO order agree.
            record = snapshot_offer_record(packet, episode_id=self.episode_id, rgb_index=None,
                                           host_ack_monotonic_s=ack)
            rgb = bool(record['rgb_ref'])
            with self._cond:
                self.counts['offered'] += 1
                target = self._target_locked()
                if target is None:
                    self.counts['refused_not_admitting'] += 1
                    return False
                index = self._rgb_index if rgb_index is None else rgb_index
                record['source_id'] = C.source_id_for(index) if rgb and type(index) is int else None
                if not self._append_locked(target, ('record', record, ack)):
                    self.counts['refused_backpressure'] += 1
                    return False
                if rgb:
                    self._rgb_index = index + 1
                self.counts['enqueued'] += 1
            self._offer_s.append(time.perf_counter() - started)
            return True
        except Exception:
            try:
                self.counts['offer_internal_error'] += 1
            except Exception:
                pass
            return False

    def _enqueue_lossless(self, kind, record, counter, error_counter):
        with self._cond:
            target = self._target_locked()
            if target is None or not self._append_locked(target, (kind, record)):
                self.counts[error_counter] += 1
                return False
            self.counts[counter] += 1
        return True

    def commit(self, reference, record, *, host_forwarded_monotonic_s=None):
        """Forward one composite-authenticated frontend commit ({path, sha256, commit_revision} + record)."""
        try:
            ref = C.make_commit_reference(reference, record, episode_id=self.episode_id,
                                          host_forwarded_monotonic_s=self.clock() if host_forwarded_monotonic_s is None
                                          else host_forwarded_monotonic_s)
        except Exception as error:
            self.counts['commit_errors'] += 1
            self._emit_record(dict(event='reactive_commit_not_forwarded', error=str(error)))
            return False
        with self._cond:
            target = self._target_locked()
            if target is None or not self._append_locked(target, ('message', ref)):
                self.counts['commit_errors'] += 1
                return False
            self.counts['commits'] += 1
            self._forwarded[int(ref['commit_revision'])] = float(ref['host_forwarded_monotonic_s'])
            while len(self._forwarded) > getattr(C, 'PIN_FORWARDED_MAX', 4096):
                self._forwarded.popitem(last=False)
        return True

    def plan_started(self, *, plan_id, anchor_id, reference_time_s, motion_generation, started_s, current_c2w_cv,
                     timed_world, turn_end_s=None, end_s=None):
        try:
            ref = C.make_plan_reference(episode_id=self.episode_id, plan_id=plan_id, anchor_id=anchor_id,
                                        reference_time_s=reference_time_s, motion_generation=motion_generation,
                                        started_s=started_s, current_c2w_cv=current_c2w_cv, timed_world=timed_world,
                                        turn_end_s=turn_end_s, end_s=end_s)
        except Exception as error:
            # No plan reference means no verdict for it: the host brakes a translating plan (6.6).
            self.counts['plan_errors'] += 1
            self._emit_record(dict(event='reactive_plan_not_forwarded', plan_id=plan_id, error=str(error)))
            return False
        return self._enqueue_lossless('message', ref, 'plans', 'plan_errors')

    def plan_ended(self, *, plan_id, end_s, cause):
        try:
            record = C.make_plan_ended(episode_id=self.episode_id, plan_id=plan_id, end_s=end_s, cause=cause)
        except Exception as error:
            self.counts['plan_errors'] += 1
            self._emit_record(dict(event='reactive_plan_end_not_forwarded', plan_id=plan_id, error=str(error)))
            return False
        return self._enqueue_lossless('message', record, 'plan_ends', 'plan_errors')

    def _enqueue_control(self, message):
        with self._cond:
            self._queue.append(('message', message))
            self._cond.notify()

    # -- consumer API (O(1) slot reads) -----------------------------------------------------------
    def read_verdict(self):
        if self.verdict is None:
            return None
        try:
            value = self.verdict.read()
            self.counts['verdict_reads'] += 1
            return value
        except C.ReactiveContractError:
            self.counts['verdict_read_errors'] += 1
            return None

    def verdict_status(self, *, plan_id, max_age_s, now_monotonic_s=None):
        """(status, verdict): status is 'current', 'missing', 'mismatched_instance', 'mismatched_plan' or
        'stale'; 'unavailable' when the stream is not in its episode state. Anything but 'current' while the
        plan translates is a brake at the host (6.6)."""
        now = self.clock() if now_monotonic_s is None else now_monotonic_s
        if self._state != 'episode' or self.episode_event is None:
            return 'unavailable', None
        verdict = self.read_verdict()
        if verdict is not None and verdict.get('episode_id') != self.episode_id:
            return 'mismatched_instance', verdict
        return C.verdict_status(verdict, plan_id=plan_id, stream_instance_id=self.episode_event['stream_instance_id'],
                                now_monotonic_s=now, max_age_s=max_age_s), verdict

    def read_head(self):
        if self.ring is None:
            return None
        self.counts['head_reads'] += 1
        return self.ring.read_head()

    def decision_pin(self):
        """``reactive=dict(instance, head_revision, published_monotonic_s, table_revision, forwarded_commits)`` for
        the decision message: the frame head, the anchor/state table revision read right after it, and the host's
        forwarding log (its newest ``PIN_FORWARDED_TAIL`` entries; review C2)."""
        if self.ring is None or self._state != 'episode':
            return None
        with self._cond:
            forwarded = list(self._forwarded.items())
        # the whole episode log (bounded by PIN_FORWARDED_MAX): a frame can name an old scale anchor (rerun1b_v1
        # keeps the last baseline commit; one flight refused every pin once it left a 128-entry tail)
        return C.make_decision_pin(self.ring, forwarded=forwarded, forwarded_tail=C.PIN_FORWARDED_MAX)

    def forwarding_log(self):
        """A copy of the host's forwarding log {commit revision: host_forwarded_monotonic_s}."""
        with self._cond:
            return dict(self._forwarded)

    def read_table(self, *, now_monotonic_s=None):
        """The newest anchor/state table as a validated immutable ``contract.AnchorStateTable`` (None before the
        first version or when the ring has no table). O(1): one seqlocked 64-row copy plus vectorised checks."""
        if self.ring is None or not self.ring.has_table or self.episode_event is None:
            return None
        try:
            head = self.ring.read_table_head()
            if not head.revision:
                return None
            table = C.validate_table(self.ring.read_table(head.revision), expectation=self.expectation(),
                                     consumption_monotonic_s=self.clock() if now_monotonic_s is None else now_monotonic_s,
                                     commits=self.forwarding_log())
            self.counts['table_reads'] += 1
            return table
        except C.ReactiveContractError:
            self.counts['table_read_errors'] += 1
            return None

    def stats(self):
        with self._cond:
            counts = dict(self.counts)
            depth = len(self._queue)
            pre_episode = len(self._pre_episode)
            state = self._state
        return dict(schema=STATS_SCHEMA, state=state, counts=counts, queue_depth=depth,
                    max_queue_depth=self.max_queue_depth, pre_episode_depth=pre_episode,
                    max_pre_episode_depth=self.max_pre_episode_depth, offer_s=_quantiles(list(self._offer_s)),
                    encode_s=_quantiles(list(self._encode_s)), write_s=_quantiles(list(self._write_s)),
                    offer_to_sent_s=_quantiles(list(self._lag_s)),
                    child_pid=None if self.process is None else self.process.pid)

    def stats_due(self, now_monotonic_s=None):
        """An aggregated 'reactive_offer_stats' record at most every stats_period_s, else None."""
        now = self.clock() if now_monotonic_s is None else now_monotonic_s
        if self._next_stats is not None and now < self._next_stats:
            return None
        self._next_stats = now + self.stats_period_s
        return dict(self.stats(), event='reactive_offer_stats', monotonic_s=now)

    # -- threads ----------------------------------------------------------------------------------
    def _send_loop(self):
        while True:
            with self._cond:
                while not self._queue and self._state not in ('closed',) and self._stdin is not None:
                    self._cond.wait(0.5)
                    if self._state_events:
                        break
                item = self._queue.popleft() if self._queue else None
                stdin = self._stdin
            self._flush_state_events()
            if item is None:
                if stdin is None or self._state == 'closed':
                    return
                continue
            started = self.clock()
            try:
                if item[0] == 'record':          # an offer snapshotted at offer time (S5)
                    _, record, ack = item
                else:
                    record, ack = item[1], None
                line = C.encode_message(record)
            except Exception as error:
                self.counts['encode_errors'] += 1
                self._fail('encode', 'cannot encode %s: %s' % (item[0], error))
                continue
            encoded = self.clock()
            try:
                stdin.write(line)
                stdin.flush()
            except (OSError, ValueError, AttributeError) as error:
                self.counts['send_errors'] += 1
                self._fail('child_exited', 'write to child failed: %s' % error)
                continue
            done = self.clock()
            self.counts['sent'] += 1
            self.counts['bytes_sent'] += len(line)
            self._encode_s.append(encoded - started)
            self._write_s.append(done - encoded)
            if ack is not None:
                self._lag_s.append(done - ack)
            if item[0] == 'message' and record.get('schema') == CONTROL_SCHEMA and record.get('type') == 'close':
                try:
                    stdin.close()
                except OSError:
                    pass
                with self._cond:
                    self._stdin = None
                return

    def _fail(self, state, reason):
        with self._cond:
            self.failure = self.failure or dict(state=state, reason=reason, monotonic_s=self.clock())
            self._admitting = False
            self._discard_pre_episode_locked()
            if self._state not in ('closing', 'closed'):
                self._set_state('child_exited' if state == 'child_exited' else 'failed', reason)
        self._flush_state_events()

    def _read_events(self):
        stream = self.process.stdout
        for line in iter(stream.readline, b''):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get('schema') != EVENT_SCHEMA:
                continue
            with self._cond:
                self._events[event['type']] = event
                self._event_log.append(event)
                if event['type'] == 'closed':
                    self.closed_receipt = event.get('receipt')
                self._cond.notify_all()
            if event['type'] == 'failure':
                self._emit_record(dict(event='reactive_stream_failure', code=event.get('code'),
                                       detail=event.get('detail')))
                self._fail('failed', 'child failure %s' % event.get('code'))
            elif event['type'] == 'state':
                self._emit_record(dict(event='reactive_stream_mode', mode=event.get('mode'),
                                       previous=event.get('previous'), reason=event.get('reason'),
                                       child_monotonic_s=event.get('monotonic_s')))
        with self._cond:
            exited = self._state not in ('closing', 'closed')
            self._cond.notify_all()
        if exited:
            self._fail('child_exited', 'child stdout closed (exit code %s)' % self.process.poll())

    def _wait_event(self, kind, timeout_s):
        deadline = self.clock() + timeout_s
        with self._cond:
            while kind not in self._events:
                if 'failure' in self._events:
                    event = self._events['failure']
                    raise ReactiveClientError('reactive child failed during %s: %s %s' % (
                        kind, event.get('code'), str(event.get('detail'))[:1000]))
                if self.process.poll() is not None and kind not in self._events:
                    raise ReactiveClientError('reactive child exited (code %s) before %s' % (self.process.poll(), kind))
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise ReactiveClientError('reactive child did not reach %s within %.1f s' % (kind, timeout_s))
                self._cond.wait(min(remaining, 0.1))
            return self._events[kind]

    # -- shutdown ---------------------------------------------------------------------------------
    def cancel(self, reason='runtime close'):
        """Signal only (thread-safe): stop admission; the planner owner closes later."""
        with self._cond:
            self._admitting = False
            self._discard_pre_episode_locked()
            if self._state in ('episode', 'ready'):
                self._set_state('cancelled', reason)

    def _discard_pre_episode_locked(self):
        """Items buffered before a begin_episode that never came are dropped, counted (never sent late)."""
        if self._pre_episode:
            self.counts['discarded_pre_episode'] = self.counts.get('discarded_pre_episode', 0) + len(self._pre_episode)
            self._pre_episode.clear()

    def close(self, deadline_monotonic_s, *, raise_on_dirty=True):
        if self.process is None:
            return dict(clean_exit=True, process_started=False)
        with self._cond:
            self._admitting = False
            self._discard_pre_episode_locked()
            self._set_state('closing', 'close')
            self._queue.append(('message', dict(schema=CONTROL_SCHEMA, type='close')))
            self._cond.notify_all()
        self._flush_state_events()
        timeout = max(0.1, deadline_monotonic_s - self.clock())
        killed = False
        try:
            code = self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            code = self.process.wait()
            killed = True
        if self._reader is not None:
            self._reader.join(max(0.1, deadline_monotonic_s - self.clock()))
        with self._cond:
            self._stdin = None
            self._cond.notify_all()
        if self._sender is not None:
            self._sender.join(1.)
        for slot in (self.ring, self.verdict):
            if slot is not None:
                try:
                    slot.close()
                except Exception:
                    pass
        self.ring = self.verdict = None
        salvage = self._salvage_shm()
        receipt = dict(event='reactive_stream_closed', clean_exit=(code == 0 and not killed and self.closed_receipt is not None
                                                                   and bool(self.closed_receipt.get('clean'))
                                                                   and salvage['shm_dir_absent']),
                       exit_code=code, killed=killed, child_pid=self.process.pid, child_receipt=self.closed_receipt,
                       client_stats=self.stats(), failure=self.failure, shm=salvage)
        with self._cond:
            self._set_state('closed', 'closed')
        self._flush_state_events()
        self._emit_record(receipt)
        if raise_on_dirty and not receipt['clean_exit']:
            raise ReactiveClientError('reactive child did not close cleanly: %s' % json.dumps(
                {k: receipt[k] for k in ('exit_code', 'killed', 'failure', 'shm')}, default=str))
        return receipt

    def _salvage_shm(self):
        """If the child died before archiving, copy leftover ring/verdict files to the receipt directory under
        salvaged/ and unlink them (shared-memory handoff: archived at the end, never left in RAM)."""
        out = dict(shm_dir=str(self.shm_dir), salvaged=[])
        if self.shm_dir.exists():
            target = self.receipt_dir / 'salvaged'
            target.mkdir(parents=True, exist_ok=True)
            for path in sorted(self.shm_dir.iterdir()):
                if path.is_file():
                    shutil.copyfile(path, target / path.name)
                    path.unlink()
                    out['salvaged'].append(path.name)
            try:
                self.shm_dir.rmdir()
            except OSError as error:
                out['rmdir_error'] = str(error)
        out['shm_dir_absent'] = not self.shm_dir.exists()
        return out
