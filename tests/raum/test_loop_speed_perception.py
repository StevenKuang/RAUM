"""Loop-speed pass (2026-11-03, item A): CPU work removed from the publication path
without changing the estimate, the accepted ledgers, the digests or the journal
rows' meaning. Each test keeps the old behaviour as a reference inside the test."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raum.policy.joint import JointSensorConsumer, _gyro_angle, _imu_stationary

SPEC = importlib.util.spec_from_file_location('loop_speed_native_latest',
    Path(__file__).resolve().parents[2] / 'native/native_frame_selection.py')
NATIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NATIVE)


# ---------------------------------------------------------------------------
# A2 reference: policy/joint.py JointSensorConsumer._validate_selection as of
# 4bd96c37 (comprehensions over all sources on every ingest, cumulative ledger
# journaled whole). Only the def line changed.
# ---------------------------------------------------------------------------
def reference_validate_selection(self, ledger, request):
    bridge = request.get('rgb_bridge_enabled', False)
    if (type(bridge) is not bool
            or bridge != getattr(self, 'config', {}).get('rgb_bridge_enabled', False)):
        raise ValueError('native RGB bridge request differs from configured contract')
    if 'rgb_bridge_enabled' in request and type(ledger.get('rgb_bridge_enabled')) is not bool:
        raise ValueError('native RGB bridge result flag is not boolean')
    if ledger.get('schema') != 'raum_latest_selection_v1' or any(ledger.get(k) != v for k,v in request.items() if k != 'schema'):
        raise ValueError('native latest selection request/result mismatch')
    interval = getattr(getattr(self, 'client', None), 'rgb_bridge_interval_s',
                       None if self.config.get('gaussian_surface', False) else 1.)
    if bridge and (type(interval) not in (int, float) or not 0. < interval <= 3.
            or type(ledger.get('rgb_bridge_interval_s')) not in (int, float)
            or ledger['rgb_bridge_interval_s'] != interval):
        raise ValueError('native RGB bridge interval differs from initialized contract')
    max_rotation = getattr(getattr(self, 'client', None), 'rgb_bridge_max_rotation_rad', None)
    if bridge and ledger.get('rgb_bridge_max_rotation_rad') != max_rotation:
        raise ValueError('native RGB bridge rotation bound differs from initialized contract')
    hop = getattr(getattr(self, 'client', None), 'rgb_bridge_stationary_hop', False)
    if bridge and ledger.get('rgb_bridge_stationary_hop', False) is not hop:
        raise ValueError('native RGB bridge stationary hop differs from initialized contract')
    hole = getattr(getattr(self, 'client', None), 'rgb_bridge_input_hole_hop', False)
    if bridge and ledger.get('rgb_bridge_input_hole_hop', False) is not hole:
        raise ValueError('native RGB bridge input-hole hop differs from initialized contract')
    partitions = []
    for name in ('completed_tracked', 'deliberately_skipped', 'pending'):
        ids = set()
        for item in ledger[name]:
            sid = item['source_id']; source = self.sources.get(sid)
            if (source is None or sid in ids or item['source_index'] != source['source_index']
                    or item['time_s'] != source['time'] or item['rgb_sha256'] != source['rgb_sha256']):
                raise ValueError('native latest source identity/hash mismatch')
            ids.add(sid)
        partitions.append(ids)
    tracked, skipped, pending = partitions
    if tracked & skipped or tracked & pending or skipped & pending or tracked | skipped | pending != set(self.sources):
        raise ValueError('native latest closed partition mismatch')
    if (ledger['completed_track_count'] != len(tracked) or ledger['skipped_rgb_count'] != len(skipped)
            or ledger['pending_rgb_count'] != len(pending) or ledger['received_rgb_count'] != len(self.sources)):
        raise ValueError('native latest partition counts mismatch')
    if not self.latest_tracked <= tracked or not self.latest_skipped <= skipped:
        raise ValueError('native latest terminal partition regressed')
    raw = np.asarray(self.rows, dtype=np.float64).reshape(-1, 7)
    if (ledger['raw_imu_count'] != len(raw) or ledger['raw_imu_sha256'] != hashlib.sha256(raw.tobytes(order='C')).hexdigest()
            or ledger['raw_imu_interval_s'] != [float(raw[0,0]), float(raw[-1,0])]
            or ledger['snapshot_time_s'] != self.last_measurement):
        raise ValueError('native latest raw IMU inventory mismatch')
    for name in ('selected', 'skipped'):
        for item in ledger[name]:
            source = self.sources.get(item['source_id'])
            if (source is None or item['source_index'] != source['source_index']
                    or item['time_s'] != source['time'] or item['rgb_sha256'] != source['rgb_sha256']):
                raise ValueError('native latest selected/skipped identity mismatch')
    selected = [f['source_id'] for f in ledger['selected']]
    skipped_delta = [f['source_id'] for f in ledger['skipped']]
    closed = self.latest_tracked | self.latest_skipped  # once, not per source
    eligible = [sid for sid, source in self.sources.items() if sid not in closed
                and raw[0,0] <= source['time'] <= raw[-1,0]]
    hold = getattr(self, '_batch_motion_request', None) is not None and self._batch_motion_request['mode'] == 'stationary_hold'
    expected_selected = [] if hold else (eligible[-1:] if request['latest_requested'] else eligible)
    selection_reason, completed_gap, expected_steps, remaining_gap = 'initialization_fifo', None, [], None
    if bridge and request['latest_requested']:
        expected_selected = []
        selection_reason = 'stationary_hold' if hold else 'no_eligible_rgb'
        if eligible and not hold:
            newest = eligible[-1]
            prior = [self.sources[sid] for sid in self.latest_tracked]
            selection_reason = 'no_completed_track'
            if prior:
                prior = max(prior, key=lambda source: (source['time'], source['source_index']))
                completed_gap = self.sources[newest]['time'] - prior['time']
                if completed_gap <= 0:
                    raise ValueError('bridge RGB must follow the last completed track')
                def step(a, b):  # mirrors the native bridge step rule
                    return 0 < b - a <= interval and (max_rotation is None or _gyro_angle(raw, a, b) <= max_rotation)
                if step(prior['time'], self.sources[newest]['time']):
                    expected_selected, selection_reason = [newest], 'within_interval'
                elif hop and _imu_stationary(raw, prior['time'], self.sources[newest]['time']):
                    expected_selected, selection_reason = [newest], 'stationary_hop'
                if not expected_selected and interval < completed_gap <= 2 * interval:
                    middle = [sid for sid in eligible if prior['time'] < self.sources[sid]['time'] < self.sources[newest]['time']]
                    if middle:
                        midpoint = (prior['time'] + self.sources[newest]['time']) / 2.
                        chosen = min(middle, key=lambda sid: (abs(self.sources[sid]['time'] - midpoint),
                            -self.sources[sid]['time'], -self.sources[sid]['source_index']))
                        if (step(prior['time'], self.sources[chosen]['time'])
                                and step(self.sources[chosen]['time'], self.sources[newest]['time'])):
                            expected_selected, selection_reason = [chosen, newest], 'midpoint_bridge'
                end_time = prior['time']
                if not expected_selected:
                    selection_reason = 'bounded_catchup'
                    for _ in range(2):
                        choices = [sid for sid in eligible if 0 < self.sources[sid]['time'] - end_time <= interval]
                        if not choices:
                            later = [sid for sid in eligible if self.sources[sid]['time'] > end_time] if hole else None
                            if hole and not later:
                                break
                            if not later:
                                selection_reason = 'unbridgeable_input_gap'
                                break
                            # mirrors the native opt-in input-hole hop
                            next_sid = min(later, key=lambda sid: (self.sources[sid]['time'], self.sources[sid]['source_index']))
                            selection_reason = 'input_hole_next_exposure'
                        else:
                            choices = ([sid for sid in choices if step(end_time, self.sources[sid]['time'])]
                                or [min(choices, key=lambda sid: (self.sources[sid]['time'], self.sources[sid]['source_index']))])
                            next_sid = max(choices, key=lambda sid: (self.sources[sid]['time'], self.sources[sid]['source_index']))
                        expected_selected.append(next_sid)
                        end_time = self.sources[next_sid]['time']
                end_time = prior['time']
                for sid in expected_selected:
                    expected_steps.append(self.sources[sid]['time'] - end_time)
                    end_time = self.sources[sid]['time']
                remaining_gap = self.sources[newest]['time'] - end_time
    if bridge and (not {'selection_reason', 'completed_source_gap_s', 'selected_step_gaps_s', 'remaining_eligible_gap_s'} <= set(ledger)
            or ledger['selection_reason'] != selection_reason
            or ledger['completed_source_gap_s'] != completed_gap
            or completed_gap is not None and type(ledger['completed_source_gap_s']) is not float
            or type(ledger['selected_step_gaps_s']) is not list or ledger['selected_step_gaps_s'] != expected_steps
            or any(type(value) is not float for value in ledger['selected_step_gaps_s'])
            or ledger['remaining_eligible_gap_s'] != remaining_gap
            or remaining_gap is not None and type(ledger['remaining_eligible_gap_s']) is not float):
        raise ValueError('native RGB bridge reason/gap mismatch')
    excluded = closed | set(expected_selected)
    expected_skips = [sid for sid, source in self.sources.items()
        if request['latest_requested'] and expected_selected
        and source['source_index'] < self.sources[expected_selected[-1]]['source_index']
        and sid not in excluded]
    if hold:
        expected_skips = eligible
        if any(f['reason'] != 'stationary_after_native_planning' for f in ledger['skipped']):
            raise ValueError('stationary skip reason mismatch')
    elif bridge and any(f['reason'] != 'superseded_before_tracking' for f in ledger['skipped']):
        raise ValueError('bridge skip reason mismatch')
    if (selected != expected_selected or skipped_delta != expected_skips
            or set(selected) != tracked - self.latest_tracked or len(selected) != len(set(selected))
            or set(skipped_delta) != skipped - self.latest_skipped or len(skipped_delta) != len(set(skipped_delta))):
        raise ValueError('native latest selected/skipped completion mismatch')
    if request['latest_requested'] and (len(ledger['selected']) > (2 if bridge else 1) or ledger['trigger']['revision'] != self.latest_trigger['revision']):
        raise ValueError('native latest activation/selection mismatch')
    if request['latest_requested']:
        trigger = ledger['trigger']
        if (trigger['metric_initialized'] is not True or trigger['finite_state_status'] is not True
                or trigger['inertial_ba_steps'] != self.latest_trigger['inertial_ba_steps']
                or trigger['source_id'] != self.latest_trigger['source_id']
                or trigger['time_s'] != self.latest_trigger['time_s']
                or not bridge and any(self.sources[sid]['time'] <= raw[-1,0] for sid in pending)):
            raise ValueError('native latest trigger/pending bracket mismatch')
    self.latest_tracked, self.latest_skipped = tracked, skipped
    self.record(dict(event='latest_selection_completed', selection=ledger))


def fresh_host(config, client):
    host = JointSensorConsumer.__new__(JointSensorConsumer)
    host.config = dict(config)
    host.client = SimpleNamespace(**client)
    host.sources, host.rows = {}, []
    host.last_measurement = -1.
    host.latest_trigger = None
    host.latest_tracked, host.latest_skipped = set(), set()
    host.journal = []
    host.record = host.journal.append
    host._batch_motion_request = None
    return host


def _digest(index):
    return hashlib.sha256(b'rgb:%d' % index).hexdigest()


class History:
    """Random causal RGB/IMU history driven through the native latest selection.

    Exposures arrive 0-3 per ingest on a 10 Hz grid with occasional input holes;
    IMU rows (100 Hz) either bracket the newest exposure or leave it pending;
    IMU content alternates between stationary, slow and fast rotation so the
    rotation bound, stationary hop and input-hole hop all fire; stationary holds
    are requested at random once the latest policy is active. The FIFO
    initialisation phase precedes activation of the host trigger.
    """
    def __init__(self, seed, *, bridge=True, hop=False, hole=False, max_rotation=None, interval=1.,
                 fifo_ingests=3, hold_probability=.08, exposures=(0, 1, 2, 3)):
        self.rng = np.random.default_rng(seed)
        self.bridge, self.hop, self.hole, self.max_rotation, self.interval = bridge, hop, hole, max_rotation, interval
        self.fifo_ingests, self.hold_probability, self.exposures = fifo_ingests, hold_probability, exposures
        self.config = dict(rgb_bridge_enabled=bridge, gaussian_surface=False)
        self.client = dict(rgb_bridge_interval_s=interval, rgb_bridge_max_rotation_rad=max_rotation,
                           rgb_bridge_stationary_hop=hop, rgb_bridge_input_hole_hop=hole)
        self.native = NATIVE.LatestRgbSelection()
        self.frames, self.tracked = [], set()
        self.sources, self.rows = {}, []          # shared host truth (append-only)
        self.last_measurement, self.last_tick = -1., -1   # first IMU row at tick 0 (t=0), as the consumer requires
        self.trigger = None
        self.ingest = 0
        self.motion = 'still'
        self.sequence = 0
        # The t=0 exposure is bracketed once IMU tick 0 arrives with the next packet.
        self._add_exposure(0.)

    def _add_exposure(self, t):
        index = len(self.frames)
        sid = 'stream:%06d' % index
        self.sequence += 1
        self.frames.append(dict(source_id=sid, source_index=index, time=float(t), rgb_sha256=_digest(index), role='stream'))
        self.sources[sid] = dict(time=float(t), source_index=index, sequence=self.sequence, rgb_sha256=_digest(index),
                                 rgb_path='/synthetic/%s.png' % sid)

    def _extend_imu(self, end_tick):
        rng = self.rng
        if rng.random() < .2:
            self.motion = rng.choice(['still', 'slow', 'fast'])
        rate = {'still': 0., 'slow': np.radians(5.), 'fast': np.radians(200.)}[self.motion]
        while self.last_tick < end_tick:
            self.last_tick += 1
            row = np.zeros(7, dtype=np.float64)
            row[0] = self.last_tick / 100.
            row[1:4] = [0., 0., rate]
            row[4:7] = [0., 0., 9.81]
            if self.motion != 'still':
                row[4:7] += rng.normal(0., .3, 3)
            self.rows.append(row)

    def step(self):
        """Produce (request, ledger, hold) for the next ingest; the hosts validate it."""
        rng = self.rng
        count = int(rng.choice(self.exposures))
        last_time = self.frames[-1]['time']
        for _ in range(count):
            gap = 1 if rng.random() > .12 else int(rng.integers(2, 30))
            last_time = round(last_time + .1 * gap, 6)
            self._add_exposure(last_time)
        newest_tick = int(round(last_time * 100))
        if count and rng.random() < .3:
            end_tick = max(self.last_tick, newest_tick - int(rng.integers(1, 6)))  # newest exposure pending
        else:
            end_tick = max(self.last_tick + int(rng.integers(0, 12)), newest_tick)
        self._extend_imu(end_tick)
        self.last_measurement = max(last_time, self.last_tick / 100. + .01)
        imus = np.asarray(self.rows, dtype=np.float64).reshape(-1, 7)
        active = self.trigger is not None
        hold = bool(active and rng.random() < self.hold_probability)
        self.ingest += 1
        request = dict(schema='raum_latest_selection_request_v1', batch_id=self.ingest,
                       sequence_range=[self.sequence, self.sequence], host_trigger_revision=self.trigger['revision'] if active else None,
                       latest_requested=active)
        if self.bridge:
            request['rgb_bridge_enabled'] = True
        picked, ledger = self.native.choose(self.frames, imus, self.tracked, request, stationary_hold=hold,
            interval_s=self.interval, max_rotation_rad=self.max_rotation, stationary_hop=self.hop, input_hole_hop=self.hole)
        self.tracked |= {f['source_index'] for f in picked}
        self.native.complete(ledger, self.frames, self.tracked)
        ledger['snapshot_time_s'] = self.last_measurement
        return request, ledger, hold

    def activate_trigger_if_due(self):
        """Mirrors _publication_impl: the host trigger appears after the ingest that completed it."""
        if self.trigger is None and self.ingest >= self.fifo_ingests and self.tracked:
            index = max(self.tracked)
            frame = self.frames[index]
            self.native.observe_completed(dict(metric_initialized=True, inertial_ba_steps=3, finite_state_status=True,
                current_pose_c2w_cv=np.eye(4).tolist(), current_pose_source_id=frame['source_id'],
                current_pose_time_s=frame['time'], completed_monotonic_s=10.), 1)
            self.trigger = copy.deepcopy(self.native.trigger)

    def attach(self, host):
        host.sources, host.rows = self.sources, self.rows
        host.last_measurement = self.last_measurement
        host.latest_trigger = copy.deepcopy(self.trigger)
        return host

    def hosts(self):
        return self.attach(fresh_host(self.config, self.client)), self.attach(fresh_host(self.config, self.client))


FORGERIES = ('old_hash', 'old_time', 'old_index', 'dup_old', 'drop_old', 'move_to_skipped', 'reorder',
             'unknown_source', 'count', 'pending_hash', 'imu_hash', 'regress', 'skipped_old_hash', 'dup_skipped')


def forge(ledger, kind, rng):
    forged = copy.deepcopy(ledger)
    tracked, skipped = forged['completed_tracked'], forged['deliberately_skipped']
    if kind in ('old_hash', 'old_time', 'old_index', 'dup_old', 'drop_old', 'move_to_skipped', 'regress') and len(tracked) < 2:
        return None
    if kind in ('skipped_old_hash', 'dup_skipped') and not skipped:
        return None
    if kind == 'pending_hash' and not forged['pending']:
        return None
    old = int(rng.integers(0, len(tracked) - 1)) if len(tracked) > 1 else 0
    if kind == 'old_hash': tracked[old]['rgb_sha256'] = 'f' * 64
    elif kind == 'old_time': tracked[old]['time_s'] += 1e-3
    elif kind == 'old_index': tracked[old]['source_index'] += 1
    elif kind == 'dup_old': tracked.append(copy.deepcopy(tracked[old]))
    elif kind == 'drop_old': del tracked[old]
    elif kind == 'move_to_skipped': skipped.append(tracked.pop(old))
    elif kind == 'reorder': tracked.reverse()
    elif kind == 'unknown_source': tracked.append(dict(source_id='stream:999999', source_index=999999, time_s=1., rgb_sha256='0' * 64))
    elif kind == 'count': forged['completed_track_count'] += 1
    elif kind == 'pending_hash': forged['pending'][0]['rgb_sha256'] = 'e' * 64
    elif kind == 'imu_hash': forged['raw_imu_sha256'] = 'd' * 64
    elif kind == 'regress':
        entry = tracked.pop(old); forged['pending'].append(entry)
        forged['completed_track_count'] -= 1; forged['pending_rgb_count'] += 1
    elif kind == 'skipped_old_hash': skipped[0]['rgb_sha256'] = 'c' * 64
    elif kind == 'dup_skipped': skipped.append(copy.deepcopy(skipped[0]))
    return forged


def run_both(history, reference, incremental, request, ledger):
    """Feed one ledger to both hosts; return (error message or None) per host."""
    outcomes = []
    for host, validate in ((reference, reference_validate_selection), (incremental, JointSensorConsumer._validate_selection)):
        host.last_measurement = history.last_measurement
        host.latest_trigger = copy.deepcopy(history.trigger)
        try:
            validate(host, copy.deepcopy(ledger), request)
            outcomes.append(None)
        except ValueError as error:
            outcomes.append(str(error))
    return outcomes


def assert_same_state(reference, incremental):
    assert incremental.latest_tracked == reference.latest_tracked
    assert incremental.latest_skipped == reference.latest_skipped
    assert len(incremental.journal) == len(reference.journal)


def assert_delta_row(full_rows, delta_rows):
    """The incremental journal is the reference journal with the two cumulative
    lists replaced by entries new since the previous row plus totals."""
    previous = {'completed_tracked': [], 'deliberately_skipped': []}
    for full, delta in zip(full_rows, delta_rows):
        assert full['event'] == delta['event'] == 'latest_selection_completed'
        full, delta = full['selection'], delta['selection']
        for name in ('completed_tracked', 'deliberately_skipped'):
            seen = {item['source_id'] for item in previous[name]}
            expected = [item for item in full[name] if item['source_id'] not in seen]
            assert delta[name + '_delta'] == expected
            assert delta[name + '_total'] == len(full[name])
            assert name not in delta
            previous[name] = full[name]
        others = {k: v for k, v in full.items() if k not in ('completed_tracked', 'deliberately_skipped')}
        rest = {k: v for k, v in delta.items() if not k.endswith('_delta') and not k.endswith('_total')}
        assert rest == others


CONFIGS = [dict(bridge=False), dict(bridge=True), dict(bridge=True, hop=True), dict(bridge=True, hole=True),
           dict(bridge=True, max_rotation=float(np.radians(26.)), interval=3.),
           dict(bridge=True, hop=True, hole=True, max_rotation=float(np.radians(26.)), interval=.5)]


@pytest.mark.parametrize('config', CONFIGS)
@pytest.mark.parametrize('seed', range(12))
def test_incremental_selection_check_equals_reference_on_random_histories(seed, config):
    history = History(seed, **config)
    reference, incremental = history.hosts()
    reasons = set()
    for _ in range(90):
        request, ledger, hold = history.step()
        for host in (reference, incremental):
            host._batch_motion_request = dict(mode='stationary_hold') if hold else None
        assert run_both(history, reference, incremental, request, ledger) == [None, None]
        assert_same_state(reference, incremental)
        reasons.add(ledger.get('selection_reason'))
        history.activate_trigger_if_due()
    assert len(history.sources) > 60 and len(reference.journal) == 90
    assert_delta_row(reference.journal, incremental.journal)
    COVERED.setdefault(json.dumps(config, sort_keys=True), set()).update(reasons)


COVERED = {}
ALL_REASONS = {'initialization_fifo', 'no_eligible_rgb', 'within_interval', 'bounded_catchup', 'midpoint_bridge',
               'stationary_hop', 'input_hole_next_exposure', 'unbridgeable_input_gap', 'stationary_hold'}


def test_random_histories_cover_every_native_selection_reason():
    """Runs after the parametrized histories above (file order)."""
    covered = set().union(*COVERED.values()) if COVERED else set()
    assert covered >= ALL_REASONS, ALL_REASONS - covered


@pytest.mark.parametrize('seed', range(8))
def test_incremental_selection_check_raises_the_reference_error_on_forged_ledgers(seed):
    rng = np.random.default_rng(1000 + seed)
    history = History(seed, bridge=True, hop=True, hole=True, max_rotation=float(np.radians(26.)))
    reference, incremental = history.hosts()
    forged_count, accepted_forgeries = 0, 0
    for _ in range(70):
        request, ledger, hold = history.step()
        for host in (reference, incremental):
            host._batch_motion_request = dict(mode='stationary_hold') if hold else None
        advanced = False
        for kind in rng.choice(FORGERIES, size=3, replace=False):
            forged = forge(ledger, str(kind), rng)
            if forged is None or advanced:
                continue
            before = (set(reference.latest_tracked), set(reference.latest_skipped), len(reference.journal))
            outcomes = run_both(history, reference, incremental, request, forged)
            assert outcomes[0] == outcomes[1], kind
            if outcomes[0] is None:
                # e.g. reorder: the old code does not check list order. Both accept
                # and advance identically (the incremental prefix path then misses).
                accepted_forgeries, advanced = accepted_forgeries + 1, True
            else:
                forged_count += 1
                assert (set(reference.latest_tracked), set(reference.latest_skipped), len(reference.journal)) == before
            assert_same_state(reference, incremental)
        if not advanced:
            assert run_both(history, reference, incremental, request, ledger) == [None, None]
        assert_same_state(reference, incremental)
        history.activate_trigger_if_due()
    assert forged_count > 40 and accepted_forgeries > 0
    assert_delta_row(reference.journal, incremental.journal)


def test_incremental_state_survives_externally_replaced_partition_sets():
    """tests/raum/test_rgb_continuity.py builds hosts by hand and replaces the
    partition sets between calls; the incremental check must fall back exactly."""
    history = History(3, bridge=True)
    reference, incremental = history.hosts()
    def step():
        request, ledger, hold = history.step()
        for host in (reference, incremental):
            host._batch_motion_request = dict(mode='stationary_hold') if hold else None
        return request, ledger
    for _ in range(12):
        request, ledger = step()
        assert run_both(history, reference, incremental, request, ledger) == [None, None]
        history.activate_trigger_if_due()
    # Replace the incremental host's sets by equal copies (new objects), then
    # by a shrunken set: the comprehension reference and the incremental path agree.
    incremental.latest_tracked, incremental.latest_skipped = set(incremental.latest_tracked), set(incremental.latest_skipped)
    request, ledger = step()
    assert run_both(history, reference, incremental, request, ledger) == [None, None]
    assert_same_state(reference, incremental)
    victim = next(iter(sorted(reference.latest_tracked)))
    for host in (reference, incremental):
        host.latest_tracked = host.latest_tracked - {victim}
    request, ledger = step()
    outcomes = run_both(history, reference, incremental, request, ledger)
    assert outcomes[0] == outcomes[1]
    assert_same_state(reference, incremental)


# ---------------------------------------------------------------------------
# B1: incremental composite pin load (CompositePoseStore.load keeps the validated
# inventory prefix; JointStateStore.load returns the registered snapshot).
# ---------------------------------------------------------------------------
import os
import time
from types import MappingProxyType

from raum.ports.realtime_protocol import PlanningAnchor, SensorPacket, StatePublication, StateRef
import raum.perception.current_pose as cp
import raum.perception.joint_state as state_module
from raum.perception.handoff import _bytes as handoff_bytes


class CompositeHistory:
    """Producer side: a growing sealed inventory and one composite publication per
    step, over a registered synthetic native snapshot (no native run)."""
    def __init__(self, root):
        self.epoch = time.monotonic() - 250.  # witnesses stay before now and the deadline after it
        self.root = Path(root); (self.root / 'rgb').mkdir()
        self.store = cp.CompositePoseStore(self.root / 'composite', 'ep', None, dict(frequency_hz=100), os.getpid(), create=True)
        self.sources, self.hasher = [], cp.ReceivedInputHasher()
        metadata = dict(schema=state_module.SCHEMA, episode_id='ep', revision=1, input_watermark_s=.01, tracking_watermark_s=.01,
            imu_watermark_s=.01, snapshot_time_s=.01, completed_monotonic_s=self.epoch, metric_initialized=False,
            finite_state_status=True, inertial_ba_steps=0, inertial_base=None, current_pose_c2w_cv=None, current_pose_time_s=None,
            current_pose_kind='unavailable', current_pose_source_id=None, keyframes=[])
        manifest = str(self.root / 'native.json')
        self.snapshot = state_module.JointSnapshot(state_module._freeze(metadata), MappingProxyType({}), 's' * 64, 'a' * 64,
                                                   manifest, state_module._freeze({}), MappingProxyType({}), None)
        state_module._register_validated_snapshot(self.snapshot)
        self.native_store = SimpleNamespace(load=lambda path, expected_sha256=None: self.snapshot, root=self.root)

    def _source(self, i):
        t = round(.01 * (i + 1), 6)
        rgb = self.root / 'rgb' / ('%d.png' % i); rgb.write_bytes(b'rgb%d' % i)
        packet = SensorPacket(i, t, self.epoch + t + .01, 'cal', str(rgb), '', 'anchor-%d' % i, 0).to_dict()
        return dict(source_id='stream:%06d' % i, time=t, source_index=i, sequence=i, anchor=PlanningAnchor('anchor-%d' % i, t, 0).to_dict(),
                    rgb_path=str(rgb), rgb_sha256=hashlib.sha256(rgb.read_bytes()).hexdigest(), source_packet=packet,
                    validated_monotonic_s=self.epoch + t + .02)

    def publish(self, added):
        for _ in range(added):
            self.sources.append(self._source(len(self.sources)))
        last = self.sources[-1]
        rows = np.zeros((int(round(last['time'] * 100)), 7)); rows[:, 0] = (np.arange(len(rows)) + 1) / 100.
        context = dict(episode_id='ep', epoch_monotonic_s=self.epoch, deadline_monotonic_s=self.epoch + 300.,
                       consumed_packet=last['source_packet'], validated_monotonic_s=last['validated_monotonic_s'],
                       **self.hasher(self.sources, rows))
        proof = self.store.register_validated_input(context, self.sources, rows)
        m = self.snapshot.metadata
        original = StatePublication(StateRef(1, m['input_watermark_s'], m['completed_monotonic_s'], m['completed_monotonic_s'] + .001,
            self.snapshot.manifest_path), PlanningAnchor.from_dict(last['anchor']), last['sequence'], m['schema'], 'a' * 64, False)
        publication, _ = self.store._publish(self.snapshot, proof, None, False, last['anchor'], None, None, original.to_dict(), None)
        return publication

    def reader(self, incremental):
        reader = cp.CompositePoseStore(self.root / 'composite', 'ep', self.native_store, dict(frequency_hz=100), os.getpid())
        reader.incremental_inventory = incremental
        return reader

    def tampered(self, publication, mutate):
        """A wrapper/inventory pair derived from ``publication`` with the inventory bytes changed."""
        body = json.loads(Path(publication['state_ref']['payload_ref']).read_bytes())
        data = mutate(Path(body['inventory_path']).read_bytes())
        digest = hashlib.sha256(data).hexdigest()
        path = self.root / 'composite' / ('input-' + digest + '.json'); path.write_bytes(data)
        body.update(inventory_path=str(path), inventory_sha256=digest, host_revision=body['host_revision'] + 1000)
        body['pose_context']['host_revision'] = body['host_revision']
        payload = cp._canonical(body); wrapper = self.root / 'composite' / ('composite-%08d.json' % body['host_revision'])
        wrapper.write_bytes(payload)
        forged = copy.deepcopy(publication)
        forged['state_ref'].update(revision=body['host_revision'], payload_ref=str(wrapper)); forged['payload_sha256'] = cp._sha(payload)
        return forged


def pin_identity(pin):
    return (cp._canonical(pin.pose_context), cp._canonical(pin.publication), pin.manifest_path, pin.manifest_sha256,
            pin.host_revision, pin.episode_id, cp._ATTEST[id(pin)][2], cp.is_validated_composite(pin))


def load_both(reference, incremental, publication):
    results = []
    for reader in (reference, incremental):
        try:
            results.append(pin_identity(reader.load(publication)))
        except ValueError as error:
            results.append('ValueError: ' + str(error))
    assert results[0] == results[1]
    return results[0]


def test_incremental_composite_load_equals_full_load_over_a_growing_inventory(tmp_path):
    history = CompositeHistory(tmp_path)
    reference, incremental = history.reader(False), history.reader(True)
    publications = [history.publish(30) for _ in range(20)]
    assert len(history.sources) == 600
    for publication in publications:
        assert type(load_both(reference, incremental, publication)) is tuple
        assert incremental._inventory['count'] == publication['consumed_sensor_sequence'] + 1
    # Repeated, backwards and skipping loads: exact hits, non-extending inventories
    # (full path) and extensions after a fallback all agree with the full reader.
    rng = np.random.default_rng(0)
    for index in [19, 19, 3, 19, 4, 10, 9, 18] + list(rng.integers(0, 20, 12)):
        assert type(load_both(reference, incremental, publications[int(index)])) is tuple


@pytest.mark.parametrize('mutation', ['old_time', 'old_index', 'new_time', 'reorder', 'context_regressed', 'extra_field', 'whitespace'])
def test_incremental_composite_load_falls_back_and_raises_the_full_reader_error(tmp_path, mutation):
    history = CompositeHistory(tmp_path)
    reference, incremental = history.reader(False), history.reader(True)
    first, second = history.publish(5), history.publish(3)
    load_both(reference, incremental, first)
    def mutate(data):
        text = data.decode()
        if mutation == 'old_time': return text.replace('"time":0.01,', '"time":0.0101,', 1).encode()
        if mutation == 'old_index': return text.replace('"source_index":0,', '"source_index":9,', 1).encode()
        if mutation == 'new_time': return text.replace('"time":0.08,', '"time":0.0801,', 1).encode()
        if mutation == 'reorder':
            inventory = json.loads(text); inventory['sources'].reverse(); return cp._canonical(inventory)
        if mutation == 'context_regressed':
            inventory = json.loads(text); inventory['received_context']['validated_monotonic_s'] -= 5.; return cp._canonical(inventory)
        if mutation == 'extra_field':
            inventory = json.loads(text); inventory['zzz'] = 1; return cp._canonical(inventory)
        if mutation == 'whitespace': return json.dumps(json.loads(text), sort_keys=True).encode()
    forged = history.tampered(second, mutate)
    outcome = load_both(reference, incremental, forged)
    if mutation in ('extra_field', 'whitespace'):
        assert type(outcome) is tuple  # still a valid inventory: both readers accept it
    else:
        assert type(outcome) is str, outcome
    assert type(load_both(reference, incremental, second)) is tuple


def test_incremental_composite_load_validates_only_new_witnesses(tmp_path, monkeypatch):
    history = CompositeHistory(tmp_path)
    incremental = history.reader(True)
    first, second = history.publish(4), history.publish(2)
    incremental.load(first)
    checked = []
    original = cp.CompositePoseStore._validate_source
    def spy(self, source, consumed, context, *, check_file=True):
        checked.append((source['source_index'], check_file)); return original(self, source, consumed, context, check_file=check_file)
    monkeypatch.setattr(cp.CompositePoseStore, '_validate_source', spy)
    incremental.load(second)
    assert checked == [(4, False), (5, False)]  # only the new witnesses (no wrapper source in this fixture)
    checked.clear()
    incremental.load(second)  # exact hit: nothing to validate again
    assert checked == []


def test_joint_store_returns_the_registered_snapshot_for_identical_manifest_bytes(tmp_path):
    """shared_memory_v1 only: resident hits never touch the filesystem there. full and
    content_once keep re-reading every load (tests/raum/test_gaussian_publication.py)."""
    from test_shared_memory_handoff import shared_writer, store as shared_store
    from test_component_publication import frame, metadata
    owner = shared_writer(tmp_path)
    first = owner.publish(metadata([frame()]), [frame()])
    second = owner.publish(metadata([frame(), frame(1)]), [frame(), frame(1)])
    store = shared_store(tmp_path)
    one = store.load(first['manifest_path'], first['manifest_sha256'])
    assert store.load(first['manifest_path'], first['manifest_sha256']) is one and store.latest_snapshot is one
    two = store.load(second['manifest_path'], second['manifest_sha256'])
    assert store.load(first['manifest_path'], first['manifest_sha256']) is one and store.latest_snapshot is two
    assert store.load(second['manifest_path'], second['manifest_sha256']) is two
    # A dead snapshot is loaded again in full, with identical contents.
    signature, digest, canonical = one.geometry_signature, one.manifest_sha256, state_module._canonical(one.metadata)
    del one
    reloaded = store.load(first['manifest_path'], first['manifest_sha256'])
    assert (reloaded.geometry_signature, reloaded.manifest_sha256, state_module._canonical(reloaded.metadata)) == (signature, digest, canonical)
    # Changed bytes under a registered revision are still rejected.
    data = Path(first['manifest_path']).read_bytes().replace(b'"inertial_ba_steps":', b'"inertial_ba_steps":1')
    assert data != Path(first['manifest_path']).read_bytes()
    forged = Path(first['manifest_path']).with_name('forged.json'); forged.write_bytes(data)
    with pytest.raises(ValueError, match='same revision has different manifest bytes'):
        store.load(str(forged))
    # Other audit policies reload (and re-audit) every time.
    from test_gaussian_publication import PublicationFixture
    fixture = PublicationFixture(tmp_path / 'full')
    receipt, _, _ = fixture.emit(); full = fixture.store()
    assert full.load(receipt['manifest_path'], receipt['manifest_sha256']) is not full.load(receipt['manifest_path'], receipt['manifest_sha256'])


def test_deferred_surface_stays_deferred_through_the_pin_validation_path(tmp_path):
    from test_gaussian_publication import PublicationFixture
    fixture = PublicationFixture(tmp_path)
    receipt, _, _ = fixture.emit()
    snapshot = fixture.store(defer_surface=True).load(receipt['manifest_path'], receipt['manifest_sha256'])
    surface = snapshot.gaussian_surface
    assert isinstance(surface, state_module.LazyGaussianSurface) and surface.materialized() is None
    assert state_module.is_validated_snapshot(snapshot)
    assert handoff_bytes(snapshot) > 0 and state_module.surface_gaussian_count(snapshot) == 2
    assert surface.materialized() is None
    assert len(surface['centers']) == 2 and surface.materialized() is not None


# ---------------------------------------------------------------------------
# A3: duplicate hashing/dumps per publication, same digests computed once.
# ---------------------------------------------------------------------------
from test_received_inventory import _context as received_context, _rows as received_rows, _source as received_source
from raum.policy.room import TracedJointClient
from raum.perception.joint_client import JointNativeWorkerClient
import raum.perception.handoff as handoff


def test_attested_rgb_digest_replaces_the_second_read_and_keeps_the_invariants(tmp_path, monkeypatch):
    store = cp.CompositePoseStore(tmp_path / 'store', 'ep', None, dict(frequency_hz=100), 1, create=True)
    sources = [received_source(tmp_path, i) for i in range(3)]
    for source in sources[:2]:
        store.attest_rgb_content(source['rgb_path'], source['rgb_sha256'], len(Path(source['rgb_path']).read_bytes()))
    reads = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: reads.append(path.name) or real(path))
    rows = received_rows(.3)
    proof = store.register_validated_input(received_context(sources, rows), sources, rows)
    assert [name for name in reads if name.startswith('rgb')] == ['rgb2.png']  # only the unattested witness is reread
    assert [s['rgb_sha256'] for s in proof.sources] == [s['rgb_sha256'] for s in sources]
    # An attestation for other bytes (different digest) does not apply: the file is hashed.
    other = received_source(tmp_path, 3); store.attest_rgb_content(other['rgb_path'], 'f' * 64, 4)
    reads.clear()
    store.register_validated_input(received_context(sources + [other], rows), sources + [other], rows)
    assert [name for name in reads if name.startswith('rgb')] == ['rgb3.png']
    # Size or existence changes under an attested digest are still rejected.
    fourth = received_source(tmp_path, 4); store.attest_rgb_content(fourth['rgb_path'], fourth['rgb_sha256'], 1)
    with pytest.raises(ValueError, match='source RGB content mismatch'):
        store.register_validated_input(received_context(sources + [other, fourth], rows), sources + [other, fourth], rows)
    fifth = received_source(tmp_path, 4); store.attest_rgb_content(fifth['rgb_path'], fifth['rgb_sha256'], 4)
    Path(fifth['rgb_path']).unlink()
    with pytest.raises(ValueError, match='source RGB content mismatch'):
        store.register_validated_input(received_context(sources + [other, fifth], rows), sources + [other, fifth], rows)
    reader = cp.CompositePoseStore(tmp_path / 'store', 'ep', None, dict(frequency_hz=100), 1)
    with pytest.raises(ValueError, match='registering owner'):
        reader.attest_rgb_content(sources[0]['rgb_path'], sources[0]['rgb_sha256'], 4)


def test_consumer_attests_the_rgb_digest_it_computed_to_its_composite_store(tmp_path):
    from raum.perception.streaming import OBS_FIELDS
    host = JointSensorConsumer.__new__(JointSensorConsumer)
    rgb = tmp_path / 'frame.png'; rgb.write_bytes(b'pixels')
    attested = []
    host.composite_store = SimpleNamespace(attest_rgb_content=lambda *args: attested.append(args))
    intrinsics = dict(width=1, height=1, fx=1., fy=1., cx=0., cy=0.)
    host.config = dict(rgb_queue_policy='latest_after_metric_init_v1', rgb_timing_policy='actual_exposure_bracketed_v1',
                       max_rgb_inventory=10, max_duration_s=300., episode_id='ep', initial_calibration=dict(intrinsics_px=[1., 1., 0., 0.]),
                       camera_intrinsics=intrinsics)
    host.owner = __import__('threading').get_ident(); host.closed = host.ended = False
    now = time.monotonic()
    host.context = dict(epoch_monotonic_s=now - 10., deadline_monotonic_s=now + 100., calibrations={'cal'})
    host.last_sequence, host.last_measurement, host.last_tick = -1, -1., -1
    host.rows, host.startup_frames, host.sources, host.anchor_ids = [], [], {}, set()
    host.rgb_count = host.ingest_count = 0; host.motion_gate = None; host.record = lambda row: None
    sensor = SensorPacket(0, 0., now - 9., 'cal', str(rgb), '', 'a0', 0).to_dict()
    observation = {field: None for field in OBS_FIELDS}
    observation.update(time=0., step=0, rgb_path=str(rgb), intrinsics=intrinsics, imu_calibration={}, stream_frames=[],
                       action_candidates=[], imu_samples=[])
    packet = dict(sensor, packet_id='ep:sensor:0', observation=observation)
    _, frames, _ = host._validate_sensor(packet)
    assert frames == [] and host.sources['stream:000000']['rgb_sha256'] == hashlib.sha256(b'pixels').hexdigest()
    assert attested == [(str(rgb.resolve()), hashlib.sha256(b'pixels').hexdigest(), 6)]


def test_trace_parse_is_offered_to_the_store_and_reused_only_for_the_same_bytes(tmp_path, monkeypatch):
    from test_gaussian_publication import PublicationFixture
    fixture = PublicationFixture(tmp_path)
    receipt, _, _ = fixture.emit()
    store, control = fixture.store(), fixture.store()
    parses = []
    original = state_module.JointStateStore.parse_manifest
    monkeypatch.setattr(state_module.JointStateStore, 'parse_manifest', staticmethod(lambda blob: parses.append(len(blob)) or original(blob)))
    blob = Path(receipt['manifest_path']).read_bytes()
    assert store.parse_and_offer(blob, 'f' * 64) == (receipt['manifest_sha256'], None) and parses == []
    digest, metadata = store.parse_and_offer(blob, receipt['manifest_sha256'])
    assert digest == receipt['manifest_sha256'] and metadata['revision'] == 1 and parses == [len(blob)]
    snapshot = store.load(receipt['manifest_path'], receipt['manifest_sha256'])
    assert parses == [len(blob)]  # the offered parse was reused, the bytes were still read and hashed
    assert store._offered_manifest is None
    reference = control.load(receipt['manifest_path'], receipt['manifest_sha256'])
    assert (snapshot.geometry_signature, snapshot.manifest_sha256, state_module._canonical(snapshot.metadata)) == (
        reference.geometry_signature, reference.manifest_sha256, state_module._canonical(reference.metadata))
    # An offer for other bytes is ignored by the next load (full parse).
    second, _, _ = fixture.emit()
    store.parse_and_offer(blob, receipt['manifest_sha256'])
    store.load(second['manifest_path'], second['manifest_sha256'])
    assert len(parses) == 4  # the offer itself and the full parse of the other manifest
    with pytest.raises(ValueError, match='duplicate JSON field'):
        store.parse_and_offer(b'{"a":1,"a":2}', hashlib.sha256(b'{"a":1,"a":2}').hexdigest())


def test_traced_client_uses_the_store_parser_and_keeps_the_manifest_digest_check(tmp_path, monkeypatch):
    from test_gaussian_publication import PublicationFixture
    fixture = PublicationFixture(tmp_path)
    receipt, _, metadata = fixture.emit()
    store = fixture.store()
    client = TracedJointClient.__new__(TracedJointClient)
    client._sequence, client.process, client.output_dir = 0, SimpleNamespace(pid=1), tmp_path
    client._room_manifest_parser = store.parse_and_offer
    result = dict(publications=[dict(receipt)], processed_rgb_count=1)
    monkeypatch.setattr(JointNativeWorkerClient, 'ingest_joint', lambda self, *args, **kwargs: result)
    assert client.ingest_joint([], np.zeros((0, 7)), {}, 1.) is result
    assert client._room_last_ba_steps == metadata['inertial_ba_steps']
    assert store._offered_manifest[0] == receipt['manifest_sha256']
    forged = dict(receipt, manifest_sha256='0' * 64)
    result['publications'] = [forged]
    with pytest.raises(ValueError, match='native trace manifest changed after ingest'):
        client.ingest_joint([], np.zeros((0, 7)), {}, 1.)


def test_store_skips_the_metadata_dump_only_for_bytes_registered_under_that_revision(tmp_path, monkeypatch):
    from test_gaussian_publication import PublicationFixture
    fixture = PublicationFixture(tmp_path)
    receipt, _, _ = fixture.emit()
    store = fixture.store()
    dumps = []
    original = state_module._canonical
    monkeypatch.setattr(state_module, '_canonical', lambda value: dumps.append(type(value) is dict and 'keyframes' in value and 'revision' in value) or original(value))
    snapshot = store.load(receipt['manifest_path'], receipt['manifest_sha256'])
    assert dumps.count(True) == 1
    signature = snapshot.geometry_signature
    del snapshot
    dumps.clear()
    reloaded = store.load(receipt['manifest_path'], receipt['manifest_sha256'])
    assert dumps.count(True) == 0 and reloaded.geometry_signature == signature
    other = fixture.store()
    dumps.clear(); other.load(receipt['manifest_path'], receipt['manifest_sha256'])
    assert dumps.count(True) == 1  # an unregistered store dumps as before


def test_handoff_bytes_caches_the_metadata_length_per_snapshot_object(tmp_path, monkeypatch):
    from test_gaussian_publication import PublicationFixture, load
    pin, _, _, _ = load(PublicationFixture(tmp_path))
    first = handoff._bytes(pin)
    frozen = []
    original = handoff._frozen
    monkeypatch.setattr(handoff, '_frozen', lambda value: frozen.append(value is pin.metadata) or original(value))
    assert handoff._bytes(pin) == first and frozen.count(True) == 0
    from dataclasses import replace
    copy_pin = replace(pin)
    assert handoff._bytes(copy_pin) == first and frozen.count(True) == 1  # another object: measured again
    identity = id(copy_pin)
    del copy_pin
    assert identity not in handoff._metadata_bytes
