"""CPU-only received-RGB selection; estimator arithmetic is outside this helper."""
import hashlib

import numpy as np

POLICY = 'latest_after_metric_init_v1'


def gyro_angle(imus, start, end):
    """Integrated gyro rotation (rad) over (start, end]; rows are [t, gyro, accel]."""
    rows = imus[(imus[:, 0] >= start) & (imus[:, 0] <= end)]
    if len(rows) < 2:
        return 0.
    return float(np.linalg.norm((rows[1:, 1:4] * np.diff(rows[:, 0])[:, None]).sum(axis=0)))


def imu_stationary(imus, start, end, max_rotation_rad=np.radians(1.), max_accel_dev=.15):
    """No rotation and a constant specific force over [start, end]: the camera did
    not move, so the newest exposure overlaps the last tracked one fully. Every
    executed command starts and stops inside a gap longer than its <= 1.5 s
    prefix, so translation always shows as acceleration."""
    rows = imus[(imus[:, 0] >= start) & (imus[:, 0] <= end)]
    if len(rows) < 2 or gyro_angle(imus, start, end) > max_rotation_rad:
        return False
    accel = rows[:, 4:7]
    return float(np.linalg.norm(accel - np.median(accel, axis=0), axis=1).max()) <= max_accel_dev


class LatestRgbSelection:
    def __init__(self):
        self.trigger = None
        self.skipped = set()
        self.skip_reasons = {}

    def observe_completed(self, metadata, revision):
        if (self.trigger is None and metadata['metric_initialized'] is True
                and metadata['inertial_ba_steps'] > 0 and metadata['finite_state_status'] is True
                and metadata['current_pose_c2w_cv'] is not None):
            self.trigger = dict(revision=revision, source_id=metadata['current_pose_source_id'],
                time_s=metadata['current_pose_time_s'], inertial_ba_steps=metadata['inertial_ba_steps'],
                metric_initialized=True, finite_state_status=True,
                completed_monotonic_s=metadata['completed_monotonic_s'])

    @staticmethod
    def identity(frame):
        return dict(source_id=frame['source_id'], source_index=frame['source_index'],
                    time_s=frame['time'], rgb_sha256=frame['rgb_sha256'])

    def choose(self, frames, imus, tracked, request, *, stationary_hold=False, interval_s=1., max_rotation_rad=None,
               stationary_hop=False, input_hole_hop=False):
        if type(interval_s) not in (float, int) or not 0. < interval_s <= 3.:
            raise ValueError('invalid RGB bridge interval')
        if max_rotation_rad is not None and (type(max_rotation_rad) is not float or not 0. < max_rotation_rad <= np.pi):
            raise ValueError('invalid RGB bridge rotation bound')
        # A bridge step also stays within a view rotation when bounded: catching up
        # over a fast in-place turn otherwise leaves consecutive tracked views
        # overlapping in a narrow strip only, and the new keyframe's scale is
        # aligned on that strip alone.
        def step(a, b):
            return 0 < b - a <= interval_s and (max_rotation_rad is None or gyro_angle(imus, a, b) <= max_rotation_rad)
        required = {'schema', 'batch_id', 'sequence_range', 'host_trigger_revision', 'latest_requested'}
        if (not required <= set(request) or set(request) - required - {'rgb_bridge_enabled'}
                or request['schema'] != 'raum_latest_selection_request_v1'
                or type(request['batch_id']) is not int or request['batch_id'] < 0
                or type(request['latest_requested']) is not bool
                or type(request.get('rgb_bridge_enabled', False)) is not bool
                or not isinstance(request['sequence_range'], list) or len(request['sequence_range']) != 2
                or any(type(x) is not int or x < 0 for x in request['sequence_range'])
                or request['sequence_range'][0] > request['sequence_range'][1]):
            raise ValueError('invalid latest selection request')
        active = request['latest_requested']
        if active and (self.trigger is None or request['host_trigger_revision'] != self.trigger['revision']):
            raise ValueError('latest selection lacks matching completed native ready trigger')
        # throughput_v1 (2026-11-05): the exclusion set is built once per batch, not once per frame.
        excluded = tracked | self.skipped
        eligible = [f for f in frames if f['role'] == 'stream'
                    and f['source_index'] not in excluded
                    and imus[0, 0] <= f['time'] <= imus[-1, 0]]
        if stationary_hold and not active:
            raise ValueError('stationary skipping requires completed latest activation')
        selected = [] if stationary_hold else (eligible[-1:] if active else eligible)
        bridge = request.get('rgb_bridge_enabled', False)
        reason, gap, step_gaps, remaining_gap = 'initialization_fifo', None, [], None
        if bridge and active:
            selected = []
            reason = 'stationary_hold' if stationary_hold else 'no_eligible_rgb'
            if eligible and not stationary_hold:
                latest = eligible[-1]
                previous = [f for f in frames if f['source_index'] in tracked]
                reason = 'no_completed_track'
                if previous:
                    previous = max(previous, key=lambda f: (f['time'], f['source_index']))
                    gap = latest['time'] - previous['time']
                    if gap <= 0:
                        raise ValueError('bridge RGB must follow the last completed track')
                    if step(previous['time'], latest['time']):
                        selected, reason = [latest], 'within_interval'
                    elif stationary_hop and imu_stationary(imus, previous['time'], latest['time']):
                        # A longer gap without camera motion needs no intermediate frame.
                        selected, reason = [latest], 'stationary_hop'
                    if not selected and interval_s < gap <= 2 * interval_s:
                        middle = [f for f in eligible if previous['time'] < f['time'] < latest['time']]
                        if middle:
                            midpoint = (previous['time'] + latest['time']) / 2.
                            chosen = min(middle, key=lambda f: (abs(f['time'] - midpoint), -f['time'], -f['source_index']))
                            if step(previous['time'], chosen['time']) and step(chosen['time'], latest['time']):
                                selected, reason = [chosen, latest], 'midpoint_bridge'
                    cursor = previous['time']
                    if not selected:
                        reason = 'bounded_catchup'
                        for _ in range(2):
                            reachable = [f for f in eligible if 0 < f['time'] - cursor <= interval_s]
                            if not reachable:
                                later = [f for f in eligible if f['time'] > cursor] if input_hole_hop else None
                                if input_hole_hop and not later:
                                    break  # the newest exposure is already selected
                                if not later:
                                    reason = 'unbridgeable_input_gap'
                                    break
                                # Opt-in: no exposure within the interval (an input hole); continue from the
                                # next exposure instead of blocking every later batch on the same gap.
                                chosen = min(later, key=lambda f: (f['time'], f['source_index']))
                                reason = 'input_hole_next_exposure'
                            else:
                                # The next exposure is always reachable, whatever its rotation.
                                reachable = ([f for f in reachable if step(cursor, f['time'])]
                                             or [min(reachable, key=lambda f: (f['time'], f['source_index']))])
                                chosen = max(reachable, key=lambda f: (f['time'], f['source_index']))
                            selected.append(chosen)
                            cursor = chosen['time']
                    cursor = previous['time']
                    for frame in selected:
                        step_gaps.append(frame['time'] - cursor)
                        cursor = frame['time']
                    remaining_gap = latest['time'] - cursor
        newly_skipped = []
        if stationary_hold:
            newly_skipped = eligible
            self.skipped.update(f['source_index'] for f in newly_skipped)
        elif active and selected:
            index = selected[-1]['source_index']
            not_skippable = excluded | {f['source_index'] for f in selected}
            newly_skipped = [f for f in frames if f['role'] == 'stream'
                and f['source_index'] < index and f['source_index'] not in not_skippable]
            self.skipped.update(f['source_index'] for f in newly_skipped)
        skip_reason = 'stationary_after_native_planning' if stationary_hold else 'superseded_before_tracking'
        self.skip_reasons.update({f['source_index']:skip_reason for f in newly_skipped})
        ledger = dict(schema='raum_latest_selection_v1', **{k:v for k,v in request.items() if k != 'schema'},
            trigger=self.trigger, selected=[self.identity(f) for f in selected],
            skipped=[dict(self.identity(f), reason=skip_reason) for f in newly_skipped],
            raw_imu_count=len(imus), raw_imu_interval_s=[float(imus[0,0]), float(imus[-1,0])],
            raw_imu_sha256=hashlib.sha256(imus.tobytes(order='C')).hexdigest())
        if bridge:
            ledger.update(rgb_bridge_interval_s=float(interval_s), selection_reason=reason, completed_source_gap_s=gap,
                          selected_step_gaps_s=step_gaps, remaining_eligible_gap_s=remaining_gap)
            if max_rotation_rad is not None:
                ledger['rgb_bridge_max_rotation_rad'] = max_rotation_rad
            if stationary_hop:
                ledger['rgb_bridge_stationary_hop'] = True
            if input_hole_hop:
                ledger['rgb_bridge_input_hole_hop'] = True
        return selected, ledger

    def complete(self, ledger, frames, tracked):
        received = {f['source_index'] for f in frames if f['role'] == 'stream'}
        pending = received - tracked - self.skipped
        if tracked & self.skipped or received != (tracked | self.skipped | pending):
            raise RuntimeError('latest RGB partition invariant failed')
        ledger.update(outcome='completed', inflight=[],
            completed_tracked=[self.identity(f) for f in frames if f['source_index'] in tracked],
            deliberately_skipped=[self.identity(f) for f in frames if f['source_index'] in self.skipped],
            pending=[self.identity(f) for f in frames if f['source_index'] in pending],
            received_rgb_count=len(received), completed_track_count=len(tracked),
            skipped_rgb_count=len(self.skipped), pending_rgb_count=len(pending))
        return ledger
