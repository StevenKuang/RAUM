"""stop_memory ahead_v1: a platform look-ahead stop of the method's own motion command, remembered briefly.

The platform's lookahead_stop only ends the command; the method kept its goal and re-admitted the same route from
the rest pose (a flight on apartment_1 at D0: 6 stops in 7.9 s). On command_completed with reason lookahead_stop the
method records the cells of its own issued path just ahead of its estimated rest pose; for TTL_S an admitted route
must not cross them.

Operational route memory, never occupancy evidence: it is kept outside LocalObstacleLedger (a newer frame's rays
would carve it within a frame) and travels to the admitting planner with each decision, as recent_refusal_v1's
records do (planning/goal_refusals.py). Inputs are method-visible only: the issued row's timed samples (planner
frame), the method's own estimated poses (published current-pose composites), the feedback time and reason, and the
declared constants below.
"""
import json
import math

import numpy as np

from raum.planning.navigation import segment_supercover

STOP_MEMORY_POLICIES = ('none', 'ahead_v1')

# Declared stopping distance D = v_max T0 + v_max^2 / (2 a): the published lookahead_stop_v1 contingency rule stops
# the vehicle when its committed trajectory makes contact within d = v T0 + v^2 / (2 a) at the current speed v
# (activebench/episode.py; T0 collision_reaction_s 0.3 s, a collision_brake_decel_m_s2 2.5 m/s^2), and the campaign
# embodiment caps v at 0.5 m/s. At the cap d = 0.15 + 0.05 = 0.2 m: the contact lies within D ahead along the path.
# Declared like the body radius, not tuned per scene.
EMBODIMENT_MAX_SPEED_M_S = .5
CONTINGENCY_REACTION_S = .3
CONTINGENCY_BRAKE_DECEL_M_S2 = 2.5
STOP_DISTANCE_M = (EMBODIMENT_MAX_SPEED_M_S * CONTINGENCY_REACTION_S
                   + EMBODIMENT_MAX_SPEED_M_S ** 2 / (2 * CONTINGENCY_BRAKE_DECEL_M_S2))   # 0.2 m
TTL_S = 15.            # as recent_refusal_v1 (planning/goal_refusals.TTL_S)
MAX_RECORDS = 64
SCHEMA = 'stop_memory_ahead_v1'


def _pose(value):
    try:
        pose = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)):
        return None
    return pose


def _time(value):
    return (isinstance(value, (int, float, np.floating)) and not isinstance(value, bool) and math.isfinite(value)
            and value >= 0)


def _gauge(value):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        return None
    episode, instance, generation = value
    if not isinstance(episode, str) or not isinstance(instance, str) or type(generation) is not int or generation < 0:
        return None
    return [episode, instance, generation]


def path_ahead(polyline, position, distance):
    """The path ahead of a position: its projection onto the polyline (the nearest point; the first segment on ties),
    then forward along the polyline by `distance` (less where the polyline ends). Returns (points starting at the
    position itself, the position's distance from the path, the length covered ahead)."""
    poly = np.asarray(polyline, dtype=float)
    p = np.asarray(position, dtype=float)
    if poly.ndim != 2 or poly.shape[1] != 3 or len(poly) < 2 or p.shape != (3,):
        raise ValueError('stop_memory_path_requires_two_points')
    best = (np.inf, 0, 0.)
    for i, (a, b) in enumerate(zip(poly[:-1], poly[1:])):
        d = b - a
        squared = float(d @ d)
        u = 0. if squared < 1e-12 else float(np.clip((p - a) @ d / squared, 0., 1.))
        off = float(np.linalg.norm(p - (a + u * d)))
        if off < best[0]:
            best = (off, i, u)
    off, i, u = best
    out, remaining = [p], float(distance)
    q = poly[i] + u * (poly[i + 1] - poly[i])
    for a, b in [(q, poly[i + 1])] + [(poly[j], poly[j + 1]) for j in range(i + 1, len(poly) - 1)]:
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            continue
        if length >= remaining:
            out.append(a + (b - a) * remaining / length)
            remaining = 0.
            break
        out.append(b)
        remaining -= length
    return np.asarray(out), off, float(distance) - remaining


def cell_of(position, origin, size, dim):
    """The grid cell id of a point (C order), or None outside the grid."""
    key = np.floor((np.asarray(position, dtype=float) - np.asarray(origin, dtype=float)) / np.asarray(size, dtype=float))
    key = key.astype(np.int64)
    dim = np.asarray(dim, dtype=np.int64)
    if np.any(key < 0) or np.any(key >= dim):
        return None
    return int(np.ravel_multi_index(tuple(key), tuple(int(v) for v in dim)))


def stop_cells(window, rest_position, origin, size, dim):
    """The window's segment supercover minus the rest cell (the vehicle's own cell; it may leave it). Returns (sorted
    unique int64 cells, rest cell id or None)."""
    origin, size = np.asarray(origin, dtype=float), np.broadcast_to(np.asarray(size, dtype=float), (3,))
    dim = np.asarray(dim, dtype=np.int64)
    rest = cell_of(rest_position, origin, size, dim)
    window = np.asarray(window, dtype=float)
    if len(window) > 1:
        cells = segment_supercover(window, origin, size, dim)
    else:
        cells = np.empty(0, np.int64) if rest is None else np.array([rest], np.int64)
    return cells[cells != rest] if rest is not None else cells, rest


def estimate_rest(polyline, times, samples, command_start_s, pose_position, pose_time_s, time_s):
    """The estimated rest position at the feedback time time_s: the newest estimated position (time pose_time_s),
    projected onto the issued path and carried along it by the commanded travel between pose_time_s and time_s (the
    plan clock of the issued samples, as the take-over prediction uses it; braking only shortens the real travel).

    The newest estimate is typically 0.25-0.6 s old at the feedback, and the first estimate at or after the feedback
    time was published only after the next decision had gone out for 15 of 20 stops (measured over four
    flights), so waiting for it would miss the repeat it is meant to stop. Returns
    (position on the path, advance_m, distance of the estimate from the path)."""
    times = np.asarray(times, dtype=float)
    travel = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(np.asarray(samples, dtype=float), axis=0), axis=1))))
    advance = max(0., float(np.interp(time_s - command_start_s, times, travel)
                            - np.interp(pose_time_s - command_start_s, times, travel)))
    points, off, covered = path_ahead(polyline, pose_position, advance)
    return points[-1], covered, off


def make_stop_record(*, request_id, command_id, time_s, gauge, gravity_transform, timed_world, command_start_s,
                     start_pose, start_pose_time_s, pose, pose_time_s, distance_m=STOP_DISTANCE_M):
    """One stop record (canonical JSON bytes) and its receipt fields, or (None, receipt with reason).

    The commanded path is flown as the platform flies it: the first leg from the estimated start pose (the estimate
    at the command start) to the issued timed samples after its plan time (never the unflown t = 0 sample). The estimated rest position (estimate_rest) is projected on
    it; the record keeps the path from there forward distance_m. Poses are planner frame (gravity_transform @
    estimated T_world_camera) of one estimator gauge; times are episode seconds (command_start_s: command_started)."""
    gauge, gravity = _gauge(gauge), _pose(gravity_transform)
    start, estimate = _pose(start_pose), _pose(pose)
    receipt = dict(request_id=request_id, command_id=command_id, time_s=time_s, distance_m=float(distance_m),
                   ttl_s=TTL_S, command_start_s=command_start_s, start_pose_time_s=start_pose_time_s,
                   estimated_pose_time_s=pose_time_s)
    try:
        samples = np.asarray([sample['c2w'] for sample in timed_world], dtype=float)[:, :3, 3]
        times = np.asarray([sample['t'] for sample in timed_world], dtype=float)
    except (TypeError, ValueError, KeyError, IndexError):
        samples = times = None
    if (not isinstance(request_id, str) or not request_id or gauge is None or gravity is None or start is None
            or estimate is None or samples is None or not len(samples) or not np.isfinite(samples).all()
            or not np.isfinite(times).all() or np.any(np.diff(times) < 0) or not _time(time_s)
            or not _time(command_start_s) or not _time(start_pose_time_s) or not _time(pose_time_s)):
        return None, dict(receipt, reason='invalid_stop_record_inputs')
    # The first leg as the platform flies it: from the estimated start to the issued samples after the start
    # estimate's plan time (the t = 0 sample is the predicted take-over pose, never flown; the platform rebuilds the
    # first leg from the vehicle's pose). At least the last sample stays, so the path has a direction.
    after = times > max(start_pose_time_s - command_start_s, 0.) + 1e-9
    after[-1] = True
    polyline = np.vstack((start[:3, 3][None], samples[after]))
    rest, advance, off = estimate_rest(polyline, times, samples, command_start_s, estimate[:3, 3], pose_time_s, time_s)
    window, _, covered = path_ahead(polyline, rest, distance_m)
    rest_pose = estimate.copy()
    rest_pose[:3, 3] = rest
    receipt.update(estimated_pose=estimate.tolist(), clock_advance_m=advance, estimate_off_path_m=off,
                   rest_pose=rest_pose.tolist(), covered_m=covered, window=window.tolist())
    blob = json.dumps(dict(schema=SCHEMA, request_id=request_id, command_id=command_id, time_s=time_s,
                           distance_m=float(distance_m), gauge=gauge, gravity_transform=gravity.tolist(),
                           rest_position=rest.tolist(), window=window.tolist()),
                      sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return blob, receipt


def _rows(records):
    """(blob, row) of the newest MAX_RECORDS valid records; invalid identity is never route evidence."""
    out = []
    for blob in tuple(records)[-MAX_RECORDS:]:
        try:
            row = json.loads(blob)
            if row.get('schema') == SCHEMA and _time(row['time_s']) and isinstance(row.get('request_id'), str):
                out.append((blob, row))
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
    return out


def split_records(records, now_s):
    """The owner's pruning: (kept blobs, expired rows); a record expires once now_s - time_s >= TTL_S."""
    kept, expired = [], []
    for blob, row in _rows(records):
        if now_s - row['time_s'] >= TTL_S:
            expired.append(row)
        else:
            kept.append(blob)
    return kept, expired


def active_stop_cells(records, gauge, gravity_transform, now_s, origin, size, dim):
    """The cells of every active record (0 <= now_s - time_s < TTL_S) of this gauge on the checking grid (the
    record's window and rest position carried into the checking planner frame), and a receipt."""
    gauge, gravity = _gauge(gauge), _pose(gravity_transform)
    kept = [row for _, row in _rows(records) if _time(now_s) and 0 <= now_s - row['time_s'] < TTL_S]
    cells, used, skipped = [], [], dict(other_gauge=0, invalid=0)
    for row in kept:
        recorded = _pose(row.get('gravity_transform'))
        if gauge is None or gravity is None or recorded is None or _gauge(row.get('gauge')) != gauge:
            skipped['other_gauge'] += 1   # another estimator gauge (or no basis): the record says nothing here
            continue
        transform = gravity @ np.linalg.inv(recorded)
        try:
            window = np.asarray(row['window'], dtype=float) @ transform[:3, :3].T + transform[:3, 3]
            rest = transform[:3, :3] @ np.asarray(row['rest_position'], dtype=float) + transform[:3, 3]
            if window.ndim != 2 or window.shape[1] != 3 or rest.shape != (3,):
                raise ValueError('stop_memory_record_shape')
            found, _ = stop_cells(window, rest, origin, size, dim)
        except (KeyError, TypeError, ValueError):
            skipped['invalid'] += 1   # malformed, or the window leaves the checking grid
            continue
        cells.append(found)
        used.append(row['request_id'])
    merged = np.unique(np.concatenate(cells)).astype(np.int64) if cells else np.empty(0, np.int64)
    return merged, dict(policy='ahead_v1', active_records=len(used), active_request_ids=used,
                        skipped_other_gauge=skipped['other_gauge'], skipped_invalid=skipped['invalid'],
                        stop_cell_count=int(len(merged)), now_s=now_s)
