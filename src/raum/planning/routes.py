"""Exact owned route validation/projection reuse within one CPU host call."""
import numpy as np

from raum.ports.api import AgentAction
from raum.ports.camera import CameraPose
from raum.ports.convention import WORLD_YUP_TO_ZUP, c2w_cv_to_pose, pose_to_c2w_cv
from raum.ports.motion import interpolate_pose
from raum.planning.base_planner import CandidateNoMotion, _se3, _wrap


def _project_validated(pose):
    """Original project_action_pose operations on a privately validated matrix."""
    yup = WORLD_YUP_TO_ZUP.T @ pose
    projected = c2w_cv_to_pose(yup)
    error = pose_to_c2w_cv(projected)[:3, :3].T @ yup[:3, :3]
    residual = float(np.arccos(np.clip((np.trace(error) - 1) / 2, -1, 1)))
    return projected, residual


def exact_route_components(current, route, motion, max_seconds):
    """Return owned full route, unchanged issued prefix/diagnostics/full cost.

    Inputs are projected only after whole-tail validation. Cached full targets
    are never replaced by the prefix interpolation, and duration sums include
    every untruncated segment in the original order. No cross-call cache exists.
    """
    current = _se3(current)
    if not np.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("controller prefix duration must be finite and positive")
    validated = [_se3(matrix) for matrix in route]
    if not validated:
        raise ValueError("controller projection received an empty unvalidated route")
    matrices = np.stack(validated)
    previous, current_roll = _project_validated(current)
    current_projected = previous
    projections = [_project_validated(matrix) for matrix in matrices]
    elapsed, residuals, targets = 0., [], []
    for projected, residual in projections:
        if (np.linalg.norm(projected.position - previous.position) <= 1e-6
                and abs(_wrap(projected.yaw - previous.yaw)) <= 1e-6
                and abs(projected.pitch - previous.pitch) <= 1e-6):
            continue
        duration = motion.travel_time(previous, projected)
        remaining = max_seconds - elapsed
        if remaining <= 1e-9:
            break
        if duration > remaining:
            projected = interpolate_pose(previous, projected, remaining / duration)
            duration = remaining
        aligned_position = WORLD_YUP_TO_ZUP[:3, :3] @ projected.position
        local = current[:3, :3].T @ (aligned_position - current[:3, 3])
        targets.append(CameraPose.from_xyz_yaw_pitch(local,
                       yaw=_wrap(projected.yaw - current_projected.yaw),
                       pitch=projected.pitch - current_projected.pitch))
        residuals.append(residual)
        elapsed += duration
        previous = projected
    if not targets:
        raise CandidateNoMotion("projected_no_controller_motion",
                                "selected native route contains no nonzero controller motion")
    action = AgentAction.trajectory(targets, capture_mode="last", frame="camera")
    projection = {
        "issued_execution_estimate_s": elapsed,
        "max_execution_s": max_seconds,
        "current_roll_projection_residual_rad": current_roll,
        "waypoint_roll_projection_residual_rad": residuals,
        "timing_model": "declared simultaneous translation/yaw/pitch; NavMesh detours unobserved",
    }
    previous = current_projected
    full_execution = 0.
    for target, _ in projections:
        full_execution += motion.travel_time(previous, target)
        previous = target
    duration = float(full_execution)
    if not np.isfinite(duration) or duration < 0:
        raise ValueError('invalid native route duration')
    return matrices, action, projection, duration


def route_duration(current, route, motion):
    """Full declared execution time of a route from ``current`` (exact_route_components' cost)."""
    previous, _ = _project_validated(_se3(current))
    total = 0.
    for matrix in route:
        projected, _ = _project_validated(_se3(matrix))
        total += motion.travel_time(previous, projected)
        previous = projected
    return float(total)


# travel_sweep_v1: one yaw period per 3 m of path (6 s at 0.5 m/s); at +-20 deg the sweep turns
# at most 21 deg/s, inside the 25 deg per 1 s RGB-bridge step (configs/working_native.yaml).
TRAVEL_SWEEP_WAVELENGTH_M = 3.


def _yaw_about_gravity(angles):
    """Rotations about the planner frame's +z (gravity-aligned, z up)."""
    c, s = np.cos(angles), np.sin(angles)
    rz = np.zeros((len(angles), 3, 3))
    rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = c, -s, s, c, 1.
    return rz


def travel_sweep(route, amplitude_rad, wavelength_m=TRAVEL_SWEEP_WAVELENGTH_M):
    """travel_sweep_v1: the route's views swing +-amplitude about gravity while translating.

    The yaw offset amplitude * sin(2 pi s / wavelength) follows the arc length s: zero at the
    start (the command starts from the current view), tapered to zero over the last half
    wavelength (the full route still ends at its target view). Positions and the views'
    elevation are unchanged.
    """
    matrices = np.stack([_se3(matrix) for matrix in route])
    arc = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(matrices[:, :3, 3], axis=0), axis=1))])
    taper = np.clip((arc[-1] - arc) / (wavelength_m / 2.), 0., 1.)
    offset = amplitude_rad * np.sin(2. * np.pi * arc / wavelength_m) * taper
    swept = matrices.copy()
    swept[:, :3, :3] = _yaw_about_gravity(offset) @ matrices[:, :3, :3]
    return list(swept)


def stop_pan_components(current, route, motion, max_seconds, amplitude_rad):
    """stop_pan_v1: exact_route_components within ``max_seconds`` less an in-place yaw pan
    (+amplitude, -amplitude, back) that ends the issued prefix where the command stops.

    Every command stops (the stationary runtime plans from post-stop anchors), so each stop
    looks around. The returned full duration is the route's alone: goal ranking is unchanged.
    Without at least 0.5 s left for the route, the plain route is issued.
    """
    pan_s = 4. * amplitude_rad / motion.yaw_rate
    if max_seconds - pan_s < .5:
        return exact_route_components(current, route, motion, max_seconds)
    matrices, action, projection, duration = exact_route_components(current, route, motion, max_seconds - pan_s)
    last = action.waypoints[-1]
    pan = [CameraPose.from_xyz_yaw_pitch(last.position, yaw=_wrap(last.yaw + delta), pitch=last.pitch)
           for delta in (amplitude_rad, -amplitude_rad, 0.)]
    action = AgentAction.trajectory(list(action.waypoints) + pan, capture_mode=action.capture_mode, frame=action.frame)
    projection = dict(projection, max_execution_s=max_seconds,
                      issued_execution_estimate_s=projection['issued_execution_estimate_s'] + pan_s,
                      view_sweep=dict(policy='stop_pan_v1', amplitude_rad=float(amplitude_rad), pan_s=float(pan_s),
                                      route_prefix_s=float(max_seconds - pan_s)))
    return matrices, action, projection, duration


def _trapezoid(total, v0, vmax, accel):
    """Phases (t1, t2, t3, peak, brake) from progress speed v0 to rest after ``total``."""
    v0 = min(max(v0, 0.), vmax)
    if total <= 0.:
        return 0., 0., 0., 0., accel, v0
    if v0 * v0 / (2 * accel) >= total:
        brake = v0 * v0 / (2 * total)
        return 0., 0., v0 / brake, v0, brake, v0
    peak = min(vmax, np.sqrt(accel * total + v0 * v0 / 2))
    cruise = total - (peak * peak - v0 * v0) / (2 * accel) - peak * peak / (2 * accel)
    return (peak - v0) / accel, max(cruise, 0.) / peak, peak / accel, peak, accel, v0


def _progress_at(phases, accel, t):
    t1, t2, t3, peak, brake, v0 = phases
    t = min(max(t, 0.), t1 + t2 + t3)
    if t <= t1:
        return v0 * t + .5 * accel * t * t, v0 + accel * t
    s = v0 * t1 + .5 * accel * t1 * t1
    if t <= t1 + t2:
        return s + peak * (t - t1), peak
    u = t - t1 - t2
    return s + peak * t2 + peak * u - .5 * brake * u * u, max(peak - brake * u, 0.)


ARC_TURN_RADIUS_M = .4        # arc_v1: at the 30 deg/s yaw cap the arc is flown at 0.21 m/s; a 90 deg turn is 0.63 m


def _forward_xz(yaw, view):
    """Horizontal travel direction of a CameraPose yaw under the heading convention of ``_face_forward``."""
    return np.array([-np.sin(yaw), 0., -np.cos(yaw)]) if view else np.array([np.sin(yaw), 0., np.cos(yaw)])


def _arc_turn_poses(start, yaw0, heading, radius_m, view, steps_per_rad=8.):
    """Level arc from ``start`` tangent to ``yaw0`` to the heading ``heading`` (shorter way), integrated so the
    yaw convention is the one used for the headings; the last pose has the path heading."""
    error = _wrap(heading - yaw0)
    n = max(2, int(np.ceil(abs(error) * steps_per_rad)))
    dpsi = error / n
    ds = abs(dpsi) * radius_m
    poses, p, yaw = [], np.asarray(start, float).copy(), float(yaw0)
    for _ in range(n):
        p = p + _forward_xz(yaw + .5 * dpsi, view) * ds       # midpoint tangent: an exact circular arc in the limit
        yaw = _wrap(yaw + dpsi)
        poses.append(CameraPose.from_xyz_yaw_pitch(p.copy(), yaw=yaw, pitch=0.))
    return poses


def _face_forward(poses, motion, lookahead_m=.6, max_lag_rad=np.radians(45.), view=False, turn_first=False,
                  arc_radius_m=None, lead_pitch_range_rad=None):
    """Level camera facing along the path, then an in-place turn to the final view.

    A CameraPose's yaw is that of its +Z axis, while the camera images along -Z
    (OpenGL; see ports/convention.py). ``view=False`` (historical) aligns +Z with
    the path, so the camera looked backward while flying; ``view=True`` aligns
    the imaging direction with the path. ``turn_first`` turns in place to the path
    heading before translating when the start heading error exceeds ``max_lag_rad``
    (otherwise that turn is spread over the first leg's few centimetres).

    The heading aims at the path point ``lookahead_m`` ahead, so grid staircases do
    not make it oscillate, and turns while translating at the yaw-rate limit. Only
    a heading error beyond ``max_lag_rad`` is turned before moving on, so the camera
    never translates more than that away from where it looks (its depth is the
    only obstacle sensing).
    """
    positions = np.array([pose.position for pose in poses])
    arc = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))])
    result, yaw = list(poses), poses[0].yaw
    lead = []
    if turn_first and len(poses) > 1:
        ahead = positions[min(int(np.searchsorted(arc, lookahead_m)), len(poses) - 1)] - positions[0]
        if np.hypot(ahead[0], ahead[2]) >= 1e-3:
            heading = float(np.arctan2(-ahead[0], -ahead[2]) if view else np.arctan2(ahead[0], ahead[2]))
            # lead_pitch_range_rad (look_first_v1): the in-place look also pitches toward the path point ahead
            # (its elevation, clipped to the declared range), so the turn-end view covers a route that starts by
            # climbing or descending (L1h-01: 49 % of the view-coverage refusals had more than 25 deg of
            # elevation over the first 0.7 m against a +-30 deg vertical field of view); a pitch change alone
            # also makes the look (no arc: arcs stay level and yaw-only)
            pitch = 0.
            if lead_pitch_range_rad is not None:
                pitch = float(np.clip(np.arctan2(ahead[1], np.hypot(ahead[0], ahead[2])),
                                      lead_pitch_range_rad[0], lead_pitch_range_rad[1]))
            needs_yaw = abs(_wrap(heading - yaw)) > max_lag_rad
            needs_pitch = lead_pitch_range_rad is not None and abs(pitch - poses[0].pitch) > 1e-3
            if needs_yaw and arc_radius_m is not None:
                # arc_v1: turn while flying a level arc; the route continues from the arc's end
                lead = _arc_turn_poses(positions[0], yaw, heading, float(arc_radius_m), view)
                yaw = lead[-1].yaw
                positions[0] = lead[-1].position
            elif needs_yaw or needs_pitch:
                yaw = heading
                lead = [CameraPose.from_xyz_yaw_pitch(poses[0].position, yaw=yaw, pitch=pitch)]
    for i in range(1, len(poses)):
        ahead = positions[min(int(np.searchsorted(arc, arc[i] + lookahead_m)), len(poses) - 1)] - positions[i - 1]
        if np.hypot(ahead[0], ahead[2]) < 1e-3:
            continue
        heading = np.arctan2(-ahead[0], -ahead[2]) if view else np.arctan2(ahead[0], ahead[2])
        error = _wrap(float(heading) - yaw)
        free_turn = (arc[i] - arc[i - 1]) * motion.yaw_rate / motion.speed
        yaw = _wrap(yaw + np.clip(error, -max(free_turn, abs(error) - max_lag_rad),
                                  max(free_turn, abs(error) - max_lag_rad)))
        result[i] = CameraPose.from_xyz_yaw_pitch(poses[i].position, yaw=yaw, pitch=0.)
    final = poses[-1]
    if abs(_wrap(final.yaw - result[-1].yaw)) > 1e-3 or abs(final.pitch - result[-1].pitch) > 1e-3:
        result.append(final)  # turn in place to the goal view after arriving
    return result[:1] + lead + result[1:]


# A new command starts from wherever the platform actually is; the predicted
# take-over pose is off by ~4-5 cm / 4 deg when that matters (noage03). The first
# waypoint therefore gets the time these offsets need at the embodiment limits.
TAKEOVER_POSITION_M, TAKEOVER_YAW_RAD = .06, np.radians(6.)


def timed_route_components(current, route, motion, *, start=None, v0=0., horizon_s=1.8, accel=.5,
                           dt=.1, margin=.95, forward_facing=False, max_speed=None, whole_turn=False,
                           arc_turn_radius_m=None, max_progress_m=None, start_turn_lag_rad=None,
                           start_turn_pitch_range_rad=None):
    """Smooth timed trajectory along ``route`` for the platform's ``times`` field.

    Starts at ``start`` (predicted pose at take-over; default the anchor pose)
    with progress speed ``v0``, accelerates at ``accel`` up to ``margin`` of the
    episode limits and brakes to rest at the route end or at ``horizon_s``.
    Each leg's progress is max(translation, scaled yaw, scaled pitch) so
    translation, yaw and pitch rates stay within the limits. Waypoints are in
    the anchor camera frame; ``projection['timed_world']`` keeps the same
    samples in the planner frame for predicting the next take-over state.

    ``whole_turn`` (turn_policy whole_turn_v1): yaw/pitch progress is scaled so the
    cruise progress speed turns at ``margin`` of the yaw/pitch limits (historically
    a cruise cap below the speed limit also slowed turns), and an in-place turn at
    the route start fits inside this command; ``projection['turn_end_s']`` marks
    its end so the caller can let it finish instead of re-planning mid-turn.
    """
    current = _se3(current)
    matrices = np.stack([_se3(matrix) for matrix in route])
    current_projected, current_roll = _project_validated(current)
    route_projected = [_project_validated(matrix)[0] for matrix in matrices]
    if start is None:
        poses = [current_projected] + route_projected
    else:
        first, _ = _project_validated(_se3(start))
        # Join the route after its point nearest to the predicted start.
        nearest = int(np.argmin([np.linalg.norm(p.position - first.position) for p in route_projected]))
        poses = [first] + route_projected[nearest + 1:]
    # arc_v1: the start turn as an arc for every take-over row (``start`` given; L1a-02: all 183 take-over rows
    # refused as turn_first_while_moving had v0 = 0, the take-over point being the end of the running route); a
    # row from rest without a predicted start keeps the in-place turn-first (its arc would face the crescent)
    arc_radius = arc_turn_radius_m if (arc_turn_radius_m is not None and start is not None) else None
    n_before = len(poses)
    if forward_facing:  # True: historical (+Z along the path); 'view_v1': looking along it
        # start_turn_lag_rad (uncertified_start look_first_v1): the start heading error beyond which the route
        # begins with an in-place turn; None keeps the 45 deg lag limit, 0 turns to the path heading first
        poses = _face_forward(poses, motion, view=forward_facing == 'view_v1', turn_first=whole_turn,
                              arc_radius_m=arc_radius,
                              lead_pitch_range_rad=start_turn_pitch_range_rad,
                              **({} if start_turn_lag_rad is None else dict(max_lag_rad=float(start_turn_lag_rad))))
    arc_m = arc_deg = 0.
    if arc_radius is not None and len(poses) > n_before:
        lead = poses[1:1 + (len(poses) - n_before)]
        pts = np.array([poses[0].position] + [p.position for p in lead])
        arc_m = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        arc_deg = float(np.degrees(abs(_wrap(lead[-1].yaw - poses[0].yaw))))
    legs = list(zip(poses[:-1], poses[1:]))
    if not legs:
        raise CandidateNoMotion("projected_no_controller_motion", "timed route has no motion after the start")
    vmax = margin * motion.speed if max_speed is None else min(margin * motion.speed, float(max_speed))
    yaw_scale, pitch_scale = ((vmax / (margin * motion.yaw_rate), vmax / (margin * motion.pitch_rate)) if whole_turn
                              else (motion.speed / motion.yaw_rate, motion.speed / motion.pitch_rate))
    cost = np.array([max(np.linalg.norm(b.position - a.position), abs(_wrap(b.yaw - a.yaw)) * yaw_scale,
                         abs(b.pitch - a.pitch) * pitch_scale) for a, b in legs])
    cum = np.concatenate([[0.], np.cumsum(cost)])
    total = float(cum[-1])
    duration = lambda value: sum(_trapezoid(value, v0, vmax, accel)[:3])
    turn_cost = 0.
    if whole_turn:
        for (a, b), value in zip(legs, cost):
            if np.linalg.norm(b.position - a.position) > 1e-6:
                break
            turn_cost += value
        if turn_cost > 0.:
            horizon_s = max(horizon_s, duration(turn_cost) + 1.)
    if max_progress_m is not None:   # the certified cut: end at rest at this progress (arc rows)
        total = min(total, max(float(max_progress_m), 1e-6))
    if duration(total) > horizon_s:  # brake to rest at the horizon instead of the route end
        low, high = 0., total
        for _ in range(40):
            middle = .5 * (low + high)
            low, high = (middle, high) if duration(middle) < horizon_s else (low, middle)
        total = low
    phases = _trapezoid(total, v0, vmax, accel)
    end = sum(phases[:3])
    if total <= 1e-6 or end <= 0.:
        raise CandidateNoMotion("projected_no_controller_motion", "timed route has no motion within the horizon")
    stamps = list(np.arange(dt, end, dt)) + [end]
    join = max(dt, TAKEOVER_POSITION_M / (margin * motion.speed), TAKEOVER_YAW_RAD / (margin * motion.yaw_rate))
    targets, times, world = [], [], []
    for stamp in stamps:
        progress, speed = _progress_at(phases, accel, stamp)
        leg = int(np.clip(np.searchsorted(cum, progress, side="right") - 1, 0, len(legs) - 1))
        span = cum[leg + 1] - cum[leg]
        pose = interpolate_pose(*legs[leg], (progress - cum[leg]) / span if span > 0 else 1.)
        aligned = WORLD_YUP_TO_ZUP[:3, :3] @ pose.position
        local = current[:3, :3].T @ (aligned - current[:3, 3])
        targets.append(CameraPose.from_xyz_yaw_pitch(local, yaw=_wrap(pose.yaw - current_projected.yaw),
                                                     pitch=pose.pitch - current_projected.pitch))
        times.append(float(stamp + join - dt))
        world.append(dict(t=float(stamp + join - dt), c2w=(WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(pose)).tolist(), speed=float(speed)))
    start_world = WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(poses[0])
    action = AgentAction.trajectory(targets, capture_mode="last", frame="camera", times=times)
    full_execution = 0.
    previous = current_projected
    for target in route_projected:
        full_execution += motion.travel_time(previous, target)
        previous = target
    turn_end_s = None
    if turn_cost > 0.:
        turn_end_s = next((float(s + join - dt) for s in stamps if _progress_at(phases, accel, s)[0] >= turn_cost - 1e-9),
                          float(end + join - dt))
    projection = {"issued_execution_estimate_s": end + join - dt, "max_execution_s": horizon_s,
                  "turn_end_s": turn_end_s,
                  "arc_turn_m": arc_m, "arc_turn_deg": arc_deg, "max_progress_m": max_progress_m,
                  "start_turn_lag_rad": start_turn_lag_rad,
                  "start_turn_pitch_range_rad": (None if start_turn_pitch_range_rad is None
                                                 else [float(x) for x in start_turn_pitch_range_rad]),
                  "takeover_join_s": float(join),
                  "current_roll_projection_residual_rad": current_roll,
                  "timing_model": "timed accelerate/cruise/brake within episode limits",
                  "v0": float(v0), "accel": float(accel), "predicted_start": start is not None,
                  "timed_world": [dict(t=0., c2w=start_world.tolist(), speed=float(phases[5]))] + world}
    return matrices, action, projection, float(full_execution)
