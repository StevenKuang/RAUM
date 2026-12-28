"""Method-side rotation-rate cap (the method rotates at most 30 deg/s).

The platform executes a camera-frame trajectory leg by leg: timed legs are interpolated over their durations
(slowed to the episode's limits when faster), untimed legs move at the embodiment's limits (60 deg/s in the
campaign). Fast in-place turns make the native estimator's RGB bridge (at most 25 deg between tracked frames) select
two frames per batch, and its lag then grows without bound (seen in flights). ``cap_rotation_rate`` gives every leg of
a camera-frame trajectory a duration of at least |d yaw| / cap and |d pitch| / cap. A given longer duration is kept,
and an untimed leg also keeps its translation time at the declared speed. Other actions are returned unchanged, and a
camera-frame move_to that rotates is reported (callers time those themselves).
"""
import math

import numpy as np

from activebench.api import ActionKind, AgentAction

MIN_LEG_S = 1e-3
POLICY = 'rotation_rate_cap_v1'

from raum.policy.rotation_lag import LAG_FLOOR, LAG_POLICIES, LAG_REFERENCE_S, lag_scale  # noqa: F401,E402


def _wrap(angle):
    return (float(angle) + math.pi) % (2. * math.pi) - math.pi


def leg_durations(waypoints, times, *, cap_rad_s, speed_m_s):
    """Per-leg durations (s) after the cap, the original per-leg durations (None for untimed) and the per-leg
    rotation (yaw, pitch) in rad. The trajectory starts at the camera-frame origin with yaw = pitch = 0."""
    prev_p, prev_yaw, prev_pitch, prev_t = np.zeros(3), 0., 0., 0.
    new, old, rot = [], [], []
    for k, w in enumerate(waypoints):
        p = np.asarray(w.position, np.float64)
        d_yaw = abs(_wrap(float(w.yaw) - prev_yaw))
        d_pitch = abs(float(w.pitch) - prev_pitch)
        need = max(d_yaw, d_pitch) / cap_rad_s
        if times is None:
            given = None
            base = float(np.linalg.norm(p - prev_p)) / speed_m_s if speed_m_s > 0 else 0.
        else:
            given = float(times[k]) - prev_t
            base = given
            prev_t = float(times[k])
        new.append(max(base, need, MIN_LEG_S))
        old.append(given)
        rot.append((d_yaw, d_pitch))
        prev_p, prev_yaw, prev_pitch = p, float(w.yaw), float(w.pitch)
    return new, old, rot


def cap_rotation_rate(action, *, cap_rad_s, speed_m_s):
    """(action, receipt). The receipt is None when the action is unchanged and needs no report."""
    if cap_rad_s is None or action is None:
        return action, None
    if not (math.isfinite(cap_rad_s) and cap_rad_s > 0):
        raise ValueError('cap_rad_s must be finite and > 0')
    if action.kind == ActionKind.MOVE_TO and getattr(action, 'frame', None) == 'camera' and action.target is not None:
        if abs(_wrap(action.target.yaw)) > 1e-9 or abs(float(action.target.pitch)) > 1e-9:
            return action, dict(policy=POLICY, changed=False, uncapped_move_to=True,
                                yaw_rad=float(action.target.yaw), pitch_rad=float(action.target.pitch))
        return action, None
    if action.kind != ActionKind.TRAJECTORY or getattr(action, 'frame', None) != 'camera' or not action.waypoints:
        return action, None
    new, old, rot = leg_durations(action.waypoints, action.times, cap_rad_s=cap_rad_s, speed_m_s=speed_m_s)
    timed = action.times is not None
    if timed and all(n <= o + 1e-9 for n, o in zip(new, old)):
        return action, None                                  # already within the cap (routes timed by the planner)
    if not timed and not any(max(r) > 0 for r in rot):
        return action, None                                  # untimed and no rotation: platform constant speed
    times = list(np.cumsum(new))
    capped = AgentAction.trajectory(list(action.waypoints), capture_mode=action.capture_mode, frame='camera',
                                    times=times)
    receipt = dict(policy=POLICY, changed=True, cap_deg_s=math.degrees(cap_rad_s), timed_before=timed,
                   duration_before_s=None if not timed else float(action.times[-1]), duration_after_s=float(times[-1]),
                   max_leg_rate_before_deg_s=None if not timed else float(max(
                       math.degrees(max(r) / o) if o and o > 0 else 0. for r, o in zip(rot, old))),
                   legs=len(new))
    return capped, receipt
