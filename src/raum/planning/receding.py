"""Receding executor (command_policy receding_v1: the 6-8 s
commands are the long-term plan, the platform should get only a short action each time).

The intent is the planner's admitted timed route (``projection['timed_world']``: planner-frame camera poses with
times and progress speeds, accelerate / cruise / brake to rest). Each command is the intent's next
``executor_prefix_s`` re-timed by the same builder the planner uses for take-over rows: from the predicted start
pose and speed, along the intent's remaining samples, braking to rest at its own end. A command superseded in time
leaves the vehicle cruising along the intent; one that is not (the method stalls) brings it to rest within the
prefix. Pure functions; the host owns the intent and the motion state (policy/goal_actions.py).
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from raum.planning.routes import CandidateNoMotion, timed_route_components

COMMAND_POLICIES = ('plan_horizon_v0', 'receding_v1')
# prefix_check_v1: every continuation prefix is swept on the evidence grid before it is issued.
REFLEX_POLICIES = ('none', 'prefix_check_v1')
REFLEX_CUT_MIN_M = .3      # a conflict closer than this along the prefix: hover instead of a cut prefix
REFLEX_CUT_BACKOFF_M = .1  # a cut prefix comes to rest this far before the first conflicting sample
DEFAULT_PREFIX_S = 2.
JOIN_ROTATION_M_PER_RAD = .15  # one radian of view change weighs like 0.15 m (body scale) when joining the intent


def predict_on(world, tau):
    """Pose (4x4, the samples' frame) and progress speed on timed samples at plan time ``tau``; past the end the
    vehicle rests at the end pose. Returns (pose, speed, stopped)."""
    stamps = [float(sample['t']) for sample in world]
    if len(world) < 2:
        return np.asarray(world[0]['c2w'], float), 0., True
    stopped = tau >= stamps[-1]
    tau = float(np.clip(tau, stamps[0], stamps[-1]))
    index = min(max(int(np.searchsorted(stamps, tau, side='right')) - 1, 0), len(world) - 2)
    a, b = world[index], world[index + 1]
    span = stamps[index + 1] - stamps[index]
    f = float(np.clip((tau - stamps[index]) / span, 0., 1.)) if span > 0 else 1.
    ra, rb = np.asarray(a['c2w'], float)[:3, :3], np.asarray(b['c2w'], float)[:3, :3]
    pose = np.eye(4)
    pose[:3, :3] = Slerp([0., 1.], Rotation.from_matrix([ra, rb]))(f).as_matrix()
    pose[:3, 3] = (1 - f) * np.asarray(a['c2w'], float)[:3, 3] + f * np.asarray(b['c2w'], float)[:3, 3]
    speed = 0. if stopped else (1 - f) * float(a.get('speed', 0.)) + f * float(b.get('speed', 0.))
    return pose, speed, stopped


def join_index(world, pose, after=0):
    """Index of the intent sample nearest to ``pose`` (position plus scaled view rotation), searched from ``after``
    on so the join never moves backwards along the intent (an in-place turn keeps its progress)."""
    pose = np.asarray(pose, float)
    best, index = np.inf, int(after)
    for i in range(int(after), len(world)):
        c2w = np.asarray(world[i]['c2w'], float)
        angle = Rotation.from_matrix(c2w[:3, :3] @ pose[:3, :3].T).magnitude()
        d = float(np.linalg.norm(c2w[:3, 3] - pose[:3, 3])) + JOIN_ROTATION_M_PER_RAD * float(angle)
        if d < best - 1e-12:
            best, index = d, i
    return index, best


def remaining_s(world, index):
    return float(world[-1]['t']) - float(world[index]['t'])


def prefix(current, world, index, motion, *, start, v0, horizon_s, accel, max_speed=None, whole_turn=False,
           max_progress_m=None):
    """The command: the intent after sample ``index`` re-timed from ``start`` (predicted pose; None = the anchor,
    at rest) with speed ``v0`` and horizon ``horizon_s``, headings kept from the intent (no forward-facing
    override). Returns timed_route_components' (matrices, action, projection, full_execution_s), or None when the
    intent has no sample left after ``index`` or no motion left after the start (the vehicle is at the intent's end:
    a flight on apartment_1 at D3 died on the uncaught CandidateNoMotion of such a finished intent)."""
    route = [np.asarray(sample['c2w'], float) for sample in world[int(index) + 1:]]
    if not route:
        return None
    try:
        return timed_route_components(np.asarray(current, float), route, motion, start=start, v0=float(v0),
                                      horizon_s=float(horizon_s), accel=float(accel), forward_facing=False,
                                      max_speed=max_speed, whole_turn=bool(whole_turn), max_progress_m=max_progress_m)
    except CandidateNoMotion:
        return None
