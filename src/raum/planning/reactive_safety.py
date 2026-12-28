"""Reactive safety (reactive_v1): the method's own collision check of the running route.

Deployment has no referee to refuse a colliding command, so the method must stop before it hits what it sees, moving
people included. At every action request while a route runs, the newest estimated depth (neutral rays: no
static-weight filtering) is back-projected into the running plan's gravity frame and the plan's timed trajectory over
the next HORIZON_S is tested against it: MIN_POINTS depth points within RADIUS of the swept centre line brake the
vehicle. Stale depth (older than MAX_DEPTH_AGE_S) brakes as well: no judgement is no permission.

Pure geometry; the host owns depth selection, gauge checks and the brake (policy/goal_actions.py)."""
import numpy as np

EXECUTION_MONITORS = ('none', 'latest_depth_v1', 'latest_depth_v2', 'latest_depth_v3')
# latest_depth_v3 (braking an in-place start turn because the frame before the turn cannot show the route made
# a brake / re-plan / turn loop, 12 cycles in 12 s): the unseen brake applies only when the plan translates within
# DEPART_DEFER_S (an in-place turn finishes first, the next check judges), and the in-view share counts only
# samples beyond MIN_VIEW_M of the depth camera (the samples still at the vehicle are no view of the route).
DEPART_DEFER_S, MIN_VIEW_M, DEPART_EPS_M = .6, .3, .05
# latest_depth_v2 (look before you go): while the horizon translates at least MOVING_MIN_M, less than MIN_SEEN_SHARE
# of it inside the newest depth frame brakes too (the frame still shows the direction before a turn).
MOVING_MIN_M, MIN_SEEN_SHARE = .35, .5
HORIZON_S = 1.5             # 0.75 m at the campaign's 0.5 m/s
EXTRA_MARGIN_M = .1         # beyond the declared body radius + contact margin (rather conservative)
MIN_POINTS = 10             # a few noisy depth pixels never brake the vehicle
MAX_DEPTH_AGE_S = 2.        # capture to publication p90 is 0.74-1.2 s (depth_age_breakdown.py)
SAMPLE_STEP_M = .05
DEPTH_RANGE_M = (.05, 5.)   # the local obstacle layer's range
MAX_POINTS = 40000
APPROACH_M = .02


def depth_points(depth, intrinsics_px, pose_c2w_cv, gravity, depth_valid=None, depth_range=DEPTH_RANGE_M,
                 max_points=MAX_POINTS):
    """World points (the plan's gravity frame) of every valid in-range depth pixel, strided to at most max_points."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError('depth must be HxW camera-z metres')
    intrinsic = np.asarray(intrinsics_px, dtype=np.float64)
    if intrinsic.shape == (3, 3):
        intrinsic = intrinsic[[0, 1, 0, 1], [0, 1, 2, 2]]
    if intrinsic.shape != (4,) or not np.isfinite(intrinsic).all() or np.any(intrinsic[:2] <= 0):
        raise ValueError('invalid depth intrinsics')
    stride = max(1, int(np.ceil(np.sqrt(depth.size / max_points))))
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > depth_range[0]) & (z < depth_range[1])
    if depth_valid is not None:
        valid &= np.asarray(depth_valid, dtype=bool)[::stride, ::stride]
    y, x = np.nonzero(valid)
    z = z[valid].astype(np.float64)
    u, v = x * stride, y * stride
    camera = np.column_stack(((u - intrinsic[2]) / intrinsic[0] * z, (v - intrinsic[3]) / intrinsic[1] * z, z))
    pose = np.asarray(gravity, dtype=np.float64) @ np.asarray(pose_c2w_cv, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('invalid depth pose')
    return camera @ pose[:3, :3].T + pose[:3, 3]


def horizon_samples(world, tau, horizon_s=HORIZON_S, step_m=SAMPLE_STEP_M, end_s=None):
    """Positions of the timed plan (samples with t and c2w) from tau to tau + horizon, at most step_m apart.
    A plan interrupted at end_s holds its pose there."""
    t = np.asarray([float(s['t']) for s in world])
    xyz = np.asarray([np.asarray(s['c2w'], dtype=float)[:3, 3] for s in world])
    if len(t) == 0:
        return np.zeros((0, 3))
    stop = tau + horizon_s if end_s is None else min(tau + horizon_s, float(end_s))
    lo, hi = np.clip([tau, stop], t[0], t[-1])
    inside = (t > lo) & (t < hi)
    knots = np.concatenate(([lo], t[inside], [hi]))
    points = np.column_stack([np.interp(knots, t, xyz[:, k]) for k in range(3)])
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.vstack(out)


def check(points, samples, radius_m, min_points=MIN_POINTS, approach_m=APPROACH_M):
    """Depth points the running route approaches within radius_m (closer along the horizon than from the current
    position samples[0] by approach_m); brake when at least min_points are. A vehicle already near a surface may
    leave it: points it does not approach never brake it."""
    from scipy.spatial import cKDTree
    receipt = dict(points=int(len(points)), samples=int(len(samples)), radius_m=float(radius_m),
                   min_points=int(min_points), nearest_m=None, points_within=0, brake=False)
    if len(points) == 0 or len(samples) == 0:
        return receipt
    distance, _ = cKDTree(samples).query(points, k=1)
    now = np.linalg.norm(points - samples[0], axis=1)
    approached = (distance <= radius_m) & (distance < now - approach_m)
    within = int(approached.sum())
    receipt.update(nearest_m=float(distance.min()), points_within=within, brake=within >= min_points,
                   nearest_approached_m=float(distance[approached].min()) if within else None)
    return receipt


def in_view(samples, intrinsics_px, pose_c2w_cv, gravity, shape, min_distance_m=0.):
    """Share of the horizon samples inside the depth frame's image and in front of its camera (diagnostic: an unseen
    horizon is judged by the map's known free space only); only samples at least min_distance_m from the depth camera
    count, None without any."""
    if len(samples) == 0:
        return None
    intrinsic = np.asarray(intrinsics_px, dtype=np.float64)
    if intrinsic.shape == (3, 3):
        intrinsic = intrinsic[[0, 1, 0, 1], [0, 1, 2, 2]]
    pose = np.asarray(gravity, dtype=np.float64) @ np.asarray(pose_c2w_cv, dtype=np.float64)
    if min_distance_m > 0.:
        samples = samples[np.linalg.norm(samples - pose[:3, 3], axis=1) >= min_distance_m]
        if len(samples) == 0:
            return None
    camera = (samples - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = intrinsic[0] * camera[:, 0] / z + intrinsic[2]
        v = intrinsic[1] * camera[:, 1] / z + intrinsic[3]
    inside = (z > 0) & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return float(inside.mean())


def time_to_departure(world, tau, eps_m=DEPART_EPS_M, end_s=None):
    """Seconds from tau until the timed plan's position leaves its position at tau by eps_m (inf if it never does:
    an in-place turn, a held end)."""
    t = np.asarray([float(s['t']) for s in world])
    xyz = np.asarray([np.asarray(s['c2w'], dtype=float)[:3, 3] for s in world])
    if len(t) == 0:
        return np.inf
    stop = t[-1] if end_s is None else min(t[-1], float(end_s))
    now = np.array([np.interp(tau, t, xyz[:, k]) for k in range(3)])
    later = (t > tau) & (t <= stop)
    away = np.flatnonzero(np.linalg.norm(xyz[later] - now, axis=1) > eps_m)
    return float(t[later][away[0]] - tau) if len(away) else np.inf
