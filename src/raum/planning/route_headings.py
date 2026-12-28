"""Route headings as an optimisation variable (route_heading gain_lookahead_v1).

wp2path gives every route pose a slerp of the current and goal views, independent of where the
vehicle moves, so the camera often flies backward. Here the camera yaw along an exact route is
chosen per decision sample by

    score(yaw) = w_ahead * A(yaw) + (1 - w_ahead) * G(yaw) / max G

A: the next ``AHEAD_M`` of path inside the horizontal field of view, weighted by the cosine of its\noff-axis angle (see where you go, centred).
G: unexplored voxels of the planning map (R3CON's explore term) newly visible at that yaw: inside
the frustum, within range, with a clear line of sight through occupied voxels; each voxel is
credited once per route (a union), so staring at the same space earns nothing. The yaw change
between samples is bounded by a rate; positions, pitch and the goal view at the route's end are
kept. All arithmetic is CPU numpy on the admission's private copies.
"""
import time

import numpy as np

SAMPLE_M = .5           # decision samples along the route (1 s at 0.5 m/s)
YAW_BINS = 24           # candidate absolute yaws (15 deg)
AHEAD_M = 1.5           # look-ahead path length
RANGE_M = (.3, 5.)      # visible voxel range
MIN_GAIN_VOXELS = 5     # below this the sample only looks ahead
MAX_POOL = 2000         # candidate voxels tested for line of sight per sample
BUDGET_S = .1           # optimisation stops here; the rest of the route blends to the goal view
RATE_CAP_RAD_S = np.radians(25.)  # RGB-bridge rotation step per second (configs/working_native.yaml)
FIRST_TURN_RAD = np.pi           # the first sample may turn in place (scored, at the yaw limit)
TURN_PENALTY = .1               # score cost of a half turn: no large turn for a marginal gain


def _yaw_of(rotation):
    """Heading (rad) of a c2w OpenCV rotation's optical axis in the z-up planner frame."""
    forward = rotation[:, 2]
    return float(np.arctan2(forward[1], forward[0]))


def _with_yaw(rotation, yaw, pitch_range=None):
    """The same camera elevation (clamped into the embodiment's pitch range when declared; positive
    looks up, as the platform's pitch) and zero roll, looking at ``yaw`` about the z-up axis."""
    forward = rotation[:, 2]
    elevation = float(np.arcsin(np.clip(forward[2], -1., 1.)))
    if pitch_range is not None:
        elevation = float(np.clip(elevation, pitch_range[0], pitch_range[1]))
    f = np.array([np.cos(elevation) * np.cos(yaw), np.cos(elevation) * np.sin(yaw), np.sin(elevation)])
    right = np.cross(f, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    return np.stack([right, down, f], axis=1)


def _wrap(angle):
    return (angle + np.pi) % (2. * np.pi) - np.pi


class VoxelView:
    """Occupied/unexplored grids of an R3CON VoxelMap (C-order ijk, bbox[0] corner, z-up frame)."""

    def __init__(self, occupied, unexplored, lower, size):
        self.occupied, self.unexplored = np.asarray(occupied, bool), np.asarray(unexplored, bool)
        self._flat = np.ascontiguousarray(self.occupied).ravel()
        self._strides = np.array([self.occupied.shape[1] * self.occupied.shape[2], self.occupied.shape[2], 1])
        self.lower, self.size = np.asarray(lower, float), np.asarray(size, float).reshape(-1)
        if self.size.size == 1:
            self.size = np.repeat(self.size, 3)

    @classmethod
    def from_voxel_map(cls, voxel_map):
        from raum.planning.metrics import as_array
        dim = tuple(int(v) for v in as_array(voxel_map.dim))
        return cls(as_array(voxel_map.occ_mask).reshape(dim),
                   (as_array(voxel_map.unexplored_mask) & as_array(voxel_map.valid_mask)).reshape(dim),
                   as_array(voxel_map.bbox)[0], as_array(voxel_map.size))

    def centres(self, mask, lo=None, hi=None):
        """Centres of ``mask`` cells, optionally only inside the world box [lo, hi] (sliced, not scanned)."""
        if lo is None:
            return self.lower + (np.argwhere(mask) + .5) * self.size
        i0 = np.clip(np.floor((np.asarray(lo) - self.lower) / self.size).astype(int), 0, mask.shape)
        i1 = np.clip(np.ceil((np.asarray(hi) - self.lower) / self.size).astype(int) + 1, 0, mask.shape)
        box = mask[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
        return self.lower + (np.argwhere(box) + i0 + .5) * self.size

    def line_of_sight(self, origin, targets):
        """True where the segment origin->target crosses no occupied voxel (target voxel excluded)."""
        step = .5 * float(self.size.min())
        delta = targets - origin
        length = np.linalg.norm(delta, axis=1)
        clear = np.ones(len(targets), bool)
        n = int(np.ceil(length.max(initial=0.) / step))
        for k in range(1, n):
            t = k * step
            active = clear & (t < length - .5 * float(self.size.min()))
            if not active.any():
                break
            points = origin + delta[active] * (t / length[active])[:, None]
            index = np.floor((points - self.lower) / self.size).astype(np.int64)
            inside = np.all((index >= 0) & (index < self.occupied.shape), axis=1)
            hit = np.zeros(len(points), bool)
            hit[inside] = self._flat[index[inside] @ self._strides]
            clear[np.flatnonzero(active)[hit]] = False
        return clear


def plan_route_headings(route, view, motion, *, hfov_rad, vfov_rad, w_ahead=.5, rate_cap=RATE_CAP_RAD_S,
                        prefix_s=None, pitch_range=None, budget_s=BUDGET_S):
    """New route matrices (positions unchanged) with optimised yaw, and a receipt.

    ``route`` are c2w OpenCV 4x4 poses in the z-up planner frame, dense along the path (wp2path,
    5 cm); the first sample starts at the first pose. Only the part within ``prefix_s`` of travel
    is optimised (the rest is never issued); the last pose keeps the goal view.
    """
    started = time.monotonic()
    # Embodiment angle limits: never turn faster than the declared yaw rate (exact_route_components
    # times every segment at it) and keep every view inside the declared pitch range.
    rate_cap = min(float(rate_cap), float(motion.yaw_rate))
    if pitch_range is None:
        pitch_range = getattr(motion, 'pitch_range', None)
    matrices = np.stack([np.asarray(m, float) for m in route])
    positions = matrices[:, :3, 3]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    arc = np.concatenate([[0.], np.cumsum(steps)])
    if arc[-1] < SAMPLE_M:  # in-place or very short: nothing to choose along the way
        return list(matrices), dict(policy='gain_lookahead_v1', samples=0, wall_s=time.monotonic() - started)
    horizon = arc[-1] if prefix_s is None else min(arc[-1], prefix_s * motion.speed)
    sample_arc = np.arange(0., horizon + 1e-9, SAMPLE_M)
    sample_index = np.searchsorted(arc, sample_arc).clip(0, len(arc) - 1)
    yaws = np.linspace(-np.pi, np.pi, YAW_BINS, endpoint=False)
    # Candidate voxels: unexplored, within range of some sample (box slice, then distance).
    samples_xyz = positions[sample_index]
    candidates = view.centres(view.unexplored, samples_xyz.min(0) - RANGE_M[1], samples_xyz.max(0) + RANGE_M[1])
    near = np.zeros(len(candidates), bool)
    for i in sample_index:
        near |= np.linalg.norm(candidates - positions[i], axis=1) <= RANGE_M[1]
    candidates = candidates[near]
    credited = np.zeros(len(candidates), bool)
    chosen, gains, aheads = [], [], []
    previous = _yaw_of(matrices[0, :3, :3])
    for n, i in enumerate(sample_index):
        if time.monotonic() - started > budget_s:
            break  # out of budget: the remaining route blends from the last chosen yaw to the goal view
        p = positions[i]
        elevation = float(np.arcsin(np.clip(matrices[i, 2, 2], -1., 1.)))
        if pitch_range is not None:
            elevation = float(np.clip(elevation, pitch_range[0], pitch_range[1]))
        # Look-ahead: bearings of the path points of the next AHEAD_M.
        ahead = positions[(arc > arc[i] + 1e-6) & (arc <= arc[i] + AHEAD_M)]
        bearing = np.arctan2(ahead[:, 1] - p[1], ahead[:, 0] - p[0]) if len(ahead) else np.empty(0)
        in_fov = lambda angles, yaw: np.abs(_wrap(angles - yaw)) <= hfov_rad / 2
        # Path ahead inside the field of view, weighted toward its centre (cosine of the off-axis angle).
        centred = lambda yaw: float(np.mean(np.where(in_fov(bearing, yaw), np.cos(_wrap(bearing - yaw)), 0.)))
        a = np.array([centred(y) for y in yaws]) if len(bearing) else np.zeros(YAW_BINS)
        # Gain: uncredited unexplored voxels in range, vertical field of view and line of sight.
        rel = candidates - p
        dist = np.linalg.norm(rel, axis=1)
        pool = np.flatnonzero(~credited & (dist >= RANGE_M[0]) & (dist <= RANGE_M[1]))
        if len(pool):
            vertical = np.arctan2(rel[pool, 2], np.linalg.norm(rel[pool, :2], axis=1))
            pool = pool[np.abs(vertical - elevation) <= vfov_rad / 2]
        if len(pool) > MAX_POOL:  # deterministic stride subsample; the gain enters as a ratio across yaws
            pool = pool[np.linspace(0, len(pool) - 1, MAX_POOL).astype(int)]
        if len(pool):
            pool = pool[view.line_of_sight(p, candidates[pool])]
        azimuth = np.arctan2(rel[pool, 1], rel[pool, 0])
        g = np.array([in_fov(azimuth, y).sum() for y in yaws], float)
        if not len(bearing):  # the route's end: keep the yaw (the goal view follows)
            desired = previous
        else:
            weight = w_ahead if g.max() >= MIN_GAIN_VOXELS else 1.
            gain_term = g / g.max() if g.max() >= MIN_GAIN_VOXELS else np.zeros(YAW_BINS)
            score = weight * a + (1. - weight) * gain_term - TURN_PENALTY * np.abs(_wrap(yaws - previous)) / np.pi
            desired = float(yaws[int(np.argmax(score))])
        reach = rate_cap * (SAMPLE_M / motion.speed) if n else FIRST_TURN_RAD
        yaw = float(previous + np.clip(_wrap(desired - previous), -reach, reach))
        seen = in_fov(azimuth, yaw)
        credited[pool[seen]] = True
        chosen.append(yaw)
        gains.append(int(seen.sum()))
        aheads.append(centred(yaw) if len(bearing) else None)
        previous = yaw
    exhausted = len(chosen) < len(sample_index)
    if not chosen:  # no time for even one sample: the plain (slerp) route
        return list(matrices), dict(policy='gain_lookahead_v1', samples=0, budget_exhausted=True,
                                    wall_s=time.monotonic() - started)
    # Yaw along the dense route: interpolate between samples; after the horizon, blend to the goal view.
    goal_yaw = _yaw_of(matrices[-1, :3, :3])
    out = matrices.copy()
    sample_yaws = np.unwrap(np.array(chosen))
    dense = np.interp(arc, sample_arc[:len(chosen)], sample_yaws)
    tail = arc > sample_arc[len(chosen) - 1]
    if tail.any():
        span = max(arc[-1] - sample_arc[len(chosen) - 1], 1e-6)
        end = sample_yaws[-1] + _wrap(goal_yaw - sample_yaws[-1])
        dense[tail] = sample_yaws[-1] + (arc[tail] - sample_arc[len(chosen) - 1]) / span * (end - sample_yaws[-1])
    for k in range(len(out) - 1):
        out[k, :3, :3] = _with_yaw(matrices[k, :3, :3], float(dense[k]), pitch_range)
    return list(out), dict(policy='gain_lookahead_v1', samples=len(chosen), w_ahead=w_ahead,
                           rate_cap_rad_s=float(rate_cap), horizon_m=float(horizon),
                           candidate_voxels=int(len(candidates)), credited_voxels=int(credited.sum()),
                           yaws_rad=[round(float(v), 4) for v in chosen], gains=gains, ahead=aheads,
                           budget_exhausted=exhausted,
                           wall_s=time.monotonic() - started)


# --- observe_safe_v1 -------------------------------------------------------------------------------------------
# The coverage gap to random on apartment_1 is surfaces within range of the path that the camera never pointed at
# (walls, ceilings). observe_safe_v1 chooses yaw AND pitch per decision sample toward the voxels the coverage metric
# still counts as unobserved (unexplored, plus occupied voxels no executed frame has seen from within the coverage
# range: VoxelMap.observed_range), under a hard safety rule: while the vehicle translates, its direction of travel
# stays inside the field of view with TRAVEL_MARGIN_RAD to spare on both axes, so a dynamic distractor on the path
# is seen in time. Where the yaw/pitch rate cap cannot keep the travel direction inside that band (a sharp corner),
# safety wins over the rate cap and the receipt counts it. gain_lookahead_v1 above is unchanged.
TRAVEL_MARGIN_RAD = np.radians(12.)
OBSERVE_PITCH_OFFSETS_RAD = tuple(float(np.radians(v)) for v in (0., 15., 25., -15.))
OBSERVE_RANGE_M = (.3, 6.)  # the coverage metric's range
# Stop and look (continuous motion only removes the forced stop after every action; a stop is
# still taken where looking pays). At a sample whose best view outside the travel band sees PAUSE_MIN_VOXELS more
# than the chosen in-band view, and whose extra voxels per second of pause (turn out and back at the embodiment
# rates + PAUSE_SETTLE_S) reach the route's in-band gain per second so far (at least PAUSE_FLOOR_RATE), the vehicle
# stops there, turns to that view, turns back into the band and continues. At most one pause per PAUSE_SPACING_M of
# route; the turn away from the travel direction is bounded by PAUSE_MAX_TURN_RAD. The vehicle is at rest while it
# looks away, so the travel-in-view rule holds whenever it translates.
PAUSE_MIN_VOXELS = 40.
PAUSE_SETTLE_S = .4
PAUSE_FLOOR_RATE = 20.  # voxels per second
PAUSE_SPACING_M = 2.
PAUSE_MAX_TURN_RAD = np.radians(120.)
# observe_pitch_policy height_v1 (the downward limit of level flight is relaxed and opens further the higher the vehicle
# flies): while translating the camera may pitch further down than the symmetric band: the travel direction may sit
# DOWN_MARGIN_RAD inside the top of the image (level flight: -28 deg with a 60 deg vertical field of view), and above
# PERSON_CLEAR_M over the floor below (no standing person reaches there; static obstacles are the map's) the limit
# opens by RELAX_RAD_PER_M per metre, down to the embodiment's limit. The upward band is unchanged. Absolute downward
# candidates join the view-relative ones (the goal views mostly look up).
OBSERVE_PITCH_POLICIES = ('band_v1', 'height_v1')
DOWN_MARGIN_RAD = np.radians(2.)
PERSON_CLEAR_M = 2.
RELAX_RAD_PER_M = np.radians(15.)
DOWN_CANDIDATES_RAD = tuple(float(np.radians(v)) for v in (-20., -35., -50., -70.))
FLOOR_RADIUS_M = 1.5
# observe_pause_policy one_long_v1 (under reactive_v1 truncated routes are short and nearly every one planned a pause,
# 268 s of planned pauses in a 300 s flight): at most PAUSE_MAX_PER_ROUTE pause per route, and none on routes shorter
# than PAUSE_MIN_ROUTE_M.
OBSERVE_PAUSE_POLICIES = ('every_v1', 'one_long_v1')
PAUSE_MAX_PER_ROUTE, PAUSE_MIN_ROUTE_M = 1, 3.


def floor_below(view, position, radius_m=FLOOR_RADIUS_M):
    """Floor height under a position from the planning map: the 10th percentile height of the occupied cells below
    it (at least 0.3 m) within radius_m horizontally; None without any."""
    p = np.asarray(position, float)
    cells = view.centres(view.occupied, p - [radius_m, radius_m, 50.], p + [radius_m, radius_m, -.3])
    if len(cells) == 0:
        return None
    cells = cells[(np.linalg.norm(cells[:, :2] - p[:2], axis=1) <= radius_m) & (cells[:, 2] <= p[2] - .3)]
    return float(np.percentile(cells[:, 2], 10)) if len(cells) else None


def _elevation_of(rotation):
    return float(np.arcsin(np.clip(rotation[2, 2], -1., 1.)))


def _with_yaw_elevation(yaw, elevation):
    """Zero-roll OpenCV c2w rotation in the z-up frame looking at (yaw, elevation); elevation > 0 looks up."""
    f = np.array([np.cos(elevation) * np.cos(yaw), np.cos(elevation) * np.sin(yaw), np.sin(elevation)])
    right = np.cross(f, [0., 0., 1.])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(f, right), f], axis=1)


def observed_view(voxel_map, max_range_m=6., surface_gap='range_v1'):
    """VoxelView whose targets are the unexplored valid voxels plus the occupied voxels never observed from within
    max_range_m (the A-metric rule, room_planner._MetricObservedView); without observed_range only the former. With
    surface_gap faces_v1 (and the map's gap_faces) the surface targets are the cells with an unobserved face toward
    known free space, kept per face in ``gap_faces`` so a target counts only when seen from outside such a face."""
    from raum.planning.metrics import as_array
    base = VoxelView.from_voxel_map(voxel_map)
    gaps = getattr(voxel_map, 'gap_faces', None) if surface_gap == 'faces_v1' else None
    observed = getattr(voxel_map, 'observed_range', None)
    if gaps is not None:
        bits = as_array(gaps).reshape(base.occupied.shape).astype(np.uint8)
        surface = base.occupied & (bits != 0)
        view = VoxelView(base.occupied, base.unexplored | surface, base.lower, base.size)
        view.gap_faces = np.where(surface, bits, 0).astype(np.uint8)
        view.surface_targets = int(surface.sum())
        return view
    if observed is not None:
        surface = base.occupied & ~(as_array(observed).reshape(base.occupied.shape) <= max_range_m)
        base = VoxelView(base.occupied, base.unexplored | surface, base.lower, base.size)
        base.surface_targets = int(surface.sum())
    return base


def _gap_bits_at(view, points):
    """The faces_v1 gap bits of the cells holding ``points`` (0 outside the grid or without gap faces)."""
    grid = getattr(view, 'gap_faces', None)
    if grid is None or not len(points):
        return None
    index = np.floor((points - view.lower) / view.size).astype(np.int64)
    inside = np.all((index >= 0) & (index < grid.shape), axis=1)
    out = np.zeros(len(points), np.uint8)
    out[inside] = grid[index[inside, 0], index[inside, 1], index[inside, 2]]
    return out


FACE_NORMALS_NP = np.array(((1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.), (0., 0., 1.), (0., 0., -1.)))
GAP_MIN_COS = .1


def plan_observe_headings(route, view, motion, *, hfov_rad, vfov_rad, w_ahead=.5, rate_cap=RATE_CAP_RAD_S,
                          prefix_s=None, pitch_range=None, budget_s=BUDGET_S, travel_margin_rad=TRAVEL_MARGIN_RAD,
                          pitch_offsets_rad=OBSERVE_PITCH_OFFSETS_RAD, range_m=OBSERVE_RANGE_M, pauses=True,
                          start_at_rest=True, pitch_policy='band_v1', pause_policy='every_v1'):
    """New route matrices with optimised yaw and pitch under the travel-in-view rule, and a receipt. Same sampling,
    credit union, budget and goal-view tail as plan_route_headings. With ``pauses`` the route may gain in-place
    look-around poses (same position: out to the view, back into the band); the receipt's pause_s_total is their
    duration at the embodiment rates. The plan starts from the route's first pose (the camera state the command will
    start from): from rest (``start_at_rest``) the first sample may turn in place (start_turn_s in the receipt),
    while moving (a continuous-motion handover) it obeys the rate cap like every later sample. Samples and pauses
    stop once travel time plus pause time reach ``prefix_s`` (the issued part of the command)."""
    started = time.monotonic()
    rate_cap = min(float(rate_cap), float(motion.yaw_rate))
    pitch_cap = min(float(rate_cap), float(motion.pitch_rate))
    if pitch_range is None:
        pitch_range = getattr(motion, 'pitch_range', None)
    clamp = (lambda e: float(np.clip(e, pitch_range[0], pitch_range[1]))) if pitch_range is not None else float
    half_h = max(hfov_rad / 2 - travel_margin_rad, np.radians(5.))
    half_v = max(vfov_rad / 2 - travel_margin_rad, np.radians(5.))
    if pitch_policy not in OBSERVE_PITCH_POLICIES:
        raise ValueError('observe pitch policy must be one of ' + ', '.join(OBSERVE_PITCH_POLICIES))
    if pause_policy not in OBSERVE_PAUSE_POLICIES:
        raise ValueError('observe pause policy must be one of ' + ', '.join(OBSERVE_PAUSE_POLICIES))
    matrices = np.stack([np.asarray(m, float) for m in route])
    positions = matrices[:, :3, 3]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    arc = np.concatenate([[0.], np.cumsum(steps)])
    base_receipt = dict(policy='observe_safe_v1', travel_margin_rad=float(travel_margin_rad),
                        travel_band_deg=[round(float(np.degrees(half_h)), 2), round(float(np.degrees(half_v)), 2)])
    floor_z = None
    if pitch_policy == 'height_v1':
        floor_z = floor_below(view, positions[0])
        base_receipt.update(pitch_policy=pitch_policy, floor_z=floor_z)

    def band(p, travel_pitch):
        """(lowest, highest) camera pitch while translating at p."""
        if pitch_policy == 'band_v1':
            return travel_pitch - half_v, travel_pitch + half_v
        down = max(vfov_rad / 2 - DOWN_MARGIN_RAD, half_v)
        if floor_z is not None:
            down += max(0., float(p[2]) - floor_z - PERSON_CLEAR_M) * RELAX_RAD_PER_M
        return travel_pitch - down, travel_pitch + half_v
    if arc[-1] < SAMPLE_M:
        return list(matrices), dict(base_receipt, samples=0, wall_s=time.monotonic() - started)
    horizon = arc[-1] if prefix_s is None else min(arc[-1], prefix_s * motion.speed)
    sample_arc = np.arange(0., horizon + 1e-9, SAMPLE_M)
    sample_index = np.searchsorted(arc, sample_arc).clip(0, len(arc) - 1)
    yaws = np.linspace(-np.pi, np.pi, YAW_BINS, endpoint=False)
    samples_xyz = positions[sample_index]
    candidates = view.centres(view.unexplored, samples_xyz.min(0) - range_m[1], samples_xyz.max(0) + range_m[1])
    near = np.zeros(len(candidates), bool)
    for i in sample_index:
        near |= np.linalg.norm(candidates - positions[i], axis=1) <= range_m[1]
    candidates = candidates[near]
    candidate_gaps = _gap_bits_at(view, candidates)
    credited = np.zeros(len(candidates), bool)
    chosen, pitches, gains, offsets, overrides = [], [], [], [], 0
    pause_plan, last_pause_arc, moving_gain, pause_total, start_turn_s = {}, -np.inf, [], 0., 0.
    previous, previous_pitch = _yaw_of(matrices[0, :3, :3]), clamp(_elevation_of(matrices[0, :3, :3]))
    dt = SAMPLE_M / motion.speed
    for n, i in enumerate(sample_index):
        if time.monotonic() - started > budget_s:
            break
        elapsed = arc[i] / motion.speed + pause_total + start_turn_s
        if prefix_s is not None and n and elapsed > prefix_s:
            break  # beyond the issued prefix once pauses are counted
        p = positions[i]
        base_el = clamp(_elevation_of(matrices[i, :3, :3]))
        ahead = positions[(arc > arc[i] + 1e-6) & (arc <= arc[i] + AHEAD_M)]
        moving = len(ahead) > 0
        bearing = np.arctan2(ahead[:, 1] - p[1], ahead[:, 0] - p[0]) if moving else np.empty(0)
        if moving:
            j = int(np.clip(np.searchsorted(arc, arc[i] + SAMPLE_M), 0, len(arc) - 1))
            d = positions[j] - p
            if np.linalg.norm(d) < 1e-3:
                d = ahead[-1] - p
            travel_yaw = float(np.arctan2(d[1], d[0]))
            travel_pitch = float(np.arctan2(d[2], np.linalg.norm(d[:2])))
        in_h = lambda angles, yaw: np.abs(_wrap(angles - yaw)) <= hfov_rad / 2
        centred = lambda yaw: float(np.mean(np.where(in_h(bearing, yaw), np.cos(_wrap(bearing - yaw)), 0.)))
        a = np.array([centred(y) for y in yaws]) if moving else np.zeros(YAW_BINS)
        free = {clamp(base_el + o) for o in pitch_offsets_rad}
        if pitch_policy == 'height_v1':
            free |= {clamp(v) for v in DOWN_CANDIDATES_RAD}
        free = np.array(sorted(free))
        cands = list(free)
        if moving:
            low, high = band(p, travel_pitch)
            cands = ([c for c in cands if low <= c <= high]
                     or [clamp(float(np.clip(base_el, low, high)))])
        cands = np.array(cands)
        union = np.unique(np.concatenate([cands, free])) if pauses else cands
        rel = candidates - p
        dist = np.linalg.norm(rel, axis=1)
        pool = np.flatnonzero(~credited & (dist >= range_m[0]) & (dist <= range_m[1]))
        if candidate_gaps is not None and len(pool):
            # faces_v1: a surface target only from outside one of its unobserved gap faces
            bits = candidate_gaps[pool]
            toward = (-rel[pool] / np.maximum(dist[pool], 1e-9)[:, None]) @ FACE_NORMALS_NP.T
            facing = ((toward >= GAP_MIN_COS) & ((bits[:, None] >> np.arange(6)[None, :]) & 1).astype(bool)).any(axis=1)
            pool = pool[(bits == 0) | facing]
        vertical = np.arctan2(rel[pool, 2], np.linalg.norm(rel[pool, :2], axis=1)) if len(pool) else np.empty(0)
        if len(pool):
            keep = np.any(np.abs(vertical[:, None] - union[None, :]) <= vfov_rad / 2, axis=1)
            pool, vertical = pool[keep], vertical[keep]
        scale = 1.
        if len(pool) > MAX_POOL:
            scale = len(pool) / MAX_POOL  # counts below estimate the full pool
            pick = np.linspace(0, len(pool) - 1, MAX_POOL).astype(int)
            pool, vertical = pool[pick], vertical[pick]
        if len(pool):
            clear = view.line_of_sight(p, candidates[pool])
            pool, vertical = pool[clear], vertical[clear]
        azimuth = np.arctan2(rel[pool, 1], rel[pool, 0])
        h_in = np.abs(_wrap(azimuth[None, :] - yaws[:, None])) <= hfov_rad / 2            # yaws x pool
        v_in = np.abs(vertical[None, :] - cands[:, None]) <= vfov_rad / 2               # pitches x pool
        g = (h_in.astype(np.int64) @ v_in.T.astype(np.int64)).astype(float)              # yaws x pitches
        g_free = (h_in.astype(np.int64) @ (np.abs(vertical[None, :] - free[:, None]) <= vfov_rad / 2).T.astype(np.int64)).astype(float)
        if not moving:
            desired, desired_pitch = previous, previous_pitch
        else:
            weight = w_ahead if g.max() >= MIN_GAIN_VOXELS else 1.
            gain_term = g / g.max() if g.max() >= MIN_GAIN_VOXELS else np.zeros_like(g)
            score = (weight * a[:, None] + (1. - weight) * gain_term
                     - TURN_PENALTY * np.abs(_wrap(yaws - previous))[:, None] / np.pi
                     - TURN_PENALTY * np.abs(cands - previous_pitch)[None, :] / np.pi)
            score[np.abs(_wrap(yaws - travel_yaw)) > half_h, :] = -np.inf
            if not np.isfinite(score).any():  # the yaw grid misses the band: look along the travel direction
                score[int(np.argmin(np.abs(_wrap(yaws - travel_yaw)))), :] = 0.
            y, c = np.unravel_index(int(np.argmax(score)), score.shape)
            desired, desired_pitch = float(yaws[y]), float(cands[c])
        free_start = n == 0 and start_at_rest
        reach = FIRST_TURN_RAD if free_start else rate_cap * dt
        reach_p = np.pi if free_start else pitch_cap * dt
        yaw = float(previous + np.clip(_wrap(desired - previous), -reach, reach))
        pitch = clamp(float(previous_pitch + np.clip(desired_pitch - previous_pitch, -reach_p, reach_p)))
        if moving:
            off = float(_wrap(yaw - travel_yaw))
            if abs(off) > half_h:  # safety over the rate cap: back to the edge of the travel band
                yaw, overrides = float(travel_yaw + np.sign(off) * half_h), overrides + 1
            if not low - 1e-9 <= pitch <= high + 1e-9:
                pitch, overrides = clamp(float(np.clip(pitch, low, high))), overrides + 1
        if free_start:  # an in-place turn before departure (vehicle at rest)
            start_turn_s = abs(_wrap(yaw - previous)) / motion.yaw_rate + abs(pitch - previous_pitch) / motion.pitch_rate
        if moving:
            offsets.append([round(float(np.degrees(_wrap(yaw - travel_yaw))), 2),
                            round(float(np.degrees(pitch - travel_pitch)), 2)])
        seen = (np.abs(_wrap(azimuth - yaw)) <= hfov_rad / 2) & (np.abs(vertical - pitch) <= vfov_rad / 2)
        pause_allowed = pause_policy == 'every_v1' or (arc[-1] >= PAUSE_MIN_ROUTE_M and len(pause_plan) < PAUSE_MAX_PER_ROUTE)
        if pauses and pause_allowed and moving and arc[i] - last_pause_arc >= PAUSE_SPACING_M and len(pool):
            # Best view regardless of the travel direction, within PAUSE_MAX_TURN_RAD of it, not yet seen.
            fresh = ~seen
            h_f = np.abs(_wrap(azimuth[None, :] - yaws[:, None])) <= hfov_rad / 2
            v_f = np.abs(vertical[None, :] - free[:, None]) <= vfov_rad / 2
            extra = (h_f[:, None, :] & v_f[None, :, :] & fresh[None, None, :]).sum(axis=2).astype(float) * scale
            extra[np.abs(_wrap(yaws - travel_yaw)) > PAUSE_MAX_TURN_RAD, :] = 0.
            y, c = np.unravel_index(int(np.argmax(extra)), extra.shape)
            best, look_yaw, look_pitch = float(extra[y, c]), float(yaws[y]), float(free[c])
            turn_s = abs(_wrap(look_yaw - yaw)) / motion.yaw_rate + abs(look_pitch - pitch) / motion.pitch_rate
            pause_s = 2. * turn_s + PAUSE_SETTLE_S
            rate = max(PAUSE_FLOOR_RATE, float(np.mean(moving_gain)) / dt if moving_gain else PAUSE_FLOOR_RATE)
            fits = prefix_s is None or elapsed + pause_s <= prefix_s
            if fits and best >= PAUSE_MIN_VOXELS and best / pause_s >= rate:
                pause_plan[int(i)] = dict(arc_m=round(float(arc[i]), 3), yaw=look_yaw, pitch=look_pitch,
                                          yaw_from_travel_deg=round(float(np.degrees(_wrap(look_yaw - travel_yaw))), 1),
                                          pitch_deg=round(float(np.degrees(look_pitch)), 1), extra_voxels=round(best, 1),
                                          pause_s=round(float(pause_s), 3), moving_rate=round(rate, 1))
                seen_pause = (np.abs(_wrap(azimuth - look_yaw)) <= hfov_rad / 2) & (np.abs(vertical - look_pitch) <= vfov_rad / 2)
                credited[pool[seen_pause]] = True
                last_pause_arc = arc[i]
                pause_total += pause_s
        if moving:
            moving_gain.append(float(seen.sum()) * scale)
        credited[pool[seen]] = True
        chosen.append(yaw)
        pitches.append(pitch)
        gains.append(int(seen.sum()))
        previous, previous_pitch = yaw, pitch
    exhausted = len(chosen) < len(sample_index)
    if not chosen:
        return list(matrices), dict(base_receipt, samples=0, budget_exhausted=True, wall_s=time.monotonic() - started)
    goal_yaw, goal_pitch = _yaw_of(matrices[-1, :3, :3]), clamp(_elevation_of(matrices[-1, :3, :3]))
    out = matrices.copy()
    sample_yaws = np.unwrap(np.array(chosen))
    dense = np.interp(arc, sample_arc[:len(chosen)], sample_yaws)
    dense_pitch = np.interp(arc, sample_arc[:len(chosen)], np.array(pitches))
    tail = arc > sample_arc[len(chosen) - 1]
    if tail.any():
        span = max(arc[-1] - sample_arc[len(chosen) - 1], 1e-6)
        frac = (arc[tail] - sample_arc[len(chosen) - 1]) / span
        dense[tail] = sample_yaws[-1] + frac * _wrap(goal_yaw - sample_yaws[-1])
        dense_pitch[tail] = pitches[-1] + frac * (goal_pitch - pitches[-1])
    shaped = []
    for k in range(len(out)):
        if k < len(out) - 1:
            out[k, :3, :3] = _with_yaw_elevation(float(dense[k]), clamp(float(dense_pitch[k])))
        shaped.append(out[k])
        pause = pause_plan.get(k)
        if pause is not None and k < len(out) - 1:  # stop here: look away and come back into the band
            away = out[k].copy()
            away[:3, :3] = _with_yaw_elevation(pause['yaw'], clamp(pause['pitch']))
            shaped.extend([away, out[k].copy()])
    worst = (max(abs(o[0]) for o in offsets), max(abs(o[1]) for o in offsets)) if offsets else (0., 0.)
    pause_rows = [{key: value for key, value in row.items() if key not in ('yaw', 'pitch')} for row in pause_plan.values()]
    return shaped, dict(base_receipt, samples=len(chosen), w_ahead=w_ahead, rate_cap_rad_s=float(rate_cap),
                           pauses=pause_rows, pause_count=len(pause_rows),
                           pause_s_total=round(float(sum(row['pause_s'] for row in pause_rows)), 3),
                           start_at_rest=bool(start_at_rest), start_turn_s=round(float(start_turn_s), 3),
                           horizon_m=float(horizon), candidate_voxels=int(len(candidates)),
                           surface_target_voxels=getattr(view, 'surface_targets', None),
                           credited_voxels=int(credited.sum()),
                           yaws_rad=[round(float(v), 4) for v in chosen], pitches_rad=[round(float(v), 4) for v in pitches],
                           gains=gains, travel_offsets_deg=offsets, travel_offset_max_deg=[round(float(v), 2) for v in worst],
                           safety_overrides=overrides, budget_exhausted=exhausted, wall_s=time.monotonic() - started)
