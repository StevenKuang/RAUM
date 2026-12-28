"""EvidenceGrid (2026-11-08): timestamps decide the cell state; a passing occluder clears; walls stay; the swept
body test and the floor rule read the same grid; coarse masks derive from it."""
import numpy as np
import pytest

from raum.planning.evidence_grid import EvidenceGrid

K = (50., 50., 32., 24.)       # a 64 x 48 pinhole
H, W = 48, 64


def _c2w(position, look=(0., 0., 1.)):
    """OpenCV camera-to-world: +z along ``look``, y down."""
    z = np.asarray(look, float); z /= np.linalg.norm(z)
    up = np.array([0., -1., 0.])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, position
    return T


def _grid(min_hits=1):
    return EvidenceGrid.for_volume([-4., -4., -4.], [4., 4., 4.], .1, min_hits=min_hits)


def test_a_wall_is_occupied_and_the_space_before_it_is_free():
    g = _grid()
    depth = np.full((H, W), 2.0, np.float32)                    # a wall 2 m ahead, fronto-parallel
    g.integrate(depth, K, _c2w([0, 0, 0]), 1.0)
    occ, free = g.occupied().cpu().numpy(), g.free().cpu().numpy()
    wall, _ = g.cells([[0., 0., 2.0]]); before, _ = g.cells([[0., 0., 1.0]]); behind, _ = g.cells([[0., 0., 3.0]])
    assert occ[int(wall[0])] and free[int(before[0])] and not occ[int(behind[0])] and not free[int(behind[0])]
    assert g.counts()['occupied'] > 0


def test_a_passing_occluder_is_cleared_by_a_later_ray_through_it_while_the_wall_stays():
    g = _grid()
    wall = np.full((H, W), 3.0, np.float32)
    person = wall.copy(); person[16:32, 24:40] = 1.0            # something 0.3 m wide 1 m ahead for a moment (it
    # covers the centre cell fully: wall rays of the same frame through a partly covered cell tie-clear it)
    g.integrate(wall, K, _c2w([0, 0, 0]), 1.0)
    g.integrate(person, K, _c2w([0, 0, 0]), 2.0)
    occ = g.occupied().cpu().numpy()
    p, _ = g.cells([[0., 0., 1.0]]); w, _ = g.cells([[0., 0., 3.0]])
    assert occ[int(p[0])] and occ[int(w[0])]                    # the person blocks while it is the newest evidence
    g.integrate(wall, K, _c2w([0, 0, 0]), 3.0)                  # it walked away: the ray sees the wall again
    occ = g.occupied().cpu().numpy()
    assert not occ[int(p[0])] and occ[int(w[0])]
    assert g.free().cpu().numpy()[int(p[0])]


def test_sweep_finds_the_first_sample_whose_body_meets_the_wall():
    g = _grid()
    g.integrate(np.full((H, W), 2.0, np.float32), K, _c2w([0, 0, 0]), 1.0)
    path = np.array([[0., 0., 0.1 * k] for k in range(30)])    # straight at the wall, 0.1 m steps
    first = g.sweep(path, radius_m=.155)
    assert first is not None
    assert 2.0 - .155 - .15 <= path[first][2] <= 2.0 - .155 + .1    # stops one body radius (plus a cell) short
    assert g.sweep(path[:10], radius_m=.155) is None             # the first metre is clear
    assert g.sweep(np.array([[9., 9., 9.]]), .155) == 0           # outside the grid counts as blocked


def test_floor_below_reads_the_highest_surface_under_the_point():
    g = _grid()
    # the planner frame's third axis is height: a camera at z = 1.0 looking straight down sees the floor 0.8 m away
    g.integrate(np.full((H, W), .8, np.float32), K, _c2w([0, 0, 1.0], look=(0., 0., -1.)), 1.0)
    top = g.floor_below([0., 0., 1.0], radius_m=.3)
    assert top is not None and .15 <= top <= .35                   # the floor's top face near z = 0.2
    assert g.floor_below([3., 3., 1.0], radius_m=.3) is None        # nothing seen under that column


def test_coarse_masks_follow_the_fine_grid():
    g = _grid()
    g.integrate(np.full((H, W), 2.0, np.float32), K, _c2w([0, 0, 0]), 1.0)
    occ, free = g.coarse_masks([-4., -4., -4.], .2, [40, 40, 40])
    occ, free = occ.cpu().numpy(), free.cpu().numpy()
    def cid(p):
        i = np.floor((np.asarray(p) + 4.) / .2).astype(int); return int(i[0] * 1600 + i[1] * 40 + i[2])
    assert occ[cid([0., 0., 2.0])] and free[cid([0., 0., 1.0])] and not (occ[cid([0., 0., 3.0])] or free[cid([0., 0., 3.0])])
    assert not (occ & free).any()


def test_min_hits_counts_frames_not_pixels():
    """One stray frame makes no obstacle (min_hits 2); a second frame hitting the same cell does; many pixels of one
    frame hitting one cell count once."""
    g = _grid(min_hits=2)
    near = np.full((H, W), .4, np.float32)                     # a close surface: many pixels per cell
    g.integrate(near, K, _c2w([0, 0, 0]), 1.0)
    assert g.counts()['occupied'] == 0 and int(g.hits.max()) == 1
    g.integrate(near, K, _c2w([0, 0, 0]), 1.2)
    assert g.counts()['occupied'] > 0 and int(g.hits.max()) == 2


def test_free_evidence_wins_a_same_time_tie_and_the_backoff_is_a_whole_cell():
    """A phantom hit that the same frame's neighbouring rays pass through is not an obstacle (strict precedence);
    the ray that ends in the real wall frees nothing closer than one cell before it, so the wall cell is not
    tie-cleared by its own frame."""
    from raum.planning.evidence_grid import SURFACE_BACKOFF
    assert SURFACE_BACKOFF == 1.
    g = _grid()
    wall = np.full((H, W), 2.0, np.float32)
    phantom = wall.copy(); phantom[24, 32] = 1.0                   # one pixel 1 m ahead, surrounded by 2 m pixels
    g.integrate(phantom, K, _c2w([0, 0, 0]), 1.0)
    occ, free = g.occupied().cpu().numpy(), g.free().cpu().numpy()
    p, _ = g.cells([[0., 0., 1.0]]); w, _ = g.cells([[0., 0., 2.0]]); b, _ = g.cells([[0., 0., 1.9]])
    assert not occ[int(p[0])] and free[int(p[0])]                  # the neighbours see through the phantom cell
    assert occ[int(w[0])]                                          # the wall stays
    assert not free[int(b[0])] and not occ[int(b[0])]              # the cell right before the wall is not carved
    g.integrate(wall, K, _c2w([0, 0, 0]), 2.0)                     # a later frame without the phantom
    assert not g.occupied().cpu().numpy()[int(p[0])]


def test_floor_below_default_is_the_body_column_not_a_lateral_wall():
    """A wall 0.3 m beside the body is not a floor under it (the 0.3 m radius = 7 x 7 column of the first flights
    fired on lateral walls 0.36-0.42 m away); the default 3 x 3 column sees only the cells under the body."""
    g = _grid()
    wall = np.full((H, W), 2.0, np.float32)
    g.integrate(wall, K, _c2w([0, 0, 0]), 1.0)                     # a wall at z = 2 (the planner's x/y plane is 0/1)
    # the wall cells at z = 2 lie below the point [0, 0, 2.3] only within the 3 x 3 column; a point 0.3 m beside the
    # wall's extent but above empty space must see no floor with the default radius
    assert g.floor_below([0., 0., 2.3]) is not None
    assert g.floor_below([3.5, 0., 2.3]) is None                   # beside the wall, nothing under the body
    assert g.floor_below([0., 0., 2.3], radius_m=.3) is not None


def test_floor_rule_escape_admits_samples_that_do_not_worsen_the_start_clearance():
    """A body already below the floor clearance (it descended before the floor under it was seen) may move while
    its clearance does not get worse than at the start; a sample that goes lower fails; a body with full
    clearance fails at the first sample that drops below it."""
    from raum.planning.room_planner import _floor_first_violation
    g = _grid()
    g.integrate(np.full((H, W), .8, np.float32), K, _c2w([0, 0, 1.0], look=(0., 0., -1.)), 1.0)   # floor top ~ 0.2
    too_low = np.array([[0., 0., .55], [0., .1, .55], [0., .2, .6], [0., .3, .8]])                   # 0.35 m above it
    assert _floor_first_violation(g, too_low, .5) is None                                           # climbing out
    lower = np.array([[0., 0., .55], [0., .1, .55], [0., .2, .54], [0., .3, .45]])
    assert _floor_first_violation(g, lower, .5) == 3                                                # 0.34 passes, 0.25 fails
    descent = np.array([[0., 0., 1.0], [0., .1, .9], [0., .2, .65], [0., .3, .6]])
    assert _floor_first_violation(g, descent, .5) == 2                                              # from full clearance
    unseen = np.array([[3., 3., .3], [3., 3.1, .2]])
    assert _floor_first_violation(g, unseen, .5) is None                                            # nothing seen below


def test_low_view_height_option_moves_the_low_goal_view():
    from raum.planning.room_planner import room_column_heights
    assert room_column_heights(1, 1.0, -0.4, 2.4, "two_v1") == pytest.approx((1.0, 0.1))
    assert room_column_heights(1, 1.0, -0.4, 2.4, "two_v1", .65) == pytest.approx((1.0, 0.25))


def test_fast_lane_hit_range_cap_carves_free_but_writes_no_far_hit():
    g = _grid()
    depth = np.full((H, W), 2.0, np.float32); depth[:, :32] = 3.5           # columns < 32 (camera -x = world +x): a wall 3.5 m away
    g.integrate(depth, K, _c2w([0, 0, 0]), 1.0, hit_range_m=2.5)
    occ, free = g.occupied().cpu().numpy(), g.free().cpu().numpy()
    near, _ = g.cells([[-0.3, 0., 2.0]]); far, _ = g.cells([[0.6, 0., 3.5]]); before_far, _ = g.cells([[0.5, 0., 3.0]])
    assert occ[int(near[0])]                                                  # within the cap: a hit
    assert not occ[int(far[0])] and free[int(before_far[0])]                  # beyond: free space carved, no hit


def test_descent_into_an_unobserved_floor_is_refused_but_a_seen_column_passes():
    from raum.planning.room_planner import _floor_first_violation
    g = _grid()
    g.integrate(np.full((H, W), 3.0, np.float32), K, _c2w([0, 0, 1.0]), 1.0)   # looking ahead at z = 1: the floor
    descent = np.array([[0., 0., 1.0], [0., .3, .9], [0., .6, .7], [0., .9, .5]])  # below is never seen
    assert _floor_first_violation(g, descent, .5) == 2                            # first sample a cell below the start
    level = np.array([[0., 0., 1.0], [0., .3, 1.0], [0., .6, .95]])
    assert _floor_first_violation(g, level, .5) is None                           # level flight needs no floor view
    g2 = _grid()
    g2.integrate(np.full((H, W), 1.5, np.float32), K, _c2w([0, 0, 1.5], look=(0., 0., -1.)), 1.0)   # floor seen at z 0
    assert g2.column_observed([0., 0., 1.0], .5)
    assert _floor_first_violation(g2, np.array([[0., 0., 1.5], [0., 0., 1.2], [0., 0., .9]]), .5) is None


def test_fast_lane_free_evidence_cannot_clear_a_keyframe_held_wall_but_keyframes_can():
    """One command of a flight: fast frames measured the wall 0.1 m too deep and their free samples swept the wall cells
    the keyframes had placed; the keyframe-held cell stays occupied under fast-lane freeing, is cleared by a later
    keyframe ray, and a fast-lane hit is cleared by later fast-lane rays as before."""
    g = _grid()
    wall = np.full((H, W), 2.0, np.float32)
    g.integrate(wall, K, _c2w([0, 0, 0]), 1.0, lane='map')
    w, _ = g.cells([[0., 0., 2.0]]); w = int(w[0])
    assert g.occupied().cpu().numpy()[w]
    deeper = np.full((H, W), 2.3, np.float32)                     # the fast lane sees the wall 0.3 m too deep
    g.integrate(deeper, K, _c2w([0, 0, 0]), 2.0, lane='fast')
    assert g.occupied().cpu().numpy()[w]                          # a fast ray through the cell does not free it
    g.integrate(np.full((H, W), 3.0, np.float32), K, _c2w([0, 0, 0]), 3.0, lane='map')
    assert not g.occupied().cpu().numpy()[w] and g.free().cpu().numpy()[w]   # a later keyframe ray does
    g2 = _grid()
    person = np.full((H, W), 3.0, np.float32); person[16:32, 24:40] = 1.0
    g2.integrate(person, K, _c2w([0, 0, 0]), 1.0, lane='fast')
    p, _ = g2.cells([[0., 0., 1.0]]); p = int(p[0])
    assert g2.occupied().cpu().numpy()[p]
    g2.integrate(np.full((H, W), 3.0, np.float32), K, _c2w([0, 0, 0]), 2.0, lane='fast')
    assert not g2.occupied().cpu().numpy()[p]                     # a fast-lane transient clears


def test_fast_free_backoff_leaves_the_last_decimetres_before_the_surface_unknown():
    g = _grid()
    g.integrate(np.full((H, W), 2.0, np.float32), K, _c2w([0, 0, 0]), 1.0, lane='fast', free_backoff_m=.3)
    occ, free = g.occupied().cpu().numpy(), g.free().cpu().numpy()
    wall, _ = g.cells([[0., 0., 2.0]]); near, _ = g.cells([[0., 0., 1.85]]); far, _ = g.cells([[0., 0., 1.5]])
    assert occ[int(wall[0])] and not free[int(near[0])] and free[int(far[0])]   # 1.7-2.0 m left unknown, 1.5 m free


def test_command_cap_index_counts_from_the_first_translating_sample():
    from raum.planning.room_planner import _command_cap_index
    def tw(times, moving_from):
        rows = []
        for k, t in enumerate(times):
            c2w = np.eye(4); c2w[2, 3] = 0. if k < moving_from else .5 * (k - moving_from + 1)
            rows.append(dict(t=t, c2w=c2w.tolist()))
        return rows
    times = [0.5 * k for k in range(13)]                                        # 0 .. 6 s
    assert _command_cap_index(tw(times, 1), 2.5) == 6                           # moves from the start: t = 3.0 is past
    assert _command_cap_index(tw(times, 5), 2.5) == 10                          # 2 s turn first: cap counts from t = 2.0
    assert _command_cap_index(tw(times, 1), None) is None and _command_cap_index([], 2.5) is None
    assert _command_cap_index(tw(times, 1), 10.) is None                        # shorter than the cap
    assert _command_cap_index(tw(times, 13), 2.5) is None                       # a pure turn is never cut


def _floor_below_reference(g, point, radius_m=.1, max_drop_m=3.):
    """floor_below as it was before the per-revision CPU copy (2026-11-10): the occupied mask and every scalar read
    from the device per call."""
    import math
    import torch
    p = np.asarray(point, np.float64).reshape(3)
    r = int(math.ceil(radius_m / g.size))
    c = np.floor((p - g.origin.cpu().numpy()) / g.size).astype(int)
    if np.any(c < 0) or np.any(c >= g.dim.cpu().numpy()):
        return None
    x0, x1 = max(c[0] - r, 0), min(c[0] + r + 1, int(g.dim[0]))
    y0, y1 = max(c[1] - r, 0), min(c[1] + r + 1, int(g.dim[1]))
    z1 = int(c[2])
    z0 = max(z1 - int(math.ceil(max_drop_m / g.size)), 0)
    if z1 <= z0:
        return None
    occ = g.occupied().reshape(*[int(d) for d in g.dim])[x0:x1, y0:y1, z0:z1]
    where = torch.nonzero(occ.any(dim=0).any(dim=0), as_tuple=False)
    if len(where) == 0:
        return None
    return float(g.origin[2].item() + (int(where[-1, 0]) + z0 + 1) * g.size)


def test_floor_below_on_the_cached_cpu_mask_equals_the_per_call_device_version_and_follows_the_revision():
    g = _grid()
    rng = np.random.default_rng(3)
    for step in range(4):       # clutter at several heights, seen from several places; checked after every frame
        depth = rng.uniform(.6, 3.5, (H, W)).astype(np.float32)
        g.integrate(depth, K, _c2w(rng.uniform(-1., 1., 3), look=rng.normal(size=3)), 1.0 + step)
        points = np.vstack((rng.uniform(-4.3, 4.3, (300, 3)), [[0., 0., -4.0], [0., 0., 3.99], [3.99, -4.0, 0.]]))
        for radius, drop in ((.1, 3.), (.3, 3.), (.1, .5)):
            got = [g.floor_below(p, radius_m=radius, max_drop_m=drop) for p in points]
            want = [_floor_below_reference(g, p, radius, drop) for p in points]
            assert got == want                                   # exact: same cells, same float
        assert any(v is not None for v in got) and any(v is None for v in got)
        assert g._occupied_cpu_cache[0] == g.revision
