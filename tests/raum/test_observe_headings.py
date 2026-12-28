"""route_heading observe_safe_v1: yaw and pitch toward voxels the
coverage metric still counts as unobserved, with the direction of travel always inside the field of view (minus a
margin) while the vehicle translates, so a dynamic distractor on the path is seen in time."""
from types import SimpleNamespace

import numpy as np
import pytest

from test_route_headings import HFOV, MOTION, VFOV, camera, empty_view, route

from raum.planning import goal_actions as ga
from raum.planning import route_headings as rh

BAND_H = np.degrees(HFOV / 2 - rh.TRAVEL_MARGIN_RAD)
BAND_V = np.degrees(VFOV / 2 - rh.TRAVEL_MARGIN_RAD)


def travel_offsets(poses, step=.5):
    """Horizontal / vertical angle (deg) between each translating pose's optical axis and the direction to the pose
    ~step ahead; poses followed by no translation (in-place look-around pauses, the vehicle at rest) are skipped."""
    out = []
    positions = np.array([np.asarray(m)[:3, 3] for m in poses])
    arc = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))])
    for k in range(len(poses)):
        j = int(np.searchsorted(arc, arc[k] + step))
        if j >= len(poses) or arc[j] - arc[k] < .2 or np.linalg.norm(positions[min(k + 1, len(poses) - 1)] - positions[k]) < 1e-9:
            continue
        d = positions[j] - positions[k]
        f = np.asarray(poses[k])[:3, 2]
        yaw_off = np.degrees(rh._wrap(np.arctan2(f[1], f[0]) - np.arctan2(d[1], d[0])))
        pitch_off = np.degrees(np.arcsin(np.clip(f[2], -1, 1)) - np.arctan2(d[2], np.linalg.norm(d[:2])))
        out.append((yaw_off, pitch_off))
    return np.array(out)


def l_route(step=.05):
    """3 m along +x, then 3 m along +y (a 90 degree corner), every pose looking along +x."""
    points = [(x, 0., 1.) for x in np.arange(0., 3. + 1e-9, step)] + [(3., y, 1.) for y in np.arange(step, 3. + 1e-9, step)]
    poses = []
    for p in points:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = camera(0.), p
        poses.append(m)
    return poses


def test_wall_behind_never_pulls_the_camera_off_the_travel_direction():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[5:20, 32:38, 3:8] = True  # a block left-behind of the route (y 2.4-3.6 m, x -1 to 2 m)
    poses = route(4., 0.)
    old, old_receipt = rh.plan_route_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, w_ahead=.5)
    moving, moving_receipt = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                                      pauses=False)
    new, receipt = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV)
    for shaped, r in ((moving, moving_receipt), (new, receipt)):
        assert r['policy'] == 'observe_safe_v1' and r['samples'] > 3
        assert np.abs(np.array(r['travel_offsets_deg'])[:, 0]).max() <= BAND_H + 1e-6
        offsets = travel_offsets(shaped[:-12])  # the last 0.5 m blends to the goal view at rest
        assert np.abs(offsets[:, 0]).max() <= BAND_H + .5 and np.abs(offsets[:, 1]).max() <= BAND_V + .5
    # The block is only visible facing away from the travel direction: the inherited policy turns past the band while
    # moving; without pauses this policy credits none of it; with pauses it stops, looks back, and turns back.
    assert np.abs(travel_offsets(old[:-12])[:, 0]).max() > BAND_H and old_receipt['credited_voxels'] > 0
    assert moving_receipt['credited_voxels'] == 0 and moving_receipt['pause_count'] == 0 and len(moving) == len(poses)
    assert receipt['pause_count'] >= 1 and receipt['credited_voxels'] > 0 and receipt['pause_s_total'] > rh.PAUSE_SETTLE_S
    pause = receipt['pauses'][0]
    assert abs(pause['yaw_from_travel_deg']) > BAND_H and pause['extra_voxels'] >= rh.PAUSE_MIN_VOXELS
    assert len(new) == len(poses) + 2 * receipt['pause_count']
    positions = np.array([np.asarray(m)[:3, 3] for m in new])
    still = np.flatnonzero(np.linalg.norm(np.diff(positions, axis=0), axis=1) < 1e-12)
    assert len(still) == 2 * receipt['pause_count']  # out and back at one position per pause
    k = int(still[0])
    assert np.allclose(np.asarray(new[k])[:3, :3], np.asarray(new[k + 2])[:3, :3])  # back to the in-band view


def test_pauses_are_spaced_and_skipped_when_moving_pays():
    poses = route(6., 0.)
    _, empty = rh.plan_observe_headings(poses, empty_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV)
    assert empty['pause_count'] == 0 and empty['pause_s_total'] == 0.
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[:, 32:38, 3:8] = True  # a long wall to the left of the whole route
    _, receipt = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, prefix_s=12.)
    arcs = [row['arc_m'] for row in receipt['pauses']]
    assert all(b - a >= rh.PAUSE_SPACING_M - 1e-9 for a, b in zip(arcs, arcs[1:]))


def test_wall_ahead_left_is_looked_at_inside_the_band():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[25:35, 30:36, 3:8] = True  # a block ahead-left (x 3-5 m, y 2-3.2 m)
    poses = route(4., 0.)
    _, receipt = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV)
    assert receipt['credited_voxels'] > 0 and np.degrees(receipt['yaws_rad']).max() > 10.
    assert np.abs(np.array(receipt['travel_offsets_deg'])[:, 0]).max() <= BAND_H + 1e-6


def test_unobserved_ceiling_ahead_raises_the_pitch_within_the_band():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[22:30, 15:25, 12:15] = True  # ceiling patch 2.4-3.0 m high above x 2.4-4 m
    poses = route(5., 0.)
    _, receipt = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV)
    pitches = np.degrees(receipt['pitches_rad'])
    assert pitches.max() >= 14. and pitches.max() <= BAND_V + 1e-6
    assert np.abs(np.array(receipt['travel_offsets_deg'])[:, 1]).max() <= BAND_V + 1e-6
    _, level = rh.plan_route_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, w_ahead=.5)
    assert receipt['credited_voxels'] > level['credited_voxels']  # looking up sees more of it


def test_sharp_corner_safety_overrides_the_rate_cap():
    poses = l_route()
    shaped, receipt = rh.plan_observe_headings(poses, empty_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV)
    assert np.abs(np.array(receipt['travel_offsets_deg'])[:, 0]).max() <= BAND_H + 1e-6
    assert receipt['safety_overrides'] >= 1  # 90 deg within one 0.5 m sample exceeds the 25 deg/s cap
    assert receipt['travel_band_deg'] == [round(BAND_H, 2), round(BAND_V, 2)]


def test_observed_view_targets_surfaces_never_seen_within_range():
    shape = (4, 3, 2)
    occ = np.zeros(shape, bool)
    occ[0, 0, 0] = occ[1, 0, 0] = occ[2, 0, 0] = True
    observed = np.full(shape, np.inf)
    observed[0, 0, 0], observed[1, 0, 0] = 2., 9.  # seen from 2 m (observed), from 9 m only (not within 6 m)
    unexplored = np.zeros(shape, bool)
    unexplored[3, 2, 1] = True
    vm = SimpleNamespace(dim=np.array(shape), occ_mask=occ.ravel(), unexplored_mask=unexplored.ravel(),
                         valid_mask=np.ones(occ.size, bool), bbox=np.array([[0., 0., 0.], [.8, .6, .4]]), size=np.array(.2),
                         observed_range=observed.ravel())
    view = rh.observed_view(vm, 6.)
    assert view.surface_targets == 2 and view.unexplored[1, 0, 0] and view.unexplored[2, 0, 0]
    assert not view.unexplored[0, 0, 0] and view.unexplored[3, 2, 1]
    plain = rh.observed_view(SimpleNamespace(**{k: v for k, v in vars(vm).items() if k != 'observed_range'}), 6.)
    assert plain.unexplored.sum() == 1 and not hasattr(plain, 'surface_targets')


def test_planner_dispatches_the_policy_and_keeps_the_inherited_one(monkeypatch):
    assert ga.ROUTE_HEADINGS['gain_lookahead_v1'] == .5 and ga.ROUTE_HEADINGS['observe_safe_v1'] == .5
    p = object.__new__(ga.GoalActionPlanner)
    p.view_sweep, p._heading_view = 'none', None
    p.motion, p.max_execution_prefix_s, p.observed_range_m = MOTION, 6., 6.
    p._evidence = type('E', (), dict(voxel_map=object(), intrinsics_px=np.array([[415.7, 0, 319.5], [0, 415.7, 239.5], [0, 0, 1]]),
                                     resolution=(480, 640)))()
    built = []
    monkeypatch.setattr(rh, 'observed_view', lambda vm, r, gap='range_v1': built.append(('observed', r)) or empty_view())
    monkeypatch.setattr(rh.VoxelView, 'from_voxel_map', classmethod(lambda cls, vm: built.append(('plain', None)) or empty_view()))
    current = route(0., np.pi)[0]
    for policy, expected in (('observe_safe_v1', 'observed'), ('gain_lookahead_v1', 'plain')):
        p.route_heading, p._heading_view = policy, None
        _, _, projection, _ = p._exact_route(current, route(4., np.pi))
        assert projection['route_heading']['policy'] == policy and built[-1][0] == expected


def test_a_moving_start_obeys_the_rate_cap_and_a_rest_start_records_its_turn():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[25:35, 30:36, 3:8] = True  # ahead-left: worth turning toward
    poses = route(4., -np.radians(20.))   # camera starts 20 deg right of the travel direction
    reach = np.degrees(rh.RATE_CAP_RAD_S * rh.SAMPLE_M / MOTION.speed)
    _, moving = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                         start_at_rest=False, pauses=False)
    first = np.degrees(rh._wrap(moving['yaws_rad'][0] + np.radians(20.)))
    assert abs(first) <= reach + .01 and moving['start_turn_s'] == 0. and moving['start_at_rest'] is False
    _, rest = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, pauses=False)
    turned = abs(np.degrees(rh._wrap(rest['yaws_rad'][0] + np.radians(20.))))
    assert rest['start_turn_s'] == pytest.approx(np.radians(turned) / MOTION.yaw_rate, abs=1e-3)
    # Far outside the band at a moving start: safety moves the camera to the band edge despite the cap.
    _, far = rh.plan_observe_headings(route(4., np.radians(120.)), empty_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                      start_at_rest=False, pauses=False)
    assert far['safety_overrides'] >= 1 and abs(far['travel_offsets_deg'][0][0]) <= BAND_H + 1e-6


def test_pauses_and_samples_fit_the_issued_prefix_time():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[:, 32:38, 3:8] = True  # a long wall to the left of the whole route
    unexplored[:, 2:8, 3:8] = True    # and one to the right
    poses = route(6., 0.)
    for prefix in (3., 6.):
        _, r = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, prefix_s=prefix)
        travel = (r['samples'] - 1) * rh.SAMPLE_M / MOTION.speed
        assert travel + r['pause_s_total'] + r['start_turn_s'] <= prefix + 1e-6


def level_route(length, z, step=.05):
    poses = []
    for x in np.arange(0., length + 1e-9, step):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = camera(0.), (x, 0., z)
        poses.append(m)
    return poses


def floor_view(block=True):
    """empty_view with an occupied floor layer (z 0-0.2 m) and an unexplored block on it below the route (x 2-3 m)."""
    view = empty_view()
    view.occupied[:, :, 0] = True
    view._flat = np.ascontiguousarray(view.occupied).ravel()
    if block:
        view.unexplored[20:25, 18:22, 1:3] = True
    return view


def test_floor_below_reads_the_occupied_layer_under_the_vehicle():
    assert np.isclose(rh.floor_below(floor_view(), [0., 0., 2.8]), .1)
    assert rh.floor_below(empty_view(), [0., 0., 2.8]) is None


def test_height_pitch_policy_looks_further_down_only_where_no_person_reaches():
    poses = level_route(4., 2.8)
    _, band = rh.plan_observe_headings(poses, floor_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, pauses=False)
    _, high = rh.plan_observe_headings(poses, floor_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, pauses=False,
                                       pitch_policy='height_v1')
    band_pitch = np.array(band['travel_offsets_deg'])[:, 1]
    high_pitch = np.array(high['travel_offsets_deg'])[:, 1]
    assert band_pitch.min() >= -BAND_V - 1e-6
    limit = np.degrees(VFOV / 2 - rh.DOWN_MARGIN_RAD) + (2.8 - .1 - rh.PERSON_CLEAR_M) * np.degrees(rh.RELAX_RAD_PER_M)
    assert high['floor_z'] == pytest.approx(.1) and high_pitch.min() < -BAND_V - 1. and high_pitch.min() >= -limit - 1e-6
    assert np.array(high['travel_offsets_deg'])[:, 1].max() <= BAND_V + 1e-6  # the upward band is unchanged
    # Level flight at 1 m (below a standing person's height): only the 2 deg top margin, no height bonus.
    _, low = rh.plan_observe_headings(level_route(4., 1.), floor_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                      pauses=False, pitch_policy='height_v1')
    assert np.array(low['travel_offsets_deg'])[:, 1].min() >= -(np.degrees(VFOV / 2 - rh.DOWN_MARGIN_RAD)) - 1e-6
    with pytest.raises(ValueError, match='observe pitch policy'):
        rh.plan_observe_headings(poses, floor_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, pitch_policy='free')


def test_one_long_pause_policy_caps_pauses_and_skips_short_routes():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[5:45, 32:38, 3:8] = True  # a long block left of the whole route
    unexplored[5:45, 2:8, 3:8] = True    # and right of it
    poses = route(8., 0.)
    _, every = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV)
    _, one = rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                      pause_policy='one_long_v1')
    assert every['pause_count'] >= 1 and 1 <= one['pause_count'] <= rh.PAUSE_MAX_PER_ROUTE
    # A short route (a truncated prefix): the default still pauses, one_long_v1 does not.
    _, short_every = rh.plan_observe_headings(route(2., 0.), empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV)
    _, short = rh.plan_observe_headings(route(2., 0.), empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                        pause_policy='one_long_v1')
    assert short_every['pause_count'] >= 1 and short['pause_count'] == 0
    with pytest.raises(ValueError, match='observe pause policy'):
        rh.plan_observe_headings(poses, empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, pause_policy='x')
