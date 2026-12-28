"""route_heading: per-step camera yaw chosen by look-ahead and newly visible unexplored space."""
import numpy as np
import pytest

from raum.planning import goal_actions as ga
from raum.planning.route_headings import SAMPLE_M, VoxelView, _yaw_of, plan_route_headings
from raum.planning.routes import exact_route_components, route_duration
from raum.ports.motion import AgentMotionModel

MOTION = AgentMotionModel(speed=.5, yaw_rate=np.radians(60.), pitch_rate=np.radians(60.))
HFOV, VFOV = np.radians(75.), np.radians(60.)


def camera(yaw):
    """Level OpenCV c2w rotation in the z-up frame looking at ``yaw``."""
    f = np.array([np.cos(yaw), np.sin(yaw), 0.])
    right = np.cross(f, [0., 0., 1.])
    return np.stack([right, np.cross(f, right), f], axis=1)


def route(length, yaw, step=.05):
    """wp2path-like: dense poses along +x at height 1 m, every pose looking at ``yaw``."""
    poses = []
    for x in np.arange(0., length + 1e-9, step):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = camera(yaw), (x, 0., 1.)
        poses.append(m)
    return poses


def empty_view(unexplored=None):
    """10 x 8 x 3 m map, 0.2 m voxels, origin (-2, -4, 0); nothing occupied."""
    shape = (50, 40, 15)
    occupied = np.zeros(shape, bool)
    return VoxelView(occupied, np.zeros(shape, bool) if unexplored is None else unexplored, [-2., -4., 0.], [.2] * 3)


def yaws(poses):
    return np.array([_yaw_of(np.asarray(m)[:3, :3]) for m in poses])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def test_lookahead_turns_a_backward_camera_to_face_the_path():
    backward = route(4., np.pi)  # slerp of a backward current view and a backward goal view
    shaped, receipt = plan_route_headings(backward, empty_view(), MOTION, hfov_rad=HFOV, vfov_rad=VFOV, w_ahead=1.)
    assert np.allclose([m[:3, 3] for m in shaped], [m[:3, 3] for m in backward])  # positions unchanged
    assert np.allclose(np.asarray(shaped[-1]), np.asarray(backward[-1]))  # the goal view is kept
    along = yaws(shaped)[np.arange(len(shaped)) * .05 < 3.]
    assert np.abs(wrap(along)).max() < np.radians(1.)  # faces +x for the whole way (first in-place turn)
    assert receipt['samples'] == len(np.arange(0., 4. + 1e-9, SAMPLE_M))


def test_yaw_changes_respect_the_rate_cap_after_the_first_turn():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[15:25, 30:38, 3:8] = True  # a block to the left of x 1-3: the turn happens mid-route
    cap = np.radians(10.)
    _, receipt = plan_route_headings(route(4., 0.), empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                     w_ahead=.5, rate_cap=cap)
    steps = np.abs(np.diff(np.unwrap(receipt['yaws_rad'])))
    assert steps.max() > 0.  # it does turn
    assert np.all(steps <= cap * SAMPLE_M / MOTION.speed + 1e-3)  # receipt yaws are rounded to 1e-4


def test_gain_turns_toward_unexplored_space_once_then_back_to_the_path():
    unexplored = np.zeros((50, 40, 15), bool)
    unexplored[15:25, 30:38, 3:8] = True  # a block 2-4 m to the left (+y) of x 1-3
    shaped, receipt = plan_route_headings(route(4., 0.), empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                          w_ahead=.5)
    chosen = np.degrees(wrap(np.array(receipt['yaws_rad'])))
    assert chosen.max() > 30.  # turned left toward the block
    assert receipt['credited_voxels'] > 0
    assert abs(chosen[-2]) < 20.  # looks ahead again once the block is credited
    # Look-ahead only never leaves the path for the block.
    _, ahead = plan_route_headings(route(4., 0.), empty_view(unexplored), MOTION, hfov_rad=HFOV, vfov_rad=VFOV,
                                   w_ahead=1.)
    assert np.abs(np.degrees(wrap(np.array(ahead['yaws_rad'][:-1])))).max() < 1.


def test_walls_hide_unexplored_space():
    shape = (50, 40, 15)
    occupied, unexplored = np.zeros(shape, bool), np.zeros(shape, bool)
    unexplored[15:25, 30:38, 3:8] = True
    occupied[:, 27, :] = True  # wall at y 1.4-1.6 between the route and the block
    view = VoxelView(occupied, unexplored, [-2., -4., 0.], [.2] * 3)
    _, receipt = plan_route_headings(route(4., 0.), view, MOTION, hfov_rad=HFOV, vfov_rad=VFOV, w_ahead=.5)
    assert receipt['credited_voxels'] == 0


def test_planner_option_shapes_exact_routes_and_keeps_the_ranking_cost():
    p = object.__new__(ga.GoalActionPlanner)
    p.view_sweep, p.route_heading, p._heading_view = 'none', 'lookahead_v1', None
    p.motion, p.max_execution_prefix_s = MOTION, 6.
    voxel_map = object()
    p._evidence = type('E', (), dict(voxel_map=voxel_map, intrinsics_px=np.array([[415.7, 0, 319.5], [0, 415.7, 239.5], [0, 0, 1]]),
                                     resolution=(480, 640)))()
    view = empty_view()
    VoxelView_from = VoxelView.from_voxel_map
    try:
        VoxelView.from_voxel_map = classmethod(lambda cls, vm: view)
        current = route(0., np.pi)[0]
        backward = route(4., np.pi)
        _, action, projection, duration = p._exact_route(current, backward)
    finally:
        VoxelView.from_voxel_map = VoxelView_from
    assert duration == pytest.approx(route_duration(current, backward, MOTION))
    assert projection['route_heading']['policy'] == 'lookahead_v1'
    assert action.to_dict() != exact_route_components(current, backward, MOTION, 6.)[1].to_dict()
    with pytest.raises(ValueError, match='route_heading must be one of'):
        ga.GoalActionPlanner(route_heading='spin')
    with pytest.raises(ValueError, match='choose one'):
        ga.GoalActionPlanner(route_heading='lookahead_v1', view_sweep='stop_pan_v1')


def test_embodiment_angle_limits_bound_turn_rate_and_pitch():
    slow = AgentMotionModel(speed=.5, yaw_rate=np.radians(10.), pitch_rate=np.radians(60.))
    _, receipt = plan_route_headings(route(4., np.pi / 2), empty_view(), slow, hfov_rad=HFOV, vfov_rad=VFOV, w_ahead=1.)
    assert receipt['rate_cap_rad_s'] == pytest.approx(np.radians(10.))  # below the 25 deg/s perception cap
    assert np.all(np.abs(np.diff(np.unwrap(receipt['yaws_rad'])[1:])) <= np.radians(10.) * SAMPLE_M / slow.speed + 1e-3)
    # A route looking 50 deg down (wp2path from a steep goal view) stays inside a declared range.
    limited = AgentMotionModel(speed=.5, yaw_rate=np.radians(60.), pitch_rate=np.radians(60.),
                               pitch_range=(np.radians(-30.), np.radians(30.)))
    steep = route(4., 0.)
    down = np.radians(-50.)
    for m in steep:
        f = np.array([np.cos(down), 0., np.sin(down)])
        right = np.cross(f, [0., 0., 1.]); right /= np.linalg.norm(right)
        m[:3, :3] = np.stack([right, np.cross(f, right), f], axis=1)
    shaped, _ = plan_route_headings(steep, empty_view(), limited, hfov_rad=HFOV, vfov_rad=VFOV, w_ahead=1.)
    elevations = np.degrees(np.arcsin(np.clip([m[2, 2] for m in shaped[:-1]], -1, 1)))
    assert elevations.min() >= -30. - 1e-6


def test_joint_admission_scores_goal_and_path_gain_in_the_goal_units():
    row = dict(gain=200000., projection=dict(route_heading=dict(credited_voxels=40)))
    assert ga.admission_score(row, 4., 'first_feasible_v1') == dict(score=40000.)
    joint = ga.admission_score(row, 4., 'joint_path_v1')
    assert joint == dict(score=pytest.approx((200000. + 1000. * 40) / 5.), goal_only_score=40000., path_gain_voxels=40)
    # A plain (slerp) route has no path gain: joint reduces to the goal score.
    assert ga.admission_score(dict(gain=200000.), 4., 'joint_path_v1')['score'] == 40000.
