"""catalog_ranking joint_path_v1: the goal process re-ranks top goals by goal + path gain."""
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning import goal_actions as ga
from raum.planning.route_headings import VoxelView
from raum.ports.motion import AgentMotionModel

MOTION = AgentMotionModel(speed=.5, yaw_rate=np.radians(60.), pitch_rate=np.radians(60.))
LEVEL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])  # OpenCV camera looking along +x (z up)


def pose(x, y):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = LEVEL, (x, y, 1.)
    return m


def planner(unexplored):
    p = object.__new__(ga.GoalActionPlanner)
    p.route_heading, p.max_execution_prefix_s, p.motion = 'gain_lookahead_v1', 6., MOTION
    p._evidence = SimpleNamespace(current_pose=pose(0., 0.))
    p._catalog_phases = SimpleNamespace(call=lambda name, fn, *args: fn(*args))
    p._check_recovery_deadline = lambda phase: None
    view = VoxelView(np.zeros((60, 60, 15), bool), unexplored, [-2., -6., 0.], [.2] * 3)
    p._heading_inputs = lambda: (view, np.radians(75.), np.radians(60.), None)

    def paths(current, xyz):  # straight cell paths along the planner grid; (9, 9) is unreachable
        out, lengths = [], []
        for target in xyz:
            if np.allclose(target[:2], (9., 9.)):
                out.append([]); lengths.append(float('inf')); continue
            n = int(np.ceil(np.linalg.norm(target[:2]) / .2)) + 1
            out.append([tuple(np.floor((np.linspace(0, 1, n)[:, None] * target - [-2., -6., 0.]) / .2)[i].astype(int)) for i in range(n)])
            lengths.append(float(np.linalg.norm(target[:2])))
        return out, lengths

    def native_route(current, rotation, cells):  # dense poses along the cells, goal rotation at the end
        xyz = np.asarray(cells, float) * .2 + np.array([-2., -6., 0.]) + .1
        route = []
        for point in np.linspace(xyz[0], xyz[-1], max(2, int(np.linalg.norm(xyz[-1] - xyz[0]) / .05))):
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = LEVEL, (point[0], point[1], 1.)
            route.append(m)
        route[-1][:3, :3] = rotation
        return route

    p._compiled_paths, p._native_route = paths, native_route
    return p


def goal(gid, x, y, gain):
    return dict(goal_id=gid, target_pose_c2w_cv=pose(x, y).tolist(), gain=gain, priority_class='frontier',
                position_id=0, heading_id=0)


def test_path_views_reorder_the_top_goals_and_keep_the_rest():
    unexplored = np.zeros((60, 60, 15), bool)
    unexplored[30:40, 45:55, 3:8] = True  # x 4-6, y 3-5: beyond view range of the start, beside goal b's route
    p = planner(unexplored)
    goals = [goal('a', -1.5, 0., 30000.), goal('b', 6., 1., 20000.), goal('c', 9., 9., 25000.)]
    goals += [goal('t%d' % i, -1., -1. - .2 * i, 100.) for i in range(ga.CATALOG_JOINT_TOP)]  # away from the block
    ranked, receipt = p._joint_rank_goals(goals)
    order = [g['goal_id'] for g in ranked]
    assert order[0] == 'b' and order.index('b') < order.index('a')  # b's route sees the block on the way
    assert receipt['unreachable'] == 1 and order.index('c') == receipt['scored']  # unreachable follows the scored
    assert order[ga.CATALOG_JOINT_TOP:] == [g['goal_id'] for g in goals[ga.CATALOG_JOINT_TOP:]]  # the rest unchanged
    b = ranked[0]
    assert b['catalog_path_voxels'] > 0 and b['catalog_joint_score'] == pytest.approx(
        (20000. + ga.EXPLORE_WEIGHT * b['catalog_path_voxels']) / (1. + b['catalog_route_s']), rel=1e-3)  # route_s is rounded to ms
    assert next(g for g in ranked if g['goal_id'] == 'a')['catalog_path_voxels'] == 0
    for g in ranked:  # still goals, never actions (validate_goal_batch's rule)
        assert not {'action', 'feasible', 'full_execution_s', 'native_path_se3'} & set(g)


def test_planner_option_requires_its_inputs():
    with pytest.raises(ValueError, match='catalog_ranking must be one of'):
        ga.GoalActionPlanner(catalog_ranking='best')
    with pytest.raises(ValueError, match='joint_path_v1 catalogs need'):
        ga.GoalActionPlanner(catalog_ranking='joint_path_v1', route_heading='gain_lookahead_v1', goal_candidates='global')


def test_agent_sends_the_catalog_options_to_the_goal_process(tmp_path):
    from raum.agent import build
    from test_planner_admission import prepared_planner, recipe, started_init
    options = dict(route_heading='gain_lookahead_v1', path_search='compiled_dijkstra_v1', catalog_ranking='joint_path_v1')
    agent = build(recipe(tmp_path, **options))
    original = agent._goal_worker
    try:
        assert '-catalog_joint_path_v1' in agent.info().name
        prepared_planner(agent)
        init = started_init(agent)
        assert {k: init['goal_options'][k] for k in options} == options
    finally:
        agent._goal_worker = original
        agent.planner = agent.maps = None
        agent.close_streaming()
        agent.close_planning()
    with pytest.raises(ValueError, match='joint_path_v1 catalogs need'):
        build(recipe(tmp_path, 'bad', catalog_ranking='joint_path_v1', route_heading='slerp_v1'))  # the recipe opts in; break one input
