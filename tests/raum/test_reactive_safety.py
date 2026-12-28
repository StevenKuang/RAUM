"""reactive_v1 contracts: the execution monitor's geometry and the admission's body clearance."""
import numpy as np
import torch
import pytest

from raum.planning import navigation as nav
from raum.planning import reactive_safety as RS
from tests.raum.test_local_obstacle_safety import cell, header, mask, populated


def straight(x0, x1, duration=2., n=5):
    return [dict(t=duration * i / (n - 1), c2w=np.block([[np.eye(3), np.array([[x0 + (x1 - x0) * i / (n - 1)], [0.], [1.]])],
                                                         [np.zeros((1, 3)), np.ones((1, 1))]]).tolist())
            for i in range(n)]


def wall(x, count=50):
    """A patch of depth points across the path at x."""
    y, z = np.meshgrid(np.linspace(-.2, .2, 10), np.linspace(.8, 1.2, count // 10))
    return np.column_stack((np.full(y.size, x), y.ravel(), z.ravel()))


def test_depth_points_back_project_into_the_plan_frame():
    depth = np.full((8, 8), 2., np.float32)
    depth[0, 0] = 0.  # invalid
    gravity = np.eye(4)
    gravity[:3, 3] = [1., 0., 0.]
    points = RS.depth_points(depth, [4., 4., 4., 4.], np.eye(4), gravity)
    assert len(points) == 63 and np.allclose(points[:, 2], 2.)
    centre = points[np.argmin(np.linalg.norm(points[:, :2] - [1., 0.], axis=1))]
    assert np.allclose(centre, [1., 0., 2.])


def test_horizon_samples_follow_the_timed_plan_and_its_interruption():
    world = straight(0., 1., duration=2.)
    samples = RS.horizon_samples(world, tau=.5, horizon_s=1.)
    assert np.isclose(samples[0, 0], .25) and np.isclose(samples[-1, 0], .75)
    assert np.all(np.diff(samples[:, 0]) <= RS.SAMPLE_STEP_M + 1e-9)
    held = RS.horizon_samples(world, tau=.5, horizon_s=1., end_s=.6)
    assert np.isclose(held[-1, 0], .3)


def test_check_brakes_on_an_approached_obstacle_only():
    samples = RS.horizon_samples(straight(0., 1.), tau=0., horizon_s=2.)
    ahead = RS.check(wall(.9), samples, .255)
    assert ahead['brake'] and ahead['points_within'] >= RS.MIN_POINTS
    far = RS.check(wall(1.5), samples, .255)
    assert not far['brake'] and far['points_within'] == 0
    few = RS.check(wall(.9)[:RS.MIN_POINTS - 1], samples, .255)
    assert not few['brake']
    # Already next to a surface behind it and flying away: never braked.
    behind = RS.check(wall(-.1), samples, .255)
    assert not behind['brake']
    assert not RS.check(np.zeros((0, 3)), samples, .255)['brake']


def test_in_view_share_of_the_horizon():
    samples = RS.horizon_samples(straight(0., 1.), tau=0., horizon_s=2.)
    # A camera behind the path looking along +x sees it; one looking along -x does not.
    look_x = np.eye(4)
    look_x[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]  # camera z -> world +x
    look_x[:3, 3] = [-1., 0., 1.]
    assert RS.in_view(samples, [100., 100., 50., 50.], look_x, np.eye(4), (100, 100)) == 1.
    back = look_x.copy()
    back[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    assert RS.in_view(samples, [100., 100., 50., 50.], back, np.eye(4), (100, 100)) == 0.


def test_body_clearance_refuses_a_route_grazing_a_recent_hit():
    ledger = populated()  # hit cell (3, 3, 2)
    route = [[-2.5, -.5, 2.5], [1.5, -.5, 2.5]]  # passes the cells next to it, never through it
    centre = ledger.check_route(route, mask(), header(), 1.02)
    assert centre['admitted']
    body = ledger.check_route(route, mask(), header(), 1.02, body_cells=1)
    assert not body['admitted'] and body['reason'] == 'recent_local_hit_body_clearance'
    assert body['physical_body_clearance'] is True and cell() in body['body_conflict_cell_ids']


def test_body_clearance_refuses_a_route_grazing_a_native_occupied_cell():
    ledger = populated(hits=())
    route = [[-2.5, -.5, 2.5], [1.5, -.5, 2.5]]
    occupied = mask(cell())  # next to the route, outside the start block
    assert ledger.check_route(route, occupied, header(), 1.02)['admitted']
    body = ledger.check_route(route, occupied, header(), 1.02, body_cells=1)
    assert not body['admitted'] and body['reason'] == 'native_occupied_body_clearance'
    assert body['body_native_conflict_count'] == 1 and body['body_local_conflict_count'] == 0


def test_body_clearance_lets_the_vehicle_leave_a_hit_next_to_its_start():
    ledger = populated()
    leave = [[.5, -.5, 2.5], [-2.5, -.5, 2.5]]  # starts in a cell next to the hit
    assert ledger.check_route(leave, mask(), header(), 1.02, body_cells=1)['admitted']
    with pytest.raises(ValueError, match='body_cells'):
        ledger.check_route(leave, mask(), header(), 1.02, body_cells=3)


def test_body_ring_excludes_the_route_and_respects_the_grid():
    dim = (6, 6, 6)
    cells = np.array([int(np.ravel_multi_index((0, 0, 0), dim))])
    ring, start = nav.body_ring(cells, dim, 1, [-2.5, -2.5, .5], np.array([-3., -3., 0.]), np.ones(3))
    assert len(ring) == 7 and cells[0] not in ring and len(start) == 8


class FakeAgent:
    """The host's monitor with a fixed running plan and a fixed depth."""
    execution_monitor = 'latest_depth_v1'
    _declared_body_radius_m, _declared_contact_margin_m = .15, .005

    def __init__(self, depth=None, error=None, age=.3):
        import time
        self.context = dict(epoch_monotonic_s=time.monotonic() - 10.)
        self._motion_current = dict(world=straight(0., 1., duration=2.), started_s=10., gravity=np.eye(4), gauge=('g',))
        self.records, self._depth, self._error, self._age = [], depth, error, age

    def _motion_running(self):
        return True

    def _monitor_depth(self, gauge):
        if self._error:
            raise ValueError(self._error)
        return dict(self._depth, time_s=10. - self._age)

    def _record(self, receipt):
        self.records.append(receipt)


def camera_depth(distance):
    """A camera at the path's start looking along +x at a wall `distance` ahead."""
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    pose[:3, 3] = [0., 0., 1.]
    return dict(kind='frontend_local', source_id='s', depth=np.full((40, 40), distance, np.float32), depth_valid=None,
                pose_c2w_cv=pose, intrinsics_px=[40., 40., 20., 20.])


def test_host_monitor_brakes_on_conflict_stale_or_missing_depth_only():
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    request = dict(request_id='r')
    clear = FakeAgent(camera_depth(3.))
    assert not Agent._execution_monitor(clear, request)
    assert clear.records[-1]['in_view'] == 1. and clear.records[-1]['brake'] is False
    blocked = FakeAgent(camera_depth(.6))
    assert Agent._execution_monitor(blocked, request) and blocked.records[-1]['reason'] == 'depth_conflict'
    stale = FakeAgent(camera_depth(3.), age=RS.MAX_DEPTH_AGE_S + .5)
    assert Agent._execution_monitor(stale, request) and stale.records[-1]['reason'] == 'stale_depth'
    missing = FakeAgent(error='no authenticated same-gauge local-depth operand')
    assert Agent._execution_monitor(missing, request) and missing.records[-1]['reason'].startswith('no_depth')


def test_planner_options_never_carry_the_host_only_monitor():
    import inspect
    from raum.planning.goal_actions import GoalActionPlanner
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    source = inspect.getsource(Agent.planner_class)
    assert "options['execution_monitor']" not in source and "options['local_body_clearance']" in source
    assert 'local_body_clearance' in inspect.signature(GoalActionPlanner.__init__).parameters


class FakeRoute:
    """RoomOnlinePolicy._truncate_route's planner surface: a straight 5 m route and an exact (untimed) projection."""
    _local_safety_header = dict(origin=np.array([-1., -1., -1.]), size=np.full(3, .2), dim=np.array([50, 20, 20]))

    def _exact_route(self, current, route):
        return np.asarray(route), SimpleAction(), None, float(len(route))

    def _route_is_free(self, matrices):
        return True


class SimpleAction:
    def to_dict(self):
        return {}


def poses(xs):
    out = []
    for x in xs:
        m = np.eye(4)
        m[0, 3] = x
        out.append(m)
    return out


def test_truncation_stops_short_of_the_first_conflict_and_rechecks():
    from raum.planning.room_planner import RoomOnlinePolicy, TRUNCATE_BACKOFF_M
    route = poses(np.arange(1, 51) * .1)  # 0.1 .. 5.0 m along x
    conflict = int(np.ravel_multi_index((20, 5, 5), (50, 20, 20)))  # cell x 3.0-3.2 m
    refused = dict(admitted=False, reason='recent_local_hit_body_clearance', body_conflict_cell_ids=[conflict])
    checked = []

    def local_check(matrices, projection):
        checked.append(float(np.asarray(matrices)[-1, 0, 3]))
        return dict(admitted=bool(np.asarray(matrices)[:, 0, 3].max() < 2.7))
    out = RoomOnlinePolicy._truncate_route(FakeRoute(), np.eye(4), route, None, local_check, refused)
    assert out is not None
    receipt = out[-1]
    first = receipt['first_conflict_m']
    assert receipt['admitted'] and 2.75 <= first <= 2.95  # the first pose within 1.5 cells of the conflict cell
    assert abs(checked[0] - (first - TRUNCATE_BACKOFF_M)) <= .1 + 1e-9  # first try: backed off from it
    assert receipt['length_m'] <= first - TRUNCATE_BACKOFF_M + 1e-9 and out[0][:, 0, 3].max() < 2.7
    # Nothing short enough passes: no truncation.
    assert RoomOnlinePolicy._truncate_route(FakeRoute(), np.eye(4), route, None,
                                            lambda m, p: dict(admitted=False), refused) is None


def test_look_before_you_go_brakes_on_an_unseen_route_only_in_v2():
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    side = camera_depth(3.)
    side['pose_c2w_cv'] = side['pose_c2w_cv'].copy()
    side['pose_c2w_cv'][:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # camera z -> world +y: the route (+x) is unseen
    v1 = FakeAgent(side)
    assert not Agent._execution_monitor(v1, dict(request_id='r')) and v1.records[-1]['in_view'] == 0.
    v2 = FakeAgent(side)
    v2.execution_monitor = 'latest_depth_v2'
    assert Agent._execution_monitor(v2, dict(request_id='r')) and v2.records[-1]['reason'] == 'route_unseen'
    seen = FakeAgent(camera_depth(3.))
    seen.execution_monitor = 'latest_depth_v2'
    assert not Agent._execution_monitor(seen, dict(request_id='r'))


def turn_then_go(turn_s=1., duration=3., n=31):
    """At rest at the origin (an in-place start turn) until turn_s, then 1 m along +x."""
    world = []
    for i in range(n):
        t = duration * i / (n - 1)
        x = 0. if t <= turn_s else (t - turn_s) / (duration - turn_s)
        m = np.eye(4)
        m[:3, 3] = [x, 0., 1.]
        world.append(dict(t=t, c2w=m.tolist()))
    return world


def test_time_to_departure_and_far_view():
    world = turn_then_go()
    assert RS.time_to_departure(world, .1) == pytest.approx(1.0, abs=.11)
    assert RS.time_to_departure(straight(0., 0.), 0.) == np.inf
    samples = RS.horizon_samples(world, .1, horizon_s=1.5)
    side = camera_depth(3.)['pose_c2w_cv'].copy()
    side[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    # Samples at the camera are never in view: only the far ones count.
    assert RS.in_view(samples, [40., 40., 20., 20.], camera_depth(3.)['pose_c2w_cv'], np.eye(4), (40, 40),
                      min_distance_m=RS.MIN_VIEW_M) == 1.
    assert RS.in_view(samples[:3], [40., 40., 20., 20.], side, np.eye(4), (40, 40), min_distance_m=RS.MIN_VIEW_M) is None


def test_v3_defers_the_unseen_brake_while_turning_in_place():
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    import time
    side = camera_depth(3.)
    side['pose_c2w_cv'] = side['pose_c2w_cv'].copy()
    side['pose_c2w_cv'][:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # looking along +y; the route goes +x
    turning = FakeAgent(side)
    turning.execution_monitor = 'latest_depth_v3'
    turning._motion_current = dict(world=turn_then_go(), started_s=10., gravity=np.eye(4), gauge=('g',))
    turning.context['epoch_monotonic_s'] = time.monotonic() - 10.1  # tau 0.1: 0.9 s of turning left
    assert not Agent._execution_monitor(turning, dict(request_id='r'))
    assert turning.records[-1]['departs_in_s'] > RS.DEPART_DEFER_S
    leaving = FakeAgent(side, age=.3)
    leaving.execution_monitor = 'latest_depth_v3'
    leaving._motion_current = dict(world=turn_then_go(), started_s=10., gravity=np.eye(4), gauge=('g',))
    leaving.context['epoch_monotonic_s'] = time.monotonic() - 10.7  # tau 0.7: departs in 0.3 s, route unseen
    leaving._depth_time = 10.4
    assert Agent._execution_monitor(leaving, dict(request_id='r')) and leaving.records[-1]['reason'] == 'route_unseen'


def test_native_only_body_clearance_ignores_recent_hits_beside_the_route():
    ledger = populated()  # hit cell (3, 3, 2) next to the route
    route = [[-2.5, -.5, 2.5], [1.5, -.5, 2.5]]
    assert not ledger.check_route(route, mask(), header(), 1.02, body_cells=1)['admitted']
    assert ledger.check_route(route, mask(), header(), 1.02, body_cells=1, body_local=False)['admitted']
    native = ledger.check_route(route, mask(cell()), header(), 1.02, body_cells=1, body_local=False)
    assert not native['admitted'] and native['reason'] == 'native_occupied_body_clearance'
    # A hit on the centre line still refuses the route.
    through = [[-2.5, .5, 2.5], [1.5, .5, 2.5]]
    assert ledger.check_route(through, mask(), header(), 1.02, body_cells=1, body_local=False)['reason'] == \
        'recent_local_hit_route_supercover'



class FakeVoxels:
    """A 0.2 m grid with a traversable set of cells."""
    def __init__(self, free):
        self.size = torch.tensor([.2, .2, .2])
        self.graph = type('G', (), {'dense_graph': set(free)})()

    def xyz_2_index(self, xyz):
        return torch.floor(xyz / self.size).long()


class ArcAgent:
    _declared_body_radius_m = .15
    IDLE_TURN_RAD, IDLE_TURN_STEPS, ARC_TURN_CHECK_SAMPLES = np.radians(25.), 3, 12

    def __init__(self):
        self.records = []

    def _record(self, r):
        self.records.append(r)


def level_camera(yaw=0.):
    """OpenCV c2w in the z-up planner frame looking horizontally at yaw."""
    f = np.array([np.cos(yaw), np.sin(yaw), 0.])
    right = np.cross(f, [0., 0., 1.])
    m = np.eye(4)
    m[:3, :3] = np.stack([right, np.cross(f, right), f], axis=1)
    m[:3, 3] = [1.1, 1.1, 1.1]
    return m


def test_arc_turn_orbits_a_pivot_behind_the_camera_and_moves_it_to_its_left():
    import torch  # noqa: F401
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    agent = ArcAgent()
    agent._arc_turn_free = Agent._arc_turn_free.__get__(agent)
    current = level_camera()
    steps = np.arange(1, 4) / 3
    evidence = type('E', (), {'voxel_map': FakeVoxels({(x, y, 5) for x in range(10) for y in range(10)})})()
    action = Agent._arc_turn_waypoints(agent, evidence, current, 0., steps, dict(request_id='r'))
    w = np.array(action.to_dict()['waypoints'])
    phi = np.radians(25.)
    # Camera frame (x right, y down, z forward): left and back, level, on the body-diameter circle.
    assert np.allclose(w[-1, :3], [-.15 * np.sin(phi), 0., .15 * (np.cos(phi) - 1.)], atol=1e-9)
    assert np.allclose(w[:, 3], phi * steps) and agent.records[-1]['policy'] == 'arc_turn_v1'
    assert np.isclose(agent.records[-1]['translation_m'], 2 * .15 * np.sin(phi / 2))
    # An arc leaving the start cell into a non-traversable one refuses (the in-place turn stands); staying in the
    # start cell is allowed.
    edge = current.copy()
    edge[:3, 3] = [1.15, 1.19, 1.1]  # the turn moves the camera +y (its left) across the cell border at 1.2
    blocked = type('E', (), {'voxel_map': FakeVoxels({(5, 5, 5)})})()
    assert Agent._arc_turn_waypoints(agent, blocked, edge, 0., steps, dict(request_id='r')) is None
    assert agent.records[-1]['event'] == 'arc_turn_refused'


def test_arc_turn_nose_direction_survives_a_camera_looking_straight_down():
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    agent = ArcAgent()
    agent._arc_turn_free = Agent._arc_turn_free.__get__(agent)
    down = np.eye(4)
    # Looking straight down (optical axis -z), image up (-y) along +x: the nose points +x.
    down[:3, :3] = np.stack([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]], axis=1)
    down[:3, 3] = [1.1, 1.1, 1.1]
    evidence = type('E', (), {'voxel_map': FakeVoxels({(x, y, 5) for x in range(10) for y in range(10)})})()
    action = Agent._arc_turn_waypoints(agent, evidence, down, 0., np.arange(1, 4) / 3, dict(request_id='r'))
    assert action is not None
    final = down[:3, :3] @ np.array(action.to_dict()['waypoints'][-1][:3]) + down[:3, 3]
    phi = np.radians(25.)
    # The pivot is 0.15 m behind the nose (-x); turning left (+y) on the circle.
    assert np.allclose(final, [1.1 - .15 + .15 * np.cos(phi), 1.1 + .15 * np.sin(phi), 1.1], atol=1e-9)



def test_decision_agent_binds_the_arc_turn_helpers():
    """M4-arc attempt01 failed: the goal process's _DecisionAgent ran _idle_action without its arc helpers."""
    from raum.policy.goal_process import _DecisionAgent
    assert {'_arc_turn_waypoints', '_arc_turn_free', '_idle_action'} <= set(_DecisionAgent.METHODS)
    assert 'ARC_TURN_CHECK_SAMPLES' in _DecisionAgent.CONSTANTS


def test_decision_agent_runs_the_arc_idle_turn():
    from raum.policy.goal_process import _DecisionAgent
    owner = type('O', (), {})()
    options = dict(goal_map_policy='exact_map_v1', goal_refusal_memory='none', attitude_guard='none',
                   idle_policy='arc_turn_v1')
    agent = _DecisionAgent(owner, options, (-1.5, .4), body_radius_m=.15)
    agent._record = lambda r: None
    current = level_camera()
    evidence = type('E', (), {'voxel_map': FakeVoxels({(x, y, 5) for x in range(10) for y in range(10)})})()
    action = agent._arc_turn_waypoints(evidence, current, 0., np.arange(1, 4) / 3, dict(request_id='r'))
    assert action is not None and len(action.to_dict()['waypoints']) == 3



def test_band_goal_heights_add_high_views_below_the_ceiling():
    from raum.planning import room_planner as rp
    floor, ceiling = 0., 2.6
    assert rp.room_column_heights(0, .7, floor, ceiling) == (.7, .5)
    assert rp.room_column_heights(1, .7, floor, ceiling) == (.7, .5)
    high = ceiling - rp.MIN_CEILING_CLEARANCE_M - rp.HIGH_VIEW_BELOW_M
    assert rp.room_column_heights(0, .7, floor, ceiling, 'band_v1') == (.7, high)
    assert rp.room_column_heights(1, .7, floor, ceiling, 'band_v1') == (.7, .5)  # every other position keeps the low view
    # A low ceiling never pushes the high view below the low one.
    assert rp.room_column_heights(0, .7, floor, .9, 'band_v1') == (.7, .5)
    with pytest.raises(ValueError, match='goal_heights'):
        rp.room_column_heights(0, .7, floor, ceiling, 'tall')



class LockupAgent:
    LOCKUP_STREAK, LOCKUP_ESCAPE_M, LOCKUP_NEAR_M = 2, .4, 1.

    def __init__(self, policy):
        from raum.policy.goal_actions import RaumGoalActionAgent as Agent
        self.contact_recovery, self._lockup_streak, self.records = policy, 0, []
        self.LOCKUP_V2_REASONS = Agent.LOCKUP_V2_REASONS

    def _record(self, r):
        self.records.append(r)


def test_lockup_v2_counts_every_blocking_refusal_v1_only_local_hits():
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    catalog = dict(room_choice=dict(selected_row=None), rows=[
        dict(rejection='recent_local_hit_route_supercover'), dict(rejection='native smoothed route leaves free graph')])
    v1, v2 = LockupAgent('lockup_escape_v1'), LockupAgent('lockup_escape_v2')
    Agent._note_lockup(v1, catalog)
    Agent._note_lockup(v2, catalog)
    assert v1._lockup_streak == 0 and v2._lockup_streak == 1


def test_lockup_escape_v2_keeps_body_clearance_to_the_map():
    """Boxed in: recent hits on the +x side (a table edge), a map-occupied cell on the -x side two cells away; v1
    escapes toward -x (no hit there), v2 refuses that direction (its last samples graze the occupied cell) and takes
    a side direction instead."""
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    dim = (20, 20, 10)
    grid = dict(bounds=[[0., 0., 0.], [4., 4., 2.]], effective_size_m=.2, dimensions=list(dim))
    hits = [int(np.ravel_multi_index((11, 10, 5), dim))]
    occupied = np.zeros(int(np.prod(dim)), bool)
    occupied[np.ravel_multi_index((7, 10, 5), dim)] = True
    planner = type('P', (), {})()
    planner._local_obstacle_ledger = type('L', (), {'cell_ids': hits})()
    planner._local_safety_native_occupied = occupied
    planner._committed_goal = None
    pose = np.eye(4)
    pose[:3, :3] = np.stack([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]], axis=1)  # level camera looking +x
    pose[:3, 3] = [2.1, 2.1, 1.1]
    evidence = type('E', (), {'occupancy_grid': grid, 'gravity_transform': np.eye(4)})()
    pin = type('Pin', (), {'pose_context': {'T_world_camera': pose}})()
    chosen = {}
    for policy in ('lockup_escape_v1', 'lockup_escape_v2'):
        agent = LockupAgent(policy)
        agent._lockup_streak = 2
        action = Agent._lockup_escape(agent, evidence, pin, dict(request_id='r'), planner)
        assert action is not None
        chosen[policy] = np.round(agent.records[-1]['planner_direction'], 3).tolist()
    assert chosen['lockup_escape_v1'] == [-1., 0., 0.]
    assert chosen['lockup_escape_v2'] != [-1., 0., 0.]


def test_decision_agent_takes_the_lockup_escape():
    from raum.policy.goal_process import _DecisionAgent
    options = dict(goal_map_policy='exact_map_v1', goal_refusal_memory='none', attitude_guard='none',
                   idle_policy='level_turn_v2', contact_recovery='lockup_escape_v2')
    agent = _DecisionAgent(type('O', (), {})(), options, (-1.5, .4))
    assert agent.contact_recovery == 'lockup_escape_v2' and 'LOCKUP_V2_REASONS' in _DecisionAgent.CONSTANTS
    options['contact_recovery'] = 'reverse_v1'
    assert _DecisionAgent(type('O', (), {})(), options, (-1.5, .4)).contact_recovery == 'none'



def test_lockup_escape_v2_moves_down_from_under_a_ceiling():
    """Hits all around at the camera's height and a ceiling of occupied cells just above: v2 escapes downward."""
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    dim = (20, 20, 10)
    grid = dict(bounds=[[0., 0., 0.], [4., 4., 2.]], effective_size_m=.2, dimensions=list(dim))
    hits = [int(np.ravel_multi_index((10 + dx, 10 + dy, 5), dim)) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)
            if max(abs(dx), abs(dy)) == 2]
    occupied = np.zeros(int(np.prod(dim)), bool)
    for x in range(20):
        for y in range(20):
            occupied[np.ravel_multi_index((x, y, 7), dim)] = True
    planner = type('P', (), {})()
    planner._local_obstacle_ledger = type('L', (), {'cell_ids': hits})()
    planner._local_safety_native_occupied = occupied
    planner._committed_goal = None
    pose = np.eye(4)
    pose[:3, :3] = np.stack([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]], axis=1)
    pose[:3, 3] = [2.1, 2.1, 1.1]
    evidence = type('E', (), {'occupancy_grid': grid, 'gravity_transform': np.eye(4)})()
    pin = type('Pin', (), {'pose_context': {'T_world_camera': pose}})()
    agent = LockupAgent('lockup_escape_v2')
    agent._lockup_streak = 2
    assert Agent._lockup_escape(agent, evidence, pin, dict(request_id='r'), planner) is not None
    assert agent.records[-1]['planner_direction'][2] < 0  # downward


def test_same_route_up_to_timing_matches_retimed_and_pitch_guarded_actions_only():
    from raum.policy.goal_actions import same_route_up_to_timing
    base = dict(kind='trajectory', frame='camera', capture_mode='all', target=None,
                waypoints=[[0., 0., 0., 0.3, 0.], [1., 0., 0., 0.3, -0.1]], times=[1.0, 3.0])
    retimed = dict(base, times=[2.2, 4.2])                                       # rotation cap
    pitched = dict(base, waypoints=[[0., 0., 0., 0.3, 0.05], [1., 0., 0., 0.3, -0.05]])   # pitch guard
    other = dict(base, waypoints=[[0., 0., 0., 0.3, 0.], [1., 0.2, 0., 0.3, -0.1]])
    assert same_route_up_to_timing(base, retimed) == 'retimed_v1'
    assert same_route_up_to_timing(base, pitched) == 'retimed_pitch_v1'
    assert same_route_up_to_timing(base, dict(base)) is None                     # identical: exact matcher's job
    assert same_route_up_to_timing(base, other) is None
    assert same_route_up_to_timing(base, dict(base, kind='move_to')) is None
    assert same_route_up_to_timing(base, dict(base, waypoints=base['waypoints'][:1], times=[1.0])) == 'cut_v1'   # a cut prefix


def test_retimed_issued_row_registers_with_lineage_under_continuous_motion():
    """A flight on apartment_1 died with KeyError 'goal_dependency_identity': the re-timed row was
    registered without the catalog lineage that _room_command_completed reads when credit is denied."""
    from raum.policy.goal_actions import RaumGoalActionAgent
    from activebench.api import AgentAction
    agent = object.__new__(RaumGoalActionAgent)
    agent.continuous_motion = True
    agent._room_active_request = dict(request_id='decision-7')
    original = dict(kind='trajectory', frame='camera', capture_mode='all', target=None,
                    waypoints=[[0., 0., 0., 0.3, 0.], [1., 0., 0., 0.3, -0.1]], times=[1.0, 3.0])
    catalog = dict(room_choice=dict(selected_row=0), rows=[dict(action=original, goal='g')],
                   goal_dependency_identity='gdi', admission_dependency_identity='adi')
    issued = AgentAction.from_dict(dict(original, times=[2.5, 4.5]))
    row = agent._room_issued_row(catalog, issued)
    assert row is not None and row['issued_action_transform']['kind'] == 'retimed_v1'
    assert row['goal_dependency_identity'] == 'gdi' and row['admission_dependency_identity'] == 'adi'
    assert row.get('policy_credit_eligible') is not False
    pitched = AgentAction.from_dict(dict(original, waypoints=[[0., 0., 0., 0.3, 0.05], [1., 0., 0., 0.3, -0.05]]))
    row = agent._room_issued_row(catalog, pitched)
    assert row['issued_action_transform']['kind'] == 'retimed_pitch_v1' and row['policy_credit_eligible'] is False
    assert agent._room_issued_row(dict(catalog, goal_dependency_identity=None), issued) is None


def test_same_route_up_to_timing_accepts_a_cut_prefix_of_the_route():
    """A flight on apartment_1: 52 of 77 admitted rows were cuts and the refusal memory recorded 1 of 17 platform
    refusals; a cut prefix (re-timed, possibly pitch-guarded) is the same issued row."""
    from raum.policy.goal_actions import same_route_up_to_timing
    base = dict(kind='trajectory', frame='camera', capture_mode='all', target=None,
                waypoints=[[0., 0., 0., 0.3, 0.], [1., 0., 0., 0.3, -0.1], [2., 0., 0., 0.3, -0.1]], times=[1., 3., 5.])
    cut = dict(base, waypoints=base['waypoints'][:2], times=[1.2, 3.4])
    assert same_route_up_to_timing(base, cut) == 'cut_v1'
    cut_pitch = dict(base, waypoints=[[0., 0., 0., 0.3, 0.05], [1., 0., 0., 0.3, -0.05]], times=[1.2, 3.4])
    assert same_route_up_to_timing(base, cut_pitch) == 'cut_pitch_v1'
    assert same_route_up_to_timing(base, dict(base, waypoints=base['waypoints'][:2] + [[9., 0., 0., 0., 0.]])) is None
    assert same_route_up_to_timing(base, dict(base, waypoints=base['waypoints'] + [[3., 0., 0., 0.3, 0.]])) is None
