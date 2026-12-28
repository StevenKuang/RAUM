"""admission_escape leave_v1 (default none = flown): a command whose start sample
already lies inside the swept radius of occupied evidence may leave it, never coming nearer to the evidence than at
its start, until it passes the flown test; the execution monitor reads the same rule. Without it every command is
refused at sample 0 for as long as the cells stay (the vehicle is trapped in its own evidence)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.planning.evidence_feed import EvidenceFeed
from raum.planning.evidence_grid import LEAVE_MAX_M, EvidenceGrid
from raum.planning.goal_actions import (ADMISSION_ESCAPES, ROOM_OPTION_DEFAULTS, GoalActionPlanner,
                                                 room_option_kwargs, validate_room_options)
from raum.planning.room_planner import RoomOnlinePolicy as RoomPlanner
from raum.planning.route_headings import _with_yaw_elevation
from raum.planning.routes import timed_route_components
from raum.policy.goal_process import monitor_sweep
from raum.ports.motion import AgentMotionModel

ROOT = Path(__file__).resolve().parents[2]
RADIUS = .205


def _grid(cells=()):
    """A grid with the cells that hold the given points occupied."""
    grid = EvidenceGrid.for_volume([-2, -2, -2], [3, 2, 2], .1, device='cpu', min_hits=1)
    if len(cells):
        linear, inside = grid.cells(np.asarray(cells, float))
        assert bool(inside.all())
        grid.hit_t[linear], grid.hits[linear] = 5., 3
    grid.revision += 1
    return grid


def _line(start, step, n):
    return np.asarray(start, float)[None, :] + np.arange(n)[:, None] * np.asarray(step, float)[None, :]


ONE = [(.05, .05, .05)]                                        # one occupied cell at the origin's corner
WALL = [(.05, y, z) for y in np.arange(-.95, 1., .1) for z in np.arange(-.45, .5, .1)]      # the plane of cells x in [0, 0.1)
START = (.22, .05, .05)                                        # 0.17 m from the cell centre: inside the 0.205 m radius


# ------------------------------------------------------------------------------------------------ options
def _room_options(**changes):
    return validate_room_options(**dict(ROOM_OPTION_DEFAULTS, **changes))


def test_default_is_the_flown_behaviour_and_is_not_forwarded():
    assert ROOM_OPTION_DEFAULTS['admission_escape'] == 'none' and ADMISSION_ESCAPES == ('none', 'leave_v1')
    owner = SimpleNamespace(**_room_options())
    assert owner.admission_escape == 'none' and 'admission_escape' not in room_option_kwargs(owner)
    owner.admission_escape = 'leave_v1'
    assert room_option_kwargs(owner) == dict(admission_escape='leave_v1')
    assert _room_options(admission_escape='leave_v1')['admission_escape'] == 'leave_v1'
    for bad in ('leave', True, None, 'on_v1'):
        with pytest.raises(ValueError, match='admission_escape must be one of'):
            _room_options(admission_escape=bad)


def test_the_option_needs_the_swept_admission():
    check = lambda source, **options: GoalActionPlanner._require_body_sweep_switches(
        SimpleNamespace(local_safety_source=source, **options))
    for source in ('ledger_v1', 'frame_bank_v1', 'frame_bank_shadow_v1'):
        with pytest.raises(ValueError, match='admission_escape leave_v1 needs local_safety_source body_sweep_v1'):
            check(source, admission_escape='leave_v1')
        check(source, admission_escape='none')
    check('body_sweep_v1', admission_escape='leave_v1')
    check('body_sweep_v1', admission_escape='none')
    check('ledger_v1')                                           # an owner built before the option existed


# ------------------------------------------------------------------------------------------------ clearance
def test_clearance_is_the_distance_from_the_point_itself_to_the_nearest_occupied_centre():
    grid = _grid(ONE)
    points = [(.22, .05, .05), (.29, .05, .05), (.31, .05, .05), (.05, .05, .05), (.05, .35, .05), (1.5, 0., 0.), (9., 0., 0.)]
    clear = grid.clearance(points, .355)
    assert clear[:5] == pytest.approx([.17, .24, .26, 0., .30])
    assert np.isinf(clear[5]) and clear[6] == 0.                 # nothing within reach; outside the grid
    # the cell-centre test jumps between the second and third point (0.29 m: cell centre 0.25, blocked; 0.31 m: cell
    # centre 0.35, passes); the clearance does not
    assert grid.sweep([points[1]], RADIUS) == 0 and grid.sweep([points[2]], RADIUS) is None
    assert grid.clearance(np.zeros((0, 3)), .3).shape == (0,)
    assert np.isinf(_grid().clearance([(0., 0., 0.)], .355)[0])


# ------------------------------------------------------------------------------------------------ the rule
def test_a_start_the_flown_sweep_passes_is_swept_as_flown():
    grid = _grid(ONE + [(1.05, .05, .05)])
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(200):
        start = rng.uniform(-1., 2., 3) * [1., .3, .3]
        pts = _line(start, rng.normal(0., .05, 3) * [1., .3, .3], 30)
        flown = grid.sweep(pts, RADIUS)
        first, receipt = grid.sweep_leaving(pts, RADIUS)
        if flown != 0:
            assert first == flown and receipt is None
            checked += flown is not None
    assert checked > 10
    assert grid.sweep_leaving(np.zeros((0, 3)), RADIUS) == (None, None)


def test_a_command_may_leave_the_radius_it_starts_in():
    grid = _grid(ONE)
    away = _line(START, (.05, 0., 0.), 20)
    assert grid.sweep(away, RADIUS) == 0                         # flown: refused at sample 0
    first, receipt = grid.sweep_leaving(away, RADIUS)
    assert first is None and receipt['status'] == 'left' and receipt['policy'] == 'leave_v1'
    assert receipt['start_clear_m'] == pytest.approx(.17) and receipt['clear_index'] == 2
    assert receipt['length_m'] == pytest.approx(.10)
    # sideways: the distance to the cell grows as well
    first, receipt = grid.sweep_leaving(_line(START, (0., .05, 0.), 20), RADIUS)
    assert first is None and receipt['status'] == 'left'
    # an in-place turn first (repeated start samples), then away
    turn = np.vstack([np.repeat(np.asarray([START]), 6, axis=0), away[1:]])
    first, receipt = grid.sweep_leaving(turn, RADIUS)
    assert first is None and receipt['status'] == 'left' and receipt['clear_index'] == 7


def test_a_command_that_comes_nearer_is_refused_as_flown():
    grid = _grid(ONE)
    toward = _line(START, (-.02, 0., 0.), 20)
    first, receipt = grid.sweep_leaving(toward, RADIUS)
    assert first == 0 and receipt['status'] == 'refused' and receipt['reason'] == 'clearance_decreases'
    assert receipt['index'] == 1
    # past the cell and out on the other side: nearer first
    through = _line((.17, .12, .05), (-.05, 0., 0.), 20)
    assert grid.sweep(through, RADIUS) == 0 and grid.sweep_leaving(through, RADIUS)[0] == 0
    # the monitor's form reports where the route comes nearer
    first, receipt = grid.sweep_leaving(toward, RADIUS, need_clear=False)
    assert first == 1 and receipt['reason'] == 'clearance_decreases'


def test_leaving_and_then_coming_back_is_refused():
    grid = _grid(ONE)
    pts = np.vstack([_line(START, (.01, 0., 0.), 5), _line((.26, .05, .05), (-.01, 0., 0.), 10)])   # out 4 cm, back
    first, receipt = grid.sweep_leaving(pts, RADIUS)
    assert first == 0 and receipt['reason'] == 'clearance_decreases'
    # a dip within the tolerance (a few mm between samples) is not coming back, as long as it stays above the start
    wobble = np.asarray([START, (.24, .05, .05), (.235, .05, .05), (.27, .05, .05), (.32, .05, .05)])
    assert grid.sweep_leaving(wobble, RADIUS)[1]['status'] == 'left'
    below = np.asarray([START, (.215, .05, .05), (.27, .05, .05), (.32, .05, .05)])           # 5 mm nearer than the start
    assert grid.sweep_leaving(below, RADIUS)[0] == 0


def test_the_flown_rule_applies_from_the_first_passing_sample():
    grid = _grid(ONE + [(1.05, .05, .05)])
    pts = _line(START, (.05, 0., 0.), 30)
    first, receipt = grid.sweep_leaving(pts, RADIUS)
    assert receipt['status'] == 'left' and receipt['clear_index'] == 2
    assert first == 12 and grid.sweep(pts[2:], RADIUS) == 10      # the next obstacle, exactly where the flown sweep finds it


def test_the_leaving_phase_is_bounded_and_must_end():
    grid = _grid(WALL)
    along_wall = lambda n: _line(START, (0., .05, 0.), n)         # 0.17 m beside the wall, never nearer, never clear
    long = along_wall(20)
    first, receipt = grid.sweep_leaving(long, RADIUS)
    assert first == 0 and receipt['reason'] == 'not_clear_within_bound' and receipt['max_m'] == LEAVE_MAX_M
    short = along_wall(6)                                         # 0.25 m of it: the command would end inside the radius
    first, receipt = grid.sweep_leaving(short, RADIUS)
    assert first == 0 and receipt['reason'] == 'never_clear'
    # the monitor's window may end before the command is out (it was admitted with a clear end); the bound still holds
    first, receipt = grid.sweep_leaving(short, RADIUS, need_clear=False)
    assert first is None and receipt['status'] == 'leaving'
    assert grid.sweep_leaving(long, RADIUS, need_clear=False)[0] is not None
    # straight away from the wall
    first, receipt = grid.sweep_leaving(_line(START, (.05, 0., 0.), 20), RADIUS)
    assert first is None and receipt['status'] == 'left'
    # a start outside the grid is unknown volume
    outside = _line((9., 0., 0.), (.05, 0., 0.), 5)
    assert grid.sweep_leaving(outside, RADIUS)[0] == 0 and grid.sweep_leaving(outside, RADIUS)[1]['reason'] == 'start_outside_grid'


# ------------------------------------------------------------------------------------------------ the admission
MOTION = AgentMotionModel(.5, np.radians(60.), np.radians(60.))
TIMED = dict(horizon_s=8., accel=.5, max_speed=.5, whole_turn=True, forward_facing='view_v1')
BEHIND = [(-.15, .05, .05)]                                    # 0.166 m from the origin: a start there is inside the radius
AHEAD = [(.25, .05, .05)]
FAR_WALL = [(1.05, y, z) for y in np.arange(-.45, .5, .1) for z in np.arange(-.45, .5, .1)]
SIDE = [(x, .25, .05) for x in np.arange(-.15, .3, .1)]        # a row of cells beside the first 0.3 m of the route
LOW_FLOOR = [(x, .05, -.35) for x in (.45, .55, .65)]          # a surface 0.3 m under the route from 0.4 m on


def _pose(x, yaw=0.):
    c2w = np.eye(4)
    c2w[:3, :3] = _with_yaw_elevation(yaw, 0.)
    c2w[0, 3] = x
    return c2w


def _route(length=2.):
    current = _pose(0.)
    route = [_pose(.1 * i) for i in range(1, int(round(length / .1)) + 1)]
    return (current, route) + tuple(timed_route_components(current, route, MOTION, **TIMED))


def _owner(grid, escape, **extra):
    feed = SimpleNamespace(align=lambda current, odo: None, counts={})
    view = SimpleNamespace(anchor=lambda anchor_id: SimpleNamespace(T_odo_camera=np.eye(4)))
    owner = SimpleNamespace(evidence_grid=grid, _evidence=SimpleNamespace(safety_margin_m=.155), _evidence_feed=feed,
                            _reactive_view=view, _reactive_anchor_id='sensor-1',
                            body_sweep_margin_m=.05, command_cap_s=None, admission_escape=escape, motion=MOTION,
                            max_camera_pitch_deg=35., **extra)
    for name in ('_frame_bank_cut', '_timed_route'):
        setattr(owner, name, (lambda method: lambda *a, **k: method(owner, *a, **k))(getattr(RoomPlanner, name)))
    owner._route_is_free = lambda matrices: True
    return owner


def _admit(owner, timed=TIMED):
    current, route, matrices, action, projection, duration = _route()
    out = RoomPlanner._body_sweep_route(owner, current, route, timed, matrices, action, projection, duration, True)
    return out, projection


def _end_x(projection):
    return float(np.asarray(projection['timed_world'][-1]['c2w'])[0, 3])


def test_without_the_option_a_start_inside_the_radius_refuses_the_command_at_sample_0():
    out, _ = _admit(_owner(_grid(BEHIND), 'none'))
    first = out['local']['body_sweep']['first']
    assert out['local']['admitted'] is False and out['local']['reason'] == 'body_sweep_occupied'
    assert first['first_index'] == 0 and first['clear_m'] == 0. and 'leave' not in first
    # an owner built before the option existed
    owner = _owner(_grid(BEHIND), 'none')
    del owner.admission_escape
    assert _admit(owner)[0]['local']['admitted'] is False


def test_leave_v1_admits_the_command_that_leaves_and_refuses_the_one_that_approaches():
    out, projection = _admit(_owner(_grid(BEHIND), 'leave_v1'))
    first = out['local']['body_sweep']['first']
    assert out['local']['admitted'] is True and out['projection'] is projection
    assert first['leave']['status'] == 'left' and first['leave']['start_clear_m'] == pytest.approx(.166, abs=2e-3)
    assert 0. < first['leave']['length_m'] <= .2
    refused, _ = _admit(_owner(_grid(AHEAD), 'leave_v1'))
    first = refused['local']['body_sweep']['first']
    assert refused['local']['admitted'] is False and refused['local']['reason'] == 'body_sweep_occupied'
    assert first['first_index'] == 0 and first['leave']['reason'] == 'clearance_decreases'
    # a start the flown sweep passes carries no leave receipt and is swept as flown
    clear, projection = _admit(_owner(_grid(FAR_WALL), 'leave_v1'))
    assert 'leave' not in clear['local']['body_sweep']['first']
    flown, _ = _admit(_owner(_grid(FAR_WALL), 'none'))
    assert clear['local']['body_sweep']['first'] == flown['local']['body_sweep']['first']
    assert _end_x(clear['projection']) == pytest.approx(_end_x(flown['projection']))


def test_after_leaving_the_command_is_cut_before_the_next_obstacle_as_flown():
    out, projection = _admit(_owner(_grid(BEHIND + FAR_WALL), 'leave_v1'))
    sweep = out['local']['body_sweep']
    assert sweep['first']['reason'] == 'body_sweep_occupied' and sweep['first']['first_index'] > sweep['first']['leave']['clear_index']
    assert out['local']['admitted'] is True and sweep['cut']['admitted'] is True
    assert sweep['first']['leave']['length_m'] < _end_x(out['projection']) < .8 < _end_x(projection)


def test_a_cut_may_not_end_inside_the_radius():
    """The leaving phase is 0.3 m long (cells beside the route); the floor rule fails at 0.3 m (a surface 0.3 m under
    the route ahead), so the flown cut would end the command at 0.2 m, still inside the radius: refused (the re-swept
    cut never passes the flown test)."""
    whole, _ = _admit(_owner(_grid(BEHIND + SIDE), 'leave_v1'))
    assert whole['local']['admitted'] is True and .25 < whole['local']['body_sweep']['first']['leave']['length_m'] < .4
    out, _ = _admit(_owner(_grid(BEHIND + SIDE + LOW_FLOOR), 'leave_v1'))
    sweep = out['local']['body_sweep']
    assert sweep['first']['leave']['status'] == 'left'
    assert sweep['first']['reason'] == 'body_sweep_floor' and .2 <= sweep['first']['clear_m'] < .3
    assert out['local']['admitted'] is False and sweep['cut']['admitted'] is False
    # the same floor without the cells beside the route: the cut ends outside every radius and is admitted
    free, _ = _admit(_owner(_grid(LOW_FLOOR), 'leave_v1'))
    assert free['local']['body_sweep']['first']['reason'] == 'body_sweep_floor' and 'leave' not in free['local']['body_sweep']['first']
    assert free['local']['admitted'] is True and free['local']['body_sweep']['cut']['admitted'] is True


# ------------------------------------------------------------------------------------------------ the monitor
def _feed(cells):
    feed = EvidenceFeed([[-2, -2, -2], [3, 2, 2]], device='cpu', min_hits=1)
    linear, _ = feed.grid.cells(np.asarray(cells, float))
    feed.grid.hit_t[linear], feed.grid.hits[linear] = 5., 3
    feed.grid.revision += 1
    return feed


def test_the_monitor_reads_the_same_rule():
    feed = _feed(ONE)
    away, toward = _line(START, (.05, 0., 0.), 20), _line(START, (-.02, 0., 0.), 10)
    turning = np.repeat(np.asarray([START]), 8, axis=0)           # the window of an escape that begins with a turn
    for samples in (away, toward, turning):
        flown = monitor_sweep(feed, samples.tolist(), RADIUS)
        assert flown['brake'] is True and flown['first_index'] == 0 and 'leave' not in flown
        assert monitor_sweep(feed, samples.tolist(), RADIUS, escape='none') == flown
    leaving = monitor_sweep(feed, away.tolist(), RADIUS, escape='leave_v1')
    assert leaving['brake'] is False and leaving['leave']['status'] == 'left' and leaving['first_index'] is None
    held = monitor_sweep(feed, turning.tolist(), RADIUS, escape='leave_v1')
    assert held['brake'] is False and held['leave']['status'] == 'leaving'
    nearer = monitor_sweep(feed, toward.tolist(), RADIUS, escape='leave_v1')
    assert nearer['brake'] is True and nearer['first_index'] == 1 and nearer['leave']['reason'] == 'clearance_decreases'
    # a window that starts clear is judged as flown, obstacle ahead included
    ahead = _line((.9, .05, .05), (-.05, 0., 0.), 20)
    flown = monitor_sweep(feed, ahead.tolist(), RADIUS)
    assert flown['brake'] is True and flown['first_index'] > 0
    assert monitor_sweep(feed, ahead.tolist(), RADIUS, escape='leave_v1') == flown


# ------------------------------------------------------------------------------------------------ the planners of a flight
# The option through every planner construction of a flight, on CPU. A recipe is built into the agent as
# `python -m raum` does; then, exactly as the flight code does it:
#   host admission planner     agent.planner_class(...) with the arguments of policy/unified.py prepare_planning
#   planner-process admission  GoalAdmissionPlanner(**init['admission']['planner_options']) (policy/goal_process.py,
#                              _decision_planner), from the payload _start_goal_process sends
#   goal-catalog planner       the first goal job's construction in _compute_goal_job, run on a ChildGoalOwner with the
#                              forwarded goal_options as its attributes (it is built without local_safety_source, so a
#                              constructor-side check of the option would fail every goal job)
#   execution monitor          the escape rule policy/goal_process.py reads from the same payload
def build_agent(tmp_path, recipe, **changes):
    from raum.agent import build
    options = yaml.safe_load((ROOT / recipe).read_text())['method_options']
    options = dict(options, output_dir=str(tmp_path / 'method'), episode_id='escape-planners', **changes)
    return build(options)


class _CatalogPlannerBuilt(Exception):
    pass


def flight_planners(agent, monkeypatch):
    """(host planner, planner-process admission planner, goal-catalog planner, goal-process init payload)."""
    from raum.policy.goal_actions import GoalAdmissionPlanner
    from raum.policy.goal_process import ChildGoalOwner, _agent_functions
    from raum.planning.operational_volume import normalize_planning_volume
    for name in ('prepared_grid_cache', 'prepared_graph_key_table'):       # prepared by prepare_planning in a flight
        if not hasattr(agent, name):
            setattr(agent, name, None)
    host = agent.planner_class(variant=agent.config['variant'], repo_root=agent.config['repo_root'],
                               device=agent.config['device'], seed=agent.config['seed'], speed=.5,
                               preset='activebench_frontend_only_v1', output_dir=None)
    agent.planner = host
    sent = {}

    def start(init, stderr_path=None):
        sent['init'] = init
        return 4242
    agent._goal_worker = SimpleNamespace(start=start)
    agent._record = lambda row: None
    agent._start_goal_process()
    init = sent['init']
    admission = GoalAdmissionPlanner(context_provider=lambda: None, trace_sink=lambda row: None,
                                     **init['admission']['planner_options'])
    owner = ChildGoalOwner.__new__(ChildGoalOwner)                       # ChildGoalOwner.__init__ / setup, the parts
    for name, function in _agent_functions().items():                    # the catalog planner's construction reads
        setattr(owner, name, function.__get__(owner))
    owner.config = dict(init['config'], device='cpu')                    # no CUDA in the unit check
    for key, value in init['goal_options'].items():
        setattr(owner, key, value)
    owner.planning_volume_m = normalize_planning_volume(init['goal_options'].get('planning_volume_m'))
    owner.goal_admission_policy = init['goal_options'].get('goal_admission_policy', 'compare3_v1')
    owner.start_allowance_policy = init['goal_options'].get('start_allowance_policy', 'native_v1')
    owner.planner = SimpleNamespace(speed=.5, yaw_rate=1., pitch_rate=1.)   # begin(): the context's planner rates
    owner.camera_pitch_range_deg = None
    owner.prepared_graph_key_table = None
    owner._record = lambda row: None
    # the first goal job builds the catalog planner and then asks it for a catalog: stop there
    owner._goal_slow_planner = None
    owner._fail = lambda message: None
    owner.context = dict(epoch_monotonic_s=0.)

    def stop(self, *args, **kwargs):
        raise _CatalogPlannerBuilt()
    monkeypatch.setattr(GoalActionPlanner, 'goal_catalog', stop)
    job = SimpleNamespace(payload=dict(snapshot=None, evidence=None, accepted=None, local_observation=None,
                                       context=None, pin=None))
    with pytest.raises(_CatalogPlannerBuilt):
        owner._compute_goal_job(job)
    monkeypatch.undo()
    return host, admission, owner._goal_slow_planner, init
