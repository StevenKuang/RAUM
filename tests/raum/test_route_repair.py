"""route_repair (default none_v1 = the behaviour before the option, bit for bit).

local_v1: inside the body-sweep admission a candidate route whose swept command is first blocked part-way (an
occupied evidence cell within the body radius plus margin, or the floor rule) keeps its goal and its route; only the
blocked span is replaced by a detour searched on the evidence grid's own cells (free evidence, outside the dilated
occupied cells, floor rule; unknown cells never), the spliced route is timed and swept by the functions the plain
cut uses, and it is issued only when it passes further than the plain cut. local_continuous_v1 adds the in-flight
part: a monitor conflict far enough ahead is answered by planning in the same decision (the repaired command
supersedes the executing one through the ordinary hand-over) instead of a brake.

The synthetic worlds are real EvidenceGrid objects. The results of the base commit were recorded with
``python tests/raum/test_route_repair.py --record-base`` before any source change
(base_results.json in the test fixtures); the default is compared with them."""
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from raum.planning.evidence_feed import EvidenceFeed
from raum.planning.evidence_grid import EvidenceGrid
from raum.planning.room_planner import RoomOnlinePolicy as RoomPlanner
from raum.planning.route_headings import _with_yaw_elevation
from raum.planning.routes import timed_route_components
from raum.policy import goal_actions as host_module
from raum.policy.goal_process import monitor_sweep
from raum.ports.api import AgentAction
from raum.ports.motion import AgentMotionModel

ROOT = Path(__file__).resolve().parents[2]
BASE_COMMIT = '3175c1ee'

# ------------------------------------------------------------------------------------------------ the worlds
# A corridor along +x in the planner frame (z up): free evidence inside, a floor 0.75 m under the route, the route
# on the line y = z = 0.05 (cell centres) from x = 0.03 in 5 cm steps (never on a cell face).
LO, HI = (-1., -2., -1.5), (5., 2., 1.5)                       # 60 x 40 x 30 cells of 0.1 m
INSIDE = ((-.5, -1.5, -.7), (4.5, 1.5, 1.2))                   # the cells with free evidence
FLOOR = ((-.5, -1.5, -.8), (4.5, 1.5, -.7))
X0, STEP = .03, .05
RADIUS = .205                                                  # declared 0.155 m + the sweep's margin 0.05 m
MOTION = AgentMotionModel(.5, np.radians(30.), np.radians(30.))   # the flown rates (rotation cap 30 deg/s)
TIMED = dict(horizon_s=6., accel=.5, forward_facing='view_v1', whole_turn=True)
PILLAR = ((1.5, -.2, -.7), (1.8, .3, .7))                      # floor to above the route, 0.5 m wide, on the route
TABLE = ((1.5, -.5, -.3), (2.1, .6, -.2))                      # a surface whose top is 0.25 m under the route
WALL = ((1.5, -2., -1.5), (1.6, 2., 1.5))                      # the whole cross-section
TUBE = ((-.5, 0., 0.), (4.5, .1, .1))                          # free evidence only in the route's own cells


def _ids(grid, box):
    lo, hi = (np.round((np.asarray(v, float) - grid.origin.cpu().numpy()) / grid.size).astype(int) for v in box)
    ix, iy, iz = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij')
    dim = [int(d) for d in grid.dim]
    return np.ravel_multi_index((ix.ravel(), iy.ravel(), iz.ravel()), dim)


def world(*occupied, free=INSIDE, floor=True, device='cpu'):
    """The corridor with the given boxes occupied (hits newer than the free evidence under them)."""
    grid = EvidenceGrid.for_volume(LO, HI, .1, device=device, min_hits=1)
    if free is not None:
        grid.free_t[_ids(grid, free)] = 1.
    for box in ((FLOOR,) if floor else ()) + tuple(occupied):
        ids = _ids(grid, box)
        grid.hit_t[ids], grid.hits[ids] = 5., 3
    grid.revision += 1
    return grid


def pose(x, y=.05, z=.05, yaw=0.):
    c2w = np.eye(4)
    c2w[:3, :3] = _with_yaw_elevation(yaw, 0.)
    c2w[:3, 3] = (x, y, z)
    return c2w


def straight(length=3.):
    """(current, route): from x = X0 along +x, a pose every 5 cm, the goal at the end."""
    return pose(X0), [pose(X0 + STEP * i) for i in range(1, int(round(length / STEP)) + 1)]


def owner(grid, **options):
    """A stand-in admission planner, as tests/raum/test_admission_escape.py builds it: the real methods of the
    room planner bound to the fields they read."""
    feed = SimpleNamespace(align=lambda current, odo: None, counts={})
    view = SimpleNamespace(anchor=lambda anchor_id: SimpleNamespace(T_odo_camera=np.eye(4)))
    fields = dict(evidence_grid=grid, _evidence=SimpleNamespace(safety_margin_m=.155), _evidence_feed=feed,
                  _reactive_view=view, _reactive_anchor_id='sensor-1', body_sweep_margin_m=.05, command_cap_s=None,
                  admission_escape='none', motion=MOTION, max_camera_pitch_deg=35.)
    fields.update(options)
    planner = SimpleNamespace(**fields)
    for name in ('_frame_bank_cut', '_timed_route', '_route_repair'):
        if hasattr(RoomPlanner, name):                         # _route_repair does not exist on the base commit
            setattr(planner, name, (lambda method: lambda *a, **k: method(planner, *a, **k))(getattr(RoomPlanner, name)))
    planner._route_is_free = lambda matrices: True
    return planner


def admit(planner, current, route, timed=TIMED, free=True):
    matrices, action, projection, duration = timed_route_components(current, route, planner.motion, **timed)
    out = RoomPlanner._body_sweep_route(planner, current, route, timed, matrices, action, projection, duration, free)
    return out, projection


LONG = dict(TIMED, horizon_s=12.)                              # one command reaches the goal of the 3 m route
MOVING = dict(TIMED, start=pose(X0 + 6 * STEP), v0=.4)         # a take-over: the predicted start on the route, moving
GOAL_PILLAR = ((2.9, -.2, -.7), (3.2, .3, .7))
TWO_PILLARS = (((.9, -.2, -.7), (1.1, .3, .7)), ((1.6, -.2, -.7), (1.8, .3, .7)))
# name -> (occupied boxes, world options, route length, timed, planner options, the route passed the free check)
ADMISSIONS = dict(
    clear=((), {}, 3., TIMED, {}, True),
    short_before_pillar=((PILLAR,), {}, 1., TIMED, {}, True),
    pillar=((PILLAR,), {}, 3., TIMED, {}, True),
    pillar_long=((PILLAR,), {}, 3., LONG, {}, True),
    pillar_moving=((PILLAR,), {}, 3., MOVING, {}, True),
    pillar_unknown=((PILLAR,), dict(free=TUBE), 3., TIMED, {}, True),
    pillar_cap=((PILLAR,), {}, 3., TIMED, dict(command_cap_s=2.), True),
    pillar_not_free=((PILLAR,), {}, 3., TIMED, {}, False),
    table=((TABLE,), {}, 3., TIMED, {}, True),
    table_long=((TABLE,), {}, 3., LONG, {}, True),
    wall=((WALL,), {}, 3., TIMED, {}, True),
    goal_in_pillar=((GOAL_PILLAR,), {}, 3., TIMED, {}, True),
    goal_in_pillar_long=((GOAL_PILLAR,), {}, 3., LONG, {}, True),
    two_pillars=(TWO_PILLARS, {}, 3., TIMED, {}, True),
    two_pillars_long=(TWO_PILLARS, {}, 3., LONG, {}, True),
    block_at_start=((((.2, 0., 0.), (.3, .1, .1)),), {}, 3., TIMED, {}, True),
    block_near_start=((((.4, 0., 0.), (.5, .1, .1)),), {}, 3., TIMED, {}, True),
    start_inside_radius=((((-.2, 0., 0.), (-.1, .1, .1)), PILLAR), {}, 3., TIMED, {}, True),
)
ESCAPES = ('none', 'leave_v1')


def admission_case(name, escape, **options):
    boxes, world_options, length, timed, planner_options, free = ADMISSIONS[name]
    grid = world(*boxes, **world_options)
    current, route = straight(length)
    planner = owner(grid, admission_escape=escape, **dict(planner_options, **options))
    out, projection = admit(planner, current, route, timed, free)
    return out, projection, grid, planner, (current, route, timed)


# ------------------------------------------------------------------------------------------------ canonical results
def canonical(value):
    """JSON data with numpy types as Python types and floats at 12 significant digits (one ulp of numpy / torch
    noise between machines is not a behaviour change; everything else is compared exactly)."""
    if isinstance(value, dict):
        return {str(key): canonical(item) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    if isinstance(value, np.ndarray):
        return canonical(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float('%.12g' % float(value)) if np.isfinite(value) else str(float(value))
    return value


def digest(value):
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def admission_result(out, without_repair_receipt=False):
    """What a row keeps of the admission: the receipt (without its wall time), the command, its samples, the route.
    ``without_repair_receipt``: the row as the base commit knows it (a row local_v1 did not repair must equal it)."""
    local = copy.deepcopy(out['local'])
    local['body_sweep'].pop('wall_s', None)
    if without_repair_receipt:
        local['body_sweep'].pop('route_repair')
    sweep = local['body_sweep']
    world_samples = out['projection']['timed_world']
    summary = dict(admitted=local['admitted'], reason=local['reason'], first_admitted=sweep['first']['admitted'],
                   first_reason=sweep['first']['reason'], first_index=sweep['first']['first_index'],
                   first_clear_m=sweep['first']['clear_m'],
                   cut=None if 'cut' not in sweep else bool(sweep['cut']['admitted']),
                   waypoints=len(out['action'].waypoints), issued_s=out['projection']['issued_execution_estimate_s'],
                   end_xyz=np.asarray(world_samples[-1]['c2w'])[:3, 3].tolist(), receipt_keys=sorted(sweep))
    full = dict(local=local, action=out['action'].to_dict(), projection=out['projection'], duration=out['duration'],
                matrices=np.asarray(out['matrices']).tolist())
    return dict(summary=canonical(summary), sha256=digest(full))


# ------------------------------------------------------------------------------------------------ the host monitor
class Clock:
    """The host module's clock, frozen: the monitor's journal rows become exact."""
    def __init__(self, now):
        self.now = float(now)

    def monotonic(self):
        return self.now


class MonitorWorker:
    """The planner process's answer to a monitor query: the real sweep on a real evidence feed's grid."""
    def __init__(self, grid, escape='none', reply=True):
        self.feed = SimpleNamespace(grid=grid, T_planner_odo=np.eye(4))
        self.escape, self.reply, self.sent = escape, reply, []

    def decide(self, message, *, wait_until_monotonic_s):
        self.sent.append((message, wait_until_monotonic_s))
        if not self.reply:
            return dict(outcome='timeout', decision_seq=len(self.sent), reply=None)
        reply = dict(status='monitor', swept_frames=None,
                     **monitor_sweep(self.feed, message['samples'], float(message['radius_m']), escape=self.escape))
        return dict(outcome='reply', decision_seq=len(self.sent), reply=reply)


NOW, EPOCH = 1000., 990.                                       # the decision is taken 10 s into the episode


def executing_plan(started_s=9., length=3.):
    """The straight route's timed plan as the host registers it, started ``started_s`` into the episode."""
    current, route = straight(length)
    _, _, projection, _ = timed_route_components(current, route, MOTION, **TIMED)
    return dict(request_id='decision-3', started_s=float(started_s), world=projection['timed_world'],
                turn_end_s=projection.get('turn_end_s'), gravity=np.eye(4), gauge=('episode', 'instance', 0),
                created=EPOCH + started_s - .1)


def host(grid, *, started_s=9., reply=True, **options):
    """The host agent's fields the monitor and the decision read, on a frozen clock at NOW."""
    agent = object.__new__(host_module.RaumGoalActionAgent)
    agent.context = dict(epoch_monotonic_s=EPOCH, deadline_monotonic_s=EPOCH + 300.)
    agent.ever_ready, agent.error = True, None
    agent.execution_monitor, agent.continuous_motion = 'evidence_grid_v1', True
    agent.plan_terminal_policy, agent.turn_hold, agent.command_policy = 'nominal_clock_v0', 'recovery_only_v0', 'plan_horizon_v0'
    agent.handover_horizon_s, agent.perception_pacing_s = 2.5, 0.
    agent._declared_body_radius_m, agent._declared_contact_margin_m = .15, .005
    agent._motion_current = executing_plan(started_s)
    agent._motion_plans, agent._motion_latency = {}, []
    agent.planner = SimpleNamespace(last_catalog=None, motion=MOTION)
    agent.records = []
    agent._record = agent.records.append
    agent._goal_worker = MonitorWorker(grid, reply=reply)
    for name, value in options.items():
        setattr(agent, name, value)
    return agent


def decide(agent, monkeypatch=None, request_id='decision-4'):
    """One host decision on the frozen clock; (action, journal rows without wall times)."""
    request = dict(request_id=request_id, state_ref=dict(revision=7), reference_time_s=NOW - EPOCH - .3,
                   anchor_id='anchor-7', motion_generation=1)
    real = host_module.time
    host_module.time = Clock(NOW)
    try:
        action = agent._plan_decision(None, state_ref=request['state_ref'], request=request)
    finally:
        host_module.time = real
    rows = [{key: value for key, value in row.items() if key != 'wall_s'} for row in agent.records]
    return action, rows


# name -> (occupied boxes, plan start in the episode (the decision is taken at 10 s), the planner process replies,
#          the admission's escape rule the monitor reads)
MONITORS = dict(
    clear=((), 9., True, 'none'),
    conflict_far=((PILLAR,), 9., True, 'none'),                # the first blocked sample is about 2.0 s ahead
    conflict_far_leave=((PILLAR,), 9., True, 'leave_v1'),
    conflict_mid=((PILLAR,), 8., True, 'none'),                # about 1.3 s ahead
    conflict_near=((PILLAR,), 7.5, True, 'none'),              # about 0.5 s ahead
    conflict_now=((PILLAR,), 6.5, True, 'none'),               # the vehicle is inside the swept radius already
    no_reply=((PILLAR,), 9., False, 'none'),
)


def monitor_case(name, **options):
    boxes, started_s, reply, escape = MONITORS[name]
    agent = host(world(*boxes), started_s=started_s, reply=reply, **options)
    agent._goal_worker.escape = escape
    action, rows = decide(agent)
    return agent, action, rows


def monitor_result(action, rows):
    return canonical(dict(action=action.to_dict(), rows=rows))


# ------------------------------------------------------------------------------------------------ recording the base


# ================================================================================================ the tests
import pytest  # noqa: E402
import yaml  # noqa: E402

from raum.planning.room_planner import _floor_first_violation  # noqa: E402

FLOOR_M = .5


def repair_module():
    from raum.planning import route_repair
    return route_repair


DECLARED_WALL_LIMITS = {}


@pytest.fixture(autouse=True)
def no_wall_time_limit(monkeypatch):
    """The outcomes asserted here must not depend on this machine's load: the two wall-time limits are lifted for every
    test (the limit tests set their own); their declared values are kept for the test that names the constants."""
    R = repair_module()
    for name in ('ROW_WALL_S', 'DECISION_WALL_S'):
        DECLARED_WALL_LIMITS.setdefault(name, getattr(R, name))
        monkeypatch.setattr(R, name, 60.)


def samples_of(out):
    return np.asarray([np.asarray(sample['c2w'], float)[:3, 3] for sample in out['projection']['timed_world']])


def passes_the_existing_sweep(grid, out):
    """The admission's own two tests on the issued command, called here directly."""
    samples = samples_of(out)
    return grid.sweep(samples, RADIUS) is None and _floor_first_violation(grid, samples, FLOOR_M) is None


def looking_along(out):
    """Per translating sample of the command: cosine between the camera's optical axis and the direction of travel
    (both horizontal)."""
    world_samples = out['projection']['timed_world']
    position = np.asarray([np.asarray(sample['c2w'], float)[:3, 3] for sample in world_samples])
    axis = np.asarray([np.asarray(sample['c2w'], float)[:3, 2] for sample in world_samples])
    step = np.diff(position, axis=0)
    moving = np.linalg.norm(step[:, :2], axis=1) > 1e-3
    travel = step[moving, :2] / np.linalg.norm(step[moving, :2], axis=1)[:, None]
    view = axis[1:][moving, :2] / np.linalg.norm(axis[1:][moving, :2], axis=1)[:, None]
    return np.einsum('ij,ij->i', travel, view)


def distance_to_box(points, box):
    lo, hi = (np.asarray(v, float) for v in box)
    return np.linalg.norm(np.maximum(np.maximum(lo - points, points - hi), 0.), axis=1)


# ------------------------------------------------------------------------------------------------ the option (g)
def test_the_default_is_the_base_behaviour_and_is_not_forwarded():
    from raum.planning.goal_actions import ROOM_OPTION_DEFAULTS, room_option_kwargs, validate_room_options
    R = repair_module()
    assert ROOM_OPTION_DEFAULTS['route_repair'] == 'none_v1'
    assert R.ROUTE_REPAIRS == ('none_v1', 'local_v1', 'local_continuous_v1')
    options = lambda **changes: validate_room_options(**dict(ROOM_OPTION_DEFAULTS, **changes))
    owner_ = SimpleNamespace(**options())
    assert owner_.route_repair == 'none_v1' and 'route_repair' not in room_option_kwargs(owner_)
    for value in ('local_v1', 'local_continuous_v1'):
        assert options(route_repair=value)['route_repair'] == value
        owner_.route_repair = value
        assert room_option_kwargs(owner_) == dict(route_repair=value)
    for bad in ('none', 'local', 'local_v2', True, None, 1):
        with pytest.raises(ValueError, match='route_repair must be one of none_v1, local_v1, local_continuous_v1'):
            options(route_repair=bad)


def test_the_declared_constants():
    """The first version's constants (the brief's starting values; MAX_NODES from the measured search time)."""
    R = repair_module()
    assert DECLARED_WALL_LIMITS == dict(ROW_WALL_S=.03, DECISION_WALL_S=.1)
    assert (R.BACK_M, R.REJOIN_CLEAR_M, R.LOOKAHEAD_M) == (.3, .3, 3.)
    assert (R.BOX_HORIZONTAL_M, R.BOX_VERTICAL_M) == (1.5, .6)
    assert (R.LENGTH_FACTOR, R.LENGTH_EXTRA_M, R.MAX_NODES) == (2., 2., 40000)
    assert (R.LEAVE_SLIDE_M, R.REJOIN_SLIDE_M, R.NEAR_COST) == (.5, .5, 1.)
    assert R.OUTCOMES == ('not_blocked', 'at_start', 'no_rejoin', 'no_path', 'over_limit', 'not_better', 'repaired')
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    assert (Agent.MONITOR_MIN_REACTION_S, Agent.MONITOR_BRAKE_RESERVE_S, Agent.GRID_MONITOR_HORIZON_S) == (1.5, .6, 2.5)


def test_the_option_needs_the_swept_admission():
    from raum.planning.goal_actions import GoalActionPlanner
    check = lambda source, **options: GoalActionPlanner._require_body_sweep_switches(
        SimpleNamespace(local_safety_source=source, **options))
    for value in ('local_v1', 'local_continuous_v1'):
        for source in ('ledger_v1', 'frame_bank_v1', 'frame_bank_shadow_v1'):
            with pytest.raises(ValueError, match='route_repair %s needs local_safety_source body_sweep_v1' % value):
                check(source, route_repair=value)
        check('body_sweep_v1', route_repair=value)
    for source in ('ledger_v1', 'body_sweep_v1'):
        check(source, route_repair='none_v1')
        check(source)                                            # an owner built before the option existed


# ------------------------------------------------------------------------------------------------ the default (a)


# ------------------------------------------------------------------------------------------------ the repair (b, c)


def test_a_take_over_row_is_repaired_from_its_predicted_start():
    out, _, grid, _, (current, route, timed) = admission_case('pillar_moving', 'leave_v1', route_repair='local_v1')
    still = admission_case('pillar', 'leave_v1', route_repair='local_v1')[0]['local']['body_sweep']['route_repair']
    repair = out['local']['body_sweep']['route_repair']
    assert repair['outcome'] == 'repaired' and passes_the_existing_sweep(grid, out)
    # the span is tested at fixed route distances: the same A and B whatever the command's own samples are
    assert (repair['a_m'], repair['b_m'], repair['violation_m']) == (still['a_m'], still['b_m'], still['violation_m'])
    world_samples = out['projection']['timed_world']
    assert np.asarray(world_samples[0]['c2w'])[:3, 3] == pytest.approx(np.asarray(timed['start'])[:3, 3])
    assert world_samples[0]['speed'] == pytest.approx(timed['v0']) and out['projection']['predicted_start'] is True


@pytest.mark.parametrize('escape', ESCAPES)
def test_a_route_too_low_over_a_surface_is_raised_and_passes(escape):
    out, _, grid, _, (current, route, timed) = admission_case('table_long', escape, route_repair='local_v1')
    sweep = out['local']['body_sweep']
    repair = sweep['route_repair']
    assert sweep['first']['reason'] == 'body_sweep_floor' == repair['reason'] and repair['outcome'] == 'repaired'
    samples = samples_of(out)
    assert passes_the_existing_sweep(grid, out) and samples[-1] == pytest.approx([X0 + 3., .05, .05], abs=1e-6)
    # over the table (its 3 x 3 body column reaches one cell beyond its edges) the body is at least 0.5 m above it
    over = (samples[:, 0] >= TABLE[0][0] - .1) & (samples[:, 0] < TABLE[1][0] + .1)
    assert over.sum() > 5 and samples[over, 2].min() >= TABLE[1][2] + FLOOR_M
    assert samples[:, 2].max() <= .05 + repair_module().BOX_VERTICAL_M and np.abs(samples[:, 1] - .05).max() < 1e-6
    assert repair['reaches_goal'] is True and repair['repaired_s'] > repair['plain_s']


def test_two_obstacles_without_a_clear_stretch_between_them_are_passed_as_one():
    out, _, grid, _, _ = admission_case('two_pillars_long', 'leave_v1', route_repair='local_v1')
    repair = out['local']['body_sweep']['route_repair']
    assert repair['outcome'] == 'repaired' and passes_the_existing_sweep(grid, out)
    # the 0.1 m of route between the two swept radii is no rejoin (REJOIN_CLEAR_M): B lies behind the second pillar
    assert repair['b_m'] == pytest.approx(1.95) and repair['replaced_m'] == pytest.approx(1.6)
    assert samples_of(out)[-1] == pytest.approx([X0 + 3., .05, .05], abs=1e-6)


# ------------------------------------------------------------------------------------------------ no repair (d, e)
NOT_REPAIRED = dict(
    clear=('not_blocked', False), short_before_pillar=('not_blocked', False), goal_in_pillar=('not_blocked', False),
    pillar_cap=('not_blocked', False),                     # the first violation is the command cap, no block
    pillar_unknown=('no_path', True),                      # no free evidence beside the route: unknown cells
    wall=('no_path', True),                                # nothing leads around
    goal_in_pillar_long=('no_rejoin', True),               # the route is never clear again
    pillar_not_free=('not_better', False),                 # the route failed the free check: refused whatever is swept
    block_at_start=('at_start', False), block_near_start=('at_start', False))


def test_a_block_less_than_the_back_distance_ahead_is_not_attempted():
    """The cut's admission floor passes (0.25 m clear), but no route point 0.3 m before the violation lies on the
    command: at_start, and the row is the none_v1 row."""
    block = ((.5, 0., 0.), (.6, .1, .1))
    current, route = straight()
    results = {}
    for value in ('none_v1', 'local_v1'):
        planner = owner(world(block), admission_escape='leave_v1', route_repair=value)
        results[value] = admit(planner, current, route)[0]
    sweep = results['local_v1']['local']['body_sweep']
    assert .2 <= sweep['first']['clear_m'] < .3 and sweep['cut']['admitted'] is True
    assert sweep['route_repair']['outcome'] == 'at_start' and sweep['route_repair']['attempted'] is False
    assert admission_result(results['local_v1'], without_repair_receipt=True) == admission_result(results['none_v1'])


# ------------------------------------------------------------------------------------------------ the limits (f)


def test_a_repaired_row_is_an_ordinary_row_of_the_catalog():
    """RoomOnlinePolicy.route builds the row that the admission puts into its catalog and that the goal process
    journals with it (goal_action_admission): the repaired row has the keys of any row, is feasible, carries the
    spliced route and its command, and its receipt lies where the body sweep's does."""
    from raum.planning import metrics as METRICS
    grid = world(PILLAR)
    current, route = straight()
    rows = {}
    for value in ('none_v1', 'local_v1'):
        planner = owner(grid, admission_escape='leave_v1', route_repair=value, local_obstacle_safety=True,
                        local_safety_source='body_sweep_v1', timed_motion=LONG, _local_safety_header=None)
        planner._evidence.current_pose = current
        planner._validated_start_prior = lambda header, pose_: None
        planner._native_route = lambda pose_, rotation, cells: route
        planner._body_sweep_route = (lambda p: lambda *a, **k: RoomPlanner._body_sweep_route(p, *a, **k))(planner)
        rows[value] = RoomPlanner.route(planner, route[-1], np.zeros((2, 3)), 7, 3)
    plain, row = rows['none_v1'], rows['local_v1']
    assert set(row) == set(plain) and (row['position_id'], row['heading_id']) == (7, 3)
    assert row['feasible'] is True and row['rejection'] is None and row['route_free_failure_index'] is None
    assert row['target_pose_c2w_cv'] == plain['target_pose_c2w_cv'] == route[-1].tolist()
    sweep = row['local_obstacle_safety']['body_sweep']
    assert sweep['route_repair']['outcome'] == 'repaired' and 'route_repair' not in plain['local_obstacle_safety']['body_sweep']
    assert set(sweep) - {'route_repair'} == set(plain['local_obstacle_safety']['body_sweep'])
    # the spliced route and its command: to the goal, where the plain row's command is cut before the pillar
    assert np.asarray(row['native_path_se3'])[-1] == pytest.approx(route[-1])
    assert len(row['native_path_se3']) > len(route) > len(plain['native_path_se3'])
    assert np.asarray(row['projection']['timed_world'][-1]['c2w'])[:3, 3] == pytest.approx([X0 + 3., .05, .05], abs=1e-6)
    assert np.asarray(plain['projection']['timed_world'][-1]['c2w'])[0, 3] < PILLAR[0][0] - RADIUS
    assert row['full_execution_s'] > plain['full_execution_s'] and row['action']['kind'] == 'trajectory'
    # the admission's receipt and the journal are JSON data: every value of the row is
    json.dumps(METRICS.serial(row), sort_keys=True, separators=(',', ':'), allow_nan=False)


def test_a_decision_starts_with_its_own_budget_and_searches():
    """admit_goals resets the repair's budget and search cache per decision, and only under the option."""
    from raum.planning.goal_actions import GoalActionPlanner

    class Stop(Exception):
        pass

    def bind(*args, **kwargs):
        raise Stop()
    for value, expected in (('local_v1', (0., {})), ('local_continuous_v1', (0., {})), ('none_v1', (7., 'earlier')), (None, (7., 'earlier'))):
        planner = SimpleNamespace(_check_recovery_deadline=lambda phase: None, _bind_stage=bind,
                                  _route_repair_spent_s=7., _route_repair_cache='earlier')
        if value is not None:
            planner.route_repair = value
        with pytest.raises(Stop):
            GoalActionPlanner.admit_goals(planner, None, None, None, None, 0., dict(dependency_identity=None),
                                          dict(dependency_identity=None))
        assert (planner._route_repair_spent_s, planner._route_repair_cache) == expected


# ------------------------------------------------------------------------------------------------ the lattice
def test_the_box_state_is_the_grid_state_of_the_box():
    rng = np.random.default_rng(5)
    grid = EvidenceGrid.for_volume(LO, HI, .1, device='cpu', min_hits=2)
    n = grid.count
    grid.free_t[rng.choice(n, n // 2, replace=False)] = 1.
    some = rng.choice(n, n // 5, replace=False)
    grid.hit_t[some], grid.hits[some] = torch_values(rng.choice([.5, 2.], len(some))), torch_values(rng.integers(1, 4, len(some)), int)
    kept = rng.choice(n, n // 50, replace=False)                 # cells the map lane holds against the fast lane
    grid.hit_t_map[kept], grid.free_t_map[kept], grid.hit_t[kept], grid.hits[kept] = 3., 2., 3., 3
    grid.free_t[kept] = 4.
    grid.revision += 1
    dim = [int(d) for d in grid.dim]
    for lower, upper in (((3, 4, 5), (20, 30, 25)), ((-5, -5, -5), (10, 10, 10)), ((50, 30, 20), (99, 99, 99)), ((7, 7, 7), (7, 9, 9))):
        lo = [min(max(a, 0), d) for a, d in zip(lower, dim)]
        hi = [min(max(b, a), d) for a, b, d in zip(lo, upper, dim)]
        crop = lambda mask: mask.reshape(*dim)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].numpy()
        occupied, free, known, blocked = grid.box_state(lower, upper, RADIUS)
        assert np.array_equal(occupied, crop(grid.occupied())) and np.array_equal(free, crop(grid.free()))
        assert np.array_equal(blocked, crop(grid.blocked(RADIUS)))
        assert np.array_equal(known, crop((grid.free_t > -1e29) | (grid.hit_t > -1e29)))
    assert grid.occupied().sum() > 100 and grid.blocked(RADIUS).any()
    occupied, _, _, blocked = grid.box_state((0, 0, 0), dim, RADIUS)
    blocked[:] = False                                           # a copy: the cached dilation is not written
    assert grid.blocked(RADIUS).any()


def torch_values(values, dtype=float):
    import torch
    return torch.as_tensor(np.asarray(values), dtype=torch.float32 if dtype is float else torch.int32)


def test_a_polyline_through_traversable_cells_passes_the_sweeps_own_tests():
    """traversable is the cell form of the sweep's point test: free evidence, outside the dilated occupied cells,
    and every point of the cell passes the floor rule; unknown cells never."""
    R = repair_module()
    rng = np.random.default_rng(11)
    for boxes, options in (((PILLAR, TABLE), {}), ((TABLE,), dict(floor=False)), ((PILLAR,), dict(free=TUBE))):
        grid = world(*boxes, **options)
        i0, i1 = np.array([8, 5, 4]), np.array([45, 36, 27])
        start_z = .05
        mask = R.traversable(grid, i0, i1, RADIUS, FLOOR_M, start_z)
        occupied, free, known, blocked = grid.box_state(i0, i1, RADIUS)
        assert not (mask & (blocked | ~free)).any()
        origin = grid.origin.numpy()
        cells = np.argwhere(mask)
        assert len(cells) > 20
        picked = cells[rng.choice(len(cells), min(len(cells), 400), replace=False)]
        points = origin + (picked + i0 + rng.uniform(.02, .98, picked.shape)) * grid.size
        assert R.points_clear(grid, points, RADIUS, FLOOR_M, start_z).all()
        # and the cell form is not needlessly strict: a free, unblocked cell whose lowest point passes the floor
        # rule is traversable
        others = np.argwhere(free & ~blocked & ~mask)
        if len(others):
            low = origin + (others + i0 + [.5, .5, .001]) * grid.size
            assert not R.points_clear(grid, low, RADIUS, FLOOR_M, start_z).any()
    # over the table the cells from 0.5 m above its top are traversable, the ones below are not
    grid = world(TABLE)
    i0 = np.floor((np.array([1.75, .05, -.15]) - grid.origin.numpy()) / grid.size).astype(int)
    column = R.traversable(grid, i0, i0 + [1, 1, 9], RADIUS, FLOOR_M, .05)
    assert column[0, 0].tolist() == [False] * 5 + [True] * 4      # z cells -0.2 .. 0.3 are too low, 0.3 .. 0.7 pass


def test_the_search_finds_the_shortest_way_and_prefers_cells_away_from_the_blocked_ones():
    R = repair_module()
    mask = np.ones((12, 9, 1), bool)
    mask[5, 2:7, 0] = False                                      # a bar across; around it at y = 1 or y = 7
    near = np.zeros_like(mask)
    path, settled = R.shortest_path(mask, 1. + near, (2, 4, 0), (9, 4, 0), .1, 10.)
    assert path[0].tolist() == [2, 4, 0] and path[-1].tolist() == [9, 4, 0] and settled == mask.sum()
    assert mask[path[:, 0], path[:, 1], path[:, 2]].all() and np.abs(np.diff(path, axis=0)).max() == 1
    assert {int(y) for x, y, z in path if x == 5} <= {1, 7}
    # one side costs double: the other side is taken although it is as long
    near[:, :4] = True
    path, _ = R.shortest_path(mask, 1. + near, (2, 4, 0), (9, 4, 0), .1, 10.)
    assert {int(y) for x, y, z in path if x == 5} == {7}
    # beyond the cost limit and through a closed bar: no path
    assert R.shortest_path(mask, 1. + near, (2, 4, 0), (9, 4, 0), .1, .5)[0] is None
    mask[5] = False
    assert R.shortest_path(mask, 1. + near, (2, 4, 0), (9, 4, 0), .1, 10.)[0] is None
    assert R.shortest_path(mask, 1. + near, (5, 4, 0), (9, 4, 0), .1, 10.) == (None, 0)


# ------------------------------------------------------------------------------------------------ the planners of a flight


def prepared_agent(tmp_path, config):
    """The recipe through the launcher's preparation (python -m raum --prepare-only: no GPU, no process), then
    the agent built from the prepared options exactly as ``activebench run --agent raum --agent-options`` builds it."""
    from raum import launch
    from raum.agent import build
    output = tmp_path / 'prepared'
    launch.prepare(config, output, lightweight_recording=True)
    options = json.loads((output / 'agent-options.json').read_text())
    return build(dict(options, output_dir=str(tmp_path / 'method'), episode_id='route-repair-planners')), options


def prepare_or_skip(tmp_path, config):
    try:
        return prepared_agent(tmp_path, config)
    except FileNotFoundError as error:                           # the recipe's interpreters / native modules
        pytest.skip('the workstation recipe cannot be prepared here: %s' % error)


# ------------------------------------------------------------------------------------------------ in flight
SNAPSHOT = SimpleNamespace(episode_id='episode', metadata=dict(estimator_gauge_generation=0, estimator_instance_id='instance'))


def continuous_host(grid, started_s, route_repair='local_continuous_v1', **options):
    """The host with the fields a decision that plans reads, and the planner process's part of the decision at the
    unit level: the hand-over's predicted pose and speed (the host's own _motion_start on the executing plan), the
    committed goal's route admitted by the real body sweep on the same grid, the reply registered as
    _planner_decision_action registers it."""
    agent = host(grid, started_s=started_s, route_repair=route_repair, motion_horizon_s=6., motion_accel=.5,
                 motion_max_speed=None, forward_heading='view_v1', turn_policy='whole_turn_v1', _room_issued={},
                 **options)
    agent._observe_catalog_qualification = lambda catalog, request: None
    agent.planned = []

    def plan(self, observation, *, state_ref, request):
        timed = self._motion_start(SimpleNamespace(gravity_transform=np.eye(4)), SNAPSHOT)
        current, route = straight()
        planner = owner(grid, admission_escape='leave_v1',
                        route_repair='none_v1' if route_repair is None else route_repair)
        out, _ = admit(planner, current, route, timed)
        admitted = bool(out['local']['admitted'])
        row = dict(goal_id='goal-1', feasible=admitted, action=out['action'].to_dict(), projection=out['projection'],
                   local_obstacle_safety=out['local'])
        self.planner.last_catalog = dict(rows=[row], room_choice=dict(selected_row=0 if admitted else None),
                                         goal_expires_monotonic_s=float('inf'))
        self.planned.append(dict(timed=timed, out=out, replanning=copy.deepcopy(getattr(self, '_monitor_replanning', None))))
        if not admitted:
            return AgentAction.hover(.2)
        self._room_issued[request['request_id']] = dict(row=row, request=request)
        self._motion_plans[request['request_id']] = dict(
            world=out['projection']['timed_world'], turn_end_s=out['projection'].get('turn_end_s'), created=NOW,
            gravity=np.eye(4), gauge=('episode', 'instance', 0))
        return out['action']
    return agent, plan


def continuous_decision(monkeypatch, boxes, started_s, world_options=None, **options):
    grid = world(*boxes, **(world_options or {}))
    agent, plan = continuous_host(grid, started_s, **options)
    monkeypatch.setattr(host_module.RaumUnifiedAgent, 'plan', plan, raising=False)
    action, rows = decide(agent)
    return agent, action, rows, grid


def test_a_decision_that_admits_nothing_or_may_not_issue_brakes_as_before(monkeypatch):
    # nothing admitted: a wall, and the predicted start already within the cut's floor of it is refused
    agent, action, rows, _ = continuous_decision(monkeypatch, (WALL,), MONITORS['conflict_far'][1])
    assert action.kind == 'hover' and rows[1]['branch'] == 'brake_no_plan' and rows[1]['why'] in ('cut_row', 'no_admitted_row')
    # a turn hold (an idle turn's anchor): no plan may be issued, so none is made
    agent, action, rows, _ = continuous_decision(monkeypatch, (PILLAR,), MONITORS['conflict_far'][1],
                                                 turn_hold='own_motion_v2', _recovery_turn_until=NOW + 1.)
    assert action.kind == 'hover' and (rows[1]['branch'], rows[1]['why']) == ('brake_no_plan', 'turn_hold')
    assert agent.planned == []
    # the executing plan's in-place turn is not finished: the planned command is not issued
    agent, plan = continuous_host(world(PILLAR), MONITORS['conflict_far'][1])
    agent._motion_current['turn_end_s'] = 3.
    monkeypatch.setattr(host_module.RaumUnifiedAgent, 'plan', plan, raising=False)
    action, rows = decide(agent)
    assert action.kind == 'hover' and (rows[1]['branch'], rows[1]['why']) == ('brake_no_plan', 'in_place_turn')
    assert not agent._motion_plans and not agent._room_issued


def test_the_planner_decision_waits_no_longer_than_a_brake_allows(monkeypatch):
    """_planner_decision's wait: the decision's own deadline, or under a monitor replan the moment from which a brake
    would no longer stop short of the block; a reply after it is abandoned like any late reply (the host hovers)."""
    import threading
    agent = host(world(), route_repair='local_continuous_v1')
    snapshot = SimpleNamespace(revision=3, episode_id='episode', metadata=SNAPSHOT.metadata)
    pin = SimpleNamespace(geometry_snapshot=snapshot, host_revision=7)
    request = dict(request_id='decision-4', state_ref=dict(revision=7))
    publication = dict(state_ref=dict(revision=7), ready_for_planning=True)
    waits = []

    class Worker:
        def decide(self, message, *, wait_until_monotonic_s):
            waits.append(wait_until_monotonic_s)
            return dict(outcome='timeout', decision_seq=1, reply=None)
    for name, value in dict(_active_pose_pin=pin, _room_active_request=request, bootstrap_only=False,
                            _takeoff_settled=lambda: True, condition=threading.Condition(), publications={7: publication},
                            snapshot_handoff=SimpleNamespace(lookup=lambda registered: pin), _goal_refusals=(),
                            _latest_native_identity=None, _reactive=None, _diagnostics={}, _goal_worker=Worker(),
                            maps=SimpleNamespace(diagnostics=None)).items():
        setattr(agent, name, value)
    agent._select_local_observation = lambda pins, gauge: (_ for _ in ()).throw(ValueError('no local depth'))
    monkeypatch.setattr(host_module, 'is_validated_composite', lambda pin: True)
    deadline = 5000.
    agent._planner_decision(snapshot, deadline)
    agent._monitor_replanning = dict(request_id='decision-4', reply_until_monotonic_s=4999.2)
    agent._planner_decision(snapshot, deadline)
    agent._monitor_replanning = dict(request_id='another-decision', reply_until_monotonic_s=4999.2)
    agent._planner_decision(snapshot, deadline)
    agent._monitor_replanning = dict(request_id='decision-4', reply_until_monotonic_s=5003.)
    agent._planner_decision(snapshot, deadline)
    assert waits == [deadline - host_module.PLANNER_REPLY_RESERVE_S, 4999.2, deadline - host_module.PLANNER_REPLY_RESERVE_S,
                     deadline - host_module.PLANNER_REPLY_RESERVE_S]
    decisions = [row for row in agent.records if row['event'] == 'planner_decision']
    assert [row['wait_until_monotonic_s'] for row in decisions] == waits
    timeouts = [row for row in agent.records if row['event'] == 'planner_decision_timeout']
    assert [row['waited_until_monotonic_s'] for row in timeouts] == waits
    assert agent._planner_reply == dict(outcome='timeout', status=None)


# ================================================================================================ timing (opt-in)
# python tests/raum/test_route_repair.py --timing cpu|cuda [cases]: the repair's wall time per row on a grid of the
# flown size (the planning volume 40 x 40 x 8 m at 0.1 m: 12.8 M cells) holding a six-room flat (about 30 thousand
# occupied and 290 thousand free cells). Not a test: nothing is asserted, and a CUDA run is the caller's decision
# (never while another process computes on the GPU).
FLOWN_VOLUME = ((-20.1, -20.1, -4.1), (19.9, 19.9, 3.9))
ROOM, HEIGHT, FLOOR_Z = (5., 4.), 2.4, -1.5                    # six rooms of 5 x 4 x 2.4 m, 3 by 2


def flat(device):
    """The flat: per room a floor, four walls of one cell with a 0.9 m door to the next room, free evidence inside."""
    grid = EvidenceGrid.for_volume(*FLOWN_VOLUME, .1, device=device, min_hits=1)
    origin = grid.origin.cpu().numpy()
    dim = [int(d) for d in grid.dim]
    cells = lambda lo, hi: [np.round((np.asarray(v, float) - origin) / grid.size).astype(int) for v in (lo, hi)]

    def mark(lo, hi, occupied):
        a, b = cells(lo, hi)
        ix, iy, iz = np.meshgrid(*[np.arange(p, q) for p, q in zip(a, b)], indexing='ij')
        ids = np.ravel_multi_index((ix.ravel(), iy.ravel(), iz.ravel()), dim)
        if occupied:
            grid.hit_t[ids], grid.hits[ids] = 5., 3
        else:
            grid.free_t[ids] = 1.
    rooms = []
    for i in range(3):
        for j in range(2):
            x0, y0 = -7.5 + i * ROOM[0], -4. + j * ROOM[1]
            x1, y1, z1 = x0 + ROOM[0], y0 + ROOM[1], FLOOR_Z + HEIGHT
            mark((x0, y0, FLOOR_Z), (x1, y1, z1), False)
            mark((x0, y0, FLOOR_Z - .1), (x1, y1, FLOOR_Z), True)                      # the floor
            for lo, hi in (((x0, y0, FLOOR_Z), (x0 + .1, y1, z1)), ((x1 - .1, y0, FLOOR_Z), (x1, y1, z1)),
                           ((x0, y0, FLOOR_Z), (x1, y0 + .1, z1)), ((x0, y1 - .1, FLOOR_Z), (x1, y1, z1))):
                mark(lo, hi, True)
            rooms.append((x0, y0))
    grid.revision += 1
    return grid, mark, rooms


def timing(device, cases=60):
    import torch
    rng = np.random.default_rng(20261115)
    grid, mark, rooms = flat(device)
    print('grid', [int(d) for d in grid.dim], 'cells', grid.count, 'device', grid.device, grid.counts(),
          'torch threads', torch.get_num_threads())
    z = FLOOR_Z + 1.2
    rows = []
    for case in range(cases):
        # a route of 2.6-3.6 m across a room, level, at 0 / 25 / 40 degrees to the walls, and one obstacle on it
        x0, y0 = rooms[case % len(rooms)]
        yaw = np.radians((0., 25., 40.)[case % 3])
        direction = np.array([np.cos(yaw), np.sin(yaw), 0.])
        start = np.array([x0 + .63 + rng.uniform(0., .2), y0 + .83 + rng.uniform(0., .2), z])
        length = rng.uniform(2.6, 3.6)
        current = pose(*start, yaw=yaw)
        route = [pose(*(start + STEP * i * direction), yaw=yaw) for i in range(1, int(round(length / STEP)) + 1)]
        kind = ('pillar', 'block', 'pillar', 'table', 'wall')[case % 5]
        centre = start + rng.uniform(1.2, 1.9) * direction
        if kind == 'pillar':                               # furniture leg to wardrobe: floor to above the route
            half = rng.uniform(.1, .4, 2)
            box = ((*(centre[:2] - half), FLOOR_Z), (*(centre[:2] + half), z + .8))
        elif kind == 'block':                              # a long piece along the route: the span is 2 m and more
            half = np.array([rng.uniform(.6, 1.), rng.uniform(.2, .5)])
            box = ((*(centre[:2] - half), FLOOR_Z), (*(centre[:2] + half), z + .8))
        elif kind == 'table':                              # a surface 0.3 m under the route
            half = rng.uniform(.3, .6, 2)
            box = ((*(centre[:2] - half), z - .4), (*(centre[:2] + half), z - .3))
        else:                                              # a wall across the room: nothing leads around
            box = ((centre[0], y0 + .1, FLOOR_Z), (centre[0] + .1, y0 + ROOM[1] - .1, FLOOR_Z + HEIGHT))
        box = tuple(tuple(round(float(v), 1) for v in corner) for corner in box)
        saved = [field.clone() for field in (grid.hit_t, grid.hits)]
        mark(*box, True)
        grid.revision += 1
        timed = dict(TIMED, start=route[3], v0=.4) if case % 2 else TIMED
        results = {}
        for value in ('none_v1', 'local_v1'):
            planner = owner(grid, admission_escape='leave_v1', route_repair=value)
            admit(planner, current, route, timed)                                  # the dilation of this revision
            out = admit(planner, current, route, timed)[0]
            results[value] = out
        grid.hit_t.copy_(saved[0])
        grid.hits.copy_(saved[1])
        grid.revision += 1
        repair = results['local_v1']['local']['body_sweep']['route_repair']
        rows.append(dict(kind=kind, outcome=repair['outcome'], limit=repair.get('limit'), detail=repair.get('detail'),
                         repair_s=repair['wall_s'], search_s=repair.get('search_s'), nodes=repair.get('nodes'),
                         box=repair.get('box_cells'), replaced_m=repair.get('replaced_m'),
                         sweep_none_s=results['none_v1']['local']['body_sweep']['wall_s'],
                         sweep_local_s=results['local_v1']['local']['body_sweep']['wall_s']))
    ms = lambda values: 'median %.1f ms, max %.1f ms (n=%d)' % (1e3 * np.median(values), 1e3 * np.max(values), len(values))
    count = lambda key: {str(value): sum(1 for row in rows if key(row) == value) for value in sorted({key(row) for row in rows}, key=str)}
    print('rows by obstacle', count(lambda row: row['kind']))
    print('outcomes', count(lambda row: row['outcome'] + ''.join(':' + str(row[k]) for k in ('limit', 'detail') if row[k])))
    searched = [row for row in rows if row['search_s'] is not None]
    repaired = [row for row in rows if row['outcome'] == 'repaired']
    print('repair, whole (span, search, splice, re-timing, re-sweep), all rows:  ', ms([row['repair_s'] for row in rows]))
    print('repair, whole, repaired rows:                                         ', ms([row['repair_s'] for row in repaired]))
    print('search stage (crop, cells, Dijkstra, shortening), rows with a search: ', ms([row['search_s'] for row in searched]))
    print('searched cells per row: median %d, max %d; largest box %s cells; replaced span median %.2f m, max %.2f m' % (
        np.median([row['nodes'] for row in searched]), max(row['nodes'] for row in searched),
        max((row['box'] for row in searched), key=lambda box: int(np.prod(box))),
        np.median([row['replaced_m'] for row in searched]), max(row['replaced_m'] for row in searched)))
    print('body sweep of the row, none_v1:                                       ', ms([row['sweep_none_s'] for row in rows]))
    print('body sweep of the row, local_v1:                                      ', ms([row['sweep_local_s'] for row in rows]))

if __name__ == '__main__':
    if sys.argv[1:] == ['--record-base']:
        record_base()
    elif len(sys.argv) in (3, 4) and sys.argv[1] == '--timing' and sys.argv[2] in ('cpu', 'cuda'):
        timing(sys.argv[2], *(int(value) for value in sys.argv[3:]))
    else:
        raise SystemExit('usage: python tests/raum/test_route_repair.py --record-base | --timing cpu|cuda [cases]')
