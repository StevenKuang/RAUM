"""route_rules (default none_v1 = the behaviour before the option, bit for bit): one rule for the route search and
for the check.

The body-radius-plus-margin computation and the check's rules must be the same for the route search and for
the check. The admission searched a route on the 0.2 m free-voxel graph (that graph's own margin, no floor rule) and
then swept the timed command on the 0.1 m evidence grid (body radius + BODY_SWEEP_MARGIN_M, floor rule): more than
half of the routes it found failed its own test, most of them within 0.2 m of the start. check_v1 applies the
sweep's own point test to the graph cells before the search, lets the route start at the predicted pose over a
first leg that passes the test, and tests the found route with the admission's own test before it is timed.

The worlds are a real EvidenceGrid (0.1 m) and a 0.2 m voxel graph over the same volume, as in a flight (a voxel
centre lies on the corner of eight evidence cells). What the code before the option returns for them was recorded with
``python tests/raum/test_route_rules.py --record-base`` before any source change
(rules_base_results.json in the test fixtures)."""
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_route_repair import (EvidenceGrid, LO, HI, MOTION, RADIUS, TIMED, _ids, canonical, pose)
from test_route_start import native_wp2path  # noqa: F401  (R3CON's own wp2path, by its code objects)

from raum.planning import goal_actions as ga
from raum.planning.navigation import initial_native_edges

ROOT = Path(__file__).resolve().parents[2]
BASE_COMMIT = 'cdc4155f'
SIZE = .2                                                      # the planning graph's cells
DIM = (30, 20, 15)                                             # over the evidence grid's volume (60 x 40 x 30 cells)
DIRECTIONS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
LENGTHS = np.linalg.norm(DIRECTIONS * SIZE, axis=1)
INTERIOR = ((-.6, -1.6, -.6), (4.6, 1.6, 1.2))                 # the graph: cells inside this box that hold no occupied cell
FREE = ((-.6, -1.6, -.7), (4.6, 1.6, 1.2))
FLOOR = ((-.6, -1.6, -.8), (4.6, 1.6, -.7))
VEHICLE = (.03, .05, .05)                                      # in graph cell (5, 10, 7), off its centre (0.1, 0.1, 0.0)
GOAL = (19, 10, 7)                                             # the graph cell with centre (2.9, 0.1, 0.0)
WALL_BESIDE = ((-.6, .3, -.7), (1., .4, 1.2))                  # along the first metre; its swept radius reaches y = 0.1
LOW_TABLE = ((.3, -.5, -.3), (.9, .7, -.2))                    # top 0.2 m under the graph layer of the vehicle
ACROSS = lambda low, high: (((1.5, -1.6, -.7), (1.6, low, 1.2)), ((1.5, high, -.7), (1.6, 1.6, 1.2)))
CEILING = ((-.6, -1.6, 1.2), (4.6, 1.6, 1.3))
# name -> occupied boxes (the worlds of the recorded base)
WORLDS = dict(
    open=(),
    wall_margin=(WALL_BESIDE,),
    low_floor=(LOW_TABLE,),
    door_aligned=ACROSS(-.2, .4),            # 0.6 m: the two free evidence rows lie on either side of a graph row
    door_shifted=ACROSS(-.3, .3),            # 0.6 m, 0.1 m aside: no graph row lies inside the two free evidence rows
    walled=(((1.5, -1.6, -.7), (1.6, 1.6, 1.2)),),
)
# worlds added after the record (their none_v1 rows are computed in the test that reads them)
MORE_WORLDS = dict(
    door_aligned_room=ACROSS(-.2, .4) + (CEILING,),     # the doors in a room with a ceiling: no way over the wall
    door_shifted_room=ACROSS(-.3, .3) + (CEILING,),
    # a corridor 1.4 m wide (its middle at y = -0.2) under a ceiling; the vehicle and the goal lie 0.4 m from one wall
    corridor=(((-.6, .5, -.7), (4.6, .6, 1.2)), ((-.6, -1., -.7), (4.6, -.9, 1.2)), CEILING),
)
CORRIDOR_MIDDLE_Y = -.2


def world(name):
    """(evidence grid, graph mask): the corridor with a floor and the world's boxes occupied; the graph holds every
    0.2 m cell of the interior without an occupied evidence cell in it (no margin of its own: the plainest graph)."""
    grid = EvidenceGrid.for_volume(LO, HI, .1, device='cpu', min_hits=1)
    grid.free_t[_ids(grid, FREE)] = 1.
    for box in (FLOOR,) + tuple(WORLDS[name] if name in WORLDS else MORE_WORLDS[name]):
        ids = _ids(grid, box)
        grid.hit_t[ids], grid.hits[ids] = 5., 3
    grid.revision += 1
    occupied = grid.occupied().reshape(60, 40, 30).numpy()
    coarse = occupied.reshape(30, 2, 20, 2, 15, 2).any(axis=(1, 3, 5))
    lo, hi = (np.round((np.asarray(v) - np.asarray(LO)) / SIZE).astype(int) for v in INTERIOR)
    mask = np.zeros(DIM, bool)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return grid, mask & ~coarse


def equip(p, grid, mask, position=VEHICLE, timed=TIMED, lower=LO):
    """Give a planner the fields its admission route reads: the compiled search on the graph of ``mask``, the native
    route with its smoothing and free check, the timed command and the evidence grid of the body sweep."""
    graph = SimpleNamespace(directions=DIRECTIONS, direction_distances=LENGTHS, dim=np.array(mask.shape),
                            previous_traversable_mask=None, dense_graph=defaultdict(list))
    initial_native_edges(graph, np.argwhere(mask), mask)
    origin = torch.tensor(lower, dtype=torch.float32)

    def xyz_2_index(xyz):
        return torch.floor((xyz.cpu() - origin) / SIZE).int()

    def index_2_xyz(indices):
        return (torch.as_tensor(np.asarray(indices, dtype=np.float32).reshape(-1, 3)) + .5) * SIZE + origin
    upper = np.asarray(lower) + np.asarray(mask.shape) * SIZE
    voxel = SimpleNamespace(graph=graph, dim=np.array(mask.shape), size=np.full(3, SIZE, np.float32),
                            bbox=np.array([lower, upper], np.float32), xyz_2_index=xyz_2_index, index_2_xyz=index_2_xyz)
    p._compiled_graph, p._path_batch = None, None
    p._admission_traversable = mask.ravel()
    p._evidence = SimpleNamespace(voxel_map=voxel, current_pose=pose(*position), safety_margin_m=.155)
    p._catalog_phases = SimpleNamespace(annotations={}, call=lambda name, function, *a, **k: function(*a, **k))
    p._native = SimpleNamespace(paths=lambda *_: (_ for _ in ()).throw(AssertionError('compiled search expected')))
    p._goal_stage_context = dict(deadline_monotonic_s=time.monotonic() + 1e6)
    p._check_recovery_deadline = lambda *a, **k: None
    p._active_route_diagnostic = None
    p.motion, p.timed_motion, p.max_execution_prefix_s = MOTION, timed, 6.
    p._local_safety_header, p.evidence_grid = None, grid
    return p


def planner(grid, mask, position=VEHICLE, timed=TIMED, **attributes):
    """A GoalActionPlanner with the fields its admission route reads (equip) and the flown options of the route."""
    p = object.__new__(ga.GoalActionPlanner)
    p.path_search, p.device = 'compiled_dijkstra_v1', 'cpu'
    p.current_start_prior, p.local_obstacle_safety = False, True
    p.local_safety_source, p.admission_escape = 'body_sweep_v1', 'leave_v1'
    p.body_sweep_margin_m, p.command_cap_s, p.goal_candidates = .05, None, 'global'
    equip(p, grid, mask, position, timed)
    for name, value in attributes.items():
        setattr(p, name, value)
    return p


def goal_at(cell=GOAL):
    centre = np.asarray(LO) + (np.asarray(cell) + .5) * SIZE
    return dict(goal_id='goal-%d-%d-%d' % tuple(cell), priority_class='static', region_id=1, gain=10., position_id=3,
                heading_id=1, target_pose_c2w_cv=pose(*centre).tolist())


def admit(p, goal=None):
    """The admission's route of one goal, as admit_goals asks for it: (row, the searched path of graph cells)."""
    goal = goal_at() if goal is None else goal
    current = np.asarray(p._evidence.current_pose, float)
    target = np.asarray(goal['target_pose_c2w_cv'], float)[:3, 3]
    (path,), (length,) = p._compiled_paths(current, [target])
    p._path_batch = {goal['goal_id']: ([path], [length])}
    row = p._admission_route(goal, current, dict(region_ids=[1]))
    return row, [tuple(int(v) for v in cell) for cell in path]


def row_result(row, path):
    """What the row keeps (without wall times): feasibility, the route's poses, the command, the sweep's receipt."""
    local = json.loads(json.dumps(canonical(row.get('local_obstacle_safety'))))
    if local is not None:
        local['body_sweep'].pop('wall_s', None)
        local['body_sweep'].get('route_repair', {}).pop('wall_s', None)
    sweep = (local or {}).get('body_sweep') or {}
    samples = (row.get('projection') or {}).get('timed_world') or []
    summary = dict(feasible=row['feasible'], rejection=row['rejection'], path_cells=len(path),
                   first=sweep.get('first'), cut=None if 'cut' not in sweep else sweep['cut'].get('admitted'),
                   end_xyz=None if not samples else np.asarray(samples[-1]['c2w'])[:3, 3].tolist(),
                   issued_s=(row.get('projection') or {}).get('issued_execution_estimate_s'))
    full = dict(path=path, local=local, action=row.get('action'), projection=row.get('projection'),
                route=row.get('native_path_se3'), feasible=row['feasible'], rejection=row['rejection'],
                full_execution_s=row.get('full_execution_s'), score=row.get('score'))
    blob = json.dumps(canonical(full), sort_keys=True, separators=(',', ':')).encode()
    return dict(summary=canonical(summary), sha256=hashlib.sha256(blob).hexdigest())


TAKE_OVER = dict(TIMED, start=pose(.21, .07, .03), v0=.4)       # a moving hand-over: the predicted pose, 0.18 m on
CASES = [(name, timed_name) for name in WORLDS for timed_name in ('rest', 'take_over')]


def case(name, timed_name, goal=None, **attributes):
    grid, mask = world(name)
    p = planner(grid, mask, timed=TIMED if timed_name == 'rest' else TAKE_OVER, **attributes)
    row, path = admit(p, goal)
    return row, path, grid, p


V1_COMMIT = '867d1e91'
V1_CASES = [(name, timed_name) for name in list(WORLDS) + list(MORE_WORLDS) for timed_name in ('rest', 'take_over')]


def rules_receipt(row):
    """The row's route_rules receipt without its wall times."""
    return canonical({key: value for key, value in row['route_rules'].items() if not key.endswith('_s')})


FLOOR_M = .5


def rules_module():
    from raum.planning import route_rules
    return route_rules


def base_floor_first_violation(grid, pts, floor_m, tolerance_m=.02):
    """room_planner._floor_first_violation as cdc4155f has it (one floor_below and column_observed per sample): the
    reference of the vectorised rule both the sweep and the route search now read."""
    start_clearance = None
    z0 = float(pts[0][2]) if len(pts) else 0.
    for i, p in enumerate(pts):
        top = grid.floor_below(p)
        if top is None:
            if i > 0 and float(p[2]) < z0 - grid.size and not grid.column_observed(p, floor_m):
                return i
            continue
        clearance = float(p[2]) - top
        if clearance >= floor_m:
            continue
        if i == 0:
            start_clearance = clearance
        elif start_clearance is None or clearance < start_clearance - tolerance_m:
            return i
    return None


def samples_of(row):
    return np.asarray([np.asarray(sample['c2w'], float)[:3, 3] for sample in row['projection']['timed_world']])


def sweep_of(row):
    return row['local_obstacle_safety']['body_sweep']


# ------------------------------------------------------------------------------------------------ the option and its default
def test_the_default_is_the_base_behaviour_and_is_not_forwarded():
    rules = rules_module()
    assert rules.ROUTE_RULES == ('none_v1', 'check_v1', 'check_v2') and ga.ROUTE_RULES is rules.ROUTE_RULES
    assert ga.ROOM_OPTION_DEFAULTS['route_rules'] == 'none_v1'
    defaults = {name: default for name, default in ga.ROOM_OPTION_DEFAULTS.items()}
    assert ga.validate_room_options(**defaults)['route_rules'] == 'none_v1'
    assert ga.room_option_kwargs(SimpleNamespace()) == {}
    assert ga.room_option_kwargs(SimpleNamespace(route_rules='check_v1')) == dict(route_rules='check_v1')
    for value in ('check', 'check_v3', None, 1, True):
        with pytest.raises(ValueError, match='route_rules must be one of none_v1, check_v1, check_v2'):
            ga.validate_room_options(**dict(defaults, route_rules=value))
    # independent of route_repair: every pair of values is valid
    for value in ('check_v1', 'check_v2'):
        for repair in ga.ROUTE_REPAIRS:
            options = ga.validate_room_options(**dict(defaults, route_rules=value, route_repair=repair))
            assert (options['route_rules'], options['route_repair']) == (value, repair)


def test_the_declared_constants():
    rules = rules_module()
    assert (rules.TEST_STEP_M, rules.MAX_SEARCHES, rules.DECISION_WALL_S, rules.SMOOTH_ROUNDS) == (.005, 4, .15, (2, 0))
    assert (rules.NEAR_CELLS, rules.MID_CELLS, rules.NEAR_COST, rules.MID_COST) == (1, 3, 4., 2.)


def test_the_option_needs_the_swept_admission():
    check = ga.GoalActionPlanner._require_body_sweep_switches
    check(SimpleNamespace(route_rules='check_v1', local_safety_source='body_sweep_v1'))
    check(SimpleNamespace(route_rules='none_v1', local_safety_source='ledger_v1'))
    check(SimpleNamespace())
    for source in ('ledger_v1', 'frame_bank_v1'):
        for value in ('check_v1', 'check_v2'):
            with pytest.raises(ValueError, match='route_rules %s needs local_safety_source body_sweep_v1' % value):
                check(SimpleNamespace(route_rules=value, local_safety_source=source))


# ------------------------------------------------------------------------------------------------ one rule, one code
def random_grid(rng, dim=(22, 18, 16), density=None):
    grid = EvidenceGrid.for_volume((-1., -1., -1.), tuple(-1. + .1 * np.asarray(dim)), .1, device='cpu', min_hits=1)
    count = int(np.prod(dim))
    grid.free_t[torch.as_tensor(rng.random(count) < .5)] = 1.
    occupied = torch.as_tensor(rng.random(count) < (rng.choice([.004, .02, .08]) if density is None else density))
    grid.hit_t[occupied], grid.hits[occupied] = 5., 3
    grid.revision += 1
    return grid


def random_points(rng, grid, count):
    lo = grid.origin.numpy() - .15
    hi = lo + grid.dim.numpy() * grid.size + .3                 # some outside the grid
    points = rng.uniform(lo, hi, (count, 3))
    points[::5] = np.round(points[::5], 1)                      # some on cell faces and corners
    return points


def test_the_batched_floor_and_column_lookups_equal_the_scalar_ones():
    rng = np.random.default_rng(20261115)
    seen = dict(floor=0, no_floor=0, observed=0, not_observed=0)
    for _ in range(6):
        grid = random_grid(rng)
        points = random_points(rng, grid, 400)
        tops = grid.floor_below_many(points)
        scalar = [grid.floor_below(point) for point in points]
        assert [None if np.isnan(top) else float(top) for top in tops] == scalar
        seen['floor'] += sum(top is not None for top in scalar)
        seen['no_floor'] += sum(top is None for top in scalar)
        for depth in (.5, .2, 1.):
            observed = [grid.column_observed(point, depth) for point in points]
            assert grid.column_observed_many(points, depth).tolist() == observed
            seen['observed'] += sum(observed)
            seen['not_observed'] += len(observed) - sum(observed)
        assert len(grid.floor_below_many(np.empty((0, 3)))) == 0 and len(grid.column_observed_many(np.empty((0, 3)), .5)) == 0
        # one point alone, and a wider column and a shorter reach
        assert all((grid.floor_below_many(point[None])[0] == top) or (top is None and np.isnan(grid.floor_below_many(point[None])[0]))
                   for point, top in zip(points[:40], scalar[:40]))
        wide = grid.floor_below_many(points, radius_m=.25, max_drop_m=.6)
        assert [None if np.isnan(top) else float(top) for top in wide] == [grid.floor_below(point, .25, .6) for point in points]
    assert min(seen.values()) > 200, seen


def test_the_floor_rule_of_the_sweep_is_the_base_rule_point_by_point():
    """_floor_first_violation reads the vectorised rule (floor_rule_fails); on random grids and polylines it returns
    what cdc4155f's loop returns, and the rule against a given start is the rule of the two-point command."""
    from raum.planning.room_planner import _floor_first_violation, floor_rule_fails
    rng = np.random.default_rng(7)
    found = 0
    for _ in range(40):
        grid = random_grid(rng)
        for _ in range(12):
            start = rng.uniform((-.8, -.8, -.4), (.8, .4, .5))
            steps = rng.normal(0., .06, (rng.integers(1, 40), 3)) + rng.uniform(-.05, .05, 3)
            points = np.vstack((start, start + np.cumsum(steps, axis=0)))
            expected = base_floor_first_violation(grid, points, FLOOR_M)
            assert _floor_first_violation(grid, points, FLOOR_M) == expected
            found += expected is not None
            fails = floor_rule_fails(grid, points[1:], FLOOR_M, start=points[0])
            assert fails.tolist() == [base_floor_first_violation(grid, np.vstack((points[0], point)), FLOOR_M) is not None
                                      for point in points[1:]]
    assert found > 100
    assert _floor_first_violation(grid, np.empty((0, 3)), FLOOR_M) is None


def test_the_point_rule_of_the_sweep_is_one_lookup():
    """EvidenceGrid.sweep reads hit_at: the first point whose cell lies in blocked(radius), or outside the grid."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        grid = random_grid(rng)
        points = random_points(rng, grid, 300)
        linear, inside = grid.cells(torch.as_tensor(points))
        expected = (~inside | grid.blocked(RADIUS)[linear]).numpy()
        assert grid.hit_at(points, RADIUS).numpy().tolist() == expected.tolist()
        for a in range(0, 300, 30):
            where = np.flatnonzero(expected[a:a + 30])
            assert grid.sweep(points[a:a + 30], RADIUS) == (int(where[0]) if len(where) else None)
    assert grid.sweep(np.empty((0, 3)), RADIUS) is None and len(grid.hit_at(np.empty((0, 3)), RADIUS)) == 0


@pytest.mark.parametrize('name,timed_name', [('wall_margin', 'rest'), ('low_floor', 'rest'), ('low_floor', 'take_over'),
                                             ('door_shifted', 'rest')])
def test_a_cell_is_usable_exactly_when_the_sweeps_test_passes_at_its_centre(native_wp2path, name, timed_name):
    """The node filter against the admission's own functions, cell by cell: the sweep of the point (EvidenceGrid.
    sweep at the admission's radius) and the floor rule of the command [start, centre] (cdc4155f's loop)."""
    row, _, grid, p = case(name, timed_name, route_rules='check_v1')
    state = p._route_rules_state
    assert state.radius == pytest.approx(RADIUS) and state.floor_m == FLOOR_M
    expected = np.array([grid.sweep(centre[None], state.radius) is None
                         and base_floor_first_violation(grid, np.vstack((state.start_xyz, centre)), FLOOR_M) is None
                         for centre in state.centres])
    assert state.usable.tolist() == expected.tolist()
    assert 0 < expected.sum() < len(expected)
    assert (row['route_rules']['graph_cells'], row['route_rules']['usable_cells']) == (len(expected), int(expected.sum()))


# ------------------------------------------------------------------------------------------------ routes under the rules


@pytest.mark.parametrize('y', [.13, .16, .19])
def test_a_start_inside_the_swept_radius_leaves_it_under_the_rules(native_wp2path, y):
    """The predicted take-over pose lies inside the wall's swept radius: every first leg is tested by the sweep's own
    test with its leave rule (admission_escape leave_v1), and the route that is timed leaves the radius as the
    sweep of its command then finds (the route's first pose is the start in single precision: it is not tested as
    a step of 1e-8 m towards the wall)."""
    grid, mask = world('wall_margin')
    p = planner(grid, mask, timed=dict(TIMED, start=pose(.21, y, .03), v0=.4), route_rules='check_v1')
    assert bool(grid.hit_at(np.array([[.21, y, .03]]), RADIUS)[0])
    row, path = admit(p)
    rules, sweep = row['route_rules'], sweep_of(row)
    assert (rules['outcome'], rules['searches'], rules['first_leg']['start']) == ('passed', 1, 'predicted')
    assert 0 < rules['first_leg']['passed'] <= rules['first_leg']['usable']
    assert row['feasible'] and sweep['first']['admitted'] and sweep['first']['leave']['status'] == 'left'
    # without the leave rule the same start refuses every first leg: no route under the rules, today's row
    q = planner(grid, mask, timed=dict(TIMED, start=pose(.21, y, .03), v0=.4), route_rules='check_v1', admission_escape='none')
    refused, _ = admit(q)
    assert refused['route_rules']['first_leg']['passed'] == 0 and refused['route_rules']['outcome'] == 'fallback_unfiltered'
    assert not refused['feasible'] and sweep_of(refused)['first']['first_index'] == 0


def test_a_doorway_of_60_cm_stays_passable_when_a_graph_row_lies_in_its_free_band(native_wp2path):
    """0.6 m between the jambs leaves two free 0.1 m rows at the swept radius (0.205 m); the door whose free rows lie
    on either side of a graph row keeps that row at every height the floor rule allows, and the route goes through."""
    for name in ('door_aligned', 'door_aligned_room'):
        for timed_name in ('rest', 'take_over'):
            row, path, grid, p = case(name, timed_name, route_rules='check_v1')
            state = p._route_rules_state
            cells = np.stack(np.unravel_index(state.compiled.node_cell, state.compiled.shape), axis=1)
            door = state.usable[(cells[:, 0] == 12) & (cells[:, 1] == 10)]
            assert door.sum() >= 6                                   # the row y = 0.1, from 0.5 m above the floor up
            assert not state.usable[(cells[:, 0] == 12) & (cells[:, 1] == 9)].any()
            assert row['route_rules']['outcome'] == 'passed' and row['route_rules']['searches'] == 1 and row['feasible']
            assert sweep_of(row)['first']['admitted'] and 'cut' not in sweep_of(row)
            assert (12, 10, 7) in path and samples_of(row)[-1][0] > 2.3     # through the door at the vehicle's height


def test_a_doorway_the_cells_cannot_hold_under_the_rule_is_approached_as_before(native_wp2path):
    """The same door 0.1 m aside: its two free rows lie between two graph rows, whose centres fall into the swept
    radius of the jambs. The node filter closes the door at every height (it is the door the plain route is cut in
    front of: the sweep refuses the same cells). No route under the rules: the row is today's row, with a receipt."""
    for timed_name in ('rest', 'take_over'):
        row, path, grid, p = case('door_shifted_room', timed_name, route_rules='check_v1')
        state = p._route_rules_state
        cells = np.stack(np.unravel_index(state.compiled.node_cell, state.compiled.shape), axis=1)
        assert (cells[:, 0] == 12).sum() > 0 and not state.usable[cells[:, 0] == 12].any()
        assert row['route_rules']['outcome'] == 'fallback_unfiltered'
        plain, plain_path, _, _ = case('door_shifted_room', timed_name)
        assert path == plain_path and row_result(row, path) == row_result(plain, plain_path)
        assert sweep_of(plain)['first']['reason'] == 'body_sweep_occupied' and sweep_of(plain)['cut']['admitted']
        assert samples_of(row)[-1][0] < 1.5                          # cut in front of the door, as before


def test_the_searches_of_a_row_and_of_a_decision_are_bounded(native_wp2path, monkeypatch):
    rules = rules_module()
    monkeypatch.setattr(rules, 'MAX_SEARCHES', 1)
    row, path, grid, p = case('door_shifted', 'rest', route_rules='check_v1')
    assert (row['route_rules']['outcome'], row['route_rules']['searches']) == ('searches_exhausted', 1)
    assert row['local_obstacle_safety'] is not None                  # the row is swept (and cut or refused) as any row
    monkeypatch.setattr(rules, 'MAX_SEARCHES', 4)
    row, path, grid, p = case('door_shifted', 'rest', route_rules='check_v1', _route_rules_spent_s=rules.DECISION_WALL_S + .01)
    assert (row['route_rules']['outcome'], row['route_rules']['searches']) == ('decision_budget', 1)
    assert p._route_rules_spent_s == rules.DECISION_WALL_S + .01


def test_a_goal_whose_own_cell_fails_keeps_its_meaning(native_wp2path):
    """A goal in the swept radius of the wall: its cell is not usable. It stays the route's last cell; the route
    leads to it through usable cells and the sweep of the timed command cuts it short of the goal, further on than
    the plain route (which runs along the wall inside its radius)."""
    goal = goal_at((9, 10, 7))                                       # centre (0.9, 0.1, 0.0), 0.2 m from the wall
    row, path, grid, p = case('wall_margin', 'rest', goal, route_rules='check_v1')
    state = p._route_rules_state
    assert path[-1] == (9, 10, 7) and state.goal_fails(path[-1])
    assert all(state.usable[state.compiled._node(cell)] for cell in path[1:-1])
    assert row['route_rules']['outcome'] == 'passed_to_goal_cell'
    plain, plain_path, _, _ = case('wall_margin', 'rest', goal)
    assert not sweep_of(plain)['first']['admitted'] and not sweep_of(row)['first']['admitted']
    assert sweep_of(row)['first']['clear_m'] > sweep_of(plain)['first']['clear_m'] + .3
    assert row['feasible'] and sweep_of(row)['cut']['admitted']
    # no unusable cell is passed through on the way to another goal
    far, far_path, _, q = case('wall_margin', 'rest', route_rules='check_v1')
    q._route_rules_state.search([(9, 10, 7), GOAL])
    (through,), _ = q._route_rules_state.search([GOAL])
    assert through == far_path and (9, 10, 7) not in through


def test_without_evidence_the_search_and_the_refusal_are_todays(native_wp2path):
    row, path, _, p = case('wall_margin', 'rest', route_rules='check_v1', evidence_grid=None)
    plain, plain_path, _, _ = case('wall_margin', 'rest', evidence_grid=None)
    assert path == plain_path and row_result(row, path) == row_result(plain, plain_path)
    assert row['rejection'] == 'evidence_grid_unavailable' and 'route_rules' not in row and p._route_rules_state is None


def test_the_search_of_a_decision_is_built_once_and_again_when_the_evidence_changes(native_wp2path):
    grid, mask = world('wall_margin')
    p = planner(grid, mask, route_rules='check_v1')
    row, path = admit(p)
    state = p._route_rules_state
    again, again_path = admit(p)
    assert p._route_rules_state is state and again_path == path and state.graph.searches == 1
    ids = _ids(grid, ((1.5, -.3, -.7), (1.6, .3, .5)))               # something new on the route
    grid.hit_t[ids], grid.hits[ids] = 6., 3
    grid.revision += 1
    goal = goal_at()
    current = np.asarray(p._evidence.current_pose, float)
    row = p._admission_route(goal, current, dict(region_ids=[1]))    # the kept path of the old evidence is not used
    assert p._route_rules_state is not state and row['route_rules']['outcome'] == 'passed'
    assert sweep_of(row)['first']['admitted'] and grid.sweep(samples_of(row), RADIUS) is None
    kept = [list(cell) for cell in p._path_batch[goal['goal_id']][0][0]]
    assert kept == row['native_path_cells'] != [list(cell) for cell in path]


def test_the_rules_and_the_repair_are_independent(native_wp2path):
    both, path, grid, _ = case('wall_margin', 'rest', route_rules='check_v1', route_repair='local_v1',
                               _route_repair_spent_s=0., _route_repair_cache={})
    alone, alone_path, _, _ = case('wall_margin', 'rest', route_rules='check_v1')
    assert both['route_rules']['outcome'] == 'passed' and sweep_of(both)['route_repair']['outcome'] == 'not_blocked'
    assert path == alone_path and both['action'] == alone['action']
    repair, repair_path, _, _ = case('wall_margin', 'rest', route_repair='local_v1', _route_repair_spent_s=0.,
                                     _route_repair_cache={})
    assert 'route_rules' not in repair and 'route_repair' in sweep_of(repair)
    assert repair_path == case('wall_margin', 'rest')[1]


# ------------------------------------------------------------------------------------------------ check_v2: room where there is room
def test_the_room_of_a_cell_is_counted_in_cells_from_the_blocked_ones():
    """EvidenceGrid.cells_from_blocked against the blocked mask itself: a point is within k cells when a blocked cell
    lies in the cube of 2k + 1 cells around its own cell."""
    rng = np.random.default_rng(11)
    seen = set()
    for density in (.0003, .0006, .001, .004):
        grid = random_grid(rng, density=density)
        points = random_points(rng, grid, 250)
        dims = [int(d) for d in grid.dim]
        blocked = grid.blocked(RADIUS).reshape(dims).numpy()
        index = np.floor((points - grid.origin.numpy()) / grid.size).astype(int)
        expected = []
        for cell in index:
            if np.any(cell < 0) or np.any(cell >= dims):
                expected.append(0)
                continue
            near = lambda k: blocked[tuple(slice(max(c - k, 0), c + k + 1) for c in cell)].any()
            expected.append(0 if near(0) else 1 if near(1) else 3 if near(3) else 4)
        assert grid.cells_from_blocked(points, RADIUS, (1, 3)).tolist() == expected
        seen |= set(expected)
    assert seen == {0, 1, 3, 4}
    assert len(grid.cells_from_blocked(np.empty((0, 3)), RADIUS, (1, 3))) == 0


@pytest.mark.parametrize('timed_name', ['rest', 'take_over'])
def test_in_a_corridor_the_route_of_check_v2_runs_nearer_the_middle(native_wp2path, timed_name):
    """A corridor 1.4 m wide; the vehicle and the goal lie 0.4 m from one wall. check_v1 flies the shortest row that
    passes the check (0.4 m from that wall); check_v2 moves to a row with room on both sides and comes back at the
    goal. Both commands pass the unchanged sweep; the usable cells are the same."""
    rules = rules_module()
    results = {}
    for value in ('check_v1', 'check_v2'):
        row, path, grid, p = case('corridor', timed_name, route_rules=value)
        assert row['route_rules']['policy'] == value and row['route_rules']['outcome'] == 'passed' and row['feasible']
        assert sweep_of(row)['first']['admitted'] and grid.sweep(samples_of(row), RADIUS) is None
        results[value] = (row, path, p._route_rules_state)
    (row1, path1, state1), (row2, path2, state2) = results['check_v1'], results['check_v2']
    assert state1.usable.tolist() == state2.usable.tolist() and state1.cost is None
    assert set(np.unique(state2.cost).tolist()) == {1., rules.MID_COST, rules.NEAR_COST}
    off_middle = lambda row: np.abs(samples_of(row)[:, 1] - CORRIDOR_MIDDLE_Y)
    assert np.median(off_middle(row1)) == pytest.approx(.3, abs=.02)          # the row y = 0.1
    assert np.median(off_middle(row2)) == pytest.approx(.1, abs=.02)          # the row y = -0.1
    assert off_middle(row2).mean() < off_middle(row1).mean() - .1
    # the receipt: how much of each route lies in the bands (check_v1 carries none)
    receipt = row2['route_rules']['clearance']
    assert 'clearance' not in row1['route_rules']
    assert (receipt['near_cells'], receipt['mid_cells'], receipt['near_cost'], receipt['mid_cost']) == (1, 3, 4., 2.)
    assert receipt['path_cells'] == len(path2) - 1 and receipt['path_near'] == 0
    assert receipt['path_mid'] < state1_mid(state2, path1)
    assert receipt['usable_near'] > 0 and receipt['usable_mid'] > 0
    # a path's length is reported in metres, not as the search's cost
    (again,), (length,) = state2.search([path2[-1]])
    points = np.vstack((state2.start_xyz, state2.centres[[state2.compiled._node(cell) for cell in again[1:]]]))
    assert again == path2 and length == pytest.approx(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def state1_mid(state, path):
    """Cells of ``path`` (after its start) in the middle band of a check_v2 state."""
    return state.clearance_receipt(path)['path_mid']


def test_check_v2_still_passes_the_aligned_doorway_and_falls_back_at_the_shifted_one(native_wp2path):
    """The 0.6 m doorway whose only graph row rides the limit: three cells at the near cost, and the way through."""
    for name in ('door_aligned_room', 'door_aligned'):
        for timed_name in ('rest', 'take_over'):
            row, path, grid, p = case(name, timed_name, route_rules='check_v2')
            assert row['route_rules']['outcome'] == 'passed' and row['feasible']
            assert sweep_of(row)['first']['admitted'] and 'cut' not in sweep_of(row)
            assert (12, 10, 7) in path and samples_of(row)[-1][0] > 2.3
            assert row['route_rules']['clearance']['path_near'] >= 1         # the door's cells
    for timed_name in ('rest', 'take_over'):
        row, path, _, _ = case('door_shifted_room', timed_name, route_rules='check_v2')
        plain, plain_path, _, _ = case('door_shifted_room', timed_name)
        assert row['route_rules']['outcome'] == 'fallback_unfiltered' and 'clearance' not in row['route_rules']
        assert path == plain_path and row_result(row, path) == row_result(plain, plain_path)


@pytest.mark.parametrize('name,timed_name', [('wall_margin', 'rest'), ('wall_margin', 'take_over'), ('low_floor', 'rest'),
                                             ('low_floor', 'take_over'), ('open', 'rest'), ('walled', 'rest')])
def test_check_v2_decides_usable_cells_and_refusals_as_check_v1(native_wp2path, name, timed_name):
    row1, path1, _, p1 = case(name, timed_name, route_rules='check_v1')
    row2, path2, grid, p2 = case(name, timed_name, route_rules='check_v2')
    assert p1._route_rules_state.usable.tolist() == p2._route_rules_state.usable.tolist()
    assert p1._route_rules_state.first_leg == p2._route_rules_state.first_leg
    assert (row1['feasible'], row1['rejection'], row1['route_rules']['outcome']) == \
        (row2['feasible'], row2['rejection'], row2['route_rules']['outcome'])
    if row2['feasible']:
        assert sweep_of(row2)['first']['admitted'] and grid.sweep(samples_of(row2), RADIUS) is None
        state = p2._route_rules_state
        assert all(state.usable[state.compiled._node(cell)] for cell in path2[1:])
        # never nearer to the blocked cells than check_v1's route, counted over the path's cells
        near = lambda path: state.clearance_receipt(path)['path_near']
        assert near(path2) <= near(path1)


# ------------------------------------------------------------------------------------------------ the planners of a flight


# ================================================================================================ timing (opt-in)
# python tests/raum/test_route_rules.py --timing cpu|cuda [rows]: the node filter, the first leg and the row test
# with its re-searches on a grid of the flown size (the planning volume 40 x 40 x 8 m at 0.1 m: 12.8 M cells) holding
# the six-room flat of test_route_repair.py, with the 0.2 m graph of its rooms. Not a test: nothing is asserted, and
# a CUDA run is the caller's decision (never while another process computes on the GPU).
def timing(device, rows=60):
    from test_route_repair import FLOOR_Z, HEIGHT, ROOM, flat
    rules = rules_module()
    rules.load()
    rng = np.random.default_rng(20261115)
    grid, mark, rooms = flat(device)
    lower = np.asarray(grid.origin.cpu().numpy(), float)
    dims = [int(d) for d in grid.dim]
    occupied = grid.occupied().reshape(dims).cpu().numpy()
    free = grid.free().reshape(dims).cpu().numpy()
    pool = lambda cells: cells.reshape(dims[0] // 2, 2, dims[1] // 2, 2, dims[2] // 2, 2)
    base_mask = pool(free).any(axis=(1, 3, 5)) & ~pool(occupied).any(axis=(1, 3, 5))
    print('grid', dims, 'device', grid.device, grid.counts(), 'graph cells', int(base_mask.sum()),
          'torch threads', torch.get_num_threads())
    z = FLOOR_Z + 1.2
    out = []
    patch = pytest.MonkeyPatch()
    native_wp2path.__wrapped__(patch)
    try:
        for index in range(rows):
            x0, y0 = rooms[index % len(rooms)]
            start = np.array([x0 + .63 + rng.uniform(0., .2), y0 + .83 + rng.uniform(0., .2), z + rng.uniform(-.05, .05)])
            target = np.array([x0 + ROOM[0] - .9, y0 + ROOM[1] - .9 - rng.uniform(0., 1.), z])
            centre = .5 * (start + target)
            kind = ('pillar', 'table', 'none', 'wardrobe')[index % 4]
            saved = [field.clone() for field in (grid.hit_t, grid.hits)]
            if kind == 'pillar':
                half = rng.uniform(.1, .4, 2)
                mark((*(centre[:2] - half), FLOOR_Z), (*(centre[:2] + half), z + .8), True)
            elif kind == 'table':
                half = rng.uniform(.3, .6, 2)
                mark((*(centre[:2] - half), z - .4), (*(centre[:2] + half), z - .3), True)
            elif kind == 'wardrobe':                             # beside the start: its swept radius reaches the vehicle's row
                mark((start[0] - .3, start[1] + .25, FLOOR_Z), (start[0] + 1.2, start[1] + .6, z + .8), True)
            grid.revision += 1
            occupied_now = grid.occupied().reshape(dims).cpu().numpy()
            mask = base_mask & ~pool(occupied_now).any(axis=(1, 3, 5))
            timed = dict(TIMED, start=pose(*(start + (.15, .02, 0.))), v0=.4) if index % 2 else TIMED
            cell = tuple(int(v) for v in np.floor((target - lower) / SIZE))
            goal = dict(goal_at(), target_pose_c2w_cv=pose(*(lower + (np.asarray(cell) + .5) * SIZE)).tolist())
            results = {}
            for value in ('none_v1', 'check_v1'):
                p = planner(grid, mask, position=tuple(start), timed=timed, _route_rules_spent_s=0.)
                equip(p, grid, mask, tuple(start), timed, lower=tuple(lower))
                admit(p, goal)                 # the graph of this map compiled, the dilation of this revision cached
                p.route_rules, p._path_batch = value, None
                began = time.monotonic()
                row, path = admit(p, goal)
                results[value] = (row, time.monotonic() - began, p)
            grid.hit_t.copy_(saved[0])
            grid.hits.copy_(saved[1])
            grid.revision += 1
            row, wall, p = results['check_v1']
            receipt = row.get('route_rules') or {}
            sweep = lambda r: ((r.get('local_obstacle_safety') or {}).get('body_sweep') or {}).get('first') or {}
            out.append(dict(kind=kind, outcome=receipt.get('outcome'), searches=receipt.get('searches'),
                            filter_s=receipt.get('filter_s'), first_leg_s=receipt.get('first_leg_s'),
                            centres_s=receipt.get('centres_s'),
                            row_s=receipt.get('wall_s'), whole_s=wall, plain_s=results['none_v1'][1],
                            graph=receipt.get('graph_cells'), usable=receipt.get('usable_cells'),
                            plain_admitted=bool(sweep(results['none_v1'][0]).get('admitted')),
                            rules_admitted=bool(sweep(row).get('admitted')),
                            plain_clear=sweep(results['none_v1'][0]).get('clear_m'), rules_clear=sweep(row).get('clear_m')))
    finally:
        patch.undo()
    ms = lambda values: 'median %.1f ms, max %.1f ms (n=%d)' % (1e3 * np.median(values), 1e3 * np.max(values), len(values))
    count = lambda key: {str(v): sum(1 for r in out if key(r) == v) for v in sorted({key(r) for r in out}, key=str)}
    print('rows by obstacle', count(lambda r: r['kind']), 'outcomes', count(lambda r: r['outcome']),
          'searches per row', count(lambda r: r['searches']))
    print('graph cells median %d, usable median %d' % (np.median([r['graph'] for r in out]), np.median([r['usable'] for r in out])))
    print('node filter (centres, point test of every cell, closing), per decision: ', ms([r['filter_s'] for r in out]))
    print('   of it the cells\' centres (this file\'s stand-in map; once per graph):    ', ms([r['centres_s'] for r in out]))
    print('   node filter without the centres:                                     ', ms([r['filter_s'] - r['centres_s'] for r in out]))
    print('first leg (the start\'s neighbours, each leg tested), per decision:       ', ms([r['first_leg_s'] for r in out]))
    print('row test (route built and tested, re-searches), per row:                ', ms([r['row_s'] for r in out]))
    again = [r for r in out if r['searches'] and r['searches'] > 1]
    if again:
        print('row test of the rows searched again:                                    ', ms([r['row_s'] for r in again]))
    print('search + route + sweep of the row, check_v1:                            ', ms([r['whole_s'] for r in out]))
    print('search + route + sweep of the row, none_v1:                             ', ms([r['plain_s'] for r in out]))
    print('timed command passes the sweep whole: none_v1 %d of %d rows, check_v1 %d of %d' % (
        sum(r['plain_admitted'] for r in out), len(out), sum(r['rules_admitted'] for r in out), len(out)))
    for kind in sorted({r['kind'] for r in out}):
        sub = [r for r in out if r['kind'] == kind]
        print('   %-9s none_v1 whole %d / %d (median clear %.2f m), check_v1 whole %d / %d (median clear %.2f m)' % (
            kind, sum(r['plain_admitted'] for r in sub), len(sub), np.median([r['plain_clear'] or 0. for r in sub]),
            sum(r['rules_admitted'] for r in sub), len(sub), np.median([r['rules_clear'] or 0. for r in sub])))


if __name__ == '__main__':
    if sys.argv[1:] == ['--record-base']:
        record_base()
    elif sys.argv[1:] == ['--record-v1']:
        record_v1()
    elif len(sys.argv) in (3, 4) and sys.argv[1] == '--timing' and sys.argv[2] in ('cpu', 'cuda'):
        timing(sys.argv[2], *(int(value) for value in sys.argv[3:]))
    else:
        raise SystemExit('usage: python tests/raum/test_route_rules.py --record-base | --timing cpu|cuda [rows]')
