"""route_start cell_centre_v1 (a flight on apartment_1 at D0 stalled from 75 to 246 s).

The native route starts at the off-centre estimate and draws a chord to the second path cell's centre. Resting 0.04 m
from a cell face with a diagonal first Dijkstra step, that chord clips the face neighbour, which is observed free but
off the dilated free graph, so route_free_check graph_v0 rejects the row. cell_centre_v1 rebuilds such a from-rest row
once as current -> centre(cells[0]) -> centre(cells[1]) -> ... and keeps it only when the unchanged free check and
local checks pass. A synthetic dense graph reproduces the corner (planner frame z up, one 0.2 m layer)."""
import builtins
from pathlib import Path
import sys
from types import CodeType, FunctionType, ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def native_wp2path(monkeypatch):
    """R3CON's own wp2path (planning/utils.py) by its code objects: the package __init__ and mapping/ (LPIPS on CUDA)
    stay unloaded; the route under test is the native interpolation plus the method's free-graph smoothing."""
    from scipy.special import comb
    path = Path(__file__).resolve().parents[2] / 'third_party/r3con/planning/utils.py'
    code = compile(path.read_bytes(), str(path), 'exec', dont_inherit=True)
    namespace = dict(__builtins__=builtins.__dict__, __name__='r3con_planning_utils_fixture', np=np, torch=torch,
                     comb=comb)
    for constant in code.co_consts:
        if isinstance(constant, CodeType) and constant.co_name in ('rotation_from_z_batch', 'bezier_curve',
                                                                  'angle_between_vec', 'slerp', 'wp2path'):
            namespace[constant.co_name] = FunctionType(constant, namespace, constant.co_name)
    namespace['wp2path'].__defaults__ = (.05, .1)
    utils = ModuleType('planning.utils')
    utils.wp2path = namespace['wp2path']
    package = ModuleType('planning')
    package.utils = utils
    monkeypatch.setitem(sys.modules, 'planning', package)
    monkeypatch.setitem(sys.modules, 'planning.utils', utils)

from raum.planning.base_planner import CandidateNoMotion
from raum.planning.room_planner import RoomOnlinePolicy
from raum.ports.motion import AgentMotionModel

SIZE = .2
DIM = (8, 8, 1)
START = (1, 1, 0)                                    # the camera's cell
PATH = [START, (2, 2, 0), (3, 2, 0), (4, 2, 0), (5, 2, 0)]   # diagonal first step, then straight along +x
FACE = (1, 2, 0)                                     # the face neighbour the direct chord clips: free, off-graph
CORNER = np.array([.22, .36, .1])                    # 0.04 m from the start cell's +y face (toward FACE)
CENTRE = np.array([.3, .3, .1])                      # the start cell's centre (a chord from here is free)
LEVEL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])   # OpenCV camera looking along +x, z up


def cell_of(point):
    return tuple(int(v) for v in np.floor(np.asarray(point, dtype=np.float32) / np.float32(SIZE)))


def centre_of(index):
    return (np.asarray(index, dtype=float) + .5) * SIZE


def pose(position):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = LEVEL, position
    return matrix


def planner(position=CORNER, graph=None, **attributes):
    """A RoomOnlinePolicy with the synthetic grid: free everywhere, the dense graph the path cells only."""
    graph = {cell: [] for cell in (PATH if graph is None else graph)}
    free = np.ones(DIM, bool)

    def xyz_2_index(xyz):
        return torch.floor(xyz / SIZE).int().tolist()

    def index_2_xyz(indices):
        return torch.as_tensor((np.asarray(indices, dtype=float).reshape(-1, 3) + .5) * SIZE, dtype=torch.float32)
    voxel = SimpleNamespace(dim=torch.tensor(DIM), size=torch.tensor([SIZE] * 3), bbox=torch.zeros(2, 3),
                            occ_mask=torch.zeros(int(np.prod(DIM)), dtype=torch.bool),
                            free_mask=torch.as_tensor(free.reshape(-1)), xyz_2_index=xyz_2_index,
                            index_2_xyz=index_2_xyz, graph=SimpleNamespace(dense_graph=graph))
    agent = RoomOnlinePolicy.__new__(RoomOnlinePolicy)
    agent._evidence = SimpleNamespace(voxel_map=voxel, current_pose=pose(position), safety_margin_m=.155)
    agent.device = 'cpu'
    agent._check_recovery_deadline = lambda *a, **k: None
    agent._active_route_diagnostic = None
    agent.current_start_prior = False
    agent.local_obstacle_safety = False
    agent._local_safety_header = None
    agent.max_execution_prefix_s = 2.
    agent.motion = AgentMotionModel(.5, np.radians(60.), np.radians(60.))
    agent.timed_motion = None
    for name, value in attributes.items():
        setattr(agent, name, value)
    return agent


def route_row(agent, cells=PATH):
    target = pose(centre_of(cells[-1]))
    return agent.route(target, np.asarray(cells), 0, 0)


def positions(row):
    return np.asarray(row['native_path_se3'])[:, :3, 3]


TIMED = dict(horizon_s=6., accel=.5, forward_facing='view_v1', whole_turn=True)


def test_the_direct_chord_from_the_corner_clips_the_off_graph_face_neighbour():
    agent = planner()
    route = agent._native_route(agent._evidence.current_pose, LEVEL, np.asarray(PATH))
    points = np.asarray([np.asarray(m)[:3, 3] for m in route])
    assert FACE in {cell_of(p) for p in points}
    assert agent._route_is_free(route) is False


@pytest.mark.parametrize('timed', [None, TIMED, dict(TIMED, start=pose(CORNER), v0=0.)])
def test_graph_v0_rejects_and_cell_centre_v1_admits_from_rest(timed):
    direct = route_row(planner(timed_motion=timed))
    assert direct['rejection'] == 'native smoothed route leaves free graph' and not direct['feasible']
    assert 'route_start' not in direct                       # estimate_v0 (default): the row as before
    row = route_row(planner(timed_motion=timed, route_start='cell_centre_v1'))
    assert row['feasible'] and row['rejection'] is None and row['route_free_failure_index'] is None
    receipt = row['route_start']
    assert receipt['policy'] == 'cell_centre_v1' and receipt['applied'] and receipt['anchored_free']
    assert receipt['direct_failure_index'] == direct['route_free_failure_index'] is not None
    assert receipt['anchored_sweep'] is None                 # no local safety in this stand-in
    cells = [cell_of(p) for p in positions(row)]
    assert set(cells) <= set(PATH)                           # every sample in graph cells (the start cell is one)
    # the first segment stays inside the start cell: the samples leave it once, straight into the diagonal cell
    leave = next(i for i, c in enumerate(cells) if c != START)
    assert all(c == START for c in cells[:leave]) and START not in cells[leave:] and cells[leave] == PATH[1]


def test_the_rebuilt_route_starts_at_the_estimate_and_passes_the_start_cell_centre():
    agent = planner()
    route = agent._native_route(agent._evidence.current_pose, LEVEL, np.asarray(PATH), start_cell_centre=True)
    points = np.asarray([np.asarray(m)[:3, 3] for m in route])
    assert np.allclose(points[0], CORNER, atol=1e-6)
    assert np.allclose(points[-1], centre_of(PATH[-1]), atol=1e-6)
    assert agent._route_is_free(route) is True


def test_unchanged_when_the_direct_chord_is_free():
    plain = route_row(planner(position=CENTRE, timed_motion=TIMED))
    row = route_row(planner(position=CENTRE, timed_motion=TIMED, route_start='cell_centre_v1'))
    assert plain['feasible'] and row.pop('route_start') == dict(policy='cell_centre_v1', applied=False,
        direct_failure_index=None, anchored_free=None, anchored_sweep=None, skipped='direct_free')
    assert row == plain


@pytest.mark.parametrize('case,why', [('moving', 'moving_start'), ('off_graph', 'start_cell_off_graph'),
                                      ('not_current', 'start_cell_not_current')])
def test_unchanged_when_moving_off_graph_or_not_from_the_current_cell(case, why):
    timed, graph, cells = TIMED, None, PATH
    if case == 'moving':
        timed = dict(TIMED, start=pose(CORNER), v0=.3)
    elif case == 'off_graph':
        graph = PATH[1:]                                     # the camera's start cell is not a graph member
    else:
        cells = [(2, 1, 0)] + PATH[1:]                       # the path's first cell is not the camera's cell
        graph = cells
    kwargs = dict(timed_motion=timed, graph=graph)
    plain = route_row(planner(**kwargs), cells)
    row = route_row(planner(route_start='cell_centre_v1', **kwargs), cells)
    receipt = row.pop('route_start')
    assert receipt['skipped'] == why and not receipt['applied'] and receipt['anchored_free'] is None
    assert receipt['direct_failure_index'] == plain['route_free_failure_index']
    assert row == plain and plain['rejection'] == 'native smoothed route leaves free graph'


def sweep_stub(admit_anchored, calls):
    """local_safety_source body_sweep_v1 with a recorded stand-in for the sweep (with its cut)."""
    def body_sweep(current, route, timed, matrices, action, projection, duration, free):
        calls.append(free)
        admitted = bool(free and admit_anchored)
        sweep = dict(policy='body_sweep_v1', first=dict(admitted=admitted, clear_m=.4))
        return dict(matrices=matrices, action=action, projection=projection, duration=duration,
                    local=dict(admitted=admitted, reason=None if admitted else 'body_sweep_occupied', body_sweep=sweep))
    return body_sweep


@pytest.mark.parametrize('admit', [True, False])
def test_the_rebuilt_route_goes_through_the_body_sweep_and_is_kept_only_when_it_passes(admit):
    calls = []
    agent = planner(timed_motion=TIMED, route_start='cell_centre_v1', local_obstacle_safety=True,
                    local_safety_source='body_sweep_v1')
    agent._body_sweep_route = sweep_stub(admit, calls)
    row = route_row(agent)
    assert calls == [False, True]                            # the direct row (receipt only), then the rebuilt one
    receipt = row['route_start']
    assert receipt['anchored_free'] and receipt['anchored_sweep']['admitted'] is admit
    assert receipt['applied'] is admit and row['feasible'] is admit
    if admit:
        assert row['local_obstacle_safety']['admitted'] and row['rejection'] is None
    else:   # the direct route and its verdicts stand
        assert row['rejection'] == 'native smoothed route leaves free graph'
        assert row['route_free_failure_index'] == receipt['direct_failure_index']
        assert row['local_obstacle_safety']['reason'] == 'body_sweep_occupied'


def test_a_rebuilt_route_without_motion_leaves_the_direct_row(monkeypatch):
    agent = planner(timed_motion=TIMED, route_start='cell_centre_v1')
    plain = route_row(planner(timed_motion=TIMED))
    original = agent._timed_route

    def timed_route(current, route, timed):
        if len(route) and np.allclose(np.asarray(route[0])[:3, 3], CORNER) and len(agent._calls) == 1:
            raise CandidateNoMotion('projected_no_controller_motion', 'timed route has no motion')
        agent._calls.append(1)
        return original(current, route, timed)
    agent._calls = []
    monkeypatch.setattr(agent, '_timed_route', timed_route)
    row = route_row(agent)
    assert row.pop('route_start')['skipped'] == 'anchored_projected_no_controller_motion'
    assert row == plain
