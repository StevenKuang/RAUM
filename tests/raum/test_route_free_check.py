"""route_free_check clearance_v1 (planning strategy, 2026-11-07): a sampled route point outside the dilated free
graph passes when its cell is observed free with at least the declared planner margin of clearance to native
occupied cells; graph_v0 keeps refusing it."""
from types import SimpleNamespace
import numpy as np
import torch

from raum.planning.base_planner import RaumAgent


def _fake(dim=(6, 1, 6), size=.2):
    """A 6 x 1 x 6 grid: x = 5 occupied (a wall); the free graph is x <= 3 (x = 4 is the dilation band)."""
    dim = np.array(dim)
    occ = np.zeros(dim, bool); occ[5, :, :] = True
    free = ~occ
    graph = {(x, 0, z): [] for x in range(4) for z in range(6)}

    def xyz_2_index(xyz):
        return torch.floor(xyz / size).int().tolist()
    voxel = SimpleNamespace(dim=torch.tensor(dim), size=torch.tensor([size] * 3), occ_mask=torch.as_tensor(occ.reshape(-1)),
                            free_mask=torch.as_tensor(free.reshape(-1)), xyz_2_index=xyz_2_index,
                            graph=SimpleNamespace(dense_graph=graph), bbox=torch.zeros(2, 3))
    agent = RaumAgent.__new__(RaumAgent)
    agent._evidence = SimpleNamespace(voxel_map=voxel, current_pose=np.eye(4), safety_margin_m=.155)
    agent.device = 'cpu'
    agent._check_recovery_deadline = lambda *a, **k: None
    return agent


def test_clearance_passes_the_band_cell_with_enough_clearance_and_graph_v0_refuses_it():
    agent = _fake()
    band = np.array([[.3, .1, .3], [.9, .1, .3]])          # x = 1 (graph), then x = 4 (band: 0.2 m from the wall)
    agent.route_free_check = 'graph_v0'
    assert agent._positions_free(band) is False and agent._route_free_failure == 1
    agent.route_free_check = 'clearance_v1'
    # clearance of the x = 4 cell centre to the wall's boundary: 0.2 - 0.1 = 0.1 m < 0.155: still refused
    assert agent._positions_free(band) is False
    agent._evidence.safety_margin_m = .1
    assert agent._positions_free(band) is True              # a smaller declared margin passes it
    wall = np.array([[.3, .1, .3], [1.1, .1, .3]])          # x = 5: occupied, never free
    assert agent._positions_free(wall) is False and agent._route_free_failure == 1


def test_route_centring_moves_a_wall_hugging_point_to_the_corridor_centre():
    """route_centring clearance_v1 (2026-11-07): in a corridor between two walls the interior route points move
    horizontally toward the greatest clearance (the centre line), by at most ROUTE_CENTRING_REACH_M; the first and
    last points stay."""
    from raum.planning.base_planner import ROUTE_CENTRING_REACH_M
    agent = _fake(dim=(6, 1, 6))
    occ = np.zeros((6, 1, 6), bool); occ[0, :, :] = True; occ[5, :, :] = True      # walls at x = 0 and x = 5
    agent._evidence.voxel_map.occ_mask = torch.as_tensor(occ.reshape(-1))
    agent._evidence.voxel_map.free_mask = torch.as_tensor((~occ).reshape(-1))
    agent.route_centring = 'clearance_v1'
    route = np.array([[.3, .1, .1], [.3, .1, .5], [.3, .1, .9], [.3, .1, 1.1]])     # hugging the x = 0 wall (x = 1 cells)
    out = agent._centred(route)
    assert np.allclose(out[0], route[0]) and np.allclose(out[-1], route[-1])
    assert np.all(out[1:-1, 0] > route[1:-1, 0]) and np.all(out[1:-1, 0] - route[1:-1, 0] <= ROUTE_CENTRING_REACH_M + 1e-9)
    assert np.allclose(out[:, 1], route[:, 1])                                       # horizontal only


def test_base_planner_clearance_helpers_do_not_shadow_the_replan_cache_attribute():
    """L1j-01 crashed at the first replan: goal_actions._clearance_paths keeps its (digest, grid) tuple in the
    instance attribute `_clearance_cache`; a base-class method of that name made `cached[0]` subscript a bound
    method. The base-class helpers must not use that name."""
    import inspect
    from raum.planning import goal_actions
    assert not callable(getattr(RaumAgent, '_clearance_cache', None))
    assert "getattr(self, '_clearance_cache', None)" in inspect.getsource(goal_actions.GoalActionPlanner._clearance_paths)


def test_route_centring_ramps_in_from_the_start():
    """The centring move scales with the arc length from the start (ROUTE_CENTRING_RAMP_M): a point 0.1 m from the
    start moves a tenth of a point 1 m along (L1j-01: full moves next to the body put a lateral jog into the first
    route points and the turn-end view failed there)."""
    from raum.planning.base_planner import ROUTE_CENTRING_RAMP_M
    agent = _fake(dim=(6, 1, 12))
    occ = np.zeros((6, 1, 12), bool); occ[0, :, :] = True; occ[5, :, :] = True
    agent._evidence.voxel_map.occ_mask = torch.as_tensor(occ.reshape(-1))
    agent._evidence.voxel_map.free_mask = torch.as_tensor((~occ).reshape(-1))
    route = np.array([[.3, .1, .1 + .1 * k] for k in range(14)])      # 1.3 m along the x = 0 wall
    out = agent._centred(route)
    move = out[:, 0] - route[:, 0]
    assert move[1] < move[5] < move[11] and move[1] <= .15 * .1 / ROUTE_CENTRING_RAMP_M + 1e-9
    assert move[11] > .1                                               # past the ramp: the full move
