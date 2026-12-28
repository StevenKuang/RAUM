"""metric_observed_v1: per-cell observed range from rays, the explore view that
counts surface cells never observed within range, and the ceiling policy."""
import numpy as np
import pytest
import torch

from raum.planning import rooms
from raum.planning.gaussian_occupancy import observed_range
from raum.planning.room_planner import _MetricObservedView


def test_observed_range_is_the_shortest_measured_endpoint_distance():
    origin, size, dim = torch.zeros(3), torch.full((3,), .5), torch.tensor([4, 4, 4])
    origins = torch.tensor([[0.25, 0.25, 0.25], [1.75, 0.25, 0.25], [0.25, 0.25, 0.25], [0.25, 0.25, 0.25]])
    directions = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [1., 0., 0.]])   # camera-z scaled rays
    depth = torch.tensor([1.5, 0.5, 1.2, -1.])            # the last ray is 'beyond range': no endpoint
    out = observed_range(origins, directions, depth, origin, size, dim, depth_range=(0.1, 8.))
    assert out.shape == (64,)
    cell = lambda x, y, z: int(x // .5) * 16 + int(y // .5) * 4 + int(z // .5)
    assert out[cell(1.75, .25, .25)] == pytest.approx(1.5)   # first ray lands at x=1.75 from 1.5 away
    assert out[cell(1.25, .25, .25)] == pytest.approx(.5)    # second ray lands at x=1.25 from 0.5 away
    assert out[cell(.25, 1.45, .25)] == pytest.approx(1.2)
    assert torch.isinf(out).sum() == 61


def test_metric_observed_view_counts_unobserved_surface_within_range_only():
    n = 3
    centers = torch.tensor([[0., 0., 2.], [0., 0., 5.], [0., 0., 9.]])     # three cells straight ahead
    voxel_map = type('V', (), {})()
    voxel_map.voxel_centers = centers
    voxel_map.unexplored_mask = torch.zeros(n, dtype=torch.bool)
    voxel_map.occ_mask = torch.tensor([True, True, True])
    voxel_map.observed_range = torch.tensor([float('inf'), 7., 1.])          # never / far only / already close
    view = _MetricObservedView(voxel_map, torch.zeros(n, dtype=torch.bool), max_range_m=6.)
    assert view.receipt['surface_unobserved'] == 2 and view.receipt['unexplored'] == 0
    assert view.unexplored_mask.tolist() == [True, True, False]
    pano = torch.full((1, 8, 16), 100.)
    pano[0, 4, 8] = 5.1   # panoramic depth straight ahead: the surface at 5 m is the visible one from the camera
    visible, _ = view.cal_visible_mask_pano(torch.zeros(1, 3), pano)
    # cell at 2 m: on the line of sight before the 5.1 m depth and within range -> visible (dist <= depth + tol)
    # cell at 5 m: at the depth (tolerance) and within 6 m -> visible
    assert visible.tolist() == [[True, True]]
    far = _MetricObservedView(voxel_map, torch.zeros(n, dtype=torch.bool), max_range_m=3.)
    visible, _ = far.cal_visible_mask_pano(torch.zeros(1, 3), pano)
    assert visible.tolist() == [[True, False]]                      # beyond the metric range: no value


def test_ceiling_policy_switches_median_to_p90(monkeypatch):
    nav = dict(keys_numeric=np.array([[0, 0, k] for k in range(10)]), centers=np.array([[0., 0., z] for z in np.linspace(.5, 5., 10)]),
               occupied_all=np.ones(10, bool))
    cells = np.ones(10, bool)
    monkeypatch.setitem(rooms.CEILING_POLICY, 'policy', 'median_v1')
    floor_m, ceil_m = rooms.room_floor_ceiling(nav, cells, 1.)
    monkeypatch.setitem(rooms.CEILING_POLICY, 'policy', 'p90_v1')
    floor_p, ceil_p = rooms.room_floor_ceiling(nav, cells, 1.)
    z = np.linspace(.5, 5., 10)
    assert floor_m == floor_p and ceil_p > ceil_m and ceil_p == pytest.approx(np.percentile(z[z > 1.], 90))


def test_derive_gaussian_occupancy_stores_the_observed_range_and_counts():
    """The evidence path every gaussian_v1 build takes (2026-11-04: an undefined helper here failed six flights
    within a second of the first build): the voxel map gains observed_range and the counts carry both totals."""
    from types import SimpleNamespace
    from raum.planning.evidence import R3ConEvidence
    dim = torch.tensor([4, 4, 4])
    class Voxel:
        occ_mask = property(lambda self: self.voxel_lo > 0)
    voxel = Voxel()
    voxel.bbox, voxel.size, voxel.dim = torch.tensor([[0., 0., 0.], [2., 2., 2.]]), torch.full((3,), .5), dim
    voxel.voxel_lo, voxel.unexplored_mask, voxel.min_gaussian_per_voxel = torch.zeros(64), torch.ones(64, dtype=torch.bool), 1
    ev = object.__new__(R3ConEvidence)
    ev.voxel_map = voxel
    ev.hash_map = SimpleNamespace(points=torch.tensor([[1.75, .25, .25]] * 3), opacities=torch.ones(3))
    ev.depth_range = (.1, 8.)
    ev.rgb_ray_policy = 'none'
    ev.device = 'cpu'
    views = [(torch.tensor([[.25, .25, .25]]), torch.tensor([[1., 0., 0.]]), torch.tensor([1.5]))]
    ev._derive_gaussian_occupancy([], views)
    assert voxel.observed_range.shape == (64,) and torch.isfinite(voxel.observed_range).sum() == 1
    counts = ev._gaussian_occupancy
    assert counts['occupied_observed_within_6m'] + counts['occupied_never_within_6m'] == counts['occupied'] >= 1
    assert counts['occupied_observed_within_6m'] == 1
