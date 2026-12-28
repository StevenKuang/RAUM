"""exact_zero_observed_void_v1: simulator void rays are explored but never free."""
from types import SimpleNamespace

import numpy as np
import torch

from raum.planning.evidence import R3ConEvidence, depth_ray_codes, rgb_ray_support


class Voxels:
    """Two voxels: one projects into the left (black) pixel column, one into the right."""
    def __init__(self):
        self.unexplored_mask = torch.ones(2, dtype=torch.bool)
        self.voxel_lo = torch.zeros(2)

    def _project_3d_points(self, extrinsic, intrinsic):
        return torch.tensor([[.1, .5], [.9, .5]]), torch.tensor([2., 2.])

    def _get_frustum_mask(self, points_2d, points_depth, depth_map):
        h, w = depth_map.shape
        x = (points_2d[:, 0] * w).long().clamp(0, w - 1); y = (points_2d[:, 1] * h).long().clamp(0, h - 1)
        values = depth_map[y, x]
        return (values > 0) & (values > points_depth), None


def test_black_rays_mark_explored_without_free_space():
    rgb = np.full((4, 4, 3), 90, np.uint8); rgb[:, :2] = 0  # left half: renderer void
    depth = np.full((4, 4), 1.5, np.float32)
    evidence = object.__new__(R3ConEvidence)
    evidence.rgb_ray_policy, evidence.device, evidence.depth_range = 'exact_zero_observed_void_v1', 'cpu', (0., 5.)
    evidence.voxel_map = Voxels()
    frame = SimpleNamespace(rgb=rgb, depth=depth)
    assert evidence._mark_void_explored(frame, dict(extrinsic=None, intrinsic=None)) == 1
    assert evidence.voxel_map.unexplored_mask.tolist() == [False, True]  # only the void voxel
    assert torch.equal(evidence.voxel_map.voxel_lo, torch.zeros(2))  # never carved free
    # Like exact_zero_unknown_v1, void pixels carry no depth (-2) for surfaces and local hits.
    codes = depth_ray_codes(depth, np.ones_like(depth), True, 'neutral', (0., 5.), rgb=rgb,
                            rgb_ray_policy='exact_zero_observed_void_v1')
    assert (codes[:, :2] == -2).all() and (codes[:, 2:] == 1.5).all()
    assert rgb_ray_support(rgb, depth.shape, 'exact_zero_observed_void_v1').sum() == 8
