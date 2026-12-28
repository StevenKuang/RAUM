"""Camera rays, depth-to-normal geometry and the normal-prior loss of the Gaussian mapping.

From the Gaussian-splatting code this directory carries (2D Gaussian splatting's depth-to-normal, as adapted by
HI-SLAM2 and the upstream estimator), with RAUM's cached rays and reliability weight; moved here unchanged.
"""
import math
import torch

from util.mapping_loss import dynamic_mapping_weight


def prepare_camera_rays(view, device):
    """Original float32 pixel-center rays, independent of depth and camera pose."""
    W, H = view.image_width, view.image_height
    fx = W / (2 * math.tan(view.FoVx / 2.))
    fy = H / (2 * math.tan(view.FoVy / 2.))
    intrins = torch.tensor([[fx, 0., W/2.], [0., fy, H/2.], [0., 0., 1.0]]).float().to(device)
    grid_x, grid_y = torch.meshgrid(torch.arange(W, device=device).float() + 0.5, torch.arange(H, device=device).float() + 0.5, indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    return points @ intrins.inverse().T


def depths_to_points(view, depthmap, world_frame, camera_rays=None):
    rays_d = prepare_camera_rays(view, depthmap.device) if camera_rays is None else camera_rays
    if world_frame:
        c2w = (view.world_view_transform.T).inverse()
        rays_d = rays_d @ c2w[:3,:3].T
        rays_o = c2w[:3,3]
        points = depthmap.reshape(-1, 1) * rays_d + rays_o
    else:
        points = depthmap.reshape(-1, 1) * rays_d
    return points


def depth_to_normal(view, depth, world_frame=False, camera_rays=None):
    """
        view: view camera
        depth: depthmap 
    """
    points = depths_to_points(view, depth, world_frame, camera_rays=camera_rays).reshape(*depth.shape[1:], 3)
    normal_map = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map[1:-1, 1:-1, :] = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    return normal_map, points


def get_loss_normal(depth_mean, viewpoint, camera_rays=None):
    prior_normal = viewpoint.normal_gpu if viewpoint.normal_gpu is not None else viewpoint.normal.cuda()
    prior_normal = prior_normal.reshape(3, *depth_mean.shape[-2:]).permute(1,2,0)
    prior_normal_normalized = torch.nn.functional.normalize(prior_normal, dim=-1)

    normal_mean, _ = depth_to_normal(viewpoint, depth_mean, world_frame=False, camera_rays=camera_rays)
    normal_error = 1 - (prior_normal_normalized * normal_mean).sum(dim=-1)
    normal_error[prior_normal.norm(dim=-1) < 0.2] = 0
    weight = dynamic_mapping_weight(viewpoint, erode=3)
    if weight is not None:
        normal_error = normal_error * weight
    return normal_error.mean()
