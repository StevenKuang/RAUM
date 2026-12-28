"""Targeted post-scan RGB-D seeds from stored mapping-camera observations."""
import math
import time

import torch
import torch.nn.functional as F

from gaussian.renderer import render
from util.depth_consistency import DepthConsistency


@torch.no_grad()
def reseed_final_map(backend, ratio):
    """Add detail seeds before fixed-topology refinement, retaining old Adam state.

    ``ratio`` targets an added fraction of the existing point count, divided
    equally across mapping views. Rounding can add at most one extra point per
    view. All selection uses the same unmodified map and stored training inputs.
    """
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Final reseed ratio must be positive and finite")
    gaussians = backend.gaussians
    count = len(gaussians.get_xyz)
    if not count or not backend.viewpoints:
        return dict(initial_count=count, final_count=count, ratio=ratio,
                    frames=[], preparation_s=0.)
    budget = math.ceil(count * ratio / len(backend.viewpoints))
    plans, rows = [], []
    start = time.perf_counter()
    consistency = (DepthConsistency(backend.viewpoints)
                   if backend.config.get('Mapping', {}).get('final_reseed_consistency', True)
                   else None)

    for index in sorted(backend.viewpoints):
        view = backend.viewpoints[index]
        backend.camera_cache.acquire(view)
        target = view.original_image_gpu
        depth = view.depth_gpu.squeeze()
        packet = render(view, gaussians, backend.background)
        image = view.exposure_log_gain.exp() * packet['render'] + view.exposure_offset
        gray = (target * target.new_tensor([.299, .587, .114])[:, None, None]).sum(0)
        gradient = torch.maximum(
            F.pad((gray[:, 1:] - gray[:, :-1]).abs(), (0, 1)),
            F.pad((gray[1:] - gray[:-1]).abs(), (0, 0, 0, 1)))
        error = (image - target).abs().mean(0)

        low = -F.max_pool2d(-depth[None, None], 3, 1, 1)[0, 0]
        high = F.max_pool2d(depth[None, None], 3, 1, 1)[0, 0]
        valid = (torch.isfinite(depth) & (depth > .01) & (depth < 100)
                 & (low > .01) & ((high - low) / depth.clamp_min(.01) < .05))
        if view.static_weight is not None:
            valid &= view.static_weight >= .8
        valid[:2] = False
        valid[-2:] = False
        valid[:, :2] = False
        valid[:, -2:] = False
        valid &= (gradient > .02) & (error > .02)
        eligible_before_consistency = int(valid.sum())
        if consistency is not None:
            valid &= consistency.mask(view, depth, valid)
        score = torch.where(valid, gradient * error, torch.zeros_like(gradient))

        # One pixel per 4x4 cell prevents concentrating the budget on one edge.
        value, pixel = F.max_pool2d(score[None, None], 4, 4, return_indices=True)
        value, pixel = value.flatten(), pixel.flatten()
        eligible = value > 0
        value, pixel = value[eligible], pixel[eligible]
        if len(pixel) > budget:
            pixel = pixel[torch.topk(value, budget, sorted=True).indices]
        masked_depth = torch.zeros_like(depth)
        masked_depth.flatten()[pixel] = depth.flatten()[pixel]
        plans.append((view, masked_depth.cpu().numpy()))
        rows.append(dict(frame=int(index), eligible=int(valid.sum()), selected=len(pixel),
                         eligible_before_consistency=eligible_before_consistency))

    # Selection already reduced the input pixels. Reuse the native RGB-D
    # initialization and optimizer extension without randomly sampling again.
    dataset = gaussians.config['Dataset']
    original_downsample = dataset['pcd_downsample']
    dataset['pcd_downsample'] = 1
    try:
        for (view, depth), row in zip(plans, rows):
            before = len(gaussians.get_xyz)
            if row['selected'] >= 4:  # The native scale initializer needs neighbours.
                gaussians.extend_from_pcd_seq(view, kf_id=row['frame'], depthmap=depth)
            row['added'] = len(gaussians.get_xyz) - before
    finally:
        dataset['pcd_downsample'] = original_downsample

    torch.cuda.synchronize()
    return dict(initial_count=count, final_count=len(gaussians.get_xyz), ratio=ratio,
                budget_per_view=budget, preparation_s=time.perf_counter() - start,
                frames=rows,
                depth_consistency=consistency.protocol if consistency is not None else None,
                protocol='Stored mapping RGB/depth and dynamic weights; native Gaussian '
                         'initialization. Input gradient and initial render residual guide '
                         'selection; no evaluation RGB or extra prior inference.')
