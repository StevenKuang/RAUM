"""Bounded frontier proposals using released R3CON cone geometry.

This named adaptation repairs the native ROI tensor boundary and explicitly
bounds enumeration, deduplicates positions and truncates its quota. It does not
use Gaussian confidence or change native utility, heading or path selection.
"""

import time

import numpy as np


def _sync(device):
    import torch
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def generate_frontier_roi_candidates(planner, voxel_map, quota=10, max_sites=32):
    """Return CPU float32 poses, aligned JSON origins and generation metadata."""
    import torch
    from raum.planning.evidence import validate_se3
    from planning.utils import select_points_within_cone, rotation_from_z_batch

    if (not isinstance(quota, (int, np.integer)) or isinstance(quota, bool)
            or not 0 <= quota <= 10):
        raise ValueError("frontier ROI quota must be an integer in [0,10]")
    if (not isinstance(max_sites, (int, np.integer)) or isinstance(max_sites, bool)
            or not 0 <= max_sites <= 32):
        raise ValueError("frontier ROI site cap must be an integer in [0,32]")
    device = voxel_map.voxel_centers.device
    _sync(device)
    started = time.perf_counter()
    voxel_map.update_utility(None, False)
    centers = voxel_map.voxel_centers
    if centers.ndim != 2 or centers.shape[1] != 3 or not torch.isfinite(centers).all():
        raise ValueError("native voxel centers must be finite Nx3 geometry")
    roi_mask, free_mask = voxel_map.roi_mask, voxel_map.free_mask_w_margin
    if (roi_mask.shape != (len(centers),) or free_mask.shape != (len(centers),)
            or roi_mask.dtype != torch.bool or free_mask.dtype != torch.bool):
        raise ValueError("native ROI/free masks must align with voxel centers")
    normals = voxel_map.voxel_normal
    if normals.shape != centers.shape or not torch.isfinite(normals).all():
        raise ValueError("native ROI normals must be finite Nx3 geometry")
    current = planner.pose[:3, 3].to(device=device, dtype=centers.dtype)
    if not torch.isfinite(current).all():
        raise ValueError("native current position must be finite")
    roi_indices = torch.nonzero(roi_mask, as_tuple=False).flatten()
    free_points = centers[free_mask]
    distances = torch.linalg.norm(centers[roi_indices] - current, dim=1).cpu().numpy()
    linear_indices = roi_indices.cpu().numpy()
    order = np.lexsort((linear_indices, distances))[:max_sites]
    diagnostics = dict(policy="frontier_roi_v1", roi_candidate_budget=int(quota),
        roi_site_limit=int(max_sites), roi_proposals_per_site=5,
        roi_site_count=len(roi_indices), roi_sites_inspected=0,
        roi_empty_site_count=0, roi_no_direction_site_count=0,
        roi_raw_proposal_count=0, roi_duplicate_count=0,
        roi_current_excluded_count=0, roi_candidate_count=0,
        roi_site_provenance=[], roi_fallback_reason=None,
        roi_geometry=dict(d_close=.3, d_far=2., cosine_sim=.5,
                          pitch_angle=planner.pitch_angle,
                          candidate_camera_radius_cap_m=None,
                          current_position_tolerance_m=1e-6))
    poses, origins, seen = [], [], set()
    if len(roi_indices) == 0:
        diagnostics["roi_fallback_reason"] = "no_roi_sites"
    elif len(free_points) == 0:
        diagnostics["roi_fallback_reason"] = "no_free_points"
    elif quota == 0 or max_sites == 0:
        diagnostics["roi_fallback_reason"] = "zero_quota_or_site_cap"
    else:
        for rank, offset in enumerate(order):
            linear = int(linear_indices[offset])
            center, normal = centers[linear], normals[linear]
            site = dict(roi_rank=rank, roi_linear_index=linear,
                        roi_voxel_index=voxel_map.xyz_2_index(center),
                        roi_position=center.cpu().tolist(), cone_proposal_count=0,
                        sampled_proposal_count=0, accepted_count=0, outcome=None)
            diagnostics["roi_sites_inspected"] += 1
            diagnostics["roi_site_provenance"].append(site)
            positions, views = select_points_within_cone(center, normal,
                d_close=.3, d_far=2., cosine_sim=.5, free_points=free_points,
                voxel_map=voxel_map, pitch_angle=planner.pitch_angle)
            # Released helper uses empty lists only when no native direction exists.
            if isinstance(positions, list) and isinstance(views, list) and not positions and not views:
                site["outcome"] = "no_direction"
                diagnostics["roi_no_direction_site_count"] += 1
                continue
            if (not isinstance(positions, torch.Tensor) or not isinstance(views, torch.Tensor)
                    or positions.ndim != 2 or positions.shape[1] != 3
                    or views.shape != positions.shape or positions.device != device
                    or views.device != device or not torch.isfinite(positions).all()
                    or not torch.isfinite(views).all()):
                raise ValueError("native cone returned malformed or nonfinite geometry")
            site["cone_proposal_count"] = len(positions)
            if len(positions) == 0:
                site["outcome"] = "empty_cone"
                diagnostics["roi_empty_site_count"] += 1
                continue
            selected = (np.random.choice(len(positions), size=5, replace=False)
                        if len(positions) > 5 else np.arange(len(positions)))
            site["sampled_proposal_count"] = len(selected)
            diagnostics["roi_raw_proposal_count"] += len(selected)
            positions, views = positions[selected], views[selected]
            matrices = torch.eye(4, device=device, dtype=positions.dtype).repeat(len(positions), 1, 1)
            matrices[:, :3, 3] = positions
            matrices[:, :3, :3] = rotation_from_z_batch(views)
            matrices = matrices.to(dtype=torch.float32).cpu()
            for proposal_index, position, view, matrix in zip(selected, positions, views, matrices):
                # Validate even rejected proposals; invalid states cannot become fallback.
                validate_se3(matrix.numpy())
                key = tuple(voxel_map.xyz_2_index(position))
                if torch.linalg.norm(position - current).item() <= 1e-6:
                    diagnostics["roi_current_excluded_count"] += 1
                    continue
                if key in seen:
                    diagnostics["roi_duplicate_count"] += 1
                    continue
                seen.add(key)
                origins.append(dict(kind="frontier_roi", roi_linear_index=linear,
                    roi_voxel_index=site["roi_voxel_index"], roi_position=site["roi_position"],
                    roi_rank=rank, proposal_direction=view.cpu().tolist(),
                    proposal_index=int(proposal_index), accepted_index=len(poses),
                    candidate_voxel_index=list(key)))
                poses.append(matrix)
                site["accepted_count"] += 1
                if len(poses) == quota:
                    break
            site["outcome"] = "proposals_processed"
            if len(poses) == quota:
                break
    diagnostics["roi_candidate_count"] = len(poses)
    if len(poses) < quota and diagnostics["roi_fallback_reason"] is None:
        diagnostics["roi_fallback_reason"] = ("no_valid_roi_proposals" if not poses
                                               else "insufficient_unique_roi_positions")
    _sync(device)
    diagnostics["roi_sampling_wall_s"] = time.perf_counter() - started
    return (torch.stack(poses) if poses else torch.empty((0, 4, 4), dtype=torch.float32),
            origins, diagnostics)
