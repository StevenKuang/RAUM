"""Opt-in post-scan mapping with every processed RGB frame.

SLAM keeps its sparse keyframe graph. Non-keyframes use DROID trajectory filling,
temporally interpolated JDSA inverse-depth scale fields, and the frozen final
DROID-W affine head. These are additional estimates, not new geometric BA states.
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


class ViewSampler:
    """Default random sampling, or shuffled passes that guarantee full coverage."""
    def __init__(self, frame_ids, cycles=False, rng=None):
        self.ids = list(frame_ids)
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError('View IDs must be nonempty and unique')
        self.cycles, self.rng = cycles, rng if rng is not None else random
        self.pending = []
        self.visits = dict.fromkeys(self.ids, 0)

    def sample(self):
        if self.cycles:
            if not self.pending:
                self.pending = self.ids.copy()
                self.rng.shuffle(self.pending)
            index = self.pending.pop()
        else:
            index = self.ids[self.rng.randint(0, len(self.ids)-1)]
        self.visits[index] += 1
        return index


def poses_for_frames(rows, frame_ids):
    """Select w2c pose rows by ID, never confuse all views with SLAM keyframes."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError('Expected finite [frame_id, tx, ty, tz, qx, qy, qz, qw] rows')
    lookup = {int(row[0]): row[1:] for row in rows}
    if len(lookup) != len(rows) or np.any(rows[:, 0] != rows[:, 0].astype(int)):
        raise ValueError('Pose frame IDs must be unique integers')
    return np.stack([lookup[int(index)] for index in frame_ids])


def interpolate_scale(frame_id, keyframe_ids, scales):
    """Interpolate positive inverse-depth scales in frame-index time; clamp ends."""
    ids = torch.as_tensor(keyframe_ids, dtype=scales.dtype, device=scales.device)
    if ids.ndim != 1 or not len(ids) or scales.shape != (len(ids), 2, 2):
        raise ValueError('Expected ordered keyframe IDs and N x 2 x 2 scale fields')
    if not torch.all(ids[1:] > ids[:-1]):
        raise ValueError('Keyframe IDs must increase strictly')
    right = int(torch.searchsorted(ids, ids.new_tensor(frame_id)).clamp(max=len(ids)-1))
    left = max(0, right-1)
    ratio = ((float(frame_id)-ids[left]) / (ids[right]-ids[left]).clamp_min(1)).clamp(0, 1)
    return torch.lerp(scales[left], scales[right], ratio)


def align_prior_depth(depth, inverse_scale):
    """JDSA scales inverse depth, so depth must be DIVIDED by its scale field."""
    if depth.ndim != 2 or inverse_scale.shape != (2, 2):
        raise ValueError('Expected H x W depth and a 2 x 2 inverse-depth scale')
    # JDSA uses a corner-aligned bilinear grid (last corner minus 1e-6).
    field = F.interpolate(inverse_scale[None, None], depth.shape,
                          mode='bilinear', align_corners=True)[0, 0]
    valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(field) & (field > 1e-6)
    result = torch.zeros_like(depth)
    result[valid] = depth[valid] / field[valid]
    result[~torch.isfinite(result) | (result >= 100)] = 0
    return result


@torch.no_grad()
def prepare_all_frame_mapping(slam, poses):
    from dynamics import static_weight
    from gaussian.renderer import render
    from util.keyframe_view import KeyframeView

    start = time.monotonic()
    gs, video = slam.gs, slam.video
    config = slam.config.get('Mapping', {})
    alpha_threshold = float(config.get('uncovered_alpha', .5))
    if not 0 < alpha_threshold < 1:
        raise ValueError('Mapping.uncovered_alpha must be between 0 and 1')
    if slam.filterx.disable_mono:
        raise ValueError('All-frame RGBD mapping requires monocular priors')
    if gs.gaussians.max_steps < len(slam.images):
        raise ValueError('All-frame mapping requires --final-iterations >= processed frame count')
    frame_ids = list(slam.images)
    if len(poses.data) != len(frame_ids) or not torch.isfinite(poses.data).all():
        raise ValueError('Trajectory filling must return a finite pose for every input frame')
    keyframe_ids = video.tstamp[:video.counter.value].clone()
    scales = video.dscales[:video.counter.value].clone()
    matrices = poses.matrix()
    intrinsics = video.intrinsics[0:1] * 8
    rows, predicted_uncertainties, extra_ids, aligned_scales = [], [], [], []
    initial_count = len(gs.gaussians.get_xyz)
    seed = config.get('seed_uncovered', True)
    for position, index in enumerate(frame_ids):
        if index in gs.viewpoints:
            continue
        raw = slam.images[index]
        inputs = raw.to(device='cuda', dtype=torch.float32) / 255
        depth, normal = slam.filterx.prior_extractor(inputs, intrinsics)
        scale = interpolate_scale(index, keyframe_ids, scales)
        depth = align_prior_depth(depth, scale)
        normal = torch.where((depth > 0)[None], normal, torch.zeros_like(normal))
        view = KeyframeView.from_estimate(raw[0].float()/255, depth.cpu(), normal.cpu(),
            matrices[position], index, gs.projection_matrix, gs.K, index, cache_gpu=False)
        # Keep large RGB/depth/normal arrays on the host, load only the chosen view.
        view.original_image_gpu = view.depth_gpu = view.normal_gpu = None
        if video.dynamics:
            uncertainty = video.dynamics.predict_uncertainty(raw[0])
            predicted_uncertainties.append(uncertainty.cpu().numpy())
            up = F.interpolate(uncertainty[None, None], depth.shape,
                               mode='bilinear', align_corners=False)[0, 0]
            view.static_weight = static_weight(up, video.dynamics.config.get('mapping_offset', 30.))
        gs.viewpoints[index] = view
        gs.camera_cache.acquire(view)
        before = len(gs.gaussians.get_xyz)
        eligible_pixels = 0
        if seed:
            packet = render(view, gs.gaussians, gs.background)
            uncovered = (1-packet['transmittance'].squeeze()) < alpha_threshold
            masked_depth = torch.where(uncovered, depth, torch.zeros_like(depth))
            if view.static_weight is not None:
                masked_depth[view.static_weight < slam.config['Dynamics'].get('seed_threshold', .5)] = 0
            eligible_pixels = int((masked_depth > 0).sum())
            # add_next_kf also applies the normal dynamic seed threshold.
            # A point needs three neighbours for the initial KNN splat size.
            if eligible_pixels >= 4 * slam.config['Dataset']['pcd_downsample']:
                gs.add_next_kf(index, view, depth_map=masked_depth.cpu().numpy())
            del packet
        rows.append({'frame_id': index, 'valid_depth_fraction': float((depth > 0).float().mean()),
                     'suppressed_fraction': (float((view.static_weight < .5).float().mean())
                                             if view.static_weight is not None else 0.),
                     'seed_eligible_pixels': eligible_pixels,
                     'seeded_gaussians': len(gs.gaussians.get_xyz)-before})
        extra_ids.append(index)
        aligned_scales.append(scale.cpu().numpy())
        if len(rows) % 50 == 0:
            print(f'All-frame mapping: prepared {position+1}/{len(frame_ids)}, '
                  f'gaussians={len(gs.gaussians.get_xyz)}', flush=True)
    if set(gs.viewpoints) != set(frame_ids):
        raise RuntimeError('Mapping views do not match the complete input frame set')
    np.savez_compressed(f'{gs.save_dir}/all_frame_priors.npz',
        frame_ids=np.array(extra_ids), inverse_depth_scales=np.array(aligned_scales),
        predicted_uncertainty=np.array(predicted_uncertainties))
    return dict(frame_policy='all', input_frames=len(frame_ids), slam_keyframes=video.counter.value,
        mapping_frames=len(gs.viewpoints), added_frames=len(rows),
        depth_alignment='Interpolated adjacent-keyframe JDSA 2x2 inverse-depth scale fields; no non-keyframe depth BA',
        dynamic_weights=('Frozen final FiT3D affine head on non-keyframes; stored uncertainty on SLAM keyframes'
                         if video.dynamics else 'disabled'),
        seed_uncovered=seed, uncovered_alpha=alpha_threshold,
        gaussians_before=initial_count, gaussians_after_seeding=len(gs.gaussians.get_xyz),
        preparation_s=time.monotonic()-start, frames=rows)
