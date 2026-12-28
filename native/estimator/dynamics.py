"""DROID-W uncertainty for Estimator visual-inertial optimization.

Upstream algorithm: MoyangLi00/DROID-W c3414af6 (Apache-2.0).
Features are retained at patch resolution on CPU. Only the active window is
expanded on GPU; old keyframes retain their locally estimated uncertainty.
"""
from collections import OrderedDict
from pathlib import Path
import json
import math
import time

import torch
import torch.nn.functional as F


def static_weight(uncertainty, offset=35.0, scale=45.0):
    """Upstream DROID-W conversion; this is a weight, not a probability."""
    return (scale * uncertainty - offset).clamp_min(0.1).reciprocal().clamp(0, 1)


def _rotate(q, vector):
    xyz, vector = torch.broadcast_tensors(q[..., :3], vector)
    twice_cross = 2 * torch.linalg.cross(xyz, vector)
    return vector + q[..., 3:] * twice_cross + torch.linalg.cross(xyz, twice_cross)


def projection_support_counts(poses, disps, intrinsics, ii, jj):
    """PyTorch recomputation of the uncertainty kernel's homogeneous predicate.

    This does not instrument CUDA and does not test depth consistency/occlusion.
    Zero source disparity remains eligible exactly as in the current kernel.
    All directed edges are reduced together, without per-edge host reads.
    """
    h, w = disps.shape[-2:]
    fx, fy, cx, cy = intrinsics.reshape(-1)
    y, x = torch.meshgrid(torch.arange(h, device=disps.device, dtype=disps.dtype),
                         torch.arange(w, device=disps.device, dtype=disps.dtype), indexing='ij')
    rays = torch.stack(((x-cx)/fx, (y-cy)/fy, torch.ones_like(x)), dim=-1)
    pi, pj = poses[ii], poses[jj]
    qi, qj = pi[:, 3:], pj[:, 3:]
    qi_inv = torch.cat((-qi[:, :3], qi[:, 3:]), dim=-1)
    relative = torch.cat((qj[:, 3:] * qi_inv[:, :3] + qi_inv[:, 3:] * qj[:, :3]
                         + torch.linalg.cross(qj[:, :3], qi_inv[:, :3]),
                         qj[:, 3:] * qi_inv[:, 3:] - (qj[:, :3]*qi_inv[:, :3]).sum(-1, keepdim=True)), dim=-1)
    translation = pj[:, :3] - _rotate(relative, pi[:, :3])
    transformed = (_rotate(relative[:, None, None], rays[None])
                   + disps[ii, :, :, None] * translation[:, None, None])
    z = transformed[..., 2]
    inverse_z = torch.where(z < .25, torch.zeros_like(z), z.reciprocal())
    u = fx * inverse_z * transformed[..., 0] + cx
    v = fy * inverse_z * transformed[..., 1] + cy
    valid = (z >= .25) & (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
    counts = torch.stack((valid.sum((-2, -1)), (disps[ii] > 0).sum((-2, -1))), dim=-1)
    return counts.detach().cpu().tolist(), h*w


class DynamicUncertainty:
    def __init__(self, config, buffer, image_size, device="cuda"):
        self.config = config
        self.device = torch.device(device)
        self.shape = (image_size[0] // 8, image_size[1] // 8)
        self.uncertainties = torch.ones(buffer, *self.shape, device=device)
        self.observed = torch.zeros(buffer, dtype=torch.bool, device=device)
        self.features = {}
        self.cache = OrderedDict()
        self.model = None
        self.theta = torch.zeros(385, device=device)
        # Neutral, spatially uniform initial prediction. Unlike random upstream
        # initialization, it cannot discard an object before geometric evidence.
        self.theta[-1] = math.log(math.exp(0.65) - 1.1)
        self.updates = 0
        self.last_stats = {}
        self.diagnostics = config.get('diagnostics', False)
        if type(self.diagnostics) is not bool:
            raise ValueError('Dynamics.diagnostics must be a Boolean')
        self.journal_path = None
        self.source_lookup = {}
        self.context = {}
        self.diagnostic_count = 0
        self.last_diagnostic = None
        self._journal_bound_path = None

    def _diagnostic_begin(self, ii, jj, context):
        started = time.monotonic()
        self.diagnostic_count += 1
        bound = self.config.get('max_diagnostic_edges', 4096)
        if type(bound) is not int or bound < 1:
            raise ValueError('max_diagnostic_edges must be a positive integer')
        pairs = torch.stack((ii[:bound], jj[:bound]), dim=-1).detach().cpu().tolist()
        operand = context or {}
        slots, times = operand.get('slot_sources', {}), operand.get('slot_times', {})
        edges = []
        for i, j in pairs:
            endpoints = []
            for slot in (i, j):
                source = slots.get(slot)
                witness = self.source_lookup.get(source, {})
                endpoints.append(dict(slot=slot, source_index=source,
                    source_id=witness.get('source_id'), time_s=times.get(slot)))
                if witness and witness.get('time_s') != times.get(slot):
                    raise ValueError('uncertainty diagnostic source/time identity mismatch')
            first, second = endpoints
            edges.append(dict(source=first, target=second, retained_by_slot_gap=abs(i-j) >= 2,
                measurement_gap_s=abs(second['time_s']-first['time_s'])
                    if first['time_s'] is not None and second['time_s'] is not None else None))
        return dict(schema='raum_uncertainty_update_diagnostic_v1', update_id=self.diagnostic_count,
            started_monotonic_s=started, input_context=dict(self.context),
            **{key: value for key, value in operand.items() if key not in ('slot_sources', 'slot_times')},
            edge_count=int(ii.numel()), edges=edges, edges_truncated=ii.numel() > bound,
            source_mapping_complete=all(e[k]['source_id'] is not None for e in edges for k in ('source', 'target')),
            support_semantics='same operand PyTorch recomputation: homogeneous Z>=0.25 and inclusive image bounds; no occlusion/depth-consistency gate',
            timing_scope='host preparation/enqueue/readback boundaries; journal persistence follows, not exact GPU kernel span',
            optimizer_or_observed_changed_by_diagnostics=False, status='pending')

    def _diagnostic_finish(self, record):
        if record is None:
            return
        issues = []
        if record['edges_truncated']:
            issues.append('edge_receipt_truncated')
        if not record['source_mapping_complete']:
            issues.append('source_mapping_incomplete')
        record['diagnostic_status'] = 'incomplete' if issues else 'complete'
        record['diagnostic_failure_reasons'] = issues
        record['completed_monotonic_s'] = time.monotonic()
        record['updates_after'] = self.updates
        payload = json.dumps(record, sort_keys=True, allow_nan=False) + '\n'
        if self.journal_path is not None:
            path = Path(self.journal_path).absolute()
            if self._journal_bound_path is not None and path != self._journal_bound_path:
                raise ValueError('uncertainty journal cannot change during an estimator lifetime')
            mode = 'x' if self._journal_bound_path is None else 'a'
            with path.open(mode) as stream:
                stream.write(payload)
            self._journal_bound_path = path
        self.last_diagnostic = record

    def _load_model(self):
        import timm
        self.model = timm.create_model(
            "vit_small_patch14_reg4_dinov2.lvd142m", pretrained=False,
            num_classes=0, dynamic_img_size=True, dynamic_img_pad=False,
        )
        url = ("https://huggingface.co/yuanwenyue/FiT3D/resolve/main/"
               "dinov2_reg_small_finetuned.pth")
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def _encode(self, rgb):
        if self.model is None:
            self._load_model()
        x = rgb.to(device=self.device, dtype=torch.float32).unsqueeze(0) / 255
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        h, w = x.shape[-2:]
        x = F.interpolate((x - mean) / std, (h // 14 * 14, w // 14 * 14),
                          mode="bilinear", align_corners=False)
        # Same final normalized patch features as DROID-W's FiT3D wrapper.
        with torch.autocast("cuda", enabled=self.device.type == "cuda"):
            tokens = self.model.forward_features(x)
            tokens = tokens[:, self.model.num_prefix_tokens:]
        feat = tokens.reshape(1, h // 14, w // 14, 384).permute(0, 3, 1, 2)
        return feat[0].to(device="cpu", dtype=torch.float16)

    @torch.no_grad()
    def add_frame(self, index, rgb):
        self.cache.pop(index, None)
        self.features[index] = self._encode(rgb)
        self.uncertainties[index].fill_(1)
        self.observed[index] = False

    @torch.no_grad()
    def predict_uncertainty(self, rgb):
        """Extrapolate the final fitted head to a non-keyframe, without fitting it.

        This is not a geometric uncertainty update: stored keyframe estimates,
        theta, feature cache and observation flags are left untouched.
        """
        features = F.interpolate(self._encode(rgb)[None].to(self.device, dtype=torch.float32),
                                 self.shape, mode="bilinear", align_corners=False)[0]
        logits = torch.einsum('chw,c->hw', features, self.theta[:-1]) + self.theta[-1]
        # Stable evaluation of the native kernel's log(1.1 + exp(logits)).
        uncertainty = F.softplus(logits - math.log(1.1)) + math.log(1.1)
        if not torch.isfinite(uncertainty).all():
            raise FloatingPointError('Non-finite non-keyframe dynamic uncertainty')
        return uncertainty

    def replace_frame(self, index, following):
        """Estimator removes its penultimate keyframe by copying the final frame."""
        self.features.pop(index, None)
        if following in self.features:
            self.features[index] = self.features.pop(following)
        self.cache.pop(index, None)
        self.cache.pop(following, None)
        self.uncertainties[index].copy_(self.uncertainties[following])
        self.observed[index] = self.observed[following]
        self.observed[following] = False

    def _feature(self, index):
        if index not in self.cache:
            self.cache[index] = F.interpolate(
                self.features[index][None].to(self.device, dtype=torch.float32),
                self.shape, mode="bilinear", align_corners=False,
            )[0].contiguous()
        self.cache.move_to_end(index)
        while len(self.cache) > self.config.get("feature_cache_size", 40):
            self.cache.popitem(last=False)
        return self.cache[index]

    @torch.no_grad()
    def update(self, poses, disps, intrinsics, ii, jj, *, diagnostic_context=None):
        record = self._diagnostic_begin(ii, jj, diagnostic_context) if self.diagnostics else None
        try:
            self._fit(poses, disps, intrinsics, ii, jj, record)
        except Exception as error:
            if record is not None:
                record.update(status='failed', error=dict(type=type(error).__name__, message=str(error)))
            raise
        finally:
            self._diagnostic_finish(record)

    def _fit(self, poses, disps, intrinsics, ii, jj, record):
        import raum_dynamics
        keep = (ii - jj).abs() >= 2
        ii, jj = ii[keep], jj[keep]
        if record is not None:
            record.update(retained_edge_count=int(ii.numel()), updates_before=self.updates)
        if not ii.numel():
            if record is not None:
                record.update(status='skipped', skip_reason='no_edges_after_slot_gap')
            return
        ids, inverse = torch.unique(torch.cat([ii, jj]), sorted=True, return_inverse=True)
        # DROID-W freezes uncertainty during global BA. Large graphs use stored
        # estimates instead of fitting one affine function across an entire map.
        if ids.numel() > self.config.get("max_update_frames", 40):
            if record is not None:
                record.update(status='skipped', skip_reason='max_update_frames', frame_count=int(ids.numel()))
            return
        frame_ids = ids.tolist()
        if any(i not in self.features for i in frame_ids):
            if record is not None:
                record.update(status='skipped', skip_reason='missing_frame_features', frame_slots=frame_ids)
            return  # non-keyframe trajectory filling has no dynamics features
        features = torch.stack([self._feature(i) for i in frame_ids]).contiguous()
        p, d = poses[ids].contiguous(), disps[ids].contiguous()
        u = self.uncertainties[ids].contiguous()
        a, b = inverse[:ii.numel()].contiguous(), inverse[ii.numel():].contiguous()
        if record is not None:
            selected = [edge for edge in record['edges'] if edge['retained_by_slot_gap']]
            counts, pixels = projection_support_counts(p, d, intrinsics,
                a[:len(selected)], b[:len(selected)])
            for edge, (support, positive) in zip(selected, counts):
                edge.update(recomputed_supported_pixels=support, total_pixels=pixels,
                            positive_source_disparity_pixels=positive, supported_fraction=support/pixels)
            record.update(frame_slots=frame_ids, iterations=int(self.config.get('iterations', 1)))
        for _ in range(self.config.get("iterations", 1)):
            result = raum_dynamics.step(
                p, d, intrinsics.contiguous(), features, u, self.theta, a, b,
                self.config.get("gamma_data", 0.1), self.config.get("gamma_prior", 0.05),
                self.config.get("lr", 0.1), self.config.get("weight_decay", 0.002),
                collect_losses=self.config.get("collect_debug_losses", False),
            )
        if not torch.isfinite(u).all() or not torch.isfinite(self.theta).all():
            raise FloatingPointError("Dynamic uncertainty optimizer produced non-finite state")
        self.uncertainties[ids] = u
        self.observed[ids] = True
        self.updates += 1
        self.last_stats = {"updates": self.updates, "window_frames": len(frame_ids),
                           "mean_uncertainty": u.mean().item(),
                           "suppressed_fraction": (static_weight(u) < 0.2).float().mean().item()}
        if record is not None:
            record.update(status='updated', observed_frame_slots=frame_ids)

    def weights(self, indices, mapping=False, upsample=None):
        offset = self.config.get("mapping_offset", 30.0) if mapping else self.config.get("tracking_offset", 35.0)
        u = self.uncertainties[indices]
        if upsample is not None:
            u = F.interpolate(u[:, None], upsample, mode="bilinear", align_corners=False)[:, 0]
        weights = static_weight(u, offset)
        known = self.observed[indices][:, None, None]
        # No motion evidence is not evidence of dynamics.
        return torch.where(known, weights, torch.ones_like(weights))

    def weight_edges(self, weights, ii):
        mask = self.weights(ii)
        if weights.ndim == 5:  # [1, edges, H, W, xy]
            return weights * mask[None, :, :, :, None]
        if weights.ndim == 4:  # [edges, xy, H, W]
            return weights * mask[:, None]
        raise ValueError(f"Unsupported visual weight shape: {tuple(weights.shape)}")

    def export(self, directory, count, timestamps):
        import numpy as np
        from PIL import Image
        out = Path(directory) / "dynamics"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "uncertainty.npz",
                            uncertainty=self.uncertainties[:count].cpu().numpy(),
                            observed=self.observed[:count].cpu().numpy(),
                            frame_ids=timestamps[:count].cpu().numpy(),
                            theta=self.theta.cpu().numpy())
        weights = self.weights(torch.arange(count, device=self.device), mapping=True)
        for k in range(count):
            Image.fromarray((weights[k].cpu().numpy() * 255).astype("uint8")).save(out / f"static_weight_{k:05d}.png")
        (out / "stats.json").write_text(json.dumps(self.last_stats, indent=2) + "\n")
