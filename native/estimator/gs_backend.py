import time
import numpy as np
import torch
import os
import threading
import copy
from pathlib import Path
import torch.multiprocessing as mp
from tqdm import trange
from munch import munchify
from lietorch import SE3, SO3

from util.utils import Log
from gaussian.renderer import render, prepare_camera_render_geometry
from gaussian.utils.loss_utils import l1_loss, ssim
from gaussian.scene.gaussian_model import GaussianModel
from gaussian.utils.graphics_utils import getProjectionMatrix, getProjectionMatrix2
from gaussian.utils.depth_normal import prepare_camera_rays, get_loss_normal
from util.keyframe_view import KeyframeView
from util.mapping_loss import rgbd_mapping_loss, get_loss_color_refinement
from util.poses import to_se3_vec
from util.se3_retraction import retract_view_pose
from util.all_frame_mapping import ViewSampler
from util.camera_cache import CameraCache
from util.gaussian_pose_updates import gaussian_keyframe_indices


def surface_supervision_positions(ids, candidates, seeded, previous_sources, model_nonempty,
                                 max_views, *, policy, online, final=False):
    """CPU-only exact payload selection; no estimator or Gaussian mutation."""
    if (policy not in ('candidate_union_v1', 'unseeded_window_v1')
            or type(online) is not bool or type(final) is not bool or type(model_nonempty) is not bool
            or type(max_views) is not int or max_views < 1
            or len(ids) != len(set(ids))
            or any(type(i) is not int or i < 0 for i in ids)
            or any(type(i) is not int or i < 0 for group in (candidates,seeded,previous_sources) for i in group)
            or not set(candidates).issubset(ids)):
        raise ValueError('invalid surface supervision policy/source inventory')
    bounded = online and not final
    window = set([i for i in ids if i in seeded][-max_views:])
    original = set(candidates) | window
    eligible = bounded and model_nonempty and set(previous_sources).issubset(ids)
    reason = ('default_policy' if policy == 'candidate_union_v1' else
        'final_transaction' if final else 'nononline_transaction' if not online else
        'empty_model' if not model_nonempty else 'source_removed' if not eligible else None)
    required = (set(candidates)-set(seeded)) | window if policy == 'unseeded_window_v1' and eligible else original
    positions = [k for k,i in enumerate(ids) if not bounded or i in required]
    original_count = sum(i in original for i in ids) if bounded else len(ids)
    return positions, dict(policy=policy, eligible=bool(policy == 'unseeded_window_v1' and eligible),
        fallback_reason=reason, original_count=original_count, effective_count=len(positions))


SEED_SUPPORT_POLICIES = ('none', 'disparity_information_v1')


def seed_support_mask(rel_sigma, shape, max_rel_sigma):
    """Mapping.seed_support_policy disparity_information_v1 (2026-11-05): full-resolution Boolean mask of pixels whose
    depth is unsupported, i.e. whose relative disparity standard deviation at the 1/8 BA grid (estimator.py
    _seed_support_maps) exceeds max_rel_sigma (NaN and inf count as unsupported); nearest upsampling by the integer
    factor between the map and ``shape``."""
    rel = np.asarray(rel_sigma, dtype=np.float32)
    if rel.ndim != 2 or len(shape) != 2:
        raise ValueError('seed support map and depth image must be two-dimensional')
    fy, fx = int(shape[0]) // rel.shape[0], int(shape[1]) // rel.shape[1]
    if fy < 1 or fx < 1 or rel.shape[0] * fy != shape[0] or rel.shape[1] * fx != shape[1]:
        raise ValueError('seed support map does not tile the depth image')
    unsupported = ~(rel <= max_rel_sigma)
    return np.repeat(np.repeat(unsupported, fy, axis=0), fx, axis=1)


class GSBackEnd(mp.Process):
    def __init__(self, config, save_dir, args, use_gui=False):
        super().__init__()
        self.first_mapping = False
        self.config = config
        record_mapper = config.get('Diagnostics', {}).get('record_mapper_transactions', False)
        if type(record_mapper) is not bool:
            raise ValueError('Diagnostics.record_mapper_transactions must be Boolean')
        if record_mapper and (config.get('Mapping', {}).get('shared_surface') is not True
                or config.get('Training', {}).get('parallel', False) is not False or use_gui):
            raise ValueError('Mapper recording requires shared surface, Training.parallel=False and no GUI')
        self.mapper_recorder = None
        mapping = config.get('Mapping', {})
        self.online_surface_only = self.validate_online_surface_owner(config, args)
        self.shared_surface = mapping.get('shared_surface', False)
        if type(self.shared_surface) is not bool:
            raise ValueError('Mapping.shared_surface must be Boolean')
        self.surface_supervision_policy = mapping.get('surface_supervision_policy', 'candidate_union_v1')
        if self.surface_supervision_policy not in ('candidate_union_v1','unseeded_window_v1'):
            raise ValueError('unsupported Mapping.surface_supervision_policy')
        if self.surface_supervision_policy == 'unseeded_window_v1' and not (self.online_surface_only and self.shared_surface):
            raise ValueError('unseeded_window_v1 requires the qualified online synchronous shared owner')
        # One maintained map: a call changes only Gaussians its training views see, and
        # reconciliation moves only sources whose pose changed (off: original path).
        self.local_updates = mapping.get('local_updates', False)
        if type(self.local_updates) is not bool:
            raise ValueError('Mapping.local_updates must be Boolean')
        if self.local_updates and not self.shared_surface:
            raise ValueError('Mapping.local_updates requires the shared surface')
        # frustum_v1: local = in some training view's frustum (occluded Gaussians too, so
        # Adam momentum moved unseen ones); contributing_v1: local = received a rendering
        # (position) gradient this call; every other Gaussian is restored after each step.
        self.local_mask_policy = mapping.get('local_mask', 'frustum_v1')
        if self.local_mask_policy not in ('frustum_v1', 'contributing_v1'):
            raise ValueError('Mapping.local_mask must be frustum_v1 or contributing_v1')
        if self.local_mask_policy != 'frustum_v1' and not self.local_updates:
            raise ValueError('Mapping.local_mask requires Mapping.local_updates')
        self.online_iterations = mapping.get('online_iterations', 2)
        self.max_views = mapping.get('max_views', 4)
        if self.shared_surface and any(type(v) is not int or v < 1 for v in (self.online_iterations, self.max_views)):
            raise ValueError('Shared surface iteration/view budgets must be positive integers')
        self._surface_poses = {}
        # Last-applied cumulative PGBA scale per birth source (synchronous PGBA only).
        self._surface_scales = {}
        self._surface_seeded = set()
        # seen_through_v1: each retained source, once, lowers the opacity of Gaussians it
        # measured a reliable static surface behind (dynamic-distractor ghosts); off: none.
        self.carve_policy = config.get('Dynamics', {}).get('carve_policy', 'none')
        if self.carve_policy not in ('none', 'seen_through_v1', 'contested_seen_through_v1'):
            raise ValueError('Unsupported Dynamics.carve_policy')
        if self.carve_policy != 'none' and not self.shared_surface:
            raise ValueError('Dynamics.carve_policy requires the shared surface')
        self._surface_carved = set()
        self._carve_stats = None
        # disparity_information_v1 (2026-11-05): pixels whose BA disparity information is too low for their depth
        # to be constrained (textureless or unmatched regions, keyframes without baseline) neither seed Gaussians
        # nor supervise depth. Maps arrive per candidate source from estimator.py and are kept while it is retained.
        mapping_config = config.get('Mapping', {})
        self.seed_support_policy = mapping_config.get('seed_support_policy', 'none')
        if self.seed_support_policy not in ('none', 'disparity_information_v1'):  # SEED_SUPPORT_POLICIES
            raise ValueError('Unsupported Mapping.seed_support_policy')
        self.seed_support_max_rel_sigma = float(mapping_config.get('seed_support_max_rel_sigma', .25))
        if self.seed_support_policy != 'none' and (not self.shared_surface
                                                   or not 0 < self.seed_support_max_rel_sigma < float('inf')):
            raise ValueError('Mapping.seed_support_policy requires the shared surface and a positive finite threshold')
        self._seed_support = {}
        self._seed_support_stats = None
        self._surface_revision = 0
        self._surface_metadata = None
        self.args = args
        self.iteration_count = 0
        self.viewpoints = {}
        self.camera_cache = CameraCache(int(config.get('Memory', {}).get('camera_cache_size', 32)))
        self.current_window = []
        self.initialized = False
        self.save_dir = save_dir
        if use_gui:
            raise ValueError('The Gaussian map viewer is not part of this release (use_gui / --gsvis)')
        # Read by the estimator (it attaches sensor times to packets and offers poses while this is set).
        self.live_preview = bool(config.get('LivePreview', {}).get('enabled', False))

        self.opt_params = munchify(config["opt_params"])
        self.config["Training"]["monocular"] = False

        self.gaussians = GaussianModel(sh_degree=0, config=self.config)
        # better for debugging
        self.gaussians.save_dir=save_dir
        self.gaussians.init_lr(6.0)
        self.gaussians.training_setup(self.opt_params)
        # Lock to prevent rescale() (called from tracking thread) from modifying
        # gaussian tensors while process_track_data() is mid forward/backward.
        self._gaussian_lock = threading.Lock()
        self._map_generation = 0
        # for evaluation and visualization, should all use same background
        self.background = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")

        self.cameras_extent = 6.0
        self.set_hyperparams()

        if record_mapper:
            from raum.diagnostics.mapper_recording import MapperRecording
            self.mapper_recorder = MapperRecording(
                directory=Path(save_dir)/'mapper_transactions', config=config,
                constructor=dict(image_size=list(args.image_size),
                                 skip_render_eval=getattr(args, 'skip_render_eval', False), use_gui=False,
                                 online_surface_only=getattr(args, 'online_surface_only', False),
                                 gsmapping=getattr(args, 'gsmapping', False)),
                initial_state=self.mapper_recording_state())

    def mapper_recording_state(self):
        """Plain metadata only; callers already own the Gaussian lock."""
        return dict(map_generation=self._map_generation, surface_revision=self._surface_revision,
                    iteration_count=self.iteration_count, seeded_source_indices=sorted(self._surface_seeded),
                    pose_source_indices=sorted(self._surface_poses),
                    gaussian_count=len(self.gaussians.get_xyz), initialized=bool(self.initialized))

    def _record_mapper_operation(self, kind, payload, operation):
        """Run unchanged mapper work with optional transaction boundaries under its lock."""
        recorder = getattr(self, 'mapper_recorder', None)
        if recorder is None:
            return operation()
        try:
            token = recorder.begin(kind, payload, self.mapper_recording_state())
            result = operation()
            recorder.end(token, self.mapper_recording_state())
            return result
        except BaseException as exc:
            recorder.abort(type(exc).__name__ + ': ' + str(exc))
            raise

    def publish_rgb(self, jpeg, sensor_ns):
        """No viewer in this release; live.py may still offer frames."""

    def publish_pose(self, pose, frame_id, sensor_ns):
        """No viewer in this release; the estimator still offers poses when LivePreview is enabled."""

    def close_gui(self, wait=True):
        """No viewer in this release; the worker and the scripts still call this on close."""

    def __getstate__(self):
        state = self.__dict__.copy()
        del state['_gaussian_lock']  # threading.Lock is not picklable
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._gaussian_lock = threading.Lock()
        

    def rescale(self, s):
        with self._gaussian_lock:
            def apply():
                self._map_generation += 1
                self.gaussians.rescale(s)
                for k, v in self.viewpoints.items():
                    v.T *= s
                    v.source_translation *= s
                    v.depth *= s
                    if v.depth_gpu is not None:
                        v.depth_gpu *= s
                if self.shared_surface:
                    for pose in self._surface_poses.values():
                        pose[:3] *= s
                    self._surface_revision += 1
                # An asynchronous mapping stream must not see these default-stream writes late.
                torch.cuda.synchronize()
            return self._record_mapper_operation('rescale', {'scale': s}, apply)
        
    # Training keys read into attributes of the same name (a missing key raises); the two extents are derived below.
    TRAINING_ATTRIBUTES = ('init_itr_num', 'init_gaussian_update', 'init_gaussian_reset', 'init_gaussian_th',
                           'gaussian_update_every', 'gaussian_update_offset', 'gaussian_th', 'gaussian_reset',
                           'size_threshold', 'window_size', 'lambda_dnormal')

    def set_hyperparams(self):
        training = self.config["Training"]
        for name in self.TRAINING_ATTRIBUTES:
            setattr(self, name, training[name])
        # densification extents scale with the assumed scene extent
        self.init_gaussian_extent = self.cameras_extent * training["init_gaussian_extent"]
        self.gaussian_extent = self.cameras_extent * training["gaussian_extent"]

    @torch.no_grad()
    def _apply_pose_updates(self, packet):
        model = self.gaussians
        indices = gaussian_keyframe_indices(packet['tstamp'], model.unique_kfIDs)
        if not indices.numel():
            return
        scale_updates = packet['scale_updates'].detach().cpu().reshape(-1, 1)
        if (not torch.isfinite(scale_updates).all()) or torch.any(scale_updates <= 0):
            raise ValueError('Gaussian pose update requires finite positive scale ratios')
        device = model.get_xyz.device
        indices = indices.to(device)
        now = SE3(packet['poses'].to(device))
        previous = packet['pose_updates'].to(device).inv() * now
        now_c2w, previous_c2w = now.inv(), previous.inv()
        # Poses are w2c. World-space Gaussian axes rotate by R_now.T @ R_prev.
        world_rotation = SO3((now_c2w * previous).data[:, 3:])[indices]
        c_now, c_previous = now_c2w.data[indices, :3], previous_c2w.data[indices, :3]
        ratios = scale_updates.to(device=device, dtype=model.get_xyz.dtype)[indices]
        xyz = c_now + world_rotation * (model.get_xyz - c_previous) / ratios
        scales = model.get_scaling / ratios
        # The rasterizer stores wxyz; lietorch expects xyzw.
        old_rotation = SO3(model.get_rotation[:, [1, 2, 3, 0]].contiguous())
        rotation = (world_rotation * old_rotation).data[:, [3, 0, 1, 2]]
        model._xyz[:] = xyz
        model._scaling[:] = model.scaling_inverse_activation(scales)
        model._rotation[:] = rotation
    
    @torch.no_grad()
    def _apply_pose_updates_subset(self, sources, poses, pose_updates, ratios=None):
        """Correction of only the Gaussians born in `sources`: rigid, or Sim3 with
        per-source scale ratios (as _apply_pose_updates)."""
        model = self.gaussians
        selected = torch.isin(model.unique_kfIDs, sources.to(model.unique_kfIDs.device).int())
        if not bool(selected.any()):
            return
        device = model.get_xyz.device
        rows = selected.to(device)
        indices = gaussian_keyframe_indices(sources, model.unique_kfIDs[selected]).to(device)
        now = SE3(poses.to(device))
        previous = pose_updates.to(device).inv() * now
        now_c2w, previous_c2w = now.inv(), previous.inv()
        world_rotation = SO3((now_c2w * previous).data[:, 3:])[indices]
        c_now, c_previous = now_c2w.data[indices, :3], previous_c2w.data[indices, :3]
        if ratios is None:
            model._xyz[rows] = c_now + world_rotation * (model.get_xyz[rows] - c_previous)
        else:
            ratio = ratios.to(device=device, dtype=model.get_xyz.dtype).reshape(-1, 1)[indices]
            model._xyz[rows] = c_now + world_rotation * (model.get_xyz[rows] - c_previous) / ratio
            model._scaling[rows] = model.scaling_inverse_activation(model.get_scaling[rows] / ratio)
        old_rotation = SO3(model.get_rotation[rows][:, [1, 2, 3, 0]].contiguous())
        model._rotation[rows] = (world_rotation * old_rotation).data[:, [3, 0, 1, 2]]

    def remove_all_gaussians(self):
        with self._gaussian_lock:
            def apply():
                self._map_generation += 1
                self._remove_all_gaussians_impl()
                torch.cuda.synchronize()
            return self._record_mapper_operation('reset', {}, apply)

    def _remove_all_gaussians_impl(self):
        self.camera_cache.clear()
        self.gaussians = GaussianModel(0, config=self.config)
        self.gaussians.init_lr(6.0)
        self.gaussians.training_setup(self.opt_params)
        self.initialized = False
        self.viewpoints = {}
        self.gaussians.save_dir = self.save_dir
        if self.shared_surface:
            self._surface_poses.clear()
            getattr(self, '_surface_scales', {}).clear()
            self._surface_seeded.clear()
            if getattr(self, 'carve_policy', 'none') == 'contested_seen_through_v1':
                self._surface_carved.clear()
            self._surface_metadata = None
            self._surface_revision += 1
    
    def process_track_data(self, packet):
        with self._gaussian_lock:
            if packet.get('map_generation', self._map_generation) != self._map_generation:
                return
            operation = self._process_shared_surface if self.shared_surface else self._process_track_data_impl
            return self._record_mapper_operation('packet', packet, lambda: operation(packet))

    def _reconcile_surface(self, sources, poses, scales=None):
        """Apply each source's accumulated rigid (or PGBA Sim3) correction exactly once.

        scales: absolute cumulative PGBA scale per source (None: all 1). A source's
        Gaussians shrink about its camera centre by the ratio to the last-applied scale,
        as PGBA divides that keyframe's translation and depth (_apply_pose_updates).
        """
        model = self.gaussians
        ids = [int(i) for i in sources.tolist()]
        if len(ids) != len(set(ids)) or not torch.isfinite(poses).all():
            raise ValueError('Shared surface requires unique sources and finite poses')
        scales = torch.ones(len(ids), dtype=torch.float64) if scales is None else scales.detach().cpu().to(torch.float64)
        if scales.shape != (len(ids),) or not torch.isfinite(scales).all() or torch.any(scales <= 0):
            raise ValueError('Shared surface requires one finite positive scale per source')
        removed = ~torch.isin(model.unique_kfIDs, sources.to(model.unique_kfIDs.device))
        pruned = int(removed.sum().item())
        if pruned:
            model.prune_points(removed)
        missing = set(model.unique_kfIDs.unique().tolist()) - self._surface_poses.keys()
        if missing:
            raise ValueError('Existing Gaussian birth source has no last-applied pose')
        old = torch.stack([self._surface_poses.get(i, poses[k]) for k, i in enumerate(ids)])
        applied = getattr(self, '_surface_scales', {})
        ratios = scales / torch.tensor([applied.get(i, float(scales[k])) for k, i in enumerate(ids)],
                                       dtype=torch.float64)
        if len(model.unique_kfIDs) and getattr(self, 'local_updates', False):
            # Exactly unchanged source poses leave their Gaussians bit-identical.
            changed = ~torch.all(old.to(poses.device) == poses, dim=1) | (ratios != 1).to(poses.device)
            if bool(changed.any()):
                device = model.get_xyz.device
                delta = SE3(poses[changed].to(device)) * SE3(old[changed].to(device)).inv()
                self._apply_pose_updates_subset(sources[changed], poses[changed], delta,
                                                ratios[changed.cpu()] if bool((ratios != 1).any()) else None)
        elif len(model.unique_kfIDs):
            device = model.get_xyz.device
            delta = SE3(poses.to(device)) * SE3(old.to(device)).inv()
            self._apply_pose_updates(dict(tstamp=sources, poses=poses,
                pose_updates=delta, scale_updates=ratios.float().reshape(-1, 1)))
        self._surface_poses = {i: poses[k].clone() for k, i in enumerate(ids)}
        self._surface_scales = {i: float(scales[k]) for k, i in enumerate(ids)}
        self._surface_seeded.intersection_update(ids)
        self.viewpoints = {i: view for i, view in self.viewpoints.items() if i in self._surface_poses}
        return pruned

    @staticmethod
    def validate_online_surface_owner(config, args):
        owner = getattr(args, 'online_surface_only', False)
        if type(owner) is not bool:
            raise ValueError('online_surface_only must be Boolean')
        if owner and (config.get('Mapping', {}).get('shared_surface') is not True
                or getattr(args, 'gsmapping', False) is not True
                or config.get('Training', {}).get('parallel', False)
                or config.get('Tracking', {}).get('pgba', {}).get('active', False)
                or config.get('Tracking', {}).get('backend', {}).get('final_ba', True)
                or config.get('Mapping', {}).get('final_refinement', True)
                or getattr(args, 'skip_render_eval', False) is not True):
            raise ValueError('Online surface owner requires synchronous shared mapping, no PGBA/final BA/refinement, and skip_render_eval')
        return owner

    def _process_shared_surface(self, packet):
        sources = packet['tstamp'].long().reshape(-1)
        n = len(sources)
        if not n:
            raise ValueError('Shared surface transaction has no retained source inventory')
        ids = sources.tolist()
        bounded = getattr(self, 'online_surface_only', False) and not packet.get('final', False)
        if bounded and 'supervision_source_positions' not in packet:
            raise ValueError('Online surface requires explicit supervision source positions')
        positions = packet.get('supervision_source_positions', torch.arange(n))
        if (not isinstance(positions, torch.Tensor) or positions.ndim != 1
                or positions.dtype != torch.long):
            raise ValueError('Supervision source positions must be a one-dimensional int64 tensor')
        selected = positions.tolist()
        if (selected != sorted(set(selected)) or any(k < 0 or k >= n for k in selected)):
            raise ValueError('Supervision source positions must be unique, ordered and in range')
        candidates = set(packet['seed_source_indices'])
        retained_seeded = [source for source in ids if source in self._surface_seeded]
        required = candidates | set(retained_seeded[-self.max_views:])
        expected = [k for k, source in enumerate(ids) if source in required] if bounded else list(range(n))
        supervision = None
        if getattr(self, 'surface_supervision_policy', 'candidate_union_v1') == 'unseeded_window_v1':
            expected, supervision = surface_supervision_positions(ids, candidates, self._surface_seeded,
                self._surface_poses.keys(), bool(len(self.gaussians.get_xyz)), self.max_views,
                policy=self.surface_supervision_policy, online=getattr(self, 'online_surface_only', False),
                final=packet.get('final', False))
        if not candidates.issubset(ids) or selected != expected:
            raise ValueError('Supervision source positions do not exactly cover required sources')
        m = len(selected)
        if (len(ids) != len(set(ids)) or packet['poses'].shape != (n, 7)
                or packet['intrinsics'].shape != (n, 4)
                or not torch.isfinite(packet['poses']).all()):
            raise ValueError('Shared surface requires unique sources and full finite pose/intrinsic inventory')
        for key in ('viz_idx', 'source_times_s', 'source_ids',
                    'depth_valid_pixel_counts', 'depth_unknown_pixel_counts'):
            if len(packet[key]) != n:
                raise ValueError('Shared surface inventory length mismatch: ' + key)
        depths = packet['depths']
        if depths.ndim != 3 or depths.shape[0] != m:
            raise ValueError('Shared surface depth supervision shape mismatch')
        shape = (m, 3, *depths.shape[-2:])
        if packet['images'].shape != shape or packet['normals'].shape != shape:
            raise ValueError('Shared surface image/normal supervision shape mismatch')
        if 'static_weights' in packet and packet['static_weights'].shape != depths.shape:
            raise ValueError('Shared surface static-weight supervision shape mismatch')
        support = packet.get('seed_support')
        supporting = getattr(self, 'seed_support_policy', 'none') != 'none'
        if support is not None and (not supporting or not isinstance(support, dict)
                                    or any(type(key) is not int or np.asarray(value).ndim != 2
                                           for key, value in support.items())):
            raise ValueError('Seed support maps require Mapping.seed_support_policy and integer-source 2-D maps')
        carve_observed = packet.get('uncertainty_observed')
        if (getattr(self, 'carve_policy', 'none') == 'contested_seen_through_v1'
                and carve_observed is not None
                and (not isinstance(carve_observed, list) or len(carve_observed) != m
                     or any(type(value) is not bool for value in carve_observed))):
            raise ValueError('Contested carving requires Boolean supervision observation flags')
        # Complete validation precedes pruning, pose correction and seed admission.
        reconciliation_started = time.monotonic()
        pruned = self._reconcile_surface(sources, packet['poses'], packet.get('source_scales'))
        if not len(self.gaussians.get_xyz):
            self._surface_seeded.clear()
        reconciliation_completed = time.monotonic()
        camera_seed_started = time.monotonic()
        if m and not hasattr(self, 'projection_matrix'):
            H, W = packet['images'].shape[-2:]
            self.K = K = list(packet['intrinsics'][0]) + [W, H]
            self.projection_matrix = getProjectionMatrix2(znear=.01, zfar=100.,
                fx=K[0], fy=K[1], cx=K[2], cy=K[3], W=W, H=H).transpose(0, 1).cuda()
        if m:
            w2c = SE3(packet['poses'][positions]).matrix().to(self.gaussians.get_xyz.device)
        self.camera_cache.clear()
        seed_count, empty_sources = 0, []
        if supporting:
            self._seed_support.update({key: np.asarray(value, np.float32) for key, value in (support or {}).items()})
            for key in [key for key in self._seed_support if key not in ids]:
                del self._seed_support[key]  # retired source
            self._seed_support_stats = dict(policy=self.seed_support_policy, max_rel_sigma=self.seed_support_max_rel_sigma,
                maps_received=len(support or {}), maps_retained=len(self._seed_support), seeded_with_map=0,
                seeded_without_map=0, seed_valid_pixels=0, seed_masked_pixels=0, supervision_masked_views=0)
        if bounded:
            # Full pose inventory remains in _surface_poses; retain only used Cameras.
            self.viewpoints = {}
        carving = getattr(self, 'carve_policy', 'none') != 'none'
        if carving:
            self._surface_carved.intersection_update(ids)
        self._carve_stats = dict(checked=0, seen_through=0, pruned=0, elapsed_s=0.) if carving else None
        contested = getattr(self, 'carve_policy', 'none') == 'contested_seen_through_v1'
        if contested:
            self._carve_stats.update(supported=0, contested=0, skipped_unobserved_sources=0)
        for row, k in enumerate(selected):
            source = ids[k]
            if (self._carve_stats is not None and source in candidates and source not in self._surface_carved
                    and 'static_weights' in packet):
                # Unknown reliability is encoded as weight one for ordinary mapping,
                # but is not static evidence for the opt-in contested rule.
                if not contested or carve_observed is not None and carve_observed[row] is True:
                    self._carve_seen_through(w2c[row], packet['depths'][row], packet['static_weights'][row])
                    self._surface_carved.add(source)
                else:
                    self._carve_stats['skipped_unobserved_sources'] += 1
            depth_row, masked = packet['depths'][row], None
            if supporting and source in self._seed_support:
                masked = seed_support_mask(self._seed_support[source], tuple(depth_row.shape), self.seed_support_max_rel_sigma)
                depth_row = depth_row.clone()
                depth_row[torch.from_numpy(masked)] = 0  # neither seed nor supervise unsupported depth
                self._seed_support_stats['supervision_masked_views'] += 1
            view = KeyframeView.from_estimate(packet['images'][row]/255., depth_row,
                packet['normals'][row], w2c[row], source, self.projection_matrix, self.K,
                packet['source_times_s'][k], cache_gpu=False)
            if 'static_weights' in packet:
                view.static_weight = packet['static_weights'][row]
            self.viewpoints[source] = view
            if source in candidates and source not in self._surface_seeded:
                if supporting:
                    self._seed_support_stats['seeded_with_map' if masked is not None else 'seeded_without_map'] += 1
                    if masked is not None:
                        valid = packet['depths'][row].numpy() > 0
                        self._seed_support_stats['seed_valid_pixels'] += int(valid.sum())
                        self._seed_support_stats['seed_masked_pixels'] += int((valid & masked).sum())
                added = self.add_next_kf(source, view, init=not len(self.gaussians.get_xyz),
                                         depth_map=depth_row.numpy())
                if added > 0:
                    self._surface_seeded.add(source)
                    seed_count += added
                else:
                    empty_sources.append(source)
        # The newest retained frame may still be excluded by the frontend. It
        # participates in pose reconciliation, but cannot supervise GS yet.
        self.current_window = [i for i in ids if i in self._surface_seeded][-self.max_views:]
        camera_seed_completed = time.monotonic()
        before = self.iteration_count
        mapping_started = time.monotonic()
        if packet['frontend_dirty'] and len(self.gaussians.get_xyz):
            self.map(self.current_window, self.online_iterations, include_global=False,
                     max_viewpoints=self.max_views)
        mapping_completed = time.monotonic()
        self.initialized = bool(len(self.gaussians.get_xyz))
        self._surface_revision += 1
        self._surface_metadata = dict(
            source_indices=ids, source_ids=list(packet['source_ids']),
            source_times_s=list(packet['source_times_s']),
            depth_valid_pixel_counts=list(packet['depth_valid_pixel_counts']),
            depth_unknown_pixel_counts=list(packet['depth_unknown_pixel_counts']),
            inventory_view_count=n, supervision_view_count=m,
            supervision_source_positions=selected,
            supervision_source_indices=[ids[k] for k in selected],
            supervision_source_ids=[packet['source_ids'][k] for k in selected],
            training_source_indices=list(self.current_window),
            seed_count=seed_count, empty_seed_sources=empty_sources,
            source_mapping_complete=all(i is not None for i in packet['source_ids']),
            native_context=copy.deepcopy(packet['native_context']),
            pruned_removed_source_count=pruned, optimizer_steps=self.iteration_count-before,
            total_optimizer_steps=self.iteration_count,
            coherence='birth-source rigid pose aligned; depth reconciled through bounded optimization')
        if supervision is not None:
            self._surface_metadata['surface_supervision'] = supervision
        if self._carve_stats is not None:
            self._surface_metadata['carve'] = dict(policy=self.carve_policy, **self._carve_stats)
        if supporting:
            self._surface_metadata['seed_support'] = dict(self._seed_support_stats)
        for phase, started, completed in (
                ('preparation', packet.get('preparation_started_monotonic_s'),
                 packet.get('preparation_completed_monotonic_s')),
                ('reconciliation', reconciliation_started, reconciliation_completed),
                ('camera_seed', camera_seed_started, camera_seed_completed),
                ('mapping', mapping_started, mapping_completed)):
            self._surface_metadata[phase + '_started_monotonic_s'] = started
            self._surface_metadata[phase + '_completed_monotonic_s'] = completed
            self._surface_metadata[phase + '_elapsed_s'] = None if started is None else completed-started

    def surface_snapshot(self, native_context=None, device_copy=False):
        """Detached activated arrays, copied while the sole GS owner is locked.

        device_copy (shared_memory_v1 incremental publication): a device-side copy plus
        per-birth-source content fingerprints instead of host arrays; the publisher copies
        only sources whose fingerprint changed since its previous publication.
        """
        with self._gaussian_lock:
            if not self.shared_surface or self._surface_metadata is None or not self.initialized:
                raise RuntimeError('No completed nonempty shared Gaussian surface')
            model = self.gaussians
            if device_copy:
                return self._device_surface_snapshot(model, native_context)
            def cpu(value):
                return value.detach().cpu().numpy().copy()
            arrays = dict(centers=cpu(model.get_xyz), scales=cpu(model.get_scaling),
                rotations=cpu(model.get_rotation), opacities=cpu(model.get_opacity).reshape(-1, 1),
                colors=np.clip(cpu(model._features_dc)[:, 0]*.28209479177387814+.5, 0, 1),
                birth_source_indices=cpu(model.unique_kfIDs).astype(np.int64),
                source_poses_w2c=cpu(torch.stack(list(self._surface_poses.values()))))
            if not len(arrays['centers']) or not all(np.isfinite(a).all() for a in arrays.values()):
                raise FloatingPointError('Shared Gaussian surface is empty or nonfinite')
            if not np.allclose(np.linalg.norm(arrays['rotations'], axis=1), 1., atol=1e-4):
                raise FloatingPointError('Shared Gaussian surface rotations are not normalized')
            for array in arrays.values():
                array.setflags(write=False)
            metadata = copy.deepcopy(self._surface_metadata)
            if native_context is not None:
                metadata['native_context'] = copy.deepcopy(native_context)
            metadata.update(map_generation=self._map_generation, surface_revision=self._surface_revision,
                gaussian_count=len(arrays['centers']), snapshot_completed_monotonic_s=time.monotonic())
            return dict(arrays=arrays, metadata=metadata)

    def _device_surface_snapshot(self, model, native_context):
        fields = dict(centers=model.get_xyz.detach().clone(), scales=model.get_scaling.detach().clone(),
            rotations=model.get_rotation.detach().clone(), opacities=model.get_opacity.detach().reshape(-1, 1).clone(),
            colors=torch.clamp(model._features_dc.detach()[:, 0]*.28209479177387814+.5, 0, 1).clone(),
            birth_source_indices=model.unique_kfIDs.detach().to(device=model.get_xyz.device, dtype=torch.int64).clone())
        values = [fields[name] for name in ('centers', 'scales', 'rotations', 'opacities', 'colors')]
        if not len(fields['centers']) or not all(bool(torch.isfinite(v).all()) for v in values):
            raise FloatingPointError('Shared Gaussian surface is empty or nonfinite')
        if not bool(torch.allclose(torch.linalg.norm(fields['rotations'], dim=1),
                                   torch.ones(1, device=fields['rotations'].device), atol=1e-4)):
            raise FloatingPointError('Shared Gaussian surface rotations are not normalized')
        from native_surface_blocks import surface_fingerprints
        sources, counts, sums = surface_fingerprints(values, fields['birth_source_indices'])
        poses = torch.stack(list(self._surface_poses.values())).detach().cpu().numpy().copy()
        if not np.isfinite(poses).all():
            raise FloatingPointError('Shared Gaussian source poses are nonfinite')
        metadata = copy.deepcopy(self._surface_metadata)
        if native_context is not None:
            metadata['native_context'] = copy.deepcopy(native_context)
        metadata.update(map_generation=self._map_generation, surface_revision=self._surface_revision,
            gaussian_count=len(fields['centers']), snapshot_completed_monotonic_s=time.monotonic())
        return dict(device=fields, fingerprints=dict(zip(sources, zip(counts, sums))),
                    source_poses_w2c=poses, metadata=metadata)

    def _process_track_data_impl(self, packet):
        if not hasattr(self, "projection_matrix"):
            H, W = packet["images"].shape[-2:]
            self.K = K = list(packet["intrinsics"][0]) + [W, H]
            self.projection_matrix = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=K[0], fy=K[1], cx=K[2], cy=K[3], W=W, H=H).transpose(0, 1).cuda()

        if (packet['pose_updates'] is not None):
            self._apply_pose_updates(packet)

        w2c = SE3(packet["poses"]).matrix().cuda()
        
        depth_packet=packet['depths']
        for i, idx in enumerate(packet['viz_idx']):
            idx = idx.item()
            idx = packet['tstamp'][i].item()
            tstamp = packet['tstamp'][i].item()

            viewpoint = KeyframeView.from_estimate(packet["images"][i]/255.0, depth_packet[i], packet["normals"][i], w2c[i], idx, self.projection_matrix, self.K, tstamp, cache_gpu=False)
            if 'static_weights' in packet:
                viewpoint.static_weight = packet['static_weights'][i]
            self.camera_cache.acquire(viewpoint)
            if idx not in self.current_window:                    
                self.current_window = [idx] + self.current_window[:-1] if len(self.current_window) > 10 else [idx] + self.current_window
            if not self.initialized:
                self.reset()
                self.viewpoints[idx] = viewpoint
                self.add_next_kf(idx, viewpoint, depth_map=depth_packet[i].numpy(), init=True)
                self.first_mapping = True
                self.initialized = True
            elif idx not in self.viewpoints:
                self.viewpoints[idx] = viewpoint
                masked_depth = depth_packet[i].detach().clone()
                # 
                self.add_next_kf(idx, viewpoint, depth_map=masked_depth.numpy(), pgba_debug=0)
            else:
                self.viewpoints[idx] = viewpoint

        if packet['pose_updates'] is not None:
            self.map(packet['tstamp'][packet['viz_idx']].tolist(), iters=20, include_global=False, max_viewpoints=12)
        else:
            if self.first_mapping:
                self.map(self.current_window, iters=self.init_itr_num//len(self.current_window), include_global=False)
                self.first_mapping = False
            else:
                self.map(self.current_window, iters=10, include_global=True)


    def finalize(self):
        if getattr(self, 'online_surface_only', False):
            raise RuntimeError('Online surface owner exports through worker close; finalize is forbidden')
        refine = self.config.get('Mapping', {}).get('final_refinement', True)
        reseed_ratio = float(self.config.get('Mapping', {}).get('final_reseed_ratio', 0.))
        if reseed_ratio and not refine:
            raise ValueError('Final reseeding requires final refinement')
        if reseed_ratio:
            if self.gaussians.max_steps < 1:
                raise ValueError('Final reseeding requires a positive refinement budget')
            import json
            from util.final_reseeding import reseed_final_map
            report = reseed_final_map(self, reseed_ratio)
            with open(os.path.join(self.save_dir, 'final_reseeding.json'), 'w') as stream:
                json.dump(report, stream, indent=2)
                stream.write('\n')
        if refine:
            self.color_refinement(iteration_total=self.gaussians.max_steps)
        else:
            self.final_frame_visits = {int(k): 0 for k in self.viewpoints}

        poses_cw = []
        for view in self.viewpoints.values():
            T_w2c = np.eye(4)
            T_w2c[0:3, 0:3] = view.R.cpu().numpy()
            T_w2c[0:3, 3] = view.T.cpu().numpy()
            poses_cw.append(np.hstack(([view.tstamp], to_se3_vec(T_w2c))))
        poses_cw.sort(key=lambda x: x[0])
        return np.stack(poses_cw)

    CARVE_WINDOW_PX, CARVE_MIN_MARGIN_M, CARVE_RELATIVE_MARGIN = 17, .15, .1
    CARVE_FACTOR, CARVE_PRUNE_OPACITY = .4, .02
    # Declared evidence range of the estimated depth: farther pixels (and a collapsed or
    # sky-like depth) never carve.
    CARVE_MAX_DEPTH_M = 6.

    def _carve_seen_through(self, w2c, depth, weight):
        """Free-space carving from one distinct source, optionally contested.

        A Gaussian centre is seen through when, in a CARVE_WINDOW_PX window around its
        projection, every valid pixel is reliably static (weight >= 0.5) and the nearest
        measured depth lies beyond it by max(CARVE_MIN_MARGIN_M, CARVE_RELATIVE_MARGIN * d).
        Depth beyond CARVE_MAX_DEPTH_M is no evidence. Its opacity is multiplied by
        CARVE_FACTOR; below CARVE_PRUNE_OPACITY it is removed. The contested
        variant first accumulates per-Gaussian through/support counts, then fades
        only fresh through evidence with through >= 2 and through > 2 * support.
        """
        model = self.gaussians
        started = time.monotonic()
        if not len(model.get_xyz):
            return
        with torch.no_grad():
            device = model.get_xyz.device
            w2c = w2c.to(device=device, dtype=torch.float32)
            camera = model.get_xyz @ w2c[:3, :3].T + w2c[:3, 3]
            fx, fy, cx, cy = (float(v) for v in self.K[:4])
            depth = depth.to(device=device, dtype=torch.float32)
            weight = weight.to(device=device, dtype=torch.float32)
            H, W = depth.shape
            z = camera[:, 2]
            u = torch.round(camera[:, 0] / z.clamp_min(1e-6) * fx + cx).long()
            v = torch.round(camera[:, 1] / z.clamp_min(1e-6) * fy + cy).long()
            inside = (z > .1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            valid = (depth > 0) & torch.isfinite(depth) & (depth < self.CARVE_MAX_DEPTH_M)
            pool = lambda x: torch.nn.functional.max_pool2d(x[None, None], self.CARVE_WINDOW_PX, 1,
                                                            self.CARVE_WINDOW_PX // 2)[0, 0]
            nearest = -pool(-torch.where(valid, depth, torch.full_like(depth, float('inf'))))
            unreliable = pool((valid & ~(weight >= .5)).float()) > 0
            rows = torch.nonzero(inside).squeeze(1)
            d = nearest[v[rows], u[rows]]
            through = (torch.isfinite(d) & ~unreliable[v[rows], u[rows]]
                       & (z[rows] < d - torch.clamp(self.CARVE_RELATIVE_MARGIN * d, min=self.CARVE_MIN_MARGIN_M)))
            inside_rows = rows
            rows = rows[through]
            stats = self._carve_stats
            stats['checked'] += int(inside.sum())
            stats['seen_through'] += int(len(rows))
            if getattr(self, 'carve_policy', 'none') == 'contested_seen_through_v1':
                # Match the offline diagnostic: support uses the raw nearest pixel,
                # without a reliability threshold or the conservative depth window.
                raw = torch.where(valid, depth, torch.zeros_like(depth))[v[inside_rows], u[inside_rows]]
                support = ((raw > 0) & ((z[inside_rows] - raw).abs()
                    < torch.clamp(self.CARVE_RELATIVE_MARGIN * raw, min=self.CARVE_MIN_MARGIN_M)))
                support_rows = inside_rows[support]
                model._carve_support[support_rows] += 1
                model._carve_through[rows] += 1
                stats['supported'] += int(len(support_rows))
                rows = rows[(model._carve_through[rows] >= 2)
                    & (model._carve_through[rows] > 2 * model._carve_support[rows])]
                stats['contested'] += int(len(rows))
            if len(rows):
                opacity = model.get_opacity[rows] * self.CARVE_FACTOR
                model._opacity.data[rows] = model.inverse_opacity_activation(opacity)
                removed = torch.zeros(len(model.get_xyz), dtype=torch.bool, device=device)
                removed[rows[opacity.squeeze(1) < self.CARVE_PRUNE_OPACITY]] = True
                if bool(removed.any()):
                    stats['pruned'] += int(removed.sum())
                    model.prune_points(removed)
        stats['elapsed_s'] += time.monotonic() - started

    def add_next_kf(self, frame_idx, viewpoint, init=False, scale=2.0, depth_map=None, pgba_debug=0):
        if viewpoint.static_weight is not None:
            depth_map = np.array(depth_map, copy=True)
            threshold = self.config.get('Dynamics', {}).get('seed_threshold', 0.5)
            depth_map[viewpoint.static_weight.detach().cpu().numpy() < threshold] = 0
        if np.sum(np.abs(depth_map)) == 0:
            return 0

        return self.gaussians.extend_from_pcd_seq(
            viewpoint, kf_id=frame_idx, init=init, scale=scale, depthmap=depth_map, pgba_debug=pgba_debug
        )

    def reset(self):
        """Start the non-shared map afresh (its first packet): no Gaussian, no step taken, an empty window."""
        self.gaussians.prune_points(self.gaussians.unique_kfIDs >= 0)
        self.iteration_count, self.current_window, self.initialized = 0, [], False

    def _render_for_mapping(self, view, geometry_cache):
        """Colour, depth and the densification record (screen points, visibility, radii) of one training view.

        A view whose pose and projection take no gradient reuses its render geometry within the mapping call."""
        geometry = None
        if not any(value.requires_grad for value in (view.R, view.T, view.projection_matrix)):
            if view not in geometry_cache:
                geometry_cache[view] = prepare_camera_render_geometry(view)
            geometry = geometry_cache[view]
        package = render(view, self.gaussians, self.background, camera_geometry=geometry)
        record = (package["viewspace_points"], package["visibility_filter"], package["radii"])
        return package["render"], package["depth"], record

    @staticmethod
    def _rays_for(view, device, ray_cache):
        key = (view.image_width, view.image_height, view.FoVx, view.FoVy, device, torch.float32)
        if key not in ray_cache:
            ray_cache[key] = prepare_camera_rays(view, device)
        return ray_cache[key]

    def _densify_and_step(self, records, local):
        """After the backward pass, without autograd: densification statistics, scheduled densification or
        opacity reset, and one optimizer step (rows outside the local mask restored after it)."""
        model = self.gaussians
        for points, visible, radii in records:
            model.max_radii2D[visible] = torch.max(model.max_radii2D[visible], radii[visible])
            model.add_densification_stats(points, visible)
        densify = self.iteration_count % self.gaussian_update_every == self.gaussian_update_offset
        if densify:
            model.densify_and_prune(self.opt_params.densify_grad_threshold, self.gaussian_th, self.gaussian_extent,
                                    self.size_threshold)
        # an opacity reset changes Gaussians outside the views: never with local updates
        if (self.iteration_count % self.gaussian_reset) == 0 and not densify and not local:
            Log("Resetting the opacity of non-visible Gaussians")
            model.reset_opacity_nonvisible([visible for _, visible, _ in records])
        frozen = ~model.local_mask if local else None
        if frozen is not None and bool(frozen.any()):
            # Adam moves zero-gradient entries through its momentum: keep the rows outside the mask as they are
            kept = [(group['params'][0], group['params'][0].data[frozen].clone())
                    for group in model.optimizer.param_groups]
        model.optimizer.step()
        if frozen is not None and bool(frozen.any()):
            for parameter, values in kept:
                parameter.data[frozen] = values
        model.optimizer.zero_grad(set_to_none=True)

    def map(self, current_window, iters, include_global=True, max_viewpoints=20):
        """Online mapping: `iters` optimizer steps on the views of `current_window` (with include_global, plus two
        other retained views drawn per step; at most max_viewpoints views per step, drawn when there are more).

        Per step the objective sums, view by view, the normal-prior term (weight lambda_dnormal / 10) and the RGB-D
        term (util/mapping_loss.py), then an isotropy term on the scales; Mapping.local_updates restricts the
        isotropy term and the update to the Gaussians the views see. Scales are clamped at 0.1 at the end."""
        if len(current_window) == 0:
            return
        model = self.gaussians
        window_views = [self.viewpoints[source] for source in current_window]
        if include_global:
            in_window = set(current_window)
            other_views = [view for source, view in self.viewpoints.items() if source not in in_window]
        # Views keep their base geometry inside this locked call; a trainable base transform is never reused across
        # backward passes (see _render_for_mapping).
        geometry_cache, ray_cache = {}, {}
        local = getattr(self, 'local_updates', False)
        if local:
            model.local_mask = torch.zeros(len(model.get_xyz), dtype=torch.bool, device=model.get_xyz.device)
        for _ in range(iters):
            if self.shared_surface and not len(model.get_xyz):
                break
            self.iteration_count += 1
            step_views = window_views
            if include_global:
                step_views = step_views + [other_views[k] for k in torch.randperm(len(other_views))[:2]]
            if len(step_views) > max_viewpoints:   # bounds memory when many views are retained
                step_views = [step_views[k] for k in torch.randperm(len(step_views))[:max_viewpoints]]

            objective, records = 0, []
            for view in step_views:
                self.camera_cache.acquire(view)
                try:
                    image, depth, record = self._render_for_mapping(view, geometry_cache)
                    rays = self._rays_for(view, depth.device, ray_cache)
                    objective += self.lambda_dnormal * get_loss_normal(depth, view, camera_rays=rays) / 10.
                    objective += rgbd_mapping_loss(self.config, image, depth, view)
                    records.append(record)
                except BaseException:
                    # the shared surface fails closed; the per-packet path skips a view it cannot supervise
                    if self.shared_surface:
                        raise

            scales = model.get_scaling
            fresh_rows = local and self.local_mask_policy == 'contributing_v1'
            if local:
                # frustum_v1: the running mask itself collects every view's visibility over the steps
                rows = torch.zeros_like(model.local_mask) if fresh_rows else model.local_mask
                for _, visible, _ in records:
                    rows |= visible
                scales = scales[rows]
            if len(scales):
                spread = torch.abs(scales - scales.mean(dim=1).view(-1, 1))
                objective += 10 * spread.mean()
            objective.backward()
            if fresh_rows and model._xyz.grad is not None:
                # contributing_v1: local = received a position gradient (the isotropy term reaches scales only)
                model.local_mask |= model._xyz.grad.abs().sum(dim=1) > 0
            with torch.no_grad():
                self._densify_and_step(records, local)

        with torch.no_grad():   # scales at most 0.1
            if local:
                rows = model.local_mask
                model._scaling[rows] = model.scaling_inverse_activation(model.get_scaling[rows].clamp(max=0.1))
                model.local_mask = None
            else:
                model._scaling[:] = model.scaling_inverse_activation(model.get_scaling.clamp(max=0.1))

    def color_refinement(self, iteration_total):
        Log("Starting color refinement")
        all_frames = self.config.get('Mapping', {}).get('final_frames', 'keyframes') == 'all'
        if all_frames and iteration_total < len(self.viewpoints):
            raise ValueError('All-frame refinement needs at least one iteration per view')
        sampler = ViewSampler(self.viewpoints, cycles=all_frames)
        checkpoints = set(self.config.get('Mapping', {}).get('refinement_checkpoints', []))
        if any(type(step) is not int or not 1 <= step <= iteration_total for step in checkpoints):
            raise ValueError('Refinement checkpoints must be integer steps within the final iteration budget')

        opt_params = []
        optimize_poses = self.config.get('Mapping', {}).get('optimize_poses', True)
        for view in self.viewpoints.values():
            if optimize_poses:
                opt_params.append({
                    "params": [view.rotation_delta],
                    "lr": self.config["opt_params"]["pose_lr"],
                    "name": "rot_{}".format(view.uid)})
                opt_params.append({
                    "params": [view.translation_delta],
                    "lr": self.config["opt_params"]["pose_lr"],
                    "name": "trans_{}".format(view.uid)})
            else:
                view.rotation_delta.requires_grad_(False)
                view.translation_delta.requires_grad_(False)
            if self.config["Training"]["compensate_exposure"]:
                opt_params.append({
                        "params": [view.exposure_log_gain],
                        "lr": self.config["opt_params"]["exposure_lr"],
                        "name": "exposure_gain_{}".format(view.uid)})
                opt_params.append({
                        "params": [view.exposure_offset],
                        "lr": self.config["opt_params"]["exposure_lr"],
                        "name": "exposure_offset_{}".format(view.uid)})
        self.keyframe_optimizers = torch.optim.Adam(opt_params) if opt_params else None

        for iteration in (pbar := trange(1, iteration_total + 1)):
            viewpoint_cam_idx = sampler.sample()
            viewpoint_cam = self.viewpoints[viewpoint_cam_idx]
            self.camera_cache.acquire(viewpoint_cam)
            render_pkg = render(viewpoint_cam, self.gaussians, self.background)
            image, depth = render_pkg["render"], render_pkg["depth"]
            image = (torch.exp(viewpoint_cam.exposure_log_gain)) * image + viewpoint_cam.exposure_offset

            gt_image = viewpoint_cam.original_image_gpu if viewpoint_cam.original_image_gpu is not None else viewpoint_cam.original_image.cuda()
            loss = get_loss_color_refinement(image, gt_image, viewpoint_cam, self.opt_params.lambda_dssim)
            loss += rgbd_mapping_loss(self.config, image, depth, viewpoint_cam)
            if iteration < 7000:
                loss += self.lambda_dnormal * get_loss_normal(depth, viewpoint_cam)
            else:
                loss += self.lambda_dnormal * get_loss_normal(depth, viewpoint_cam) / 2
            loss.backward()
            with torch.no_grad():
                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                lr = self.gaussians.update_learning_rate(iteration)

                if self.keyframe_optimizers is not None:
                    self.keyframe_optimizers.step()
                    self.keyframe_optimizers.zero_grad(set_to_none=True)
                if optimize_poses:
                    retract_view_pose(viewpoint_cam)

            # if iteration % 5000 == 0:
            #     self.gaussians.save_ply(f"{self.save_dir}/3dgs_{int(iteration):04d}_after_color_refinement.ply")
            
            pbar.set_description(f"Global GS Refinement lr {lr:.3E} loss {loss.item():.3f}")
            if iteration in checkpoints:
                self.save_refinement_snapshot(iteration, sampler.visits)

        self.final_frame_visits = sampler.visits
        Log("Map refinement done")

    @torch.no_grad()
    def save_refinement_snapshot(self, iteration, visits):
        """Record within-run convergence at exactly the currently optimized views."""
        import json
        from pathlib import Path
        from PIL import Image
        import yaml

        out = Path(self.save_dir) / 'refinement' / f'step_{iteration:05d}'
        out.mkdir(parents=True, exist_ok=False)
        self.gaussians.save_ply(str(out / '3dgs_final.ply'))
        ids, poses, rows = [], [], []
        normal_weight = self.lambda_dnormal if iteration < 7000 else self.lambda_dnormal / 2
        for index in sorted(self.viewpoints):
            view = self.viewpoints[index]
            self.camera_cache.acquire(view)
            ids.append(index)
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3] = view.R.cpu().numpy(), view.T.cpu().numpy()
            poses.append(to_se3_vec(w2c))
            packet = render(view, self.gaussians, self.background)
            raw, depth = packet['render'], packet['depth']
            gt = view.original_image_gpu if view.original_image_gpu is not None else view.original_image.cuda()
            adjusted = torch.exp(view.exposure_log_gain) * raw + view.exposure_offset
            objective = (get_loss_color_refinement(adjusted, gt, view, self.opt_params.lambda_dssim)
                         + rgbd_mapping_loss(self.config, adjusted, depth, view)
                         + normal_weight * get_loss_normal(depth, view))
            rgb = raw.clamp(0, 1)
            if not all(torch.isfinite(x).all() for x in (rgb, depth, objective)):
                raise FloatingPointError('Non-finite refinement snapshot')
            rows.append(dict(frame_id=int(index), visits=visits[index], loss=float(objective),
                psnr_db=float(-10*torch.log10((rgb-gt).square().mean().clamp_min(1e-12))),
                ssim=float(ssim(rgb[None], gt[None])),
                coverage_alpha_05=float((packet['transmittance'] < .5).float().mean())))
            Image.fromarray((rgb.permute(1, 2, 0).cpu().numpy()*255).astype('uint8')).save(
                out / f'frame_{int(index):04d}.png')
        # These are mapping cameras; this snapshot does not claim inertial states
        # or an all-input trajectory. Saved maps can still be opened in view_map.
        np.savez_compressed(out / 'states.npz', poses_cw=np.asarray(poses, dtype=np.float32), keyframe_ids=np.asarray(ids),
                            intrinsics=np.asarray(self.K[:4]), image_size=np.asarray(self.K[-2:][::-1]))
        (out / 'config.yaml').write_text(yaml.safe_dump(self.config, sort_keys=False))
        report = dict(status='refinement_snapshot', step=iteration,
            gaussian_count=len(self.gaussians.get_xyz), mapping_frames=len(ids),
            lr=self.gaussians.optimizer.param_groups[0]['lr'], normal_weight=normal_weight,
            protocol='Within one run at current optimized mapping poses. Raw RGB metrics; '
                     'objective uses exposure compensation and dynamic weights. Not held-out evaluation.',
            frames=rows)
        (out / 'status.json').write_text(json.dumps(report, indent=2)+'\n')
