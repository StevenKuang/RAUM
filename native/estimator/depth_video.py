import os
import sys
_imu_cpp_build = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imu_cpp", "build")
if _imu_cpp_build not in sys.path:
    sys.path.append(_imu_cpp_build)
try:
    import imu_integrator_cpp as _imu_integrator_cpp_mod
    _HAS_IMU_CPP = True
except ImportError:
    _HAS_IMU_CPP = False

import torch
import lietorch
import raum_backends
from lietorch import SE3, Sim3
from torch.multiprocessing import Value

from modules.droid_net import cvx_upsample
import geom.projective_ops as pops
from geom.ba import JDSA
from mono_priors import inverse_depth_prior
from geom.ba import get_preint_factors_cpp, get_preint_factors, get_bias_factors_cuda, get_bias_prior_factors, get_bias_prior_factors_cuda, velo_retr, bias_retr
from pgo_buffer import global_relative_posesim3_constraints

# Mapping.surface_depth_source (the DROID depth serves BA only; the high-resolution MoGe-2 depth,
# aligned to the metric scale, feeds the map). ba_v1 (default): the 3DGS surface seeds and supervises from disps_up,
# the BA disparity convex-upsampled x8. moge_jdsa_v1: from the full-resolution MoGe-2 inverse depth of each keyframe
# times its JDSA scale field (moge_surface_depth); the BA itself is unchanged.
SURFACE_DEPTH_SOURCES = ('ba_v1', 'moge_jdsa_v1', 'moge_median_v1')
# moge_median_v1: the scale is not JDSA's (after metric initialization the regular frontend runs without JDSA, so a
# keyframe keeps the single median ratio of its insertion, against an unrefined disparity) but, at dispatch, the
# median of the per-keyframe median BA / MoGe ratios over the keyframe and the MOGE_SCALE_WINDOW - 1 before it.
MOGE_SCALE_WINDOW, MOGE_SCALE_MIN_PIXELS = 10, 10


def moge_median_scales(disps, priors, rows, window=MOGE_SCALE_WINDOW):
    """moge_median_v1 scales [len(rows)]: per keyframe the median BA / MoGe inverse-depth ratio over the 1/8-grid pixels
    where both are positive (at least MOGE_SCALE_MIN_PIXELS, else none), then for each requested row the median of the
    available ratios of that keyframe and the window - 1 keyframes before it (current BA state; 1 without any)."""
    d, p = disps.float().flatten(1).cpu(), priors.float().flatten(1).cpu()
    ok = torch.isfinite(d) & torch.isfinite(p) & (d > 0) & (p > 0)
    ratio = torch.where(ok, d / torch.where(ok, p, torch.ones_like(p)), torch.full_like(d, float('nan')))
    per_frame = torch.nanmedian(ratio, dim=1).values
    per_frame[ok.sum(dim=1) < MOGE_SCALE_MIN_PIXELS] = float('nan')
    out = torch.ones(len(rows))
    for i, k in enumerate(int(r) for r in rows):
        w = per_frame[max(0, k - window + 1):k + 1]
        w = w[torch.isfinite(w)]
        if len(w):
            out[i] = w.median()
    return out


MOGE_SUPPORT_MIN_PIXELS = 100


def moge_supported_scales(sources, disps, priors, rel_maps, cache, support, window=MOGE_SCALE_WINDOW):
    """Mapping.surface_moge_support (M2-agree: keyframes taken while rotating in place seeded 59 % floaters, their BA
    disparity being unconstrained without parallax and the MoGe scale fitted to it): per keyframe source, the median
    BA / MoGe inverse-depth ratio over the 1/8-grid pixels whose BA relative disparity std (rel_maps, the seed-support
    maps) is at most support, when at least MOGE_SUPPORT_MIN_PIXELS are (stored in cache, so a later, refined measure
    replaces it); otherwise the cached scale of that source, otherwise the median of the cached scales of the window
    sources before it (borrowed); otherwise None (the keyframe is not seeded). Returns (scales, kinds)."""
    scales, kinds = [], []
    for source, d, p in zip(sources, disps, priors):
        rel = rel_maps.get(int(source))
        if rel is not None:
            rel = torch.as_tensor(rel, dtype=torch.float32)
            d, p = d.float().cpu(), p.float().cpu()
            ok = torch.isfinite(rel) & (rel <= support) & (d > 0) & (p > 0) & torch.isfinite(d) & torch.isfinite(p)
            if int(ok.sum()) >= MOGE_SUPPORT_MIN_PIXELS:
                cache[int(source)] = float((d[ok] / p[ok]).median())
        if int(source) in cache:
            scales.append(cache[int(source)])
            kinds.append('measured')
            continue
        earlier = [cache[k] for k in sorted(k for k in cache if k < int(source))[-window:]]
        if earlier:
            scales.append(float(torch.tensor(earlier).median()))
            kinds.append('borrowed')
        else:
            scales.append(None)
            kinds.append('unscaled')
    return scales, kinds


def moge_rescale_factors(sources, seeded_with, measured):
    """Mapping.surface_moge_rescale (M5-newest: keyframes seeded at once took the scale of their young BA disparity,
    floaters 19 vs 10 %): per source, the latest measured MoGe scale over the one its Gaussians were seeded with
    (1 without both). As a source scale, the backend divides that keyframe's depth by the change since the last
    applied value (gs_backend._reconcile_surface), so early seeds follow the refined scale; applied once."""
    out = []
    for source in sources:
        first, now = seeded_with.get(int(source)), measured.get(int(source))
        out.append(now / first if first and now and first > 0 and now > 0 else 1.)
    return out


def moge_agreement_mask(depth, ba_depth, tolerance):
    """Mapping.surface_moge_agreement (M1-moge: unmasked MoGe tails tripled the floaters): True where the aligned MoGe
    depth disagrees with a positive BA depth of the same pixel by more than tolerance x the BA depth (a MoGe outlier
    the BA geometry contradicts); pixels without BA depth keep MoGe alone."""
    ba = ba_depth.float()
    return (ba > 0) & (depth > 0) & ((depth - ba).abs() > tolerance * ba)


def moge_surface_depth(mono_disps, dscales):
    """Camera-z depth [K, H, W] of K keyframes from their full-resolution MoGe inverse depth [K, H, W] and JDSA scale
    grids [K, hs, ws]: the grid is interpolated bilinearly over the image with its corners on the corner pixels, as
    geom.ba.get_prior_depth_aligned does on the 1/8 grid (linspace(0, hs - 1, H)), so the aligned inverse depth is the
    one JDSA fits to the BA disparity. Pixels without MoGe depth (0) or with a non-positive product are 0 (unknown)."""
    mono = mono_disps.float()
    scale = torch.nn.functional.interpolate(dscales.float().to(mono.device)[:, None], size=tuple(mono.shape[-2:]),
                                            mode='bilinear', align_corners=True)[:, 0]
    aligned = mono * scale
    depth = torch.zeros_like(aligned)
    valid = torch.isfinite(aligned) & (aligned > 0)
    depth[valid] = 1. / aligned[valid]
    return depth


# Mapping.publish_surface_depth (the planner's free-space rays from the MoGe depth with
# uncertainty suppression, one clean pipeline): the MoGe surface depth of each keyframe, exactly as
# _moge_surface_depths hands it to the map at the keyframe's newest mapping dispatch (its committed MoGe scale,
# 0 where unscaled, disagreeing with the BA depth or without MoGe depth), is also published to the host as two
# joint-state components on the native 1/8 grid: surface_depth (float32 camera-z metres, 0 = unknown) and
# surface_valid (bool). The 1/8-grid cell (i, j) takes the centre sample, full-resolution pixel (8 i + 3, 8 j + 3):
# the pixel from which the native itself builds its 1/8 prior grid (disps_prior = prior[3::8, 3::8]), so the cell
# carries the MoGe depth of the very pixel whose BA disparity is published as depth[i, j], and the full-resolution
# agreement mask applies pixel for pixel. A block minimum would be more conservative for free space but mixes the
# directions of 64 pixels into one ray and puts a hit where no pixel of that ray saw one; it is not used.
SURFACE_GRID_OFFSET = 3


def surface_depth_publication(depth, sources, support_maps=None, max_rel_sigma=None):
    """{source: (surface_depth float32 [h, w], surface_valid bool [h, w])} for the K rows of depth [K, H, W]
    (a MoGe surface depth as _moge_surface_depths leaves it) and their K source indices: the centre sample
    [SURFACE_GRID_OFFSET::8, SURFACE_GRID_OFFSET::8] of each row, valid where finite and positive. With
    support_maps (Mapping.seed_support_policy disparity_information_v1: {source: rel sigma [h, w]}) the cells whose
    BA relative disparity std exceeds max_rel_sigma (NaN and inf included) are suppressed as well, exactly as
    gs_backend.seed_support_mask suppresses the seeds; a source without a map stays unmasked, as there."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 3 or len(sources) != depth.shape[0]:
        raise ValueError('surface depth publication needs one source per depth row')
    out = {}
    for row, source in zip(depth, sources):
        sample = np.ascontiguousarray(row[SURFACE_GRID_OFFSET::8, SURFACE_GRID_OFFSET::8])
        valid = np.isfinite(sample) & (sample > 0)
        rel = None if support_maps is None else support_maps.get(int(source))
        if rel is not None:
            rel = np.asarray(rel, dtype=np.float32)
            if rel.shape != sample.shape:
                raise ValueError('seed support map does not match the native 1/8 grid')
            valid &= rel <= np.float32(max_rel_sigma)
        published = np.where(valid, sample, np.float32(0.)).astype(np.float32)
        out[int(source)] = (published, valid)
    return out
import numpy as np

_get_preint_factors = get_preint_factors_cpp if _HAS_IMU_CPP else get_preint_factors


class DepthVideo:
    def __init__(self, config, args, image_size, buffer):
        self.IMU_initialized = False
        self.solver_stats = {'visual_ba_steps': 0, 'inertial_ba_steps': 0}
        self.args = args
        # current keyframe count
        self.counter = Value('i', 0)
        self.ht = ht = image_size[0]
        self.wd = wd = image_size[1]
        self.is_initialized = False
        self.config = config
        self.buffer_limit = buffer
        self.storage_chunk = int(config.get('Memory', {}).get('keyframe_chunk', 256))
        if self.storage_chunk < 1:
            raise ValueError('Memory.keyframe_chunk must be positive')
        # Child visualizers retain tensor aliases. Keep their original fixed
        # allocation; the headless synchronous path can grow large payloads.
        shared_reader = any(getattr(args, name, False) for name in
                            ('droidvis', 'rerunvis', 'rerun_record'))
        shared_reader |= config['Tracking'].get('pgba', {}).get('active', False)
        self.storage_capacity = capacity = (buffer if shared_reader else
                                            min(buffer, self.storage_chunk))
        self.disable_mono = config['Tracking']['disable_mono']
        self.dynamics = None
        if config.get('Dynamics', {}).get('enabled', False):
            from dynamics import DynamicUncertainty
            self.dynamics = DynamicUncertainty(config['Dynamics'], buffer, image_size)
        self.imu_late_init_from = config['Tracking']['frontend']['imu_late_init_from']
        self.IMU_poseinit_after = args.IMU_poseinit_after
        ### state attributes ###
        self.tstamp = torch.zeros(buffer, device="cuda", dtype=torch.float).share_memory_()
        self.images = torch.zeros(capacity, 3, ht, wd, device="cpu", dtype=torch.uint8)
        self.dirty = torch.zeros(buffer, device="cuda", dtype=torch.bool).share_memory_()
        self.poses = torch.zeros(buffer, 7, device="cuda", dtype=torch.float).share_memory_()
        self.poses_sim3 = torch.zeros(buffer, 8, device="cuda", dtype=torch.float).share_memory_()
        self.disps = torch.ones(buffer, ht//8, wd//8, device="cuda", dtype=torch.float).share_memory_()
        self.disps_up = torch.zeros(capacity, ht, wd, device="cpu", dtype=torch.float).share_memory_() #temporary to cuda
        self.disps_prior = torch.zeros(buffer, ht//8, wd//8, device="cuda", dtype=torch.float).share_memory_()
        self.intrinsics = torch.zeros(buffer, 4, device="cuda", dtype=torch.float).share_memory_()
        self.normals = torch.zeros(capacity, 3, ht, wd, device="cpu", dtype=torch.float)
        self.surface_depth_source = config.get('Mapping', {}).get('surface_depth_source', 'ba_v1')
        if self.surface_depth_source not in SURFACE_DEPTH_SOURCES:
            raise ValueError('Mapping.surface_depth_source must be one of ' + ', '.join(SURFACE_DEPTH_SOURCES))
        if self.surface_depth_source != 'ba_v1' and self.disable_mono:
            raise ValueError('Mapping.surface_depth_source ' + self.surface_depth_source + ' requires the monocular prior')
        self.surface_moge_window = int(config.get('Mapping', {}).get('surface_moge_window', MOGE_SCALE_WINDOW))
        if self.surface_moge_window < 1:
            raise ValueError('Mapping.surface_moge_window must be positive')
        agreement = config.get('Mapping', {}).get('surface_moge_agreement')
        self.surface_moge_agreement = None if agreement is None else float(agreement)
        if self.surface_moge_agreement is not None and not 0. < self.surface_moge_agreement < 10.:
            raise ValueError('Mapping.surface_moge_agreement must be a positive relative tolerance')
        support = config.get('Mapping', {}).get('surface_moge_support')
        self.surface_moge_support = None if support is None else float(support)
        if self.surface_moge_support is not None and not self.surface_moge_support > 0.:
            raise ValueError('Mapping.surface_moge_support must be a positive relative disparity std')
        self.surface_moge_scale_cache = {}
        self.surface_moge_seed_scale = {}  # the scale each source was first given (measured or borrowed)
        self.surface_moge_rescale = config.get('Mapping', {}).get('surface_moge_rescale', False)
        if type(self.surface_moge_rescale) is not bool:
            raise ValueError('Mapping.surface_moge_rescale must be Boolean')
        if self.surface_moge_rescale and self.surface_moge_support is None:
            raise ValueError('Mapping.surface_moge_rescale requires Mapping.surface_moge_support')
        # Mapping.seed_newest_keyframe: the frontend hands the newest keyframe to the map at
        # once instead of after the next keyframe (one keyframe interval, 0.6 s p50, of the RGB -> map latency). Only
        # with a MoGe surface: its depth does not wait for the BA refinement; the scale and the pose do, and the
        # backend re-aligns seeds to refined poses and prunes the Gaussians of sources the frontend culls later.
        self.seed_newest_keyframe = config.get('Mapping', {}).get('seed_newest_keyframe', False)
        if type(self.seed_newest_keyframe) is not bool:
            raise ValueError('Mapping.seed_newest_keyframe must be Boolean')
        if self.seed_newest_keyframe and self.surface_depth_source == 'ba_v1':
            raise ValueError('Mapping.seed_newest_keyframe requires a MoGe surface depth source')
        self.surface_moge_stats = dict(rows=0, valid=0, disagreeing=0, measured=0, borrowed=0, unscaled=0)
        # Mapping.publish_surface_depth (surface_depth_publication above; default false: nothing is recorded or
        # published). surface_published: source index -> (surface_depth, surface_valid) of the newest mapping
        # dispatch that scaled the keyframe; native_worker publishes it as joint-state components.
        self.publish_surface_depth = config.get('Mapping', {}).get('publish_surface_depth', False)
        if type(self.publish_surface_depth) is not bool:
            raise ValueError('Mapping.publish_surface_depth must be Boolean')
        if self.publish_surface_depth and self.surface_depth_source == 'ba_v1':
            raise ValueError('Mapping.publish_surface_depth requires a MoGe surface depth source')
        self.surface_published = {}
        # Full-resolution MoGe inverse depth per keyframe (fp16, CPU), kept only for the MoGe surface sources.
        self.mono_disps_full = (torch.zeros(capacity, ht, wd, device="cpu", dtype=torch.half)
                                if self.surface_depth_source != 'ba_v1' else None)
        
        ### feature attributes ###
        self.fmaps = torch.zeros(capacity, 1, 128, ht//8, wd//8, dtype=torch.half, device="cuda").share_memory_()
        self.nets = torch.zeros(capacity, 128, ht//8, wd//8, dtype=torch.half, device="cuda").share_memory_()
        self.inps = torch.zeros(capacity, 128, ht//8, wd//8, dtype=torch.half, device="cuda").share_memory_()

        # initialize poses to identity transformation
        self.poses[:] = torch.as_tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float, device="cuda")
        self.poses_sim3[:] = torch.as_tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.float, device="cuda")

        # depth prior scale
        self.dscales = torch.ones(buffer, 2, 2, device='cuda', dtype=torch.float).share_memory_()
        
        ### IMU states ###
        self.imus = args.imus
        self.Rwg = None
        self.init_g = args.init_g
        self.preints = {}
        self.kf_stamps = {}
        self.kf_source_indices = {}
        self.dynamics_geometry_generation = 0
        self.dynamics_geometry_revision = 0
        self.velos_w = torch.zeros(buffer, 3, device='cuda', dtype=torch.float)
        self.biass_w = torch.tensor(np.concatenate([args.init_bg, args.init_ba]), dtype=torch.float, device='cuda').repeat(buffer, 1)
        self.Tcb = args.Tcb
        self.use_imu_cpp = _HAS_IMU_CPP

        # Ablation: No per-keyframe bias estimation, fix bias to mean value after IMU initialization
        self.fix_bias_after_init = False
        self.fixed_mean_bias = None  # Will be set after IMU init

        # Ablation: No covariance-based weights, use uniform IMU weights (identity information matrices instead of covariance-based)
        self.use_uniform_imu_weights = False


    def get_lock(self):
        return self.counter.get_lock()

    def ensure_capacity(self, required):
        """Grow only image/feature payloads; low-resolution solver state stays put."""
        with self.get_lock():
            if required > self.buffer_limit:
                raise RuntimeError('Keyframe buffer is full; increase --buffer')
            if required <= self.storage_capacity:
                return
            capacity = min(self.buffer_limit,
                           ((required + self.storage_chunk - 1) // self.storage_chunk) * self.storage_chunk)
            # Grow one field at a time to avoid keeping two complete inventories.
            for name in ('images', 'disps_up', 'normals', 'fmaps', 'nets', 'inps') + (
                    ('mono_disps_full',) if getattr(self, 'mono_disps_full', None) is not None else ()):
                old = getattr(self, name)
                new = old.new_zeros((capacity, *old.shape[1:]))
                if old.device.type == 'cpu' and old.is_shared():
                    new.share_memory_()
                new[:len(old)].copy_(old)
                setattr(self, name, new)
                del old, new
            self.storage_capacity = capacity


    def rescale(self, s, t1):
        self.dynamics_geometry_generation += 1
        print('[INFO] Rescaling to Metric Scale:', s)
        self.poses[:t1,:3] *= s
        self.velos_w[:t1] *= s
        self.disps[:t1] /= s
        self.disps_up[:t1] /= s
        self.dscales[:t1] /= s
        # pose graph
        # Only begin adding the relative pose to PGO (add_rel_poses) after IMU init, since joint visual inertial BA will change all poses (not only scale)
        if hasattr(self, 'pgobuf') and self.pgobuf is not None:
            poses = SE3(self.poses[:t1][None])
            rel_poses = poses[:, self.pgobuf.rel_jj[: self.pgobuf.rel_N.value]] * poses[:, self.pgobuf.rel_ii[: self.pgobuf.rel_N.value]].inv()
            prev_norm = torch.linalg.norm(self.pgobuf.rel_poses[: self.pgobuf.rel_N.value][:, :3], dim=1)
            cur_norm = torch.linalg.norm(rel_poses.data[0][:, :3].cpu(), dim=1)
            rel_scale = cur_norm / prev_norm
            self.pgobuf.rel_poses[: self.pgobuf.rel_N.value] = rel_poses.data[0].cpu()
            self.pgobuf.rel_covs[:self.pgobuf.rel_N.value, :3] *= (rel_scale*rel_scale).unsqueeze(1)
            
        # gaussian, but anyway we build from beginning now
        if hasattr(self, 'gs') and self.gs is not None:
            self.gs.rescale(s)
            

    def rm_and_reintegrate(self, index):
        self.kf_stamps[index] = self.kf_stamps[index+1]
        self.kf_source_indices[index] = self.kf_source_indices[index+1]
        self.kf_source_indices.pop(index+1)
        self.velos_w[index] = self.velos_w[index+1]
        self.biass_w[index] = self.biass_w[index+1]
        if self.imus is not None:
            del self.preints[(index, index+1)]
            self.__preintegrate(index)
        
    def reintegrate_all(self):
        self.preints = {}
        for i in range(1, self.counter.value):
            self.__preintegrate(i)
            
    def __preintegrate(self, index):
        if index < 1:
            return
        prev_stamp = self.kf_stamps[index-1]
        curr_stamp = self.kf_stamps[index]
        
        ts = self.imus[:, 0]   # sorted, strictly increasing

        i0 = max(0, np.searchsorted(ts, prev_stamp, side="right") - 1)
        i1 = min(len(ts) - 1, np.searchsorted(ts, curr_stamp, side="left"))

        measurements = self.imus[i0 : i1 + 1]

        if not self.use_imu_cpp:
            from imu import IMUIntegrator
            inter = IMUIntegrator(prev_stamp, curr_stamp, self.biass_w[index-1, :3].cpu().numpy(), self.biass_w[index-1, 3:].cpu().numpy(), self.init_g, self.args, self.config)
            # Ablation: set uniform weights flag before integration
            if self.use_uniform_imu_weights:
                inter.set_uniform_weights(True)
        else:
            from imu_integrator_cpp import IMUIntegrator

            FREQ = self.config['IMU']['frequency']
            gyro_noise_density = self.config['IMU']['gyroscope_noise_density']
            acc_noise_density = self.config['IMU']['accelerometer_noise_density']
            gyro_random_walk = self.config['IMU']['gyroscope_random_walk']
            acc_random_walk = self.config['IMU']['accelerometer_random_walk']
            inter = IMUIntegrator(prev_stamp, curr_stamp, self.biass_w[index-1, :3].cpu().numpy(), self.biass_w[index-1, 3:].cpu().numpy(), self.init_g, FREQ, gyro_noise_density, acc_noise_density, gyro_random_walk, acc_random_walk)
            # Ablation: set uniform weights flag before integration
            if self.use_uniform_imu_weights:
                inter.set_uniform_weights(True)
        inter.integrate(measurements)

        self.preints[(index-1,index)] = inter
    
    def init_next_pose(self, index, use_uncer=False):
        import torch
        from scipy.spatial.transform import Rotation as R

        def pose_to_SE3(pose):
            """Convert 7D [t, q] to 4x4 SE3 matrix."""
            t = pose[:3].cpu().numpy()
            q = pose[3:].cpu().numpy()
            R_mat = R.from_quat(q).as_matrix()
            T = torch.eye(4)
            T[:3, :3] = torch.tensor(R_mat)
            T[:3, 3] = torch.tensor(t)
            return T

        def SE3_to_pose(T):
            """Convert 4x4 SE3 to 7D pose [t, q]."""
            R_mat = T[:3, :3].cpu().numpy()
            t = T[:3, 3].cpu().numpy()
            q = R.from_matrix(R_mat).as_quat()
            return torch.cat([torch.tensor(t, dtype=T.dtype), torch.tensor(q, dtype=T.dtype)])

        # Previous camera pose and velocity
        pose_prev = self.poses[index - 1]
        vel_prev = self.velos_w[index - 1]
        T_cam_prev = pose_to_SE3(pose_prev).cuda()

        # IMU preintegration delta
        preint = self.preints[(index - 1, index)]
        dP = torch.tensor(preint.get_updated_dP(), dtype=pose_prev.dtype, device=pose_prev.device)
        dV = torch.tensor(preint.get_updated_dV(), dtype=pose_prev.dtype, device=pose_prev.device)
        if self.use_imu_cpp:
            dR_log = torch.tensor(preint.get_updated_dR_log(), dtype=pose_prev.dtype, device=pose_prev.device)
        else:
            dR_log = torch.tensor(preint.get_updated_dR().log(), dtype=pose_prev.dtype, device=pose_prev.device)
        
        if use_uncer:
            # usually only position have large uncertainty
            cov = preint.cov[:9, :9]
            # cov_rot = cov[:3, :3]
            # cov_vel = cov[3:6, 3:6]
            cov_pos = cov[6:9, 6:9]
            # Compute trace
            # trace_rot = np.trace(cov_rot)
            # trace_vel = np.trace(cov_vel)
            trace_pos = np.trace(cov_pos)
            weight_rot = 1.0
            weight_vel = 1.0
            # weight_pos = 1.0
            weight_pos = 1.0 if trace_pos < 1e-4 else 0.0 
            
            # Downweight each component separately
            dP *= weight_pos
            dV *= weight_vel
            dR_log *= weight_rot
        
        dT = preint.dT
        g = torch.tensor(self.Rwg @ preint.g, dtype=pose_prev.dtype, device=pose_prev.device)
        # Rotation increment
        dR_mat = R.from_rotvec(dR_log.cpu().numpy()).as_matrix()
        dR_mat = torch.tensor(dR_mat, dtype=pose_prev.dtype, device=pose_prev.device)

        # Tcb: body (IMU) to camera , invert it to get Tbc
        T_cb = self.Tcb.matrix().squeeze(0).squeeze(0)           # (4, 4)
        T_bc = torch.linalg.inv(T_cb)

        # Compute pose of IMU at next frame
        T_imu_prev = torch.linalg.inv(T_cam_prev) @ T_cb   # world to imu
        R_imu_prev = T_imu_prev[:3, :3]
        p_imu_prev = T_imu_prev[:3, 3]

        # New imu rotation
        R_imu_next = R_imu_prev @ dR_mat

        # # New imu velocity
        vel_imu_prev = vel_prev
        vel_imu_next = vel_imu_prev + g * dT + R_imu_prev @ dV
        
        # New imu position
        if trace_pos < 1e-4:
            p_imu_next = p_imu_prev + vel_imu_prev * dT + 0.5 * g * dT * dT + R_imu_prev @ dP
        else:
            # print('trace_pos > 1e-4, No IMU keyframe Init')
            p_imu_next = p_imu_prev

        # Assemble T_imu_next
        T_imu_next = torch.eye(4, dtype=pose_prev.dtype, device=pose_prev.device)
        T_imu_next[:3, :3] = R_imu_next
        T_imu_next[:3, 3] = p_imu_next

        # Now transform back to camera
        T_cam_next = T_imu_next @ T_bc
        T_cam_next = torch.linalg.inv(T_cam_next)  # we store T_cw

        # Convert back to pose format
        pose_next = SE3_to_pose(T_cam_next).cuda()
        self.poses[index] = pose_next
        self.velos_w[index] = vel_imu_next

    @torch.amp.autocast("cuda", enabled=False)
    def __item_setter(self, index, item):
        if isinstance(index, slice):
            required = index.stop
        elif isinstance(index, torch.Tensor):
            required = int(index.max().item()) + 1
        else:
            required = index + 1
        self.ensure_capacity(required)
        if isinstance(index, int) and index >= self.counter.value:
            self.counter.value = index + 1
        
        elif isinstance(index, torch.Tensor) and index.max().item() > self.counter.value:
            self.counter.value = index.max().item() + 1

        self.tstamp[index] = item[0]
        
        # imu related update
        _new_kf = len(item) > 10 and item[10] is not None
        if _new_kf:
            self.kf_stamps[index] = item[10]
            self.kf_source_indices[index] = int(item[0])
            online_entry = None
            if getattr(self.args, 'online_surface_only', False) and not self.disable_mono:
                import native_post_metric as post_metric
                state = post_metric._state(self)
                if state is not None and state['entry'].active:
                    online_entry = state['entry']
                # One latest prediction only; absence never reuses an older source.
                self._activebench_last_imu_prediction = None
            if self.imus is not None:
                self.__preintegrate(index)
                if self.IMU_initialized and (index >= self.IMU_poseinit_after or online_entry is not None):
                    if online_entry is not None:
                        require = post_metric._require
                        require(index > 0 and self.kf_source_indices[index] == online_entry.input_source_index
                            and float(self.kf_stamps[index]) == online_entry.input_time_s
                            and self.kf_source_indices[index-1] < online_entry.input_source_index
                            and float(self.kf_stamps[index-1]) < online_entry.input_time_s,
                            'IMU prediction source differs from entry')
                        preint = self.preints.get((index-1, index))
                        require(preint is not None and np.isfinite(preint.dT) and preint.dT > 0
                            and np.asarray(preint.g).shape == (3,) and np.isfinite(preint.g).all()
                            and np.asarray(preint.cov).ndim == 2 and np.asarray(preint.cov).shape[0] >= 9 and np.asarray(preint.cov).shape[1] >= 9
                            and np.isfinite(preint.cov).all() and np.all(np.diag(preint.cov) >= 0),
                            'invalid current preintegration for IMU prediction')
                        require(self.Rwg is not None and np.asarray(self.Rwg).shape == (3, 3)
                            and np.isfinite(self.Rwg).all()
                            and bool(torch.isfinite(self.poses[index-1]).all())
                            and bool((self.poses[index-1, 3:].norm() - 1).abs() <= 1e-3)
                            and bool(torch.isfinite(self.velos_w[index-1]).all())
                            and bool(torch.isfinite(self.biass_w[index-1]).all())
                            and bool(torch.isfinite(self.Tcb.matrix()).all()),
                            'invalid initialized state for IMU prediction')
                        previous_pose = self.poses[index-1].clone()
                    self.init_next_pose(index, use_uncer=True)
                    if online_entry is not None:
                        require(bool(torch.isfinite(self.poses[index]).all())
                            and bool((self.poses[index, 3:].norm() - 1).abs() <= 1e-3)
                            and bool(torch.isfinite(self.velos_w[index]).all()), 'invalid actual IMU prediction')
                        self._activebench_last_imu_prediction = dict(entry=online_entry,
                            source_index=self.kf_source_indices[index], time_s=float(self.kf_stamps[index]), slot=index,
                            previous_source_index=self.kf_source_indices[index-1],
                            previous_time_s=float(self.kf_stamps[index-1]), previous_slot=index-1,
                            pose=self.poses[index].clone(), previous_pose=previous_pose,
                            pose_overridden=item[2] is not None)

        self.images[index] = item[1]

        if item[2] is not None:
            self.poses[index] = item[2]

        if item[3] is not None:
            self.disps[index] = item[3]

        if item[4] is not None:
            prior = inverse_depth_prior(item[4])
            self.disps_prior[index] = prior[3::8, 3::8]
            if getattr(self, 'mono_disps_full', None) is not None:
                self.mono_disps_full[index] = prior.to(device="cpu", dtype=torch.half)

        if item[5] is not None:
            self.normals[index] = item[5]

        if item[6] is not None:
            self.intrinsics[index] = item[6]
        else:
            self.intrinsics[index] = self.intrinsics[0].clone()

        if len(item) > 7:
            self.fmaps[index] = item[7]

        if len(item) > 8:
            self.nets[index] = item[8]

        if len(item) > 9:
            self.inps[index] = item[9]
        

    def __setitem__(self, index, item):
        with self.get_lock():
            self.__item_setter(index, item)

    def __getitem__(self, index):
        """ index the depth video """

        with self.get_lock():
            # support negative indexing
            if isinstance(index, int) and index < 0:
                index = self.counter.value + index

            item = (
                self.poses[index],
                self.disps[index],
                self.intrinsics[index],
                self.fmaps[index],
                self.nets[index],
                self.inps[index])

        return item

    def append(self, *item):
        with self.get_lock():
            self.__item_setter(self.counter.value, item)

    @staticmethod
    def format_indicies(ii, jj):
        """ to device, long, {-1} """

        if not isinstance(ii, torch.Tensor):
            ii = torch.as_tensor(ii)

        if not isinstance(jj, torch.Tensor):
            jj = torch.as_tensor(jj)

        ii = ii.to(device="cuda", dtype=torch.long).reshape(-1)
        jj = jj.to(device="cuda", dtype=torch.long).reshape(-1)

        return ii, jj
    
    def upsample(self, ix, mask):
        """ upsample disparity """
        # torch.cuda.synchronize()
        disps_up = cvx_upsample(self.disps[ix].unsqueeze(-1), mask)
        # torch.cuda.synchronize()
        self.disps_up[ix] = disps_up.squeeze().cpu()

    def normalize(self, enforce_scale=None):
        """ normalize depth and poses """

        with self.get_lock():
            self.dynamics_geometry_generation += 1
            if enforce_scale is not None:
                s = enforce_scale
            else:    
                # this is assuming the mean depth should be 1 meter
                s = self.disps[:self.counter.value].mean().item() * self.config['Dataset']['scale_multiplier']
            
            # print(f"Normalize pose and depth by {s:.3f}")
            self.poses[:self.counter.value,:3] *= s
            self.disps[:self.counter.value] /= s
            self.disps_up[:self.counter.value] /= s
            self.dscales[:self.counter.value] /= s
            self.dirty[:self.counter.value] = True

    def reproject(self, ii, jj, sim3=False):
        """ project points from ii -> jj """
        ii, jj = DepthVideo.format_indicies(ii, jj)
        Gs = Sim3(self.poses_sim3[None]) if sim3 else SE3(self.poses[None])

        coords, valid_mask = \
            pops.projective_transform(Gs, self.disps[None], self.intrinsics[None], ii, jj)

        return coords, valid_mask

    def distance(self, ii=None, jj=None, beta=0.3, bidirectional=True):
        """ frame distance metric """

        return_matrix = False
        if ii is None:
            return_matrix = True
            N = self.counter.value
            ii, jj = torch.meshgrid(torch.arange(N), torch.arange(N), indexing='ij')
        
        ii, jj = DepthVideo.format_indicies(ii, jj)

        if bidirectional:

            poses = self.poses[:self.counter.value].clone()

            d1 = raum_backends.frame_distance(
                poses, self.disps, self.intrinsics[0], ii, jj, beta)

            d2 = raum_backends.frame_distance(
                poses, self.disps, self.intrinsics[0], jj, ii, beta)

            d = .5 * (d1 + d2)

        else:
            d = raum_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], ii, jj, beta)

        if return_matrix:
            return d.reshape(N, N)

        return d
        
    def distance_covis(self, ii=None):
        """ frame distance metric based on covisibility """
        ii = torch.as_tensor(ii)
        ii = ii.to(device="cuda", dtype=torch.long).reshape(-1)
        poses = self.poses[:self.counter.value].clone()
        d = raum_backends.covis_distance(poses, self.disps, self.intrinsics[0], ii)
        d = d * (1. / self.disps[ii].median())
        return d

    DYNAMICS_UPDATE_POLICIES = ('every_iteration', 'last_iteration')

    def dynamics_fit_iterations(self, itrs):
        """Iterations (0-based) of one BA call after which the dynamic-uncertainty fit runs: every iteration
        (the inherited behaviour) or only the last (Dynamics.update_policy last_iteration, throughput_v1
        2026-11-05: the fit was the largest estimator cost after the frontend, run 2x per BA call)."""
        policy = self.dynamics.config.get('update_policy', 'every_iteration') if self.dynamics is not None else 'every_iteration'
        if policy not in self.DYNAMICS_UPDATE_POLICIES:
            raise ValueError('Dynamics.update_policy must be one of %s' % (self.DYNAMICS_UPDATE_POLICIES,))
        return tuple(range(itrs)) if policy == 'every_iteration' else ((itrs - 1,) if itrs > 0 else ())

    def update_dynamics(self, poses, disps, intrinsics, ii, jj, *, phase):
        """Identify the actual operands supplied at each uncertainty call."""
        self.dynamics_geometry_revision += 1
        context = dict(phase=phase, geometry_generation=self.dynamics_geometry_generation,
            geometry_revision=self.dynamics_geometry_revision,
            geometry_revision_scope='uncertainty operand occurrence; not a published map revision',
            slot_sources=self.kf_source_indices, slot_times=self.kf_stamps)
        return self.dynamics.update(poses, disps, intrinsics, ii, jj, diagnostic_context=context)

    def cuda_ba(self, target, weight, eta, ii, jj, t0=1, t1=None, itrs=2, lm=1e-4, ep=0.1, motion_only=False, use_mono=False, update_dynamics=True):
        with self.get_lock():

            # [t0, t1] window of bundle adjustment optimization
            if t1 is None:
                t1 = max(ii.max().item(), jj.max().item()) + 1

            ht, wd = self.disps.shape[1:]
            target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
            weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

            raw_weight = weight
            if self.dynamics is None:
                dx, dz, dzcov = raum_backends.ba(self.poses, self.disps, self.intrinsics[0], target, weight, eta, ii, jj, t0, t1, itrs, lm, ep, motion_only, False)
            else:
                fit_at = self.dynamics_fit_iterations(itrs)
                for it in range(itrs):
                    weight = self.dynamics.weight_edges(raw_weight, ii)
                    dx, dz, dzcov = raum_backends.ba(self.poses, self.disps, self.intrinsics[0], target, weight, eta, ii, jj, t0, t1, 1, lm, ep, motion_only, False)
                    if update_dynamics and not motion_only and it in fit_at:
                        self.update_dynamics(self.poses, self.disps, self.intrinsics[0], ii, jj, phase='visual_ba_after_solve')

            if (not self.disable_mono) and use_mono:
                poses = lietorch.SE3(self.poses[:t1][None])
                disps = self.disps[:t1][None]
                dscales = self.dscales[:t1]
                disps, dscales, _ = JDSA(target, weight, eta, poses, disps, self.intrinsics[None], self.disps_prior, dscales, ii, jj, self.mono_depth_alpha,
                                       compute_covariance=False)
                self.disps[:t1] = disps[0]
                self.dscales[:t1] = dscales

            self.disps.clamp_(min=0.001)
            self.solver_stats['visual_ba_steps'] += itrs
            
    def inertial_ba(self, target, weight, eta, ii, jj, t0=1, t1=None, itrs=2, lm=1e-4, ep=0.1, use_mono=False, update_dynamics=True):
        """ inertial dense bundle adjustment (DBA) """
        verbose = False
        preint_scale = 1e-5
        import native_post_metric as post_metric
        preint_scale = post_metric.imu_factor_scale(self, preint_scale)
        with self.get_lock():
            # [t0, t1] window of bundle adjustment optimization
            if t1 is None:
                t1 = max(ii.max().item(), jj.max().item()) + 1
            
            eta_native = eta
            if getattr(self.args, 'online_surface_only', False):
                import native_post_metric as post_metric
                state = post_metric._state(self)
                if state is not None and state['entry'].active and state['frontend_path'] == 'regular_update' and not self.disable_mono:
                    entry, n = state['entry'], self.counter.value
                    require = post_metric._require
                    require(0 <= t0 < t1 <= n and self.kf_source_indices[n-1] == entry.input_source_index
                        and float(self.kf_stamps[n-1]) == entry.input_time_s, 'depth step current source differs from entry')
                    require(ii.ndim == 1 and ii.dtype == torch.long, 'depth step invalid native source indices')
                    kx = torch.unique(torch.cat((torch.arange(t0, t1, device=ii.device, dtype=ii.dtype), ii)))
                    slots = kx.detach().cpu().tolist()
                    require(all(0 <= k < n for k in slots), 'depth step native union outside active inventory')
                    sources = [dict(slot=k, source_index=self.kf_source_indices[k], time_s=float(self.kf_stamps[k])) for k in slots]
                    require(self.tstamp[kx].detach().cpu().tolist() == [s['source_index'] for s in sources]
                        and all(np.isfinite(s['time_s']) and s['time_s'] <= entry.input_time_s for s in sources),
                        'depth step native slot/source mapping differs')
                    prior = self.disps_prior[kx]
                    alpha = float(self.mono_depth_alpha)
                    require(tuple(eta.shape) == tuple(prior.shape) and eta.device == prior.device
                        and np.isfinite(alpha) and alpha > 0, 'depth step invalid eta shape/device or alpha')
                    require(bool(torch.isfinite(prior).all() & (prior >= 0).all()
                        & torch.isfinite(eta).all() & (eta >= 0).all()), 'depth step nonfinite or negative prior/eta')
                    positive = prior > 0
                    eta_native = eta + alpha * positive.to(dtype=eta.dtype)
                    rows = state.setdefault('depth_step_regularization', [])
                    require(len(rows) < 6, 'unbounded depth step calls within whole track')
                    rows.append(dict(call_index=len(rows), input_source_index=entry.input_source_index,
                        input_time_s=entry.input_time_s, inertial_ba_steps_before=self.solver_stats['inertial_ba_steps'],
                        itrs=itrs, use_mono=bool(use_mono), alpha=alpha, eta_shape=list(eta.shape), native_union_slots=slots,
                        slot_sources=sources,
                        positive_prior_pixel_count=int(positive.sum().item()), prior_pixel_count=positive.numel()))

            ht, wd = self.disps.shape[1:]
            target = target.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()
            weight = weight.view(-1, ht, wd, 2).permute(0,3,1,2).contiguous()

            iii = torch.arange(t0-1, t1-1, device='cuda') 
            jjj = iii + 1

            if verbose:
                print("="*100)
                print("Cuda inertial BA from frame '{}' to '{}' size {}".format(t0, t1, ii.shape[0]))
            
            # in imu/body frame
            poses_bw = self.Tcb.inv() * SE3(self.poses[:t1][None])
            velos_w = self.velos_w[:t1].unsqueeze(0)
            biass_w = self.biass_w[:t1].unsqueeze(0)
            # iii, jjj: torch tensors on GPU/CPU
            iii_cpu = iii.detach().cpu().numpy().astype(np.int64)
            jjj_cpu = jjj.detach().cpu().numpy().astype(np.int64)
            integrators = [self.preints[(i,j)] for i, j in zip(iii_cpu, jjj_cpu)]
            info2s = torch.tensor([inter.info2 for inter in integrators], dtype=torch.float, device='cuda').contiguous()
            raw_weight = weight
            fit_at = self.dynamics_fit_iterations(itrs) if self.dynamics else ()
            for it in range(itrs):
                weight = self.dynamics.weight_edges(raw_weight, ii) if self.dynamics else raw_weight
                # i->j,   j in camera frame, i in body frame
                Gibj = self.Tcb * poses_bw[:,jj] * poses_bw[:,ii].inv()
                Gij = Gibj * self.Tcb.inv()
                
                Hintii, Hintij, Hintji, Hintjj, vinti, vintj, chi2 = _get_preint_factors(poses_bw, velos_w, biass_w, integrators, self.Rwg, iii_cpu, jjj_cpu, preint_scale=preint_scale)
                post_metric.record_imu_factor_call(self, 'preintegration', preint_scale)
                # if verbose:
                #     print("- - Chi2 error preint: {:.5f}".format(torch.sum(chi2).item()))
                Hbii, Hbij, Hbji, Hbjj, vbi, vbj = get_bias_factors_cuda(biass_w, integrators, iii, jjj, preint_scale=preint_scale, info2s=info2s)
                post_metric.record_imu_factor_call(self, 'bias_random_walk', preint_scale)
                Hbpii, vbpi = get_bias_prior_factors_cuda(biass_w, iii, preint_scale=preint_scale)
                post_metric.record_imu_factor_call(self, 'bias_prior', preint_scale)
                Hint = torch.cat([Hintii, Hintij, Hintji, Hintjj, Hbii, Hbij, Hbji, Hbjj, Hbpii, Hbpii])    # 10xNx15x15
                vint = torch.cat([vinti, vintj, vbi, vbj, vbpi])                                            # 5xNx15

                dx = raum_backends.inertial_ba(poses_bw.data[0], self.disps, self.intrinsics[0], Gij.data[0], Gibj.data[0],
                                                self.Tcb.data[0,0], Hint, vint, target, weight, eta_native, ii, jj, t0, t1, 1, lm, ep, False)

                velos_w = velo_retr(velos_w, dx[None, :, 6:9], torch.arange(t1-t0) + t0)
                # Ablation: skip bias update if using fixed mean bias after init
                if not (self.fix_bias_after_init and self.IMU_initialized):
                    biass_w = bias_retr(biass_w, dx[None, :, 9:], torch.arange(t1-t0) + t0)
                if self.dynamics and update_dynamics and it in fit_at:
                    self.update_dynamics((self.Tcb * poses_bw).data[0].contiguous(), self.disps[:t1].contiguous(), self.intrinsics[0], ii, jj, phase='inertial_ba_after_solve')

            self.poses[:t1] = (self.Tcb * poses_bw).data[0]
            self.solver_stats['inertial_ba_steps'] += itrs
            self.velos_w[:t1] = velos_w[0]
            # Ablation: skip bias write-back if using fixed mean bias after init
            if not (self.fix_bias_after_init and self.IMU_initialized):
                self.biass_w[:t1] = biass_w[0]


            if (not self.disable_mono) and use_mono:
                poses = lietorch.SE3(self.poses[:t1][None])
                disps = self.disps[:t1][None]
                dscales = self.dscales[:t1]
                disps, dscales, _ = JDSA(target, weight, eta, poses, disps, self.intrinsics[None], self.disps_prior, dscales, ii, jj, self.mono_depth_alpha,
                                       compute_covariance=False)
                self.disps[:t1] = disps[0]
                self.dscales[:t1] = dscales
            
            self.disps.clamp_(min=0.001, max=10)


    def cuda_pgba(self, target, weight, eta, ii, jj, t0=1, t1=None, itrs=2, lm=1e-4, ep=0.1, verbose=False, se3=False):
        # print("Start PGBA optimization...")
        from geom.ba import pose_retr
        poses = Sim3(self.poses_sim3[:t1][None])
        if self.dynamics:
            weight = self.dynamics.weight_edges(weight, ii)
        
        # rel pose constraints (loop closure)
        rel_N = self.pgobuf.rel_N.value
        iip_lc = self.pgobuf.rel_ii[:rel_N].cuda()
        jjp_lc = self.pgobuf.rel_jj[:rel_N].cuda()
        rel_poses = self.pgobuf.rel_poses[:rel_N].cuda()[None]
        infos = 1 / self.pgobuf.rel_covs[:rel_N].cuda()
        infos = torch.cat((infos, infos.min(dim=1, keepdim=True)[0]), dim=1)
        infos = infos.unsqueeze(2).expand(*infos.size(), infos.shape[-1]) * torch.eye(infos.shape[-1], device='cuda')[None]
        infos[torch.isnan(infos) | torch.isinf(infos)] = 0.

        # The pose-graph Hessian is built in Python (unlike local BA which is fully CUDA),
        # so the iteration loop runs here rather than inside the CUDA kernel.
        for _ in range(itrs):
            Hsp, vsp, pchi2, pchi2_scaled, pr = global_relative_posesim3_constraints(iip_lc, jjp_lc, poses, rel_poses, infos, pw=1e-3)

            iip = iip_lc
            jjp = jjp_lc
            
            disps = self.disps[:t1][None]

            if verbose:
                coords, valid = pops.projective_transform(poses, disps, self.intrinsics[None], ii, jj)
                r = (target - coords).view(1, ii.shape[0], -1, 1)
                rw = .001 * (valid * weight).view(1, ii.shape[0], -1, 1)
                rchi2 = torch.sum((rw * r).transpose(2,3) @ r)
                print("- Chi2 error reproj: {:.5f} relpose: {:.5f} {:.5f}".format(rchi2.item(), pchi2.item(), pchi2_scaled.item()))

            B, P, ht, wd = disps.shape
            N = ii.shape[0]
            D = poses.manifold_dim

            ### 1: commpute jacobians and residuals ###
            coords, valid, (Ji, Jj, Jz) = pops.projective_transform(
                poses, disps, self.intrinsics[None], ii, jj, jacobian=True)

            r = (target - coords).view(B, N, -1, 1)
            w = .001 * (valid * weight).view(B, N, -1, 1)

            ### 2: construct linear system ###
            Ji = Ji.reshape(B, N, -1, D)
            Jj = Jj.reshape(B, N, -1, D)
            wJiT = (w * Ji).transpose(2,3)
            wJjT = (w * Jj).transpose(2,3)

            Jz = Jz.reshape(B, N, ht*wd, -1)

            Hii = torch.matmul(wJiT, Ji)
            Hij = torch.matmul(wJiT, Jj)
            Hji = torch.matmul(wJjT, Ji)
            Hjj = torch.matmul(wJjT, Jj)
            Hs = torch.cat((Hii, Hij, Hji, Hjj))

            vi = torch.matmul(wJiT, r).squeeze(-1)
            vj = torch.matmul(wJjT, r).squeeze(-1)
            vs = torch.cat((vi, vj))

            Ei = (wJiT.view(B,N,D,ht*wd,-1) * Jz[:,:,None]).sum(dim=-1)
            Ej = (wJjT.view(B,N,D,ht*wd,-1) * Jz[:,:,None]).sum(dim=-1)

            w = w.view(B, N, ht*wd, -1)
            r = r.view(B, N, ht*wd, -1)
            wk = torch.sum(w*r*Jz, dim=-1)
            Ck = torch.sum(w*Jz*Jz, dim=-1)

            # disable scale if se3
            if se3:
                Hsp[:, :, :, -1, :] = 0
                Hsp[:, :, :, :, -1] = 0
                vsp[:, :, :, -1] = 0
                Hs[:, :, -1, :] = 0
                Hs[:, :, :, -1] = 0
                vs[:, :, -1] = 0
                Ei[:, :, -1, :] = 0
                Ej[:, :, -1, :] = 0
            
            dx, dz = raum_backends.pgba(poses.data[0], self.disps, eta,
                                Hs, vs, Ei[0], Ej[0], Ck[0], wk[0],
                                Hsp, vsp, ii, jj, iip, jjp, t0, t1, lm, ep, True)
            # print(f"[PGBA]   \
            #     dx max={dx.abs().max().item():.4e}  \
            #     mean={dx.abs().mean().item():.4e}  \
            #     dx/x_mean={dx.abs().mean().item()/poses.data[0].abs().mean().item():.4e}")

            poses = pose_retr(poses, dx[None], torch.arange(t0, t1))
    
        self.poses_sim3[:t1] = poses.data
        self.disps.clamp_(min=0.001, max=10)
