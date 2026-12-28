"""Revision-correct estimated-input boundary for released R3CON maps.

This is a named adaptation, not the faithful RGB-D/pose baseline. Native mapping
and rendering are imported only on rebuild; the geometry and ledger interfaces
are usable without CUDA. A snapshot is a *complete* retained-keyframe inventory.
The configured volume is an operational limit in the gravity-aligned estimator
gauge, never a scene AABB. ``voxel_size`` controls the native surface hash only;
occupancy keeps native configuration unless explicitly overridden by its separate
``occupancy_resolution_m`` option.
"""

from dataclasses import dataclass, replace
import copy
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import sys
import time

import numpy as np

from raum.planning.metrics import PhaseRecorder

# exact_zero_observed_void_v1: exact-black pixels (a simulator's unmodelled void, e.g. the open
# side of apartment_1) carry no depth, as exact_zero_unknown_v1, and additionally mark the voxels
# along their rays up to the depth range as explored but never free (no log-odds change): the void
# stops attracting exploration views while remaining non-traversable.
RGB_RAY_POLICIES = ("none", "exact_zero_unknown_v1", "exact_zero_observed_void_v1")
UNKNOWN_DEPTH_POLICIES = ("native_zero_disparity_unknown_v1", "native_solver_bounds_unknown")


def validate_depth_mask(depth, mask, policy):
    if (policy not in UNKNOWN_DEPTH_POLICIES or mask.dtype != np.bool_ or mask.shape != depth.shape
            or not np.isfinite(depth).all() or np.any(depth < 0)
            or not np.array_equal(mask, depth > 0) or np.any(np.signbit(depth[~mask]))):
        raise ValueError('invalid exact estimated depth validity mask')
    if policy == 'native_solver_bounds_unknown':
        with np.errstate(over='ignore', divide='ignore'):
            disparity = np.reciprocal(depth[mask])
        if np.any(disparity <= np.float32(.001)) or np.any(disparity >= 10):
            raise ValueError('solver-saturated depth must be unknown')


def validate_local_obstacle_safety(value, variant):
    if type(value) is not bool:
        raise ValueError('local_obstacle_safety must be a boolean')
    if value and variant != 'neutral':
        raise ValueError('local_obstacle_safety requires neutral depth evidence')
    return value


def _owned_readonly(value, dtype=None):
    array = np.asarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)


def surface_hit_cell_ids(points, grid_origin, grid_size, grid_dim):
    """Unique native float32 endpoint cells, without another backprojection.

    Tensor input keeps floor/index arithmetic on its original device; only the
    compact IDs reach CPU. NumPy input supports saved CPU replay of the same
    already-computed point cloud. No map observations or occupancy are changed.
    """
    dim = np.asarray(grid_dim)
    if (dim.shape != (3,) or dim.dtype.kind not in 'iu' or np.any(dim <= 0)
            or int(np.prod(dim, dtype=object)) > np.iinfo(np.int64).max):
        raise ValueError('invalid local obstacle grid dimensions')
    dim = dim.astype(np.int64, copy=False)
    origin = np.asarray(grid_origin, dtype=np.float32)
    size = np.asarray(grid_size, dtype=np.float32)
    if origin.shape != (3,) or size.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('invalid local obstacle grid calibration')
    if hasattr(points, 'detach'):
        import torch
        if points.ndim != 2 or points.shape[1] != 3 or points.dtype != torch.float32:
            raise ValueError('local obstacle points require native float32 Nx3')
        # Same subtraction/division/floor as VoxelMap.update, before int cast.
        keys = torch.floor((points - torch.as_tensor(origin, device=points.device))
                           / torch.as_tensor(size, device=points.device)).to(torch.int64)
        valid = torch.isfinite(points).all(dim=1) & (keys >= 0).all(dim=1)
        valid &= (keys < torch.as_tensor(dim, device=points.device)).all(dim=1)
        keys = keys[valid]
        ids = torch.unique(keys[:, 0] * int(dim[1]*dim[2]) + keys[:, 1] * int(dim[2]) + keys[:, 2], sorted=True)
        return _owned_readonly(ids.detach().cpu().numpy(), np.int64)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('local obstacle points require Nx3')
    chunks = []
    for start in range(0, len(points), 65536):
        batch = points[start:start+65536]
        finite = np.isfinite(batch).all(axis=1)
        keys = np.floor((batch[finite] - origin) / size).astype(np.int64)
        keys = keys[((keys >= 0) & (keys < dim)).all(axis=1)]
        chunks.append(np.ravel_multi_index(keys.T, tuple(dim)))
    ids = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.int64)
    return _owned_readonly(ids, np.int64)


def local_obstacle_observation(frame, coded_depth, hit_cell_ids, intrinsics_px,
                               grid_origin, grid_size, grid_dim):
    """Freeze one original measurement descriptor, including one depth copy."""
    codes = np.asarray(coded_depth)
    if (codes.dtype != np.float32 or codes.ndim != 2 or not codes.size
            or not np.isfinite(codes).all() or not ((codes > 0) | (codes == -1) | (codes == -2)).all()):
        raise ValueError('invalid native coded depth for local obstacles')
    if not np.isfinite(frame.time_s):
        raise ValueError('local obstacle measurement time must be finite')
    pose = validate_se3(frame.pose_c2w_cv)
    intrinsic = np.asarray(intrinsics_px, dtype=np.float64)
    if intrinsic.shape == (3, 3):
        intrinsic = intrinsic[[0, 1, 0, 1], [0, 1, 2, 2]]
    if intrinsic.shape != (4,) or not np.isfinite(intrinsic).all() or np.any(intrinsic[:2] <= 0):
        raise ValueError('invalid local obstacle intrinsics')
    dim = np.asarray(grid_dim)
    origin, size = np.asarray(grid_origin, dtype=np.float32), np.asarray(grid_size, dtype=np.float32)
    if (dim.shape != (3,) or dim.dtype.kind not in 'iu' or np.any(dim <= 0)
            or int(np.prod(dim, dtype=object)) > np.iinfo(np.int64).max
            or origin.shape != (3,) or size.shape != (3,) or not np.isfinite(origin).all()
            or not np.isfinite(size).all() or np.any(size <= 0)):
        raise ValueError('invalid local obstacle grid calibration')
    ids = np.asarray(hit_cell_ids)
    if (ids.dtype != np.int64 or ids.ndim != 1 or np.any(ids < 0)
            or np.any(ids >= int(np.prod(dim, dtype=object))) or np.any(ids[1:] <= ids[:-1])):
        raise ValueError('local obstacle IDs must be sorted unique native cells')
    depth = _owned_readonly(codes)
    return dict(source_id=frame.source_id, payload_revision=copy.deepcopy(frame.payload_revision),
        time_s=float(frame.time_s), pose_c2w_cv=_owned_readonly(pose),
        intrinsics_px=_owned_readonly(intrinsic), coded_depth=depth, depth=depth,
        depth_encoding='native_surface_positive_free_-1_unknown_-2',
        hit_cell_ids=_owned_readonly(ids), grid_origin=_owned_readonly(origin),
        grid_size=_owned_readonly(size), grid_dim=_owned_readonly(dim, np.int64))


def latest_local_observation(frame_or_snapshot, intrinsics_px, grid_origin, grid_size, grid_dim,
                             *, loader=None, variant='neutral', depth_range=(0., 5.), rgb_ray_policy='none',
                             gravity_transform=None):
    """Prepare one original depth observation on CPU, without replaying a map.

    EvidenceFrame inputs are already gravity aligned. Legacy snapshot mappings
    are reduced to their latest retained source before component loading; loader
    may resolve the parent's authenticated immutable CPU pin.
    """
    if isinstance(frame_or_snapshot, EvidenceFrame):
        frame = frame_or_snapshot
    else:
        snapshot = dict(frame_or_snapshot)
        records = snapshot['keyframes']
        if not records:
            raise ValueError('local observation requires a retained source')
        latest = max(records, key=lambda row: (row['time_s'], row['source_id']))
        snapshot.update(keyframes=[latest], retained_keyframe_count=1)
        origin, size, dim = np.asarray(grid_origin), np.asarray(grid_size), np.asarray(grid_dim)
        evidence = R3ConEvidence('.', [origin, origin + size*dim], variant=variant,
            depth_range=depth_range, rgb_ray_policy=rgb_ray_policy)
        if loader is not None:
            evidence._load = loader
        frame = evidence.prepare_snapshot(snapshot)[0]
        intrinsics_px = evidence.intrinsics_px
        if gravity_transform is not None:
            frame = replace(frame, pose_c2w_cv=validate_se3(gravity_transform)
                @ validate_se3(latest['pose_c2w_cv']))
    if isinstance(frame_or_snapshot, EvidenceFrame) and gravity_transform is not None:
        raise ValueError('an aligned EvidenceFrame must not be gravity aligned twice')
    codes = depth_ray_codes(frame.depth, frame.static_weight, frame.uncertainty_observed,
        variant, depth_range, rgb=frame.rgb, rgb_ray_policy=frame.rgb_ray_policy, depth_valid=frame.depth_valid)
    intrinsic = np.asarray(intrinsics_px, dtype=np.float32)
    if intrinsic.shape == (3, 3):
        intrinsic = intrinsic[[0, 1, 0, 1], [0, 1, 2, 2]]
    if intrinsic.shape != (4,) or not np.isfinite(intrinsic).all() or np.any(intrinsic[:2] <= 0):
        raise ValueError('invalid local obstacle intrinsics')
    y, x = np.indices(codes.shape, dtype=np.float32)
    valid = codes > 0
    z = codes[valid]
    camera = np.column_stack(((x[valid]-intrinsic[2])/intrinsic[0]*z,
                              (y[valid]-intrinsic[3])/intrinsic[1]*z, z)).astype(np.float32)
    pose = validate_se3(frame.pose_c2w_cv).astype(np.float32)
    points = camera @ pose[:3, :3].T + pose[:3, 3]
    hits = surface_hit_cell_ids(points, grid_origin, grid_size, grid_dim)
    return local_obstacle_observation(frame, codes, hits, intrinsic, grid_origin, grid_size, grid_dim)


def snapshot_local_observation(snapshot, gravity_transform, grid_origin, grid_size, grid_dim):
    """Latest depth from a validated JointSnapshot, aligned to the map's gauge.

    Read only that source's immutable components. The caller checks gauge/reset
    compatibility; this function never substitutes the snapshot's newer gravity
    transform or an IMU-predicted pose for the depth's actual measurement pose.
    """
    from raum.perception.joint_state import JointSnapshot
    if not isinstance(snapshot, JointSnapshot):
        raise TypeError('local depth requires a validated JointSnapshot')
    meta = snapshot.metadata
    if (meta.get('metric_initialized') is not True or meta.get('finite_state_status') is not True
            or meta.get('inertial_ba_steps', 0) <= 0 or not snapshot.keyframes):
        raise ValueError('local depth requires finite initialized inertial geometry')
    row = max(snapshot.keyframes, key=lambda item: (item['time_s'], item['source_id']))
    if not 0 <= row['time_s'] <= meta['input_watermark_s']:
        raise ValueError('local depth source time is outside the native input prefix')
    sid = row['source_id']
    transform = validate_se3(gravity_transform)
    mask = snapshot.component(sid, 'depth_valid') if 'depth_valid' in row['components'] else None
    frame = EvidenceFrame(sid, float(row['time_s']), transform @ validate_se3(snapshot.component(sid, 'pose_c2w_cv')),
        snapshot.component(sid, 'prepared_rgb'), snapshot.component(sid, 'depth'),
        snapshot.component(sid, 'static_weight'), row['uncertainty_observed'],
        max(item['revision'] for item in row['components'].values()), depth_valid=mask)
    result = latest_local_observation(frame, snapshot.component(sid, 'intrinsics_px'),
        grid_origin, grid_size, grid_dim)
    result.update(episode_id=snapshot.episode_id, gravity_transform=_owned_readonly(transform))
    return result


def composite_local_observation(pin, gravity_transform, grid_origin, grid_size, grid_dim):
    """Use an authenticated frontend tuple's own measurement geometry only."""
    from raum.perception.current_pose import is_validated_composite
    if not is_validated_composite(pin) or pin.local_observation is None:
        raise ValueError('authenticated frontend local operand required')
    local = pin.local_observation; arrays = local['arrays']; d = local['descriptor']
    transform = validate_se3(gravity_transform)
    revision = dict(kind='frontend_local', target_joint_revision=local['target_joint_revision'],
        commit_revision=local['commit_revision'], component_sha256=d['sha256'])
    frame = EvidenceFrame(local['source_id'], local['time_s'], transform @ validate_se3(arrays['pose_c2w_cv']),
        arrays['prepared_rgb'], arrays['depth'], arrays['static_weight'], d['uncertainty_observed'], revision,
        'none', arrays['depth_valid'])
    result = latest_local_observation(frame, arrays['intrinsics_px'], grid_origin, grid_size, grid_dim)
    result.update(episode_id=pin.episode_id, gravity_transform=_owned_readonly(transform))
    return result


def validate_occupancy_resolution(value):
    """Optional cubic occupancy step; booleans/coercible strings are not numbers."""
    if value is None:
        return None
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))):
        raise ValueError('occupancy_resolution_m must be a finite positive number or None')
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError('occupancy_resolution_m must be finite and positive') from None
    if not np.isfinite(result) or result <= 0:
        raise ValueError('occupancy_resolution_m must be finite and positive')
    return result


def occupancy_voxel_config(native_config, occupancy_resolution_m=None):
    """Owned native config copy shared by declared setup and actual VoxelMap."""
    resolution = validate_occupancy_resolution(occupancy_resolution_m)
    effective = copy.deepcopy(native_config)
    if resolution is not None:
        effective.map_resolution = [resolution]*3
    return effective


def occupancy_grid_contract(volume, voxel_config, occupancy_resolution_m=None):
    """Native float32 header arithmetic only; no grid/observations allocated."""
    requested = validate_occupancy_resolution(occupancy_resolution_m)
    bounds = np.asarray(volume, dtype=np.float32)
    step = np.asarray(voxel_config.map_resolution, dtype=np.float32)
    if (bounds.shape != (2, 3) or step.shape != (3,) or not np.isfinite(step).all()
            or np.any(step <= 0) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0])):
        raise ValueError('invalid effective native occupancy grid')
    extents = bounds[1]-bounds[0]
    dimensions = np.ceil(extents/step)
    if not np.isfinite(dimensions).all() or np.any(dimensions < 1) or np.any(dimensions > np.iinfo(np.int32).max):
        raise ValueError('effective native occupancy dimension overflow')
    dimensions = dimensions.astype(np.int32)
    return dict(schema='occupancy_grid_config_v1', requested_resolution_m=requested,
        option_source='explicit_occupancy_resolution_m' if requested is not None else 'native_mapper_config',
        configured_resolution_m=step.tolist(), effective_size_m=(extents/dimensions.astype(np.float32)).tolist(),
        dimensions=dimensions.tolist(), bounds=bounds.tolist(),
        surface_hash_resolution_independent=True)


def rgb_ray_support(rgb: Any, depth_shape: Sequence[int], policy: str = "none") -> np.ndarray:
    """Sensor-only validity on the same prepared RGB/depth pixel grid."""
    if policy not in RGB_RAY_POLICIES:
        raise ValueError("unknown RGB ray policy")
    if policy == "none":
        return np.ones(depth_shape, dtype=bool)
    pixels = np.asarray(rgb)
    if pixels.shape != (*depth_shape, 3) or pixels.dtype != np.uint8:
        raise ValueError("RGB ray support needs matched uint8 prepared HxWx3 pixels")
    return np.any(pixels != 0, axis=-1)


def validate_se3(value: Any) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("estimated pose must be finite 4x4 SE(3)")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("estimated pose has an invalid homogeneous row")
    rot = pose[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rot), 1, atol=1e-4):
        raise ValueError("estimated pose rotation is not SO(3)")
    return pose.copy()


def gravity_alignment(direction: Any) -> np.ndarray:
    """Minimum rotation taking estimated gravity (down) to planner -Z.

    No simulator orientation or absolute heading participates. Recomputed on a
    revised snapshot and applied to every retained pose, preserving full roll.
    """
    gravity = np.asarray(direction, dtype=np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) < 1e-8:
        raise ValueError("a finite nonzero estimated gravity direction is required")
    source = gravity / np.linalg.norm(gravity)
    target = np.array([0., 0., -1.])
    cross = np.cross(source, target)
    cosine = float(source @ target)
    if cosine < -1 + 1e-10:
        # Antiparallel gravity: choose a deterministic arbitrary heading.
        axis = np.cross(source, np.array([1., 0., 0.]))
        axis /= np.linalg.norm(axis)
        rotation = 2 * np.outer(axis, axis) - np.eye(3)
    else:
        skew = np.array([[0., -cross[2], cross[1]], [cross[2], 0., -cross[0]], [-cross[1], cross[0], 0.]])
        rotation = np.eye(3) + skew + skew @ skew / max(1 + cosine, 1e-10)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    return transform


def depth_ray_codes(depth: Any, weights: Any, observed: bool, variant: str,
                    depth_range: Tuple[float, float] = (0., 5.),
                    threshold: float = .5, *, rgb: Any = None,
                    rgb_ray_policy: str = "none", depth_valid: Any = None) -> np.ndarray:
    """Native ray codes: -2 unknown/rejected; -1 measured out of range."""
    if variant not in ("neutral", "filtered"):
        raise ValueError("variant must be neutral or filtered")
    measured = np.asarray(depth, dtype=np.float32)
    if measured.ndim != 2:
        raise ValueError("depth must be HxW camera-z meters")
    reliable = np.isfinite(measured) & (measured > 0)
    if depth_valid is not None:
        mask = np.asarray(depth_valid)
        if mask.dtype != np.bool_ or mask.shape != measured.shape or not np.array_equal(mask, measured > 0) or not np.isfinite(measured).all() or np.any(measured < 0):
            raise ValueError("invalid estimated validity mask for rays")
        reliable &= mask
    reliable &= rgb_ray_support(rgb, measured.shape, rgb_ray_policy)
    if variant == "filtered":
        weight = np.asarray(weights, dtype=np.float32)
        if weight.shape != measured.shape:
            raise ValueError("weight and depth images must have matching shape")
        reliable &= bool(observed) & np.isfinite(weight) & (weight >= threshold)
    lo, hi = depth_range
    if not (0 <= lo < hi and np.isfinite([lo, hi]).all()):
        raise ValueError("depth_range must be finite and increasing")
    codes = np.full_like(measured, -2.)
    in_range = reliable & (measured > lo) & (measured < hi)
    codes[reliable & ~in_range] = -1.
    codes[in_range] = measured[in_range]
    return codes


def contributor_mask(points_world: Any, indices: Any, pixels_xy: Any,
                     pose_c2w: Any, coded_depth: Any,
                     absolute_tolerance: float = .05,
                     relative_tolerance: float = .05) -> np.ndarray:
    """Gate native renderer contributors before colors/counts are updated.

    The measured depth has already passed the common finite-ray and optional
    weight gates. Invalid indices/pixels cannot reach native image indexing.
    The implementation is shared by production and CPU contract tests; its
    host/device transfers are part of charged rebuild time.
    """
    points = np.asarray(points_world)
    idx = np.asarray(indices)
    pixel = np.asarray(pixels_xy)
    depth = np.asarray(coded_depth)
    pose = validate_se3(pose_c2w)
    if points.ndim != 2 or points.shape[1] != 3 or idx.ndim != 1 or pixel.shape != (len(idx), 2) or depth.ndim != 2:
        raise ValueError("invalid native contributor shapes")
    h, w = depth.shape
    keep = np.isfinite(idx) & (idx == np.floor(idx)) & (idx >= 0) & (idx < len(points))
    keep &= np.isfinite(pixel).all(axis=1) & (pixel == np.floor(pixel)).all(axis=1)
    keep &= (pixel[:, 0] >= 0) & (pixel[:, 0] < w) & (pixel[:, 1] >= 0) & (pixel[:, 1] < h)
    valid = np.flatnonzero(keep)
    if len(valid):
        selected = idx[valid].astype(np.int64)
        xy = pixel[valid].astype(np.int64)
        measured = depth[xy[:, 1], xy[:, 0]]
        camera_points = (points[selected] - pose[:3, 3]) @ pose[:3, :3]
        z = camera_points[:, 2]
        agreement = np.isfinite(camera_points).all(axis=1) & np.isfinite(measured) & (measured > 0) & (z > 0)
        agreement &= np.abs(z - measured) <= np.maximum(absolute_tolerance, relative_tolerance * measured)
        keep[valid] = agreement
    return keep


def native_intrinsic(intrinsics_px: Any, image_size: Sequence[int]) -> np.ndarray:
    """Normalize OpenCV integer-center K for native half-pixel ray grids."""
    h, w = image_size
    intrinsic = np.asarray(intrinsics_px, dtype=np.float64).copy()
    intrinsic[0, 2] += .5
    intrinsic[1, 2] += .5
    intrinsic[0] /= w
    intrinsic[1] /= h
    return intrinsic


def parallax_unsupported(frames, min_baseline_m, neighbours=3):
    """Source IDs of keyframes without translation baseline: no keyframe among the
    ``neighbours`` before/after it (time order) lies ``min_baseline_m`` away. Hover
    and in-place turns give such keyframes depth only by prior alignment chained from
    earlier views; it drifted 1.2-1.4x too far and walled off a corridor (frontier01
    183-210 s), so their depth enters no planning map."""
    order = sorted(frames, key=lambda f: (f.time_s, f.source_id))
    centres = np.array([validate_se3(f.pose_c2w_cv)[:3, 3] for f in order]).reshape(-1, 3)
    return frozenset(f.source_id for i, f in enumerate(order)
        if np.max(np.linalg.norm(centres[max(0, i - neighbours):i + neighbours + 1] - centres[i], axis=1)) < min_baseline_m)


def frame_key(frame):
    """Content key of everything an occupancy update reads from one frame."""
    import hashlib
    digest = hashlib.blake2b(digest_size=16)
    digest.update(f'{frame.source_id}|{frame.uncertainty_observed}|{frame.rgb_ray_policy}'.encode())
    for array in (frame.pose_c2w_cv, frame.depth, frame.static_weight, frame.depth_valid):
        if array is not None:
            array = np.ascontiguousarray(array)
            digest.update(str((array.dtype, array.shape)).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def views_close(pose, other, max_translation_m, max_rotation_deg):
    pose, other = np.asarray(pose), np.asarray(other)
    if np.linalg.norm(pose[:3, 3] - other[:3, 3]) > max_translation_m:
        return False
    return (np.trace(pose[:3, :3].T @ other[:3, :3]) - 1) / 2 >= np.cos(np.radians(max_rotation_deg))


def pose_delta(pose, other):
    """Translation (m) and rotation (deg) between two camera-to-world poses."""
    pose, other = np.asarray(pose), np.asarray(other)
    cos_angle = np.clip((np.trace(pose[:3, :3].T @ other[:3, :3]) - 1) / 2, -1., 1.)
    return float(np.linalg.norm(pose[:3, 3] - other[:3, 3])), float(np.degrees(np.arccos(cos_angle)))


def dedup_views(frames, max_translation_m, max_rotation_deg):
    """Newest frame per viewpoint cluster, in original order; last frame always kept.

    A vectorised translation prefilter (with slack above the threshold) only excludes
    kept frames that ``views_close`` would reject on translation anyway; the exact
    ``views_close`` decides among the remaining ones, so the kept set is unchanged.
    """
    frames = list(frames)
    if not frames:
        return []
    positions = np.array([np.asarray(frame.pose_c2w_cv, dtype=np.float64)[:3, 3] for frame in frames])
    slack = 1e-4 * max(1., float(max_translation_m))
    kept, rows = [], []
    for i in range(len(frames) - 1, -1, -1):
        frame = frames[i]
        close = []
        if kept:
            distance = np.linalg.norm(positions[rows] - positions[i], axis=1)
            close = [kept[j] for j in np.flatnonzero(distance <= max_translation_m + slack)]
        if not any(views_close(frame.pose_c2w_cv, other.pose_c2w_cv, max_translation_m, max_rotation_deg)
                   for other in close):
            kept.append(frame)
            rows.append(i)
    return kept[::-1]


@dataclass(frozen=True)
class EvidenceFrame:
    source_id: str
    time_s: float
    pose_c2w_cv: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    static_weight: np.ndarray
    uncertainty_observed: bool
    payload_revision: Any
    rgb_ray_policy: str = "none"
    depth_valid: Optional[np.ndarray] = None

    @property
    def unknown_depth(self) -> bool:
        return self.depth_valid is not None and bool(np.any(~self.depth_valid))

    @property
    def rgb_supported(self) -> np.ndarray:
        return rgb_ray_support(self.rgb, self.depth.shape, self.rgb_ray_policy)

    @property
    def unknown_rgb_valid_depth(self) -> np.ndarray:
        return np.isfinite(self.depth) & (self.depth > 0) & ~self.rgb_supported

    @property
    def rejected_fraction(self) -> Optional[float]:
        valid = np.isfinite(self.depth) & (self.depth > 0) & self.rgb_supported
        if not self.uncertainty_observed or not (valid & np.isfinite(self.static_weight)).any():
            return None  # Unknown is not observed rejection or reliable static.
        rejected = valid & np.isfinite(self.static_weight) & (self.static_weight < .5)
        return float(rejected.sum() / valid.sum())


@dataclass(frozen=True)
class ReturnEntry:
    source_id: str
    time_s: float
    pose_c2w_cv: np.ndarray
    rejected_fraction: float
    image_size: Tuple[int, int]
    intrinsics_px: np.ndarray
    last_attempt_time_s: Optional[float] = None
    attempts: int = 0

    @property
    def position(self) -> np.ndarray:
        return self.pose_c2w_cv[:3, 3].copy()

    @property
    def heading(self) -> np.ndarray:
        return self.pose_c2w_cv[:3, 2].copy()


class ReturnLedger:
    """Bounded measured missed-opportunity ledger with no temporal decay."""

    def __init__(self, capacity: int = 32, min_reject: float = .10,
                 clear: float = .05, cooldown_s: float = 5.,
                 max_attempts: int = 3, merge_distance_m: float = .25,
                 merge_angle_deg: float = 10.) -> None:
        if capacity < 1 or max_attempts < 1 or not 0 <= clear < min_reject <= 1 or cooldown_s < 0 or merge_distance_m < 0 or not 0 <= merge_angle_deg <= 180:
            raise ValueError("invalid return ledger parameters")
        self.capacity, self.min_reject, self.clear = capacity, min_reject, clear
        self.cooldown_s, self.max_attempts = cooldown_s, max_attempts
        self.merge_distance_m, self.merge_angle_deg = merge_distance_m, merge_angle_deg
        self.entries: Dict[str, ReturnEntry] = {}
        self.diagnostics: Dict[str, int] = {}

    def _near(self, first: ReturnEntry, second: ReturnEntry) -> bool:
        relative_rotation = first.pose_c2w_cv[:3, :3].T @ second.pose_c2w_cv[:3, :3]
        cosine = float(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1))
        angle = np.degrees(np.arccos(cosine))
        return np.linalg.norm(first.position - second.position) <= self.merge_distance_m and angle <= self.merge_angle_deg + 1e-8

    def reconcile(self, frames: Sequence[EvidenceFrame], intrinsics_px: Any) -> Dict[str, int]:
        """Replay the complete *current* inventory, preserving recovery history.

        Later actual nearby measurements replace deficits or clear them. Replaying
        from scratch handles revised poses/weights, removed IDs and changed merge
        relationships. Attempts follow stable IDs or spatial view lineage; a
        repeatedly rejected patch cannot reset its budget on keyframe insertion.
        """
        ids = [frame.source_id for frame in frames]
        if len(set(ids)) != len(ids):
            raise ValueError("ledger inventory contains duplicate stable source IDs")
        old = self.entries
        entries: Dict[str, ReturnEntry] = {}
        counts = {"capacity_dropped": 0, "merged": 0, "cleared": 0, "unknown": 0, "removed": len(set(old) - set(ids))}
        revised_pose = {frame.source_id: frame.pose_c2w_cv for frame in frames}
        old = {key: replace(entry, pose_c2w_cv=revised_pose[key]) for key, entry in old.items() if key in revised_pose}

        def retain_unknown(source_id: str) -> None:
            if source_id in old:
                retained = old[source_id]
                neighbors = [value for value in entries.values() if self._near(value, retained)]
                history = [retained] + neighbors + [value for value in old.values() if self._near(value, retained)]
                times = [value.last_attempt_time_s for value in history if value.last_attempt_time_s is not None]
                retained = replace(retained, rejected_fraction=max(value.rejected_fraction for value in history),
                    attempts=max(value.attempts for value in history), last_attempt_time_s=max(times) if times else None)
                for neighbor in neighbors:
                    del entries[neighbor.source_id]
                counts["merged"] += len(neighbors)
                entries[source_id] = retained
                if len(entries) > self.capacity:
                    oldest = min(entries, key=lambda key: (entries[key].time_s, key))
                    del entries[oldest]
                    counts["capacity_dropped"] += 1

        for frame in sorted(frames, key=lambda item: (item.time_s, item.source_id)):
            fraction = frame.rejected_fraction
            if fraction is None:
                counts["unknown"] += 1
                if (frame.rgb_ray_policy != "none" or frame.unknown_depth) and frame.source_id in old:
                    # Preserve a real previously observed deficit on this still
                    # retained source; missing RGB is not a measured clearing.
                    retain_unknown(frame.source_id)
                continue
            entry = ReturnEntry(frame.source_id, frame.time_s, frame.pose_c2w_cv.copy(), fraction, frame.depth.shape, np.asarray(intrinsics_px).copy())
            neighbors = [value for value in entries.values() if self._near(value, entry)]
            history = [value for value in old.values() if value.source_id == entry.source_id or self._near(value, entry)] + neighbors
            if history:
                times = [item.last_attempt_time_s for item in history if item.last_attempt_time_s is not None]
                entry = replace(entry, attempts=max(item.attempts for item in history), last_attempt_time_s=max(times) if times else None)
            if fraction < self.clear:
                valid = np.isfinite(frame.depth) & (frame.depth > 0)
                if frame.unknown_depth or np.any(valid & ~np.isfinite(frame.static_weight)) or np.any(frame.unknown_rgb_valid_depth):
                    # Missing reliability cannot certify that a deficit cleared.
                    counts["unknown"] += 1
                    if (frame.rgb_ray_policy != "none" or frame.unknown_depth) and frame.source_id in old:
                        retain_unknown(frame.source_id)
                    continue
                for neighbor in neighbors:
                    del entries[neighbor.source_id]
                counts["cleared"] += len(neighbors)
                continue
            if fraction < self.min_reject and not neighbors:
                continue
            for neighbor in neighbors:
                del entries[neighbor.source_id]
            counts["merged"] += len(neighbors)
            entries[entry.source_id] = entry
            if len(entries) > self.capacity:
                oldest = min(entries, key=lambda key: (entries[key].time_s, key))
                del entries[oldest]
                counts["capacity_dropped"] += 1
        self.entries = entries
        self.diagnostics = dict(counts, entries=len(entries))
        return self.diagnostics.copy()

    def eligible(self, now_s: float, limit: int = 8) -> Sequence[ReturnEntry]:
        if not np.isfinite(now_s) or limit < 0:
            raise ValueError("invalid ledger query time/limit")
        values = [entry for entry in self.entries.values()
                  if entry.attempts < self.max_attempts
                  and now_s - (entry.time_s if entry.last_attempt_time_s is None else entry.last_attempt_time_s) >= self.cooldown_s]
        return sorted(values, key=lambda entry: (-entry.rejected_fraction, entry.time_s, entry.source_id))[:limit]

    def mark_attempt(self, source_id: str, now_s: float) -> None:
        key = str(source_id)
        if key not in {entry.source_id for entry in self.eligible(now_s, limit=self.capacity)}:
            raise ValueError("recovery attempt requires an eligible ledger entry")
        entry = self.entries[key]
        self.entries[key] = replace(entry, last_attempt_time_s=float(now_s), attempts=entry.attempts + 1)

    def opportunity(self, position: Any, now_s: float, radius: float = .5) -> Optional[ReturnEntry]:
        position = np.asarray(position, dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all() or radius < 0:
            raise ValueError("invalid recovery position/radius")
        return next((entry for entry in self.eligible(now_s, limit=self.capacity) if np.linalg.norm(entry.position - position) <= radius), None)


OCCUPANCY_SOURCES = ('depth_replay_v1', 'gaussian_v1')
# surface_v1 (2026-11-08, Mapping.publish_surface_depth): every keyframe's rays come from the native's published
# surface_depth / surface_valid components (its MoGe surface depth as mapped, with the recipe's suppression) on
# the native 1/8 grid; a keyframe whose components are absent or still a placeholder casts no rays (counted in
# the receipt as absent / placeholder), never the BA depth.
RAY_DEPTH_SOURCES = ('native_v1', 'moge_frames_v1', 'surface_v1')


class R3ConEvidence:
    """Native R3CON mapping over causal, stable-ID native estimator snapshots."""

    def __init__(self, repo_root: str, volume: Any, voxel_size: float = .05,
                 device: str = "cuda", variant: str = "filtered",
                 depth_range: Tuple[float, float] = (0., 5.),
                 rgb_ray_policy: str = "none", *, occupancy_resolution_m=None,
                 local_obstacle_safety: bool = False, safety_margin_m=None,
                 safety_kernel_policy: str = 'ceil_v1', occupancy_source: str = 'depth_replay_v1',
                 renderability: bool = True, return_ledger: bool = True,
                 ray_depth_source: str = 'native_v1') -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        # False: the owning planner never consumes the return ledger (only the
        # planner's "return" variant reads it), so rebuilds skip its reconciliation
        # and the rebuild diagnostics carry no 'ledger' entry.
        if type(return_ledger) is not bool:
            raise ValueError('return_ledger must be an explicit boolean')
        self.return_ledger = return_ledger
        self.volume = np.asarray(volume, dtype=np.float32)
        if self.volume.shape != (2, 3) or not np.isfinite(self.volume).all() or not np.all(self.volume[1] > self.volume[0]):
            raise ValueError("volume must be finite [min,max] operational gravity-frame bounds")
        if variant not in ("neutral", "filtered") or not np.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("invalid evidence variant/hash voxel_size")
        if rgb_ray_policy not in RGB_RAY_POLICIES:
            raise ValueError("unknown RGB ray policy")
        depth_ray_codes(np.ones((1, 1)), np.ones((1, 1)), True, variant, depth_range)
        self.voxel_size, self.device, self.variant = voxel_size, device, variant
        self.depth_range = tuple(depth_range)
        self.rgb_ray_policy = rgb_ray_policy
        self.local_obstacle_safety = validate_local_obstacle_safety(local_obstacle_safety, variant)
        self._local_obstacle_frame = None
        self.occupancy_resolution_m = validate_occupancy_resolution(occupancy_resolution_m)
        if safety_margin_m is not None and (not np.isfinite(safety_margin_m) or safety_margin_m <= 0):
            raise ValueError('declared safety margin must be finite and positive')
        self.safety_margin_m = None if safety_margin_m is None else float(safety_margin_m)
        # half_cell_v1: exclude every cell whose centre is within margin + half a voxel of an
        # occupied cell centre (real radius, centred integer offsets), so a usable cell centre
        # keeps the margin to a surface lying anywhere on the occupied cell's face.
        if safety_kernel_policy not in ('ceil_v1', 'half_cell_v1'):
            raise ValueError('unknown safety kernel policy')
        self.safety_kernel_policy = safety_kernel_policy
        # gaussian_v1: occupancy derived from the learned Gaussian surface plus keyframe rays
        # (planning/gaussian_occupancy.py) instead of the per-keyframe log-odds depth replay.
        if occupancy_source not in OCCUPANCY_SOURCES:
            raise ValueError('unknown occupancy source')
        self.occupancy_source = occupancy_source
        # S6 (reactive/keyframe_depths.py): moge_frames_v1 replaces every keyframe's published 1/8 BA depth by the
        # scale-aligned MoGe-2 L3 frame of the same source (else the nearest within 0.11 s, else no rays) before the
        # rays are cast; ``ray_depth_provider`` (a KeyframeDepthArchive.lookup) is attached by the map owner. With an
        # empty archive the rebuild keeps the native depth and counts it (declared fallback, never silent).
        if ray_depth_source not in RAY_DEPTH_SOURCES:
            raise ValueError('unknown ray depth source')
        self.ray_depth_source = ray_depth_source
        self.ray_depth_provider = None
        self._ray_depth_receipt = None
        # False: an admission-only cache (occupancy and navigation; no renderability views).
        if type(renderability) is not bool:
            raise ValueError('renderability must be an explicit boolean')
        self.renderability = renderability
        self.occupancy_grid = None
        self.ledger = ReturnLedger()
        self.diagnostics: Dict[str, Any] = {}
        self.frames: Dict[str, EvidenceFrame] = {}
        self.gravity_transform = np.eye(4)
        self.current_pose: Optional[np.ndarray] = None
        self.current_pose_time_s: Optional[float] = None
        self.voxel_map = self.hash_map = self.metric_map = self.observer = self.sampler = None
        self.intrinsic = self.resolution = None
        self._previous_metric_initialized = False
        self.raw_obstacles: Optional[Dict[str, Any]] = None
        self._gaussian_surface = None
        self._map_timing = PhaseRecorder()

    @property
    def map_tuple(self) -> Tuple[Any, Any, Any, Any]:
        return None, self.voxel_map, self.metric_map, self.hash_map

    @staticmethod
    def _load(path: str, rgb: bool = False) -> np.ndarray:
        file = Path(path)
        if file.suffix == ".npy":
            array = np.load(file, allow_pickle=False)
        elif rgb:
            from PIL import Image
            with Image.open(file) as image:
                array = np.asarray(image.convert("RGB"))
        else:
            raise ValueError("estimated depth and weights must be numeric .npy payloads")
        return np.asarray(array)

    def prepare_snapshot(self, snapshot: Mapping[str, Any]) -> Sequence[EvidenceFrame]:
        """Load/validate and align a full inventory without native map imports."""
        if not snapshot.get("metric_initialized", False):
            raise ValueError("R3CON evidence requires metric initialization")
        if int(snapshot.get("inertial_ba_steps", 0)) <= 0:
            raise ValueError("R3CON evidence requires actual inertial BA")
        size_wh = tuple(snapshot["image_size"])
        if len(size_wh) != 2 or not all(isinstance(value, (int, np.integer)) and value > 0 for value in size_wh):
            raise ValueError("snapshot image_size must be [width,height]")
        size = (size_wh[1], size_wh[0])  # Worker W,H -> native R3CON H,W.
        intrinsic = np.asarray(snapshot["intrinsics_px"], dtype=np.float64)
        if intrinsic.shape == (4,):
            fx, fy, cx, cy = intrinsic
            intrinsic = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all() or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0 or not np.allclose(intrinsic[2], [0, 0, 1]):
            raise ValueError("snapshot intrinsics_px must be finite calibrated K")
        if not np.allclose([intrinsic[0, 1], intrinsic[1, 0]], 0):
            raise ValueError("released SimpleCamera does not support skewed calibration")
        transform = gravity_alignment(snapshot["estimated_gravity_direction"])
        watermark = float(snapshot["input_watermark_s"])
        current_time = float(snapshot["current_pose_time_s"])
        if not np.isfinite([watermark, current_time]).all() or current_time > watermark + 1e-8:
            raise ValueError("current estimated pose is later than the input watermark")
        current_pose = transform @ validate_se3(snapshot["current_pose_c2w_cv"])
        frames: Dict[str, EvidenceFrame] = {}
        removed = {str(item) for item in snapshot.get("removed_source_ids", [])}
        ray_depth = self._ray_depth_begin()
        native_size, native_intrinsic = size, intrinsic
        ray_grid = None if ray_depth is None else self._ray_depth_grid()
        if ray_grid is not None:
            size, intrinsic = ray_grid              # the MoGe level's grid replaces the native 1/8 grid
            factor = size[0] // native_size[0]
            if size != (native_size[0] * factor, native_size[1] * factor):
                raise ValueError('ray depth grid %s is not an integer multiple of the native grid %s' % (size, native_size))
        for record in snapshot["keyframes"]:
            key = str(record["source_id"])
            if key in frames or key in removed:
                raise ValueError("snapshot has duplicate or removed retained source IDs")
            source_time = float(record["time_s"])
            if not np.isfinite(source_time) or source_time > watermark + 1e-8:
                raise ValueError("retained frame is later than input watermark")
            pose = transform @ validate_se3(record["pose_c2w_cv"])
            if "image_size" in record and tuple(record["image_size"]) != size_wh:
                raise ValueError("keyframe image_size differs from snapshot calibration")
            if "intrinsics_px" in record:
                frame_k = np.asarray(record["intrinsics_px"], dtype=np.float64)
                if frame_k.shape == (4,):
                    fx, fy, cx, cy = frame_k
                    frame_k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
                if frame_k.shape != (3, 3) or not np.allclose(frame_k, native_intrinsic, rtol=0, atol=1e-6):
                    raise ValueError("keyframe intrinsics differ from snapshot calibration")
            rgb = self._load(record["prepared_rgb_path"], rgb=True)
            depth = self._load(record["depth_path"]).astype(np.float32)
            weights = self._load(record["static_weight_path"]).astype(np.float32)
            if depth.shape != native_size or weights.shape != native_size or rgb.shape != (*native_size, 3):
                raise ValueError("prepared RGB/depth/weights must match snapshot size and K")
            if ray_grid is not None:              # RGB and static weights follow the finer ray grid (nearest)
                rgb = np.repeat(np.repeat(rgb, factor, axis=0), factor, axis=1)
                weights = np.repeat(np.repeat(weights, factor, axis=0), factor, axis=1)
            if rgb.dtype != np.uint8:
                raise ValueError("prepared RGB payload must be uint8 HxWx3")
            observed = record["uncertainty_observed"]
            if not isinstance(observed, (bool, np.bool_)):
                raise ValueError("uncertainty_observed must be a separate boolean")
            mask = None
            if snapshot.get("depth_validity_policy") in UNKNOWN_DEPTH_POLICIES:
                mask = self._load(record["depth_valid_path"])
                validate_depth_mask(depth, mask, snapshot['depth_validity_policy'])
            elif "depth_valid_path" in record:
                raise ValueError("unnegotiated depth validity mask")
            if ray_depth is not None and self.ray_depth_source == 'surface_v1':
                depth, mask = self._surface_ray_depth(ray_depth, record, native_size, mask)
            elif ray_depth is not None:
                depth, mask = self._ray_depth(ray_depth, key, source_time, depth, mask, size)
            frames[key] = EvidenceFrame(key, source_time, pose, rgb, depth, weights, bool(observed), record["payload_revision"], self.rgb_ray_policy, mask)
        if int(snapshot.get("retained_keyframe_count", len(frames))) != len(frames):
            raise ValueError("retained keyframe count does not match full inventory")
        if ray_depth is not None and self.ray_depth_source == 'surface_v1' and frames and not ray_depth['exact']:
            raise ValueError('surface_v1 rays: no keyframe has an exact published surface depth yet '
                             '(placeholder %d, absent %d); the BA depth is not substituted'
                             % (ray_depth['placeholder'], ray_depth['absent']))
        if snapshot.get("depth_validity_policy") in UNKNOWN_DEPTH_POLICIES and not any(np.any(f.depth_valid) for f in frames.values()):
            raise ValueError("all-invalid depth inventory cannot construct or commit a map")
        self.intrinsics_px = intrinsic
        self.resolution = np.array(size, dtype=np.int64)
        self.gravity_transform = transform
        self.current_pose, self.current_pose_time_s = current_pose, current_time
        self.frames = frames
        return sorted(frames.values(), key=lambda frame: (frame.time_s, frame.source_id))

    def _ray_depth_begin(self):
        """S6: the per-rebuild ray-depth state (counts), or None when the native depth is used."""
        source = getattr(self, 'ray_depth_source', 'native_v1')
        provider = getattr(self, 'ray_depth_provider', None)
        if source == 'surface_v1':
            self._ray_depth_receipt = counts = dict(policy=source, exact=0, placeholder=0, absent=0)
            return counts
        if source != 'moge_frames_v1':
            self._ray_depth_receipt = None
            return None
        counts = dict(policy=source, exact=0, nearest=0, none=0, nearest_dt_max_s=0.)
        if provider is None or (hasattr(provider, '__self__') and len(provider.__self__) == 0):
            counts.update(fallback='native_v1_archive_empty')     # declared and counted, never silent
            self._ray_depth_receipt = counts
            return None
        self._ray_depth_receipt = counts
        return counts

    def _ray_depth_grid(self):
        """S6: ((H, W), K) of the archive's level when it is finer than the native 1/8 grid, else None."""
        archive = getattr(self.ray_depth_provider, '__self__', None)
        if archive is None or getattr(archive, 'level', 3) == 3:
            return None
        grid = archive.grid()
        if grid is not None and self._ray_depth_receipt is not None:
            self._ray_depth_receipt.update(level=archive.level, grid=[int(v) for v in grid[0]])
        return grid

    def _surface_ray_depth(self, counts, record, size, mask):
        """surface_v1: the keyframe's rays from its published surface_depth / surface_valid components (exact), or
        no rays at all (placeholder: published but not yet scaled by a mapping dispatch; absent: a publication
        without the components). The BA depth is never substituted."""
        size = tuple(size)
        zeros = np.zeros(size, dtype=np.float32)
        if 'surface_depth_path' not in record or 'surface_valid_path' not in record:
            counts['absent'] += 1
            return zeros, (None if mask is None else zeros > 0)
        if record.get('surface_depth_state') != 'exact':
            counts['placeholder'] += 1
            return zeros, (None if mask is None else zeros > 0)
        surface = np.asarray(self._load(record['surface_depth_path']), dtype=np.float32)
        valid = np.asarray(self._load(record['surface_valid_path']))
        if (surface.shape != size or valid.shape != size or valid.dtype != np.bool_
                or not np.isfinite(surface).all() or not np.array_equal(valid, surface > 0)):
            raise ValueError('published surface depth %s does not match the native grid %s or its validity' % (surface.shape, size))
        counts['exact'] += 1
        return surface, (None if mask is None else valid)

    def _ray_depth(self, counts, key, source_time, depth, mask, size=None):
        """S6: the keyframe's rays from its MoGe frame (metric depth, 0 = unknown), or no rays at all."""
        size = depth.shape if size is None else tuple(size)
        got = self.ray_depth_provider(key, source_time)
        if got is None:
            counts['none'] += 1
            zeros = np.zeros(size, dtype=np.float32)
            return zeros, (None if mask is None else np.zeros(zeros.shape, dtype=bool))
        moge, valid, receipt = got
        moge = np.asarray(moge, np.float32)
        if moge.shape != size:
            raise ValueError('MoGe ray depth %s does not match the ray grid %s' % (moge.shape, size))
        counts[receipt['match']] += 1
        if receipt['match'] == 'nearest':
            counts['nearest_dt_max_s'] = max(counts['nearest_dt_max_s'], float(receipt['dt_s']))
        return moge, (None if mask is None else np.asarray(valid, bool))

    def _prepare_navigation_margin(self, voxel_config):
        """Round shared-GS navigation inflation up to a centered native kernel."""
        if self._gaussian_surface is None or self.occupancy_resolution_m is None:
            return {}
        size = self.voxel_map.size.detach().cpu().numpy().astype(np.float64)
        margin = np.asarray(voxel_config.safety_margin, dtype=np.float64)
        if margin.shape not in ((), (3,)) or not np.isfinite(margin).all() or np.any(margin < 0):
            raise ValueError('invalid shared navigation safety margin')
        if getattr(self, 'safety_kernel_policy', 'ceil_v1') == 'half_cell_v1':
            reach = float(np.max(margin / size)) + .5
            radius = int(np.floor(reach))
            x, y, z = np.ogrid[-radius:radius+1, -radius:radius+1, -radius:radius+1]
            kernel = x*x + y*y + z*z <= reach*reach
            self.voxel_map.occ_structure_element = kernel
            return dict(safety_margin_m=margin.tolist(), safety_kernel_policy='half_cell_v1',
                safety_kernel_radius_cells=reach, safety_kernel_shape=list(kernel.shape),
                safety_kernel_cells=int(kernel.sum()), safety_kernel_axis_reach_m=(radius*size).tolist())
        radius = int(np.ceil(np.max(margin / size)))
        kernel = self.voxel_map._create_spherical_structuring_element(radius)
        x, y, z = np.ogrid[-radius:radius+1, -radius:radius+1, -radius:radius+1]
        expected = x*x + y*y + z*z <= radius*radius
        if kernel.dtype != np.bool_ or not np.array_equal(kernel, expected):
            raise ValueError('shared navigation safety kernel is not centered and symmetric')
        self.voxel_map.occ_structure_element = kernel
        return dict(safety_margin_m=margin.tolist(), safety_kernel_radius_cells=radius,
            safety_kernel_shape=list(kernel.shape), safety_kernel_axis_reach_m=(radius*size).tolist())

    def _new_native_stack(self) -> None:
        import torch
        from omegaconf import OmegaConf
        root = str(self.repo_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from mapping.camera_new_utils import SimpleCamera
        from mapping.renderability import PointMetrics, VoxelHashMap
        from mapping.voxel_map import VoxelMap
        from utils.operations import sample_image_grid

        # The released renderer and FibonacciSphere contain hardcoded CUDA
        # allocations. Do not pretend a CPU geometry test is native integration.
        if torch.device(self.device).type != "cuda":
            raise RuntimeError("released R3CON map/render stack requires CUDA; geometry helpers support CPU")
        cfg = OmegaConf.load(self.repo_root / "config" / "mapper" / "incremental.yaml")
        voxel_config = occupancy_voxel_config(cfg.voxel_map, self.occupancy_resolution_m)
        margin = self.safety_margin_m
        if margin is not None:
            # Navigation inflation from the platform-declared body radius instead of
            # R3CON's 0.3 m default (which, on 0.2 m voxels, closed an 0.8 m doorway).
            voxel_config.safety_margin = [margin] * 3
        grid_contract = occupancy_grid_contract(self.volume, voxel_config, self.occupancy_resolution_m)
        h, w = self.resolution
        normalized = native_intrinsic(self.intrinsics_px, self.resolution)
        self.intrinsic = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        xy, _ = sample_image_grid((int(h), int(w)), device=torch.device(self.device))
        self._xy_ray = xy.reshape(int(h * w), 1, 2)
        self.voxel_map = VoxelMap(voxel_config, self.volume, torch.device(self.device), None)
        if (self.voxel_map.dim.tolist() != grid_contract['dimensions']
                or not np.array_equal(self.voxel_map.size.detach().cpu().numpy(), np.asarray(grid_contract['effective_size_m'], dtype=np.float32))):
            raise ValueError('actual native occupancy grid differs from declared config')
        self.occupancy_grid = dict(grid_contract, safety_margin_m=np.atleast_1d(np.asarray(voxel_config.safety_margin, dtype=float)).tolist(),
            safety_margin_source='declared_body_radius' if margin is not None else 'native_mapper_config',
            actual_native_size_m=self.voxel_map.size.tolist(),
            actual_native_dimensions=self.voxel_map.dim.tolist(), surface_hash_size_m=self.voxel_size)
        self.occupancy_grid.update(self._prepare_navigation_margin(voxel_config))
        if self._gaussian_surface is None:
            self.hash_map = VoxelHashMap(self.voxel_size, device=self.device)
            self.metric_map = PointMetrics(Fx=float(normalized[0, 0]), device=self.device)
            scale_val = self.hash_map.scale_val
        else:
            from raum.planning.gaussian_surface import GaussianSurfaceAdapter
            self.hash_map = GaussianSurfaceAdapter(self._gaussian_surface, self.gravity_transform, self.device)
            self.metric_map = PointMetrics(Fx=float(normalized[0, 0]), device=self.device)
            self.metric_map.add_new_points(len(self.hash_map))
            scale_val = .866*self.voxel_size  # Camera construction only; GS contributor radius is disabled below.
            self.occupancy_grid.update(surface_hash_size_m=None, surface_representation='learned_gaussians')
        # Pass pixel focal lengths explicitly; SimpleCamera's fx<1 heuristic
        # would otherwise misread normalized fx>1 for narrower-FOV cameras.
        self.observer = SimpleCamera(width=int(w), height=int(h), fx=float(self.intrinsics_px[0, 0]), fy=float(self.intrinsics_px[1, 1]), scale_val=scale_val, tag="perspective", device=self.device)
        # Its default projection assumes the centered principal point. Native
        # ndc2Pix=((ndc+1)*size-1)/2 requires these shifts for OpenCV pixel K.
        self.observer.projectionMatrix[2, 0] = 2 * float(normalized[0, 2]) - 1
        self.observer.projectionMatrix[2, 1] = 2 * float(normalized[1, 2]) - 1
        self.sampler = SimpleCamera(width=int(w), height=int(w), scale_val=scale_val, tag="spherical", device=self.device)
        if self._gaussian_surface is not None:
            from raum.planning.gaussian_surface import GaussianCamera
            self.observer, self.sampler = GaussianCamera(self.observer), GaussianCamera(self.sampler)

    def dataframe(self, frame: EvidenceFrame, *, coded_depth=None) -> Dict[str, Any]:
        import torch
        depth = self.coded_depth(frame) if coded_depth is None else coded_depth
        return {
            "extrinsic": torch.as_tensor(frame.pose_c2w_cv, dtype=torch.float32, device=self.device),
            "intrinsic": self.intrinsic,
            "uv": self._xy_ray,
            "rgb": torch.as_tensor(frame.rgb.astype(np.float32) / 255., device=self.device).permute(2, 0, 1),
            "depth": torch.as_tensor(depth, device=self.device).unsqueeze(0),
            "depth_range": torch.tensor(self.depth_range, dtype=torch.float32, device=self.device),
        }

    def coded_depth(self, frame: EvidenceFrame) -> np.ndarray:
        if frame.source_id in getattr(self, '_parallax_unsupported', ()):
            return np.full(np.shape(frame.depth), -2., dtype=np.float32)  # neither surface nor free
        return depth_ray_codes(frame.depth, frame.static_weight, frame.uncertainty_observed,
                               self.variant, self.depth_range, rgb=frame.rgb, rgb_ray_policy=self.rgb_ray_policy, depth_valid=frame.depth_valid)

    def _check_deadline(self, deadline_monotonic_s: Optional[float], phase: str) -> None:
        if deadline_monotonic_s is None:
            return
        if not np.isfinite(deadline_monotonic_s):
            raise ValueError("mapping host deadline must be finite")
        now = time.monotonic()
        if now >= deadline_monotonic_s:
            self.diagnostics["deadline_exhaustion"] = dict(phase=phase, deadline_monotonic_s=deadline_monotonic_s,
                checked_monotonic_s=now, observed_overshoot_s=max(0., now - deadline_monotonic_s),
                scope="phase boundary; foreign native/CUDA work is noninterruptible")
            raise RuntimeError("R3CON map update deadline exhausted at " + phase
                + f" (deadline_monotonic_s={deadline_monotonic_s}, checked_monotonic_s={now}, remaining_s={deadline_monotonic_s - now})")

    def _get_visible_points(self, *args, **kwargs):
        from utils.operations import get_visible_points
        return get_visible_points(*args, **kwargs)

    def _mark_void_explored(self, frame: EvidenceFrame, dataframe) -> int:
        """Voxels in the frustum of exact-black pixels, up to the depth range: explored, not free."""
        import torch
        void = ~rgb_ray_support(frame.rgb, frame.depth.shape, self.rgb_ray_policy)
        if not void.any():
            return 0
        voxel = self.voxel_map
        depth = torch.full(frame.depth.shape, -2., dtype=torch.float32, device=self.device)
        depth[torch.as_tensor(void, device=self.device)] = float(self.depth_range[1])
        points_2d, points_depth = voxel._project_3d_points(dataframe["extrinsic"], dataframe["intrinsic"])
        passed, _ = voxel._get_frustum_mask(points_2d, points_depth, depth)
        passed = passed.view(-1) & voxel.unexplored_mask
        voxel.unexplored_mask[passed] = False
        return int(passed.sum())

    def _view_rays(self, posed_codes):
        """World rays of the retained views (native get_world_rays, per view) with depth codes.

        Poses and codes cross to the device in one copy each instead of two per view."""
        import torch
        from utils.operations import get_world_rays
        if not posed_codes:
            return []
        poses = torch.as_tensor(np.stack([pose for pose, _ in posed_codes]), dtype=torch.float32, device=self.device)
        codes = torch.as_tensor(np.stack([code for _, code in posed_codes]), dtype=torch.float32, device=self.device)
        views = []
        for extrinsic, code in zip(poses, codes):
            origins, directions = get_world_rays(self._xy_ray, extrinsic, self.intrinsic)
            views.append((origins.reshape(-1, 3), directions.reshape(-1, 3), code.reshape(-1)))
        return views

    def _derive_gaussian_occupancy(self, frames, views):
        """Replace the log-odds state by the Gaussian-derived one (same VoxelMap contract)."""
        import torch
        from raum.planning.gaussian_occupancy import gaussian_occupancy
        voxel = self.voxel_map
        started = time.perf_counter()
        lo, unexplored, counts = gaussian_occupancy(self.hash_map.points, self.hash_map.opacities, views,
            voxel.bbox[0].float(), voxel.size.float(), voxel.dim, depth_range=self.depth_range,
            min_gaussians=int(voxel.min_gaussian_per_voxel))
        voxel.voxel_lo = lo.to(dtype=voxel.voxel_lo.dtype, device=voxel.voxel_lo.device)
        voxel.unexplored_mask = unexplored.to(device=voxel.unexplored_mask.device)
        # metric_observed_v1 support: shortest observation distance per cell from the same rays (+inf: never).
        from raum.planning.gaussian_occupancy import observed_range
        if views:
            origins, directions, depth = (torch.cat(parts) for parts in zip(*views))
            voxel.observed_range = observed_range(origins, directions, depth, voxel.bbox[0].float(), voxel.size.float(),
                                                  voxel.dim, depth_range=self.depth_range).to(device=voxel.unexplored_mask.device)
            from raum.planning.gaussian_occupancy import observed_faces
            faces = observed_faces(origins, directions, depth, voxel.bbox[0].float(), voxel.size.float(), voxel.dim,
                                   depth_range=self.depth_range).to(device=voxel.unexplored_mask.device)
        else:
            voxel.observed_range = torch.full((int(torch.prod(voxel.dim)),), float('inf'), device=voxel.unexplored_mask.device)
            faces = torch.zeros(int(torch.prod(voxel.dim)), dtype=torch.uint8, device=voxel.unexplored_mask.device)
        occupied_cells = voxel.occ_mask.reshape(-1).to(device=voxel.observed_range.device)
        within = voxel.observed_range <= 6.
        # surface_gap faces_v1 support (2026-11-05): faces of occupied cells toward known free space not yet observed.
        from raum.planning.gaussian_occupancy import FREE_LO, gap_faces
        free_cells = (voxel.voxel_lo.reshape(-1) <= FREE_LO + 1e-6).to(device=occupied_cells.device) & ~occupied_cells
        voxel.gap_faces = gap_faces(occupied_cells, free_cells, faces.to(occupied_cells.device), voxel.dim)
        counts = dict(counts, occupied_observed_within_6m=int((occupied_cells & within).sum().item()),
                      occupied_never_within_6m=int((occupied_cells & ~within).sum().item()),
                      occupied_with_gap_faces=int((voxel.gap_faces != 0).sum().item()),
                      gap_faces=int(sum(int(((voxel.gap_faces >> f) & 1).sum().item()) for f in range(6))))
        if self.rgb_ray_policy == "exact_zero_observed_void_v1":
            for frame in frames:
                extrinsic = torch.as_tensor(frame.pose_c2w_cv, dtype=torch.float32, device=self.device)
                self._mark_void_explored(frame, dict(extrinsic=extrinsic, intrinsic=self.intrinsic))
        self._gaussian_occupancy = dict(counts, views=len(views), wall_s=time.perf_counter() - started)

    def _update_frame(self, frame: EvidenceFrame, *, coded_depth=None, metric=True, voxel=True,
                      metric_floor=None, metric_mask=None) -> Dict[str, int]:
        import torch
        from utils.operations import compute_valid_point_cloud
        timing = self._map_timing
        with timing.phase("frame_dataframe"):
            depth = self.coded_depth(frame) if coded_depth is None else coded_depth
            dataframe = self.dataframe(frame, coded_depth=depth)
        local_frame = self.local_obstacle_safety and frame is self._local_obstacle_frame
        if not (metric or local_frame or self._gaussian_surface is None):
            pcd = torch.empty((0, 3), device=self.device)
        else:
          with timing.phase("frame_point_cloud"):
            pcd = compute_valid_point_cloud(dataframe)
        # Native hash keys have a finite range with possible aliases beyond it.
        # Clip to the declared operational volume, then reject unsafe key ranges.
        with timing.phase("frame_surface_hash"):
            bounds = torch.as_tensor(self.volume, device=self.device)
            pcd = pcd[((pcd >= bounds[0]) & (pcd < bounds[1])).all(dim=1)]
            if self._gaussian_surface is None:
                coordinates = self.hash_map.voxelize_points(pcd)
                if ((coordinates < -self.hash_map.offset) | (coordinates >= self.hash_map.R - self.hash_map.offset)).any():
                    raise ValueError("estimated surface exceeds released R3CON hash coordinate range")
                self.hash_map.update(pcd)
                self.metric_map.add_new_points(self.hash_map.new_num_voxels)
        accepted = rejected = 0
        if metric and len(self.hash_map):
            with timing.phase("frame_render"):
                out = self.observer.render_simple(self.hash_map.points, self.hash_map.opacities, self.hash_map.scales, self.hash_map.rotations, dataframe["extrinsic"], self.hash_map.colors)
            with timing.phase("frame_contributor_gate"):
                # The exact CPU float32 operands already supplied to CUDA. Native
                # rendering does not mutate depth; avoid its redundant round trip.
                # A learned-surface adapter keeps the CPU float32 centres its device
                # tensor was created from (GaussianSurfaceAdapter.points_cpu), so no
                # per-view device-to-host copy of every Gaussian is needed.
                points_cpu = getattr(self.hash_map, 'points_cpu', None)
                if points_cpu is None or len(points_cpu) != len(self.hash_map.points):
                    points_cpu = self.hash_map.points.detach().cpu().numpy()
                contrib = out["contrib"].detach().cpu().numpy()
                mask = contributor_mask(points_cpu, contrib, out["pixel_contrib"].detach().cpu().numpy(), frame.pose_c2w_cv, depth)
                if metric_floor is not None:
                    # Backfill: this view already updated every Gaussian below the floor.
                    mask &= contrib >= metric_floor
                if metric_mask is not None:
                    # Moved-prefix backfill: only the reset and appended Gaussians (per-Gaussian bool).
                    mask &= metric_mask[contrib]
                accepted, rejected = int(mask.sum()), int((~mask).sum())
            if accepted:
                with timing.phase("frame_metric_update"):
                    gate = torch.as_tensor(mask, device=self.device)
                    out = dict(out, contrib=out["contrib"][gate], pixel_contrib=out["pixel_contrib"][gate])
                    data = self._get_visible_points(out, dataframe["rgb"], dataframe["extrinsic"], self.hash_map.points)
                    self.metric_map.update_all(data)
        if voxel:
            with timing.phase("frame_voxel_update"):
                self.voxel_map.update(dataframe)
            if self.rgb_ray_policy == "exact_zero_observed_void_v1":
                with timing.phase("frame_void_explored"):
                    self._mark_void_explored(frame, dataframe)
        if self.local_obstacle_safety and frame is self._local_obstacle_frame:
            with timing.phase('local_obstacle_endpoint_extract'):
                origin = self.voxel_map.bbox[0].detach().cpu().numpy()
                size = self.voxel_map.size.detach().cpu().numpy()
                dim = self.voxel_map.dim.detach().cpu().numpy()
                hit_ids = surface_hit_cell_ids(pcd, origin, size, dim)
            with timing.phase('local_obstacle_descriptor_copy'):
                self.raw_obstacles = local_obstacle_observation(frame, depth, hit_ids,
                    self.intrinsics_px, origin, size, dim)
        return {"metric_accepted": accepted, "metric_rejected": rejected, "surface_points": int(len(pcd))}

    RENDER_STATE = ('counts', 'color_mean', 'color_M2', 'keys_exist', 'write_ptr', 'min_dists')
    RENDER_PREFIX_MOVE_M = .05      # a rescale or gravity change moves old Gaussians far more
    # BA moves recent keyframes by a few mm; renderability bins/distances are insensitive to that.
    RENDER_VIEW_POSE_M, RENDER_VIEW_POSE_DEG = .02, 1.
    RENDER_BACKFILL_VIEWS = 8
    # RAUM_MAP_RENDER_INCREMENTAL=2: instead of vetoing reuse, prefix
    # Gaussians that moved more than RENDER_RESET_MOVE_M get fresh render state and are backfilled like
    # appended ones, from at most RENDER_RESET_BACKFILL_VIEWS retained views.
    RENDER_RESET_MOVE_M = .05
    RENDER_RESET_BACKFILL_VIEWS = 8

    def _render_prefix_plan(self, frames, prior, dedup_ids, dedup, moved_reset=False):
        """Decide whether renderability can merge new views into the previous state.

        Reuse requires the same gauge, the previous Gaussians as an exact birth
        prefix that moved < 5 cm, and unchanged poses for already processed views.
        Otherwise this is a full rebuild over the usual deduplicated views.
        moved_reset: prefix Gaussians that moved > RENDER_RESET_MOVE_M are reset to
        fresh state and backfilled with the appended ones instead of forcing a rebuild.
        """
        import torch
        birth = self.hash_map.birth_source_indices
        plan = dict(reuse=False, reason=None, prior_count=None, count=len(birth), appended=None,
                    prefix_move_max_m=None, prefix_move_p99_m=None, view_pose_change_max_m=None,
                    floor=None, new_view_count=None, backfill_count=0, processed_view_count=None,
                    metric_ids=dedup_ids, backfill=[])
        moved = None
        if moved_reset:
            plan.update(mode=2, moved_count=None, reset_move_m=self.RENDER_RESET_MOVE_M,
                        backfill_cap=self.RENDER_RESET_BACKFILL_VIEWS, rendered_view_count=None)
        if prior is None:
            plan['reason'] = 'no_prior_state'
        elif tuple(prior['gauge']) != tuple(getattr(self, 'render_gauge', ())):
            plan['reason'] = 'gauge_changed'
        elif prior['count'] > len(birth) or not torch.equal(birth[:prior['count']], prior['birth']):
            plan['reason'] = 'surface_not_append_only'
        else:
            n = prior['count']
            move = torch.linalg.norm(self.hash_map.points[:n] - prior['points'], dim=1)
            plan.update(prior_count=n, appended=len(birth) - n)
            if n:
                plan['prefix_move_max_m'] = float(move.max())
                plan['prefix_move_p99_m'] = float(move.kthvalue(max(1, int(.99 * n))).values)
            change = 0.
            for frame in frames:
                pose = prior['views'].get(frame.source_id)
                if pose is not None:
                    translation, rotation = pose_delta(pose, frame.pose_c2w_cv)
                    change = max(change, translation)
                    if translation > self.RENDER_VIEW_POSE_M or rotation > self.RENDER_VIEW_POSE_DEG:
                        plan.update(view_pose_change_max_m=change, reason='processed_view_pose_changed')
                        break
            else:
                plan['view_pose_change_max_m'] = change
                if moved_reset:
                    # Only the prefix move can fail here: reset the moved Gaussians, keep the rest.
                    moved = torch.nonzero(move > self.RENDER_RESET_MOVE_M).flatten()
                    plan.update(reuse=True, moved_count=int(len(moved)))
                    if len(moved):
                        plan['reason'] = 'moved_prefix_reset'
                    else:
                        moved = None
                elif n and plan['prefix_move_max_m'] > self.RENDER_PREFIX_MOVE_M:
                    plan['reason'] = 'surface_prefix_moved'
                else:
                    plan['reuse'] = True
        if not plan['reuse']:
            ids = dedup_ids if dedup_ids is not None else {frame.source_id for frame in frames}
            plan['_views'] = {frame.source_id: frame.pose_c2w_cv.copy() for frame in frames if frame.source_id in ids}
            plan['_partial'] = set()
            plan['processed_view_count'] = len(plan['_views'])
            if moved_reset:
                plan['rendered_view_count'] = len(plan['_views'])
            return plan
        self._restore_render_state(prior, moved)
        views, partial = dict(prior['views']), set(prior.get('partial', ()))
        limits = tuple(map(float, dedup.split(','))) if dedup else None
        new = []
        for frame in frames:
            # A backfilled near-duplicate already updated some Gaussians; a later
            # full pass would add conflicting second observations of them.
            if frame.source_id in views or frame.source_id in partial:
                continue
            if limits is not None and any(views_close(frame.pose_c2w_cv, pose, *limits) for pose in views.values()):
                continue
            views[frame.source_id] = frame.pose_c2w_cv.copy()
            new.append(frame.source_id)
        plan.update(metric_ids=set(new), new_view_count=len(new), floor=prior['count'],
                    processed_view_count=len(views), _views=views, _partial=partial)
        if moved is not None:
            # Backfill views update only the reset and the appended Gaussians.
            reset = moved.detach().cpu().numpy()
            update = np.zeros(len(birth), dtype=bool)
            update[reset] = True
            update[prior['count']:] = True
            plan.update(_update_mask=update, _reset_indices=reset)
        if plan['appended'] or moved is not None:
            plan['backfill'] = (self._backfill_views(frames, set(new), prior['count']) if not moved_reset else
                self._backfill_views(frames, set(new), prior['count'], moved=moved, limit=self.RENDER_RESET_BACKFILL_VIEWS))
            plan['backfill_count'] = len(plan['backfill'])
            partial.update(frame.source_id for frame in plan['backfill'] if frame.source_id not in views)
        if moved_reset:
            plan['rendered_view_count'] = len(new) + plan['backfill_count']
        return plan

    def _restore_render_state(self, prior, reset=None):
        """Previous rows for the prefix and fresh rows for the appended Gaussians;
        reset (prefix indices) also get fresh rows, exactly a new Gaussian's state."""
        import torch
        n = prior['count']
        for name in self.RENDER_STATE:
            old, fresh = prior['metric'][name], getattr(self.metric_map, name)
            value = torch.cat([old.clone(), fresh[n:].to(old.dtype)])
            if reset is not None:
                value[reset] = fresh[reset].to(old.dtype)
            setattr(self.metric_map, name, value)

    def _backfill_views(self, frames, rendered, floor, sample=1024, *, moved=None, limit=None):
        """Retained views not rendered in full this build that see the appended
        Gaussians (earlier views and new near-duplicates), most covering first.
        moved: also score on these (reset) prefix Gaussians; limit: the view cap."""
        import torch
        points = self.hash_map.points[floor:]
        if moved is not None:
            points = torch.cat([self.hash_map.points[moved], points])
        points = points.detach().cpu().numpy()
        if len(points) > sample:
            points = points[np.linspace(0, len(points) - 1, sample).astype(int)]
        h, w = self.resolution
        K = self.intrinsics_px
        scored = []
        for frame in frames:
            if frame.source_id in rendered:
                continue
            c2w = np.asarray(frame.pose_c2w_cv, dtype=float)
            camera = (points - c2w[:3, 3]) @ c2w[:3, :3]
            z = camera[:, 2]
            front = (z > .1) & (z < self.depth_range[1])
            u = K[0, 0] * camera[:, 0] / np.where(front, z, 1.) + K[0, 2]
            v = K[1, 1] * camera[:, 1] / np.where(front, z, 1.) + K[1, 2]
            count = int((front & (u >= 0) & (u < w) & (v >= 0) & (v < h)).sum())
            if count and count >= max(min(5, len(points)), .01 * len(points)):
                scored.append((count, frame.time_s, frame))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [frame for _, _, frame in scored[:self.RENDER_BACKFILL_VIEWS if limit is None else limit]]

    def _render_prefix_commit(self, plan):
        return dict(gauge=tuple(getattr(self, 'render_gauge', ())), count=len(self.hash_map),
                    birth=self.hash_map.birth_source_indices, points=self.hash_map.points,
                    metric={name: getattr(self.metric_map, name) for name in self.RENDER_STATE},
                    views=plan.pop('_views'), partial=plan.pop('_partial'))

    def _render_incremental_check(self, frames, dedup, deadline_monotonic_s):
        """Diagnostic only: recompute renderability from scratch and compare."""
        import torch
        kept = self.metric_map
        fresh = copy.copy(kept)
        for name in self.RENDER_STATE:
            value = getattr(kept, name)
            if name == 'keys_exist':
                setattr(fresh, name, torch.full_like(value, -1))
            elif name == 'min_dists':
                setattr(fresh, name, torch.full_like(value, float('inf')))
            else:
                setattr(fresh, name, torch.zeros_like(value))
        fresh.update_all = type(kept).update_all.__get__(fresh)
        ids = ({frame.source_id for frame in dedup_views(frames, *map(float, dedup.split(',')))}
               if dedup else {frame.source_id for frame in frames})
        self.metric_map = fresh
        try:
            with torch.no_grad():
                for frame in frames:
                    if frame.source_id in ids:
                        self._check_deadline(deadline_monotonic_s, "before_check:" + frame.source_id)
                        R3ConEvidence._update_frame(self, frame, coded_depth=self.coded_depth(frame), voxel=False)
        finally:
            self.metric_map = kept
        seen_a, seen_b = kept.counts > 0, fresh.counts > 0
        both = seen_a & seen_b
        bins_a, bins_b = kept.write_ptr.float(), fresh.write_ptr.float()
        return dict(seen_incremental=int(seen_a.sum()), seen_full=int(seen_b.sum()), seen_both=int(both.sum()),
                    bins_mean_incremental=float(bins_a[both].mean()) if both.any() else None,
                    bins_mean_full=float(bins_b[both].mean()) if both.any() else None,
                    min_dist_median_ratio=float((kept.min_dists[both] / fresh.min_dists[both]).median()) if both.any() else None)

    def rebuild(self, snapshot: Mapping[str, Any], deadline_monotonic_s: Optional[float] = None) -> Dict[str, Any]:
        """Replace all native geometry using each retained source exactly once."""
        import torch
        started = time.perf_counter()
        self._map_timing = timing = PhaseRecorder()
        old_ids = set(self.frames)
        self._check_deadline(deadline_monotonic_s, "before_prepare")
        frames = timing.call("prepare_snapshot", self.prepare_snapshot, snapshot)
        # Renderability uses the newest
        # frame per viewpoint; occupancy replays every frame in order but reuses
        # the log-odds state of an unchanged prefix (pose/depth/static weight).
        dedup = os.environ.get('RAUM_MAP_VIEW_DEDUP')
        metric_ids = ({frame.source_id for frame in dedup_views(frames, *map(float, dedup.split(',')))}
                      if dedup else None)
        parallax = os.environ.get('RAUM_MAP_PARALLAX_M')
        self._parallax_unsupported = parallax_unsupported(frames, float(parallax)) if parallax else frozenset()
        gaussian = self.occupancy_source == 'gaussian_v1'
        incremental = os.environ.get('RAUM_MAP_INCREMENTAL') == '1' and not gaussian
        keys = ([(frame_key(frame), frame.source_id in self._parallax_unsupported) for frame in frames]
                if incremental else None)
        prefix_cache, self.voxel_prefix_out = getattr(self, 'voxel_prefix_cache', None), None
        self._gaussian_surface = snapshot.get('gaussian_surface')
        if gaussian and self._gaussian_surface is None:
            raise ValueError('gaussian_v1 occupancy requires the learned Gaussian surface')
        self._local_obstacle_frame = frames[-1] if self.local_obstacle_safety and frames else None
        if self.local_obstacle_safety:
            self.raw_obstacles = None
        self._check_deadline(deadline_monotonic_s, "before_native_reset")
        timing.call("new_native_stack", self._new_native_stack)
        self._check_deadline(deadline_monotonic_s, "after_native_reset")
        # Incremental renderability: the learned surface is append-only
        # and old Gaussians barely move, so renderability merges only new views.
        render_plan, self.render_prefix_out, self.render_reset_indices = None, None, None
        if not self.renderability:
            metric_ids = frozenset()
        # '1': any prefix move > RENDER_PREFIX_MOVE_M vetoes reuse; '2': moved-prefix reset.
        render_mode = os.environ.get('RAUM_MAP_RENDER_INCREMENTAL')
        if render_mode in ('1', '2') and self._gaussian_surface is not None and self.renderability:
            render_plan = timing.call('render_prefix_plan', self._render_prefix_plan, frames,
                                      getattr(self, 'render_prefix_cache', None), metric_ids, dedup,
                                      **({'moved_reset': True} if render_mode == '2' else {}))
            metric_ids = render_plan.pop('metric_ids')
        reuse, save_at = 0, None
        check = incremental and os.environ.get('RAUM_MAP_INCREMENTAL_CHECK') == '1'
        if check:
            initial = (self.voxel_map.voxel_lo.clone(), self.voxel_map.unexplored_mask.clone())
        if incremental:
            grid = (tuple(self.voxel_map.dim.tolist()), tuple(self.voxel_map.size.tolist()),
                    tuple(self.voxel_map.bbox[0].tolist()))
            cached = prefix_cache['keys'] if prefix_cache is not None and prefix_cache['grid'] == grid else None
            if cached and keys[:len(cached)] == cached:
                reuse = len(cached)
                self.voxel_map.voxel_lo = prefix_cache['voxel_lo'].clone()
                self.voxel_map.unexplored_mask = prefix_cache['unexplored'].clone()
            save_at = max(0, len(frames) - 24)
            if save_at <= reuse:
                self.voxel_prefix_out = prefix_cache if reuse else None
        totals = {"metric_accepted": 0, "metric_rejected": 0, "surface_points": 0,
                  "unknown_weight_pixels": 0, "rejected_weight_pixels": 0, "valid_depth_pixels": 0,
                  "unknown_ray_pixels": 0, "out_of_range_ray_pixels": 0, "static_surface_pixels": 0,
                  "rgb_supported_pixels": 0, "unsupported_rgb_pixels": 0, "rgb_unknown_valid_depth_pixels": 0,
                  "unsupported_previous_surface_pixels": 0, "unsupported_previous_free_ray_pixels": 0}
        with torch.no_grad():
            views = []
            for index, frame in enumerate(frames):
                metric = metric_ids is None or frame.source_id in metric_ids
                voxel = index >= reuse and not gaussian
                if gaussian:
                    codes = timing.call("frame_depth_codes", self.coded_depth, frame)
                    views.append((frame.pose_c2w_cv, codes))  # rays are made in one batch below
                if incremental and index == save_at and save_at > reuse:
                    self.voxel_prefix_out = dict(keys=keys[:save_at], grid=grid,
                        voxel_lo=self.voxel_map.voxel_lo.clone(), unexplored=self.voxel_map.unexplored_mask.clone())
                # gaussian_v1 still passes the latest frame for its local obstacle endpoints.
                local = gaussian and frame is self._local_obstacle_frame
                if not (metric or voxel or local):
                    continue
                self._check_deadline(deadline_monotonic_s, "before_frame:" + frame.source_id)
                if not gaussian:
                    codes = timing.call("frame_depth_codes", self.coded_depth, frame)
                flags = {} if metric and voxel else dict(metric=metric, voxel=voxel)
                update = timing.call("frame_update", self._update_frame, frame, coded_depth=codes, **flags)
                self._check_deadline(deadline_monotonic_s, "after_frame:" + frame.source_id)
                for key, value in update.items():
                    totals[key] += value
                valid = np.isfinite(frame.depth) & (frame.depth > 0)
                totals["valid_depth_pixels"] += int(valid.sum())
                supported = frame.rgb_supported
                totals["rgb_supported_pixels"] += int(supported.sum())
                totals["unsupported_rgb_pixels"] += int((~supported).sum())
                totals["rgb_unknown_valid_depth_pixels"] += int((valid & ~supported).sum())
                valid &= supported
                totals["unknown_weight_pixels"] += int(valid.sum()) if not frame.uncertainty_observed else int((valid & ~np.isfinite(frame.static_weight)).sum())
                totals["rejected_weight_pixels"] += int((valid & np.isfinite(frame.static_weight) & (frame.static_weight < .5)).sum()) if frame.uncertainty_observed else 0
                previous_codes = codes if self.rgb_ray_policy == "none" else depth_ray_codes(
                    frame.depth, frame.static_weight, frame.uncertainty_observed, self.variant, self.depth_range)
                totals["unsupported_previous_surface_pixels"] += int(((previous_codes > 0) & ~supported).sum())
                totals["unsupported_previous_free_ray_pixels"] += int(((previous_codes == -1) & ~supported).sum())
                totals["unknown_ray_pixels"] += int((codes == -2).sum())
                totals["out_of_range_ray_pixels"] += int((codes == -1).sum())
                totals["static_surface_pixels"] += int((codes > 0).sum())
        if gaussian:
            self._check_deadline(deadline_monotonic_s, "before_gaussian_occupancy")
            with torch.no_grad():
                with timing.phase("frame_rays"):
                    views = self._view_rays(views)
                with timing.phase("gaussian_occupancy"):
                    self._derive_gaussian_occupancy(frames, views)
        if render_plan is not None:
            # Moved-prefix reset: the backfill updates a per-Gaussian mask (reset + appended).
            update_mask = render_plan.pop('_update_mask', None)
            self.render_reset_indices = render_plan.pop('_reset_indices', None)
            bound = (dict(metric_floor=render_plan['floor']) if update_mask is None
                     else dict(metric_mask=update_mask))
            with torch.no_grad():
                for frame in render_plan.pop('backfill'):
                    self._check_deadline(deadline_monotonic_s, "before_backfill:" + frame.source_id)
                    codes = timing.call("frame_depth_codes", self.coded_depth, frame)
                    update = timing.call("frame_backfill", self._update_frame, frame, coded_depth=codes,
                                         metric=True, voxel=False, **bound)
                    for key in ("metric_accepted", "metric_rejected"):
                        totals[key] += update[key]
            self.render_prefix_out = timing.call('render_prefix_commit', self._render_prefix_commit, render_plan)
            if os.environ.get('RAUM_MAP_RENDER_INCREMENTAL_CHECK') == '1' and render_plan['reuse']:
                render_plan['check'] = timing.call('render_incremental_check', self._render_incremental_check,
                                                   frames, dedup, deadline_monotonic_s)
        self._check_deadline(deadline_monotonic_s, "before_ledger")
        incremental_check = None
        if check and reuse:
            # Verification only: replay every frame from the empty grid and compare.
            kept = (self.voxel_map.voxel_lo, self.voxel_map.unexplored_mask)
            self.voxel_map.voxel_lo, self.voxel_map.unexplored_mask = initial[0].clone(), initial[1].clone()
            with torch.no_grad():
                for frame in frames:
                    replayed = self.dataframe(frame, coded_depth=self.coded_depth(frame))
                    self.voxel_map.update(replayed)
                    if self.rgb_ray_policy == "exact_zero_observed_void_v1":
                        self._mark_void_explored(frame, replayed)
            incremental_check = dict(lo_equal=bool(torch.equal(kept[0], self.voxel_map.voxel_lo)),
                unexplored_equal=bool(torch.equal(kept[1], self.voxel_map.unexplored_mask)),
                lo_max_abs=float((kept[0] - self.voxel_map.voxel_lo).abs().max()))
            self.voxel_map.voxel_lo, self.voxel_map.unexplored_mask = kept
        # Only the planner's return variant reads the ledger (base_planner: eligible /
        # opportunity / entries under variant == "return"); with return_ledger=False
        # it is not reconciled and diagnostics has no 'ledger' key (loop-speed C6).
        ledger = (timing.call("ledger_reconcile", self.ledger.reconcile, frames, self.intrinsics_px)
                  if self.return_ledger else None)
        self._check_deadline(deadline_monotonic_s, "after_ledger")
        if frames and not self.local_obstacle_safety:
            newest = frames[-1]
            self.raw_obstacles = {"source_id": newest.source_id, "time_s": newest.time_s, "pose_c2w_cv": newest.pose_c2w_cv.copy(),
                "depth": (newest.depth.copy() if self.rgb_ray_policy == "none" else self.coded_depth(newest)),
                "depth_encoding": ("measured_camera_z_meters" if self.rgb_ray_policy == "none" else "native_surface_positive_free_-1_unknown_-2"),
                "rgb_ray_policy": self.rgb_ray_policy, "intrinsics_px": self.intrinsics_px.copy()}
        elif not frames:
            self.raw_obstacles = None
        if self.local_obstacle_safety and frames and self.raw_obstacles is None:
            raise ValueError('latest local obstacle observation was not captured')
        # Preserve the original completion barrier; phase instrumentation adds none.
        timing.call("native_completion_barrier", torch.cuda.synchronize, torch.device(self.device))
        self._check_deadline(deadline_monotonic_s, "after_native_synchronize")
        self.diagnostics = dict(totals, snapshot_id=snapshot.get("snapshot_id"), map_revision=snapshot.get("map_revision"),
                                variant=self.variant, rgb_ray_policy=self.rgb_ray_policy, deadline_monotonic_s=deadline_monotonic_s,
                                history_size=len(frames), source_ids=[frame.source_id for frame in frames],
                                voxel_prefix_reused=reuse, incremental_check=incremental_check, parallax_unsupported_frames=len(self._parallax_unsupported), metric_frame_count=len(frames) if metric_ids is None else len(metric_ids),
                                source_times_s=[frame.time_s for frame in frames], render_incremental=render_plan,
                                removed_count=len(old_ids - set(self.frames)), metric_transition=not self._previous_metric_initialized,
                                map_points=len(self.hash_map), current_pose_time_s=self.current_pose_time_s,
                                current_pose_age_s=float(snapshot["input_watermark_s"]) - self.current_pose_time_s,
                                volume_frame="gravity_aligned_estimator",
                                **({} if ledger is None else dict(ledger=ledger)),
                                rebuild_wall_s=time.perf_counter() - started)
        self.diagnostics["map_phase_timing"] = dict(phases=timing.receipt()["phases"],
            native_kernel_spans=False, nested_wall_spans=True, added_cuda_synchronizations=0)
        if self.occupancy_grid is not None:
            self.diagnostics['occupancy_grid'] = copy.deepcopy(self.occupancy_grid)
        if gaussian:
            self.diagnostics['occupancy_source'] = dict(policy='gaussian_v1', **self._gaussian_occupancy)
        if getattr(self, '_ray_depth_receipt', None) is not None:
            self.diagnostics['ray_depth'] = dict(self._ray_depth_receipt)
        if self._gaussian_surface is not None:
            self.diagnostics.update(surface_representation='learned_gaussians',
                metric_source_count=len(frames), contributor_semantics='first_front_alpha_qualified_screen_pixel')
        self._previous_metric_initialized = True
        return self.diagnostics.copy()
