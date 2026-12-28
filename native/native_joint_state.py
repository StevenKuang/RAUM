"""Immutable CPU publications from a completed, foreground-only Estimator track.

This serializes retained estimates, not a Gaussian reconstruction. Native owners
must synchronize and detach all tensors before invoking this module.
"""
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

SCHEMA = 'raum_joint_components_v1'
SCHEMA_V2 = 'raum_joint_components_v2'
STRICT_POLICY = 'strict_positive_v1'
UNKNOWN_POLICY = 'native_zero_disparity_unknown_v1'
SOLVER_BOUNDS_POLICY = 'native_solver_bounds_unknown'
UNKNOWN_POLICIES = (UNKNOWN_POLICY, SOLVER_BOUNDS_POLICY)

def validate_depth_validity(depth, mask, policy=UNKNOWN_POLICY):
    if mask.dtype != np.bool_ or mask.shape != depth.shape or not np.isfinite(depth).all() or np.any(depth < 0) or not np.array_equal(mask, depth > 0) or np.any(np.signbit(depth[~mask])):
        raise ValueError('invalid exact estimated depth validity mask')
    if policy == SOLVER_BOUNDS_POLICY:
        with np.errstate(over='ignore', divide='ignore'):
            disparity = np.reciprocal(depth[mask])
        if np.any(disparity <= np.float32(.001)) or np.any(disparity >= 10):
            raise ValueError('solver-saturated depth must be unknown')


def disparity_depth(disparity, policy=STRICT_POLICY):
    """Publish camera-z and validity without changing native solver buffers."""
    disparity = np.asarray(disparity)
    if policy not in (STRICT_POLICY,) + UNKNOWN_POLICIES:
        raise ValueError('unsupported depth validity policy')
    if disparity.dtype.kind != 'f' or not np.isfinite(disparity).all() or np.any(disparity < 0):
        raise FloatingPointError('nonfinite or negative native disparity')
    valid = disparity > 0
    if policy == STRICT_POLICY and not valid.all():
        raise FloatingPointError('nonpositive native disparity')
    if policy == SOLVER_BOUNDS_POLICY:
        valid &= (disparity > np.float32(.001)) & (disparity < 10)
    depth = np.zeros_like(disparity)
    with np.errstate(over='ignore', divide='ignore'):
        np.divide(1., disparity, out=depth, where=valid)
    if not np.isfinite(depth).all():
        raise FloatingPointError('native disparity depth overflow')
    return depth, valid

BOUNDARY = 'completed_track_cuda_sync_pgba_off_mapping_off'
GAUSSIAN_BOUNDARY = 'completed_track_cuda_sync_pgba_off_shared_mapping'
CONTENT_AUDIT_POLICIES = ('full', 'content_once', 'shared_memory_v1')
# shared_memory_v1: publications live in RAM (tmpfs under SHARED_MEMORY_ROOT) as raw npy
# arrays that readers memory-map; components are write-once and identified by
# source/name/revision instead of a content hash, and descriptor paths are relative
# to the publication root so the run's archive (archive_shared_memory) stays readable.
SHARED_MEMORY_ROOT = Path('/dev/shm/raum-joint-state')


def shared_memory_root(episode_id):
    return SHARED_MEMORY_ROOT / episode_id / 'joint_state'
PERSISTENCE_POLICIES = ('per_publication', 'end_of_run')
COMPONENT_CACHE_BYTES = 64 * 1024 * 1024
COMPONENTS = ('pose_c2w_cv', 'prepared_rgb', 'depth', 'static_weight', 'intrinsics_px')
# Mapping.publish_surface_depth (2026-11-08, depth_video.surface_depth_publication): two more components per
# keyframe, published in the same full inventories and revised the way depth is (an array whose bytes changed
# gets the publication's revision): surface_depth (float32 [h, w] MoGe camera-z metres on the native 1/8 grid,
# 0 = unknown) and surface_valid (bool [h, w], the suppression mask). A keyframe no mapping dispatch has scaled
# yet carries a placeholder (all 0 / False, surface_depth_state 'pending'); once scaled, the exact arrays
# ('exact'). The manifest declares the publication (surface_depth_publication, with counts). A publisher
# without the option is byte-identical to before: no component, no record field, no manifest field.
SURFACE_COMPONENTS = ('surface_depth', 'surface_valid')
SURFACE_DEPTH_POLICY = 'moge_surface_v1'
SURFACE_DEPTH_STATES = ('pending', 'exact')


def validate_surface_depth(depth, valid, state):
    if state not in SURFACE_DEPTH_STATES:
        raise ValueError('invalid surface depth state')
    if (depth.ndim != 2 or depth.dtype.kind != 'f' or valid.dtype != np.bool_ or valid.shape != depth.shape
            or not np.isfinite(depth).all() or np.any(depth < 0) or not np.array_equal(valid, depth > 0)
            or np.any(np.signbit(depth[~valid]))):
        raise ValueError('invalid published surface depth/validity')
    if state == 'pending' and valid.any():
        raise ValueError('pending surface depth must be a placeholder')


def surface_depth_declaration(mapping_config):
    """The manifest's surface_depth_publication (the publisher adds the counts): what the two arrays are."""
    support = mapping_config.get('seed_support_policy', 'none')
    return dict(policy=SURFACE_DEPTH_POLICY, components=list(SURFACE_COMPONENTS), states=list(SURFACE_DEPTH_STATES),
        depth_kind='moge2_full_resolution_camera_z_scaled_as_mapped_centre_sample_8i_plus_3_v1',
        surface_depth_source=mapping_config.get('surface_depth_source'),
        scale='the scale of the keyframe at its newest mapping dispatch (moge_supported_scales or moge_median_scales)',
        suppression=dict(moge_scale_required=True,
            surface_moge_agreement=mapping_config.get('surface_moge_agreement'),
            surface_moge_support=mapping_config.get('surface_moge_support'),
            seed_support_policy=support,
            seed_support_max_rel_sigma=float(mapping_config.get('seed_support_max_rel_sigma', .25)) if support != 'none' else None,
            static_weight='separate component, not folded in'))


def source_order(source_id):
    return (0, source_id) if isinstance(source_id, int) else (1, source_id)


def validate_pose(pose):
    pose = np.asarray(pose)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('pose must be finite 4x4 SE(3)')
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4, rtol=0)):
        raise ValueError('pose must be a valid SE(3) transform')


def _valid_source(source_id):
    return isinstance(source_id, (str, int)) and not isinstance(source_id, bool)


INITIALIZATION_STATUSES = ('pending', 'accepted', 'rejected', 'failed')


def validate_initialization(value, metric_initialized):
    """Optional `initialization` manifest field (init_gate_v1 contract): status/attempts/last_attempt/
    next_attempt_after_s; `accepted` exactly when the metric flag is set; absent stays valid (older natives)."""
    if value is None:
        return
    if (not isinstance(value, dict) or set(value) != {'status', 'attempts', 'last_attempt', 'next_attempt_after_s'}
            or value['status'] not in INITIALIZATION_STATUSES
            or type(value['attempts']) is not int or value['attempts'] < 0
            or (value['status'] == 'accepted') != bool(metric_initialized)
            or (value['status'] in ('pending', 'accepted', 'failed') and value['next_attempt_after_s'] is not None and value['status'] != 'pending')
            or (value['last_attempt'] is not None and not isinstance(value['last_attempt'], dict))):
        raise ValueError('invalid initialization metadata')
    rearm = value['next_attempt_after_s']
    if rearm is not None and (isinstance(rearm, bool) or not isinstance(rearm, (int, float)) or not math.isfinite(rearm) or rearm < 0):
        raise ValueError('invalid initialization re-arm time')


def _array_key(array):
    return hashlib.sha256(str(array.dtype).encode() + repr(array.shape).encode() + array.tobytes()).hexdigest()


class ComponentPublisher:
    """One writer, immutable per-component files and atomic full inventories.

    publish(metadata, keyframes) takes keyframe dictionaries with legacy metadata
    and an ``arrays`` dictionary holding all five detached numpy components.
    Failed writes are preserved but never exposed as committed manifests.
    """
    def __init__(self, root, episode_id, *, depth_validity_policy=STRICT_POLICY, gaussian_surface=False, content_audit_policy='full', persistence_policy='per_publication', surface_depth=False):
        if type(gaussian_surface) is not bool:
            raise ValueError('gaussian_surface must be a boolean')
        if type(surface_depth) is not bool:
            raise ValueError('surface_depth must be a boolean')
        if surface_depth and not gaussian_surface:
            raise ValueError('surface depth publication requires the Gaussian surface')
        self.surface_depth = surface_depth
        if content_audit_policy not in CONTENT_AUDIT_POLICIES:
            raise ValueError('unsupported content audit policy')
        if type(persistence_policy) is not str or persistence_policy not in PERSISTENCE_POLICIES:
            raise ValueError('unsupported persistence policy')
        self.persistence_policy = persistence_policy
        self.content_audit_policy = content_audit_policy
        self.gaussian_surface = gaussian_surface
        if depth_validity_policy not in (STRICT_POLICY,) + UNKNOWN_POLICIES:
            raise ValueError('unsupported depth validity policy')
        self.depth_validity_policy = depth_validity_policy
        self.schema = SCHEMA_V2 if depth_validity_policy in UNKNOWN_POLICIES else SCHEMA
        self.components = (COMPONENTS + (('depth_valid',) if depth_validity_policy in UNKNOWN_POLICIES else ())
                           + (SURFACE_COMPONENTS if surface_depth else ()))
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError('episode_id must be a nonempty string')
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.episode_id, self.revision = episode_id, 0
        self.previous, self.identities, self._cache = {}, {}, {}
        if any((self.root / 'manifests').glob('*.json')):
            raise ValueError('publisher root already has committed manifests')

    def _shared_component(self, source_index, name, array, revision):
        # Write-once raw npy in RAM; the (source, component, revision) name is the identity.
        relative = Path('components') / ('source_%08d' % source_index) / name / ('r%08d.npy' % revision)
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.partial')
        with temporary.open('xb') as output:
            np.save(output, np.ascontiguousarray(array), allow_pickle=False)
        os.replace(temporary, path)
        return dict(revision=revision, identity='%d:%s:%d' % (source_index, name, revision), path=str(relative),
                    dtype=str(array.dtype), shape=list(array.shape))

    def _component(self, source_index, name, array, revision, cache=None):
        if self.content_audit_policy == 'shared_memory_v1':
            return self._shared_component(source_index, name, array, revision)
        cache = self._cache if cache is None else cache
        key = (source_index, name, _array_key(array))
        if key in cache:
            descriptor = cache[key]
            if hashlib.sha256(Path(descriptor['path']).read_bytes()).hexdigest() != descriptor['sha256']:
                raise ValueError('committed component bytes changed')
            descriptor = copy.deepcopy(descriptor)
            prior = next((record['components'][name] for record in self.previous.values()
                          if record['source_index'] == source_index), None)
            if prior is not None and prior['sha256'] == descriptor['sha256']:
                return copy.deepcopy(prior)
            descriptor['revision'] = revision
            return descriptor
        stream = io.BytesIO()
        np.save(stream, array, allow_pickle=False)
        data = stream.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        directory = self.root / 'components' / ('source_%08d' % source_index) / name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (digest + '.npy')
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('existing content-addressed component bytes changed')
        else:
            # Atomic creation; never replace an existing immutable component.
            with tempfile.NamedTemporaryFile(dir=directory, prefix='.partial-', delete=False) as output:
                output.write(data)
                output.flush()
                if self.persistence_policy == 'per_publication':
                    os.fsync(output.fileno())
                temporary = Path(output.name)
            try:
                os.link(temporary, path)
            finally:
                temporary.unlink()
        descriptor = dict(revision=revision, sha256=digest, path=str(path),
                          dtype=str(array.dtype), shape=list(array.shape))
        cache[key] = descriptor
        return copy.deepcopy(descriptor)

    def publish(self, snapshot_metadata, keyframes):
        metadata = copy.deepcopy(snapshot_metadata)
        if metadata.get('persistence_policy', self.persistence_policy) != self.persistence_policy:
            raise ValueError('persistence policy mismatch')
        if self.persistence_policy != 'per_publication':
            metadata['persistence_policy'] = self.persistence_policy
        if metadata.get('content_audit_policy', self.content_audit_policy) != self.content_audit_policy:
            raise ValueError('content audit policy mismatch')
        if metadata.get('depth_validity_policy', self.depth_validity_policy) != self.depth_validity_policy:
            raise ValueError('depth validity policy mismatch')
        declaration = metadata.get('surface_depth_publication')
        if self.surface_depth != (declaration is not None) or (declaration is not None and (
                not isinstance(declaration, dict) or declaration.get('policy') != SURFACE_DEPTH_POLICY
                or declaration.get('components') != list(SURFACE_COMPONENTS))):
            raise ValueError('surface depth publication declaration mismatch')
        required = ('completed_monotonic_s', 'input_watermark_s', 'imu_watermark_s',
                    'tracking_watermark_s', 'metric_initialized', 'inertial_ba_steps',
                    'finite_state_status', 'estimated_gravity_direction', 'current_pose_c2w_cv',
                    'current_pose_time_s', 'current_pose_source_id', 'current_pose_kind')
        if not all(key in metadata for key in required):
            raise ValueError('missing completed-state metadata')
        if (metadata.get('worker_preset') != ('activebench_sync_v1' if self.gaussian_surface else 'activebench_frontend_only_v1')
                or metadata.get('online_gaussian_mapping') is not self.gaussian_surface
                or metadata.get('publication_boundary') != (GAUSSIAN_BOUNDARY if self.gaussian_surface else BOUNDARY)
                or metadata['finite_state_status'] is not True):
            raise ValueError('publication requires finite completed frontend-only boundary')
        for key in required[:4]:
            if isinstance(metadata[key], bool) or not math.isfinite(float(metadata[key])) or float(metadata[key]) < 0:
                raise ValueError('publication timestamps must be finite')
        watermark = metadata['tracking_watermark_s']
        if metadata['input_watermark_s'] != watermark or watermark > metadata['imu_watermark_s']:
            raise ValueError('publication input must be completed RGB with received IMU bracket')
        if self.revision and watermark < self.last_watermark:
            raise ValueError('tracking watermark moved backward')
        if not isinstance(metadata['metric_initialized'], bool) or type(metadata['inertial_ba_steps']) is not int or metadata['inertial_ba_steps'] < 0:
            raise ValueError('invalid metric initialization or inertial BA count')
        validate_initialization(metadata.get('initialization'), metadata['metric_initialized'])
        gravity = metadata['estimated_gravity_direction']
        if gravity is not None and (np.asarray(gravity).shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) == 0):
            raise ValueError('invalid estimated gravity direction')
        pose = metadata['current_pose_c2w_cv']
        pose_time, pose_id = metadata['current_pose_time_s'], metadata['current_pose_source_id']
        if pose is None:
            if pose_time is not None or pose_id is not None or metadata['current_pose_kind'] != 'unavailable':
                raise ValueError('unavailable pose must have unavailable source/time')
        else:
            validate_pose(pose)
            if not _valid_source(pose_id) or pose_time is None or isinstance(pose_time, bool) or not math.isfinite(float(pose_time)) or pose_time < 0 or pose_time > watermark:
                raise ValueError('current retained pose must have causal source/time')
            expected_kind = 'retained_current' if pose_time == watermark else 'retained_stale'
            if metadata['current_pose_kind'] != expected_kind:
                raise ValueError('current pose freshness is not truthful')
        # Only the last successful inventory can authorize content reuse. Caller
        # arrays remain untrusted and never become the backing of cached arrays.
        cache_content = self.content_audit_policy in ('content_once', 'shared_memory_v1')
        keyframes = list(keyframes)
        retain_content = cache_content and sum(
            np.asarray(value).nbytes for frame in keyframes for value in frame['arrays'].values()
        ) <= COMPONENT_CACHE_BYTES
        pending_cache = {}
        prepared = []
        ids, indices = set(), set()
        for frame in keyframes:
            record = copy.deepcopy({key: value for key, value in frame.items() if key != 'arrays'})
            sid, index, stamp = record['source_id'], record['source_index'], record['time_s']
            if not _valid_source(sid) or sid in ids or type(index) is not int or index < 0 or index in indices:
                raise ValueError('invalid or duplicate stable source identity')
            if isinstance(stamp, bool) or not math.isfinite(float(stamp)) or stamp < 0 or stamp > watermark:
                raise ValueError('retained source timestamp is not causal')
            if sid in self.identities and self.identities[sid] != (index, stamp):
                raise ValueError('retained source identity changed')
            if any(other != sid and (identity[0] == index or str(other) == str(sid))
                   for other, identity in self.identities.items()):
                raise ValueError('source index or legacy alias assigned to another identity')
            if any(other != sid and str(other) == str(sid) for other in ids):
                raise ValueError('ambiguous source identity legacy alias')
            ids.add(sid); indices.add(index)
            if (type(record.get('uncertainty_observed')) is not bool
                    or type(record.get('depth_metric')) is not bool
                    or record.get('depth_metric') != metadata['metric_initialized']):
                raise ValueError('invalid reliability-observed or metric metadata')
            if (record.get('depth_kind') != 'native_video_inverse_disparity_camera_z'
                    or record.get('rgb_grid') != 'prepared_RGB_sampled_at_integer_native_disparity_grid_times_8'):
                raise ValueError('invalid native depth/RGB grid declaration')
            for name in ('image_size', 'prepared_image_size'):
                size = record.get(name)
                if type(size) is not list or len(size) != 2 or any(type(value) is not int or value < 1 for value in size):
                    raise ValueError('invalid calibrated grid dimensions')
            if set(frame['arrays']) != set(self.components):
                raise ValueError('components must be finite nonobject arrays')
            arrays, reused = {}, {}
            for name in self.components:
                value = np.asarray(frame['arrays'][name])
                if value.dtype.hasobject:
                    raise ValueError('components must be finite nonobject arrays')
                prior = self._cache.get((sid, name)) if retain_content else None
                # Void views compare exact element bytes, including signed zero.
                same = (prior is not None and value.dtype == prior[0].dtype
                        and value.shape == prior[0].shape
                        and np.array_equal(value.view('V%d' % value.dtype.itemsize),
                                           prior[0].view('V%d' % value.dtype.itemsize)))
                if same:
                    arrays[name], reused[name] = prior
                else:
                    if retain_content:
                        # Match numpy's legacy K-order copy / NPY layout even for
                        # strided inputs, then freeze in an immutable bytes owner.
                        layout = value if value.flags.c_contiguous or value.flags.f_contiguous else np.array(value, copy=True)
                        order = 'F' if layout.flags.f_contiguous and not layout.flags.c_contiguous else 'C'
                        arrays[name] = np.frombuffer(layout.tobytes(order=order), dtype=layout.dtype).reshape(layout.shape, order=order)
                    else:
                        arrays[name] = np.array(value, copy=True)
                    if not np.isfinite(arrays[name]).all():
                        raise ValueError('components must be finite nonobject arrays')
            if 'pose_c2w_cv' not in reused:
                validate_pose(arrays['pose_c2w_cv'])
            depth, weight, rgb, intrinsics = [arrays[name] for name in ('depth', 'static_weight', 'prepared_rgb', 'intrinsics_px')]
            if (depth.ndim != 2 or not depth.size or depth.dtype.kind != 'f' or weight.dtype.kind != 'f'
                    or 'depth' not in reused and np.any(depth <= 0) and self.depth_validity_policy == STRICT_POLICY
                    or weight.shape != depth.shape
                    or 'static_weight' not in reused and (np.any(weight < 0) or np.any(weight > 1))
                    or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8
                    or intrinsics.shape != (4,) or 'intrinsics_px' not in reused and np.any(intrinsics[:2] <= 0)
                    or record['image_size'] != [depth.shape[1], depth.shape[0]]
                    or record['prepared_image_size'] != [depth.shape[1]*8, depth.shape[0]*8]):
                raise ValueError('invalid calibrated RGB/depth/reliability grid')
            if self.depth_validity_policy in UNKNOWN_POLICIES:
                if not {'depth', 'depth_valid'} <= reused.keys():
                    validate_depth_validity(depth, arrays['depth_valid'], self.depth_validity_policy)
                if {'depth', 'depth_valid'} <= reused.keys():
                    prior_record = self.previous[sid]
                    record.update(valid_depth_pixel_count=prior_record['valid_depth_pixel_count'],
                                  unknown_depth_pixel_count=prior_record['unknown_depth_pixel_count'])
                else:
                    valid_count = int(arrays['depth_valid'].sum())
                    record.update(valid_depth_pixel_count=valid_count,
                                  unknown_depth_pixel_count=int(arrays['depth_valid'].size)-valid_count)
            if self.surface_depth:
                state = record.get('surface_depth_state')
                if state not in SURFACE_DEPTH_STATES:
                    raise ValueError('invalid surface depth state')
                surface, surface_valid = arrays['surface_depth'], arrays['surface_valid']
                if surface.shape != depth.shape:
                    raise ValueError('surface depth grid differs from the native depth grid')
                prior_record = self.previous.get(sid)
                if (set(SURFACE_COMPONENTS) <= reused.keys() and prior_record is not None
                        and prior_record.get('surface_depth_state') == state):
                    record['surface_valid_pixel_count'] = prior_record['surface_valid_pixel_count']
                else:
                    validate_surface_depth(surface, surface_valid, state)
                    record['surface_valid_pixel_count'] = int(surface_valid.sum())
            if pose_id == sid and (pose_time != stamp or not np.array_equal(np.asarray(pose), arrays['pose_c2w_cv'])):
                raise ValueError('current pose disagrees with authoritative retained component')
            prepared.append((record, arrays, reused))
        if pose is not None and pose_id not in ids:
            raise ValueError('current pose is not a retained source')
        prepared.sort(key=lambda item: (item[0]['time_s'], source_order(item[0]['source_id'])))
        revision = self.revision + 1
        records = []
        for record, arrays, reused in prepared:
            record['components'] = {}
            for name in self.components:
                descriptor = (copy.deepcopy(reused[name]) if name in reused else
                              self._component(record['source_index'], name, arrays[name], revision,
                                              cache={} if cache_content else None))
                if cache_content and name not in reused:
                    prior = self.previous.get(record['source_id'], {}).get('components', {}).get(name)
                    # The complete over-budget path has authenticated the bytes
                    # again; keep a still-current descriptor's original revision.
                    identity = 'identity' if self.content_audit_policy == 'shared_memory_v1' else 'sha256'
                    if prior is not None and all(prior[key] == descriptor[key] for key in ('path', identity, 'shape', 'dtype')):
                        descriptor = copy.deepcopy(prior)
                record['components'][name] = descriptor
                if retain_content:
                    pending_cache[(record['source_id'], name)] = (arrays[name], copy.deepcopy(descriptor))
            records.append(record)
        current = {record['source_id']: record for record in records}
        manifest = dict(metadata, schema=self.schema, episode_id=self.episode_id, revision=revision,
                        base_revision=self.revision or None, full_inventory=True, keyframes=records,
                        added_source_ids=sorted(ids-self.previous.keys(), key=source_order),
                        changed_source_ids=sorted([sid for sid in ids & self.previous.keys() if current[sid] != self.previous[sid]], key=source_order),
                        removed_source_ids=sorted(self.previous.keys()-ids, key=source_order))
        if cache_content:
            manifest['component_publication'] = dict(
                reused_components=sum(len(reused) for _, _, reused in prepared),
                reused_payload_bytes=sum(arrays[name].nbytes for _, arrays, reused in prepared for name in reused),
                copied_payload_bytes=sum(array.nbytes for _, arrays, reused in prepared
                                         for name, array in arrays.items() if name not in reused),
                resident_payload_bytes=sum(array.nbytes for array, _ in pending_cache.values()),
                cache_limit_bytes=COMPONENT_CACHE_BYTES)
        if self.depth_validity_policy in UNKNOWN_POLICIES:
            manifest.update(depth_validity_policy=self.depth_validity_policy,
                valid_depth_pixel_count=sum(r['valid_depth_pixel_count'] for r in records),
                unknown_depth_pixel_count=sum(r['unknown_depth_pixel_count'] for r in records))
        if self.surface_depth:
            manifest['surface_depth_publication'] = dict(declaration,
                exact_keyframes=sum(r['surface_depth_state'] == 'exact' for r in records),
                pending_keyframes=sum(r['surface_depth_state'] == 'pending' for r in records),
                surface_valid_pixel_count=sum(r['surface_valid_pixel_count'] for r in records))
        data = json.dumps(manifest, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
        directory = self.root / 'manifests'
        directory.mkdir(exist_ok=True)
        path = directory / ('%08d.json' % revision)
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.partial-', delete=False) as output:
            output.write(data); output.flush()
            if self.persistence_policy == 'per_publication':
                os.fsync(output.fileno())
            temporary = Path(output.name)
        try:
            os.link(temporary, path)
        finally:
            temporary.unlink()
        self.revision, self.previous, self.last_watermark = revision, current, watermark
        if cache_content:
            self._cache = pending_cache
        self.identities.update({record['source_id']: (record['source_index'], record['time_s']) for record in records})
        return dict(manifest_path=str(path), revision=revision, manifest_sha256=hashlib.sha256(data).hexdigest())


def archive_shared_memory(root, destination, surface_manifest=None):
    """Copy a shared_memory_v1 publication root to disk once after the run: every
    manifest (joint and surface) and every component, plus only the blocks of the final
    surface and of the surface the newest joint manifest names (it can be published after
    the terminal export). Descriptor paths are relative, so the archive reads like the
    live root."""
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for name in ('manifests', 'components'):
        if (root / name).is_dir():
            shutil.copytree(root / name, destination / name, ignore=shutil.ignore_patterns('*.partial'))
    if (root / 'surfaces').is_dir():
        (destination / 'surfaces').mkdir(exist_ok=True)
        for path in (root / 'surfaces').glob('*.json'):
            shutil.copy2(path, destination / 'surfaces' / path.name)
        joint = sorted((root / 'manifests').glob('*.json')) if (root / 'manifests').is_dir() else []
        latest = json.loads(joint[-1].read_bytes()).get('gaussian_surface') if joint else None
        latest = latest.get('path') if isinstance(latest, dict) else None
        for kept in dict.fromkeys(path for path in (surface_manifest, latest) if path is not None):
            manifest = json.loads((root / kept).read_bytes())
            for entry in manifest['blocks'] + [manifest['source_poses']]:
                shutil.copytree(root / entry['path'], destination / entry['path'], dirs_exist_ok=True)
    for path in destination.rglob('*'):
        if path.is_file():
            copied += path.stat().st_size
    # The launcher removes a shared-memory root only after its archive completed.
    (root / 'ARCHIVED').write_text(str(destination))
    return dict(policy='shared_memory_v1_manifests_components_final_surface', archive=str(destination),
                archived_bytes=copied, final_surface_manifest=surface_manifest, latest_manifest_surface=latest)
