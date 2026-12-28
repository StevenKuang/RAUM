"""Small CPU bundles of genuine completed native KF perspective diagnostics.

The producer receives an authenticated resident snapshot and already rendered
CPU images. The viewer never loads an estimator or all keyframe pixel data.
"""
from io import BytesIO
from pathlib import Path
from collections.abc import Mapping
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
import os
import stat
import threading
import time
import uuid
import zipfile

import numpy as np

from raum.map_display import FRAME, _digest, _integer, _json, _parse, _se3, _sha, _time
from raum.query_display import _DebugQueueFull, _owned, _read_regular, _reference

SCHEMA = 'raum_kf_renderability_v1'
HISTORY = 'all_snapshot_keyframes_after_metric_replay'
ALPHA_THRESHOLD = 1e-6
MAX_PIXELS = 262144
MAX_JSON = 1024 * 1024
MAX_SOURCE = 16 * 1024 * 1024
MAX_PAYLOAD = 11 * MAX_PIXELS + 8192
DTYPES = dict(rgb='|u1', static_weight='<f4', metric_rgb='|u1', valid_mask='|b1')
DEBUG_QUEUE_CAPACITY = 256


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _k(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape == (4,):
        fx, fy, cx, cy = value
        value = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    if (value.shape != (3, 3) or not np.isfinite(value).all()
            or value[0, 0] <= 0 or value[1, 1] <= 0
            or not np.allclose(value[2], [0., 0., 1.])
            or not np.allclose([value[0, 1], value[1, 0]], 0.)):
        raise ValueError('invalid KF camera calibration')
    return value


def _cpu(value):
    if not isinstance(value, np.ndarray):
        raise ValueError('KF view requires already resident CPU numpy arrays')
    return value


def _image(value, height, width):
    value = _cpu(value)
    if value.shape != (height, width, 3) and value.shape == (3, height, width):
        value = value.transpose(1, 2, 0)
    if value.shape != (height, width, 3):
        raise ValueError('KF render grid differs from selected source grid')
    if value.dtype == np.uint8:
        return _owned(value, '|u1')
    if value.dtype.kind != 'f' or not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1):
        raise ValueError('KF rendered RGB must be uint8 or finite unit float')
    return _owned(np.rint(value * 255.), '|u1')


def _atomic(path, blob, *, publication_guard=None):
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        if publication_guard is not None:
            return publication_guard(lambda: os.replace(temporary, path))
        os.replace(temporary, path)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def write_kf_view(method_root, snapshot, frame, evidence, render_rgb, alpha, *,
                  epoch_monotonic_s, completed_monotonic_s, retain_all=False, _publication_guard=None):
    """Publish one selected KF only; throttling belongs to the cache builder."""
    if type(retain_all) is not bool:
        raise ValueError('retain_all must be a boolean')
    from raum.perception.joint_state import is_validated_snapshot
    if not is_validated_snapshot(snapshot):
        raise ValueError('KF view requires an authenticated native JointSnapshot')
    matches = [row for row in snapshot.keyframes if str(row['source_id']) == frame.source_id]
    if len(matches) != 1:
        raise ValueError('selected KF is outside authenticated retained inventory')
    record = matches[0]
    sid = record['source_id']
    width, height = map(int, record['image_size'])
    if min(width, height) <= 0 or max(width, height) > 1024 or width * height > MAX_PIXELS:
        raise ValueError('KF image exceeds display bound')
    gravity = _se3(evidence.gravity_transform)
    from raum.planning.evidence import gravity_alignment
    if not np.allclose(gravity, gravity_alignment(snapshot.metadata['estimated_gravity_direction']), atol=1e-6, rtol=0.):
        raise ValueError('KF gravity transform differs from authenticated source')
    native_pose = _se3(snapshot.component(sid, 'pose_c2w_cv'))
    pose, intrinsic = _se3(frame.pose_c2w_cv), _k(evidence.intrinsics_px)
    if (float(frame.time_s) != record['time_s']
            or not np.allclose(pose, gravity @ native_pose, atol=1e-6, rtol=0.)
            or not np.allclose(intrinsic, _k(snapshot.component(sid, 'intrinsics_px')), atol=1e-6, rtol=0.)
            or type(frame.uncertainty_observed) is not bool
            or frame.uncertainty_observed != record['uncertainty_observed']):
        raise ValueError('KF pose/time/calibration/uncertainty differs from native source')
    rgb, weights = _cpu(frame.rgb), _cpu(frame.static_weight)
    if (rgb.dtype != np.uint8 or rgb.shape != (height, width, 3) or weights.shape != (height, width)
            or not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights > 1)
            or not np.array_equal(rgb, snapshot.component(sid, 'prepared_rgb'))
            or not np.array_equal(weights, snapshot.component(sid, 'static_weight'))):
        raise ValueError('KF RGB/weight arrays differ from native selected source')
    alpha = _cpu(alpha)
    if alpha.shape == (1, height, width):
        alpha = alpha[0]
    if alpha.shape != (height, width) or not np.isfinite(alpha).all() or np.any(alpha < 0) or np.any(alpha > 1.00001):
        raise ValueError('invalid KF rendered alpha grid')
    arrays = dict(rgb=_owned(rgb, '|u1'), static_weight=_owned(weights, '<f4'),
        metric_rgb=_image(render_rgb, height, width), valid_mask=_owned(alpha > ALPHA_THRESHOLD, '|b1'))
    root = Path(method_root).resolve() / 'kf_renderability'
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or root.resolve() != root:
        raise ValueError('KF display output must be an owned canonical directory')
    latest = root / 'latest.json'
    sequence = 1
    if latest.exists():
        sequence = _integer(_parse(_read_regular(latest, MAX_JSON))['capture_sequence']) + 1
    meta = snapshot.metadata
    instance = meta.get('estimator_instance_id')
    if not isinstance(instance, str) or not instance or len(instance) > 512:
        raise ValueError('missing KF estimator instance')
    generation = _integer(meta.get('estimator_gauge_generation'))
    manifest = dict(schema=SCHEMA, frame_id=FRAME, episode_id=snapshot.episode_id,
        epoch_monotonic_s=_time(epoch_monotonic_s), completed_monotonic_s=_time(completed_monotonic_s),
        capture_sequence=sequence, native_revision=snapshot.revision,
        native_manifest_path=snapshot.manifest_path, native_manifest_sha256=snapshot.manifest_sha256,
        geometry_signature=snapshot.geometry_signature, estimator_instance_id=instance,
        estimator_gauge_generation=generation, gravity_transform=gravity.tolist(),
        history_stage=HISTORY, alpha_threshold=ALPHA_THRESHOLD,
        selected_keyframe=dict(source_id=sid, source_index=record['source_index'], time_s=float(frame.time_s),
            native_revision=snapshot.revision, selection='latest_completed_renderability_kf',
            native_pose_c2w_cv=native_pose.tolist(), pose_c2w_cv=pose.tolist(),
            intrinsics_px=intrinsic.tolist(), image_size=[width, height],
            uncertainty_observed=frame.uncertainty_observed,
            component_provenance={name: _plain(record['components'][name]) for name in
                ('pose_c2w_cv', 'intrinsics_px', 'prepared_rgb', 'static_weight')}))
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    payload = buffer.getvalue()
    if len(payload) > MAX_PAYLOAD:
        raise ValueError('KF bundle exceeds display byte bound')
    stem = 'view-%08d-%s' % (sequence, uuid.uuid4().hex)
    payload_path, manifest_path = root / (stem + '.npz'), root / (stem + '.json')
    keep = False
    try:
        _atomic(payload_path, payload)
        manifest['payload'] = dict(path=str(payload_path), sha256=_sha(payload), bytes=len(payload))
        blob = _json(manifest)
        if len(blob) > MAX_JSON:
            raise ValueError('KF manifest exceeds byte bound')
        _atomic(manifest_path, blob)
        admitted = _atomic(latest, _json(dict(schema=SCHEMA, episode_id=snapshot.episode_id, capture_sequence=sequence,
            manifest_path=str(manifest_path), manifest_sha256=_sha(blob))), publication_guard=_publication_guard)
        if not admitted:
            return dict(available=False, reason='writer_stopped_before_publication',
                native_revision=snapshot.revision, payload_bytes=len(payload))
        keep = True
        if not retain_all:
            for old in sorted(root.glob('view-*.json'))[:-2]:
                old.with_suffix('.npz').unlink(missing_ok=True)
                old.unlink(missing_ok=True)
    finally:
        if not keep:
            payload_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
    return dict(manifest, manifest_path=str(manifest_path), manifest_sha256=_sha(blob),
                available=True, payload_bytes=len(payload))


@dataclass(frozen=True)
class _CpuFrame:
    source_id: str
    time_s: float
    pose_c2w_cv: np.ndarray
    rgb: np.ndarray
    static_weight: np.ndarray
    uncertainty_observed: bool


class KfViewWriter:
    """Owned CPU writer with latest-only preview or a bounded debug FIFO.

    Capture performs bounded CPU copies only. File creation, compression/header
    work, hashing, validation, fsync and diagnostic logging run on this thread.
    No mutable evidence, native map or device object is retained.
    """
    def __init__(self, method_root, *, episode_id, epoch_monotonic_s, record=None, retain_all=False):
        if type(retain_all) is not bool:
            raise ValueError('retain_all must be a boolean')
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError('missing KF writer episode')
        self.method_root = method_root
        self.episode_id, self.epoch = episode_id, _time(epoch_monotonic_s)
        self.record = record
        self.condition = threading.Condition()
        self.retain_all = retain_all
        self.queue = deque()
        self.pending = None
        self.stopping = False
        self.published = self.dropped = self.errors = self.record_errors = 0
        self.accepted = self.capture_errors = self.queue_overflows = 0
        self.last_error = self.last_record_error = None
        self.writer_wall_s = 0.
        self.thread = threading.Thread(target=self._run, name='kf-view-cpu-writer', daemon=False)
        self.thread.start()

    def capture(self, snapshot, frame, evidence, rgb, alpha, completed_monotonic_s):
        try:
            return self._capture_checked(snapshot, frame, evidence, rgb, alpha, completed_monotonic_s)
        except _DebugQueueFull:
            raise
        except Exception as error:
            with self.condition:
                self.capture_errors += 1
                self.errors += 1
                self.last_error = '%s: %s' % (type(error).__name__, error)
            self._record(dict(event='kf_renderability_display_capture_error',
                error_type=type(error).__name__, error=str(error)))
            raise

    def _capture_checked(self, snapshot, frame, evidence, rgb, alpha, completed_monotonic_s):
        began = time.monotonic()
        with self.condition:
            if self.stopping:
                self.dropped += 1
                return False
        from raum.perception.joint_state import is_validated_snapshot
        if not is_validated_snapshot(snapshot) or snapshot.episode_id != self.episode_id:
            raise ValueError('KF writer requires same-episode authenticated immutable snapshot')
        if (type(frame.source_id) is not str or type(frame.time_s) not in (int, float)
                or type(frame.uncertainty_observed) is not bool):
            raise ValueError('KF CPU frame identity/time/observation must be plain scalars')
        values = dict(pose=_cpu(frame.pose_c2w_cv), rgb=_cpu(frame.rgb), weight=_cpu(frame.static_weight),
            gravity=_cpu(evidence.gravity_transform), intrinsics=_cpu(evidence.intrinsics_px),
            render=_cpu(rgb), alpha=_cpu(alpha))
        if (values['pose'].shape != (4, 4) or values['gravity'].shape != (4, 4)
                or values['intrinsics'].shape not in ((4,), (3, 3))
                or values['rgb'].ndim != 3 or values['rgb'].shape[2] != 3
                or values['rgb'].shape[0] * values['rgb'].shape[1] > MAX_PIXELS
                or values['weight'].shape != values['rgb'].shape[:2]
                or values['render'].size > 3 * MAX_PIXELS or values['alpha'].size > MAX_PIXELS
                or any(v.dtype.hasobject or v.dtype.kind not in 'fuib' for v in values.values())
                or sum(v.nbytes for v in values.values()) > 32 * MAX_PIXELS + 1024):
            raise ValueError('KF CPU capture exceeds shape/dtype/byte bound')
        owned = {name: _owned(value, value.dtype) for name, value in values.items()}
        packet = dict(snapshot=snapshot,
            frame=_CpuFrame(frame.source_id, frame.time_s, owned['pose'], owned['rgb'], owned['weight'], frame.uncertainty_observed),
            evidence=SimpleNamespace(gravity_transform=owned['gravity'], intrinsics_px=owned['intrinsics']),
            rgb=owned['render'], alpha=owned['alpha'], completed_monotonic_s=_time(completed_monotonic_s),
            owner_copy_wall_s=time.monotonic()-began)
        with self.condition:
            if self.stopping:
                self.dropped += 1
                return False
            if self.retain_all:
                if len(self.queue) >= DEBUG_QUEUE_CAPACITY:
                    self.queue_overflows += 1
                    self.dropped += 1
                    self.errors += 1
                    self.last_error = 'debug KF history FIFO full; capture rejected'
                    raise _DebugQueueFull(self.last_error)
                self.queue.append(packet)
            else:
                if self.pending is not None:
                    self.dropped += 1
                self.pending = packet
            self.accepted += 1
            self.condition.notify()
        return True

    def _publish(self, operation):
        # Only atomic pointer replacement is locked; no disk writes/fsync here.
        with self.condition:
            if self.stopping and not self.retain_all:
                return False
            operation()
            return True

    def _record(self, value):
        if self.record is not None:
            try:
                self.record(value)
            except Exception as error:
                self.record_errors += 1
                self.last_record_error = '%s: %s' % (type(error).__name__, error)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or self.pending is not None or self.queue)
                if self.stopping and not (self.retain_all and self.queue):
                    return
                if self.retain_all:
                    packet = self.queue.popleft()
                else:
                    packet, self.pending = self.pending, None
            began = time.monotonic()
            common = dict(native_revision=packet['snapshot'].revision,
                source_id=packet['frame'].source_id, source_time_s=packet['frame'].time_s,
                owner_copy_wall_s=packet['owner_copy_wall_s'], writer_thread=threading.get_ident())
            try:
                receipt = write_kf_view(self.method_root, packet['snapshot'], packet['frame'], packet['evidence'],
                    packet['rgb'], packet['alpha'], epoch_monotonic_s=self.epoch,
                    completed_monotonic_s=packet['completed_monotonic_s'], retain_all=self.retain_all,
                    _publication_guard=self._publish)
                elapsed = time.monotonic()-began
                self.writer_wall_s += elapsed
                if receipt['available']:
                    self.published += 1
                    self._record(dict(event='kf_renderability_display_published', **common,
                        manifest_path=receipt['manifest_path'], manifest_sha256=receipt['manifest_sha256'],
                        payload_bytes=receipt['payload_bytes'], writer_wall_s=elapsed,
                        completed_monotonic_s=packet['completed_monotonic_s']))
                else:
                    with self.condition:
                        self.dropped += 1
            except Exception as error:
                elapsed = time.monotonic()-began
                self.writer_wall_s += elapsed
                with self.condition:
                    self.errors += 1
                    self.last_error = '%s: %s' % (type(error).__name__, error)
                self._record(dict(event='kf_renderability_display_write_error', **common,
                    error_type=type(error).__name__, error=str(error), writer_wall_s=elapsed))
            finally:
                del packet  # do not pin an otherwise obsolete native CPU snapshot while idle.

    def stop_admission(self):
        with self.condition:
            self.stopping = True
            if self.pending is not None and not self.retain_all:
                self.dropped += 1
            self.pending = None
            self.condition.notify()

    def close(self, deadline_monotonic_s=None):
        self.stop_admission()
        deadline = time.monotonic()+2. if deadline_monotonic_s is None else _time(deadline_monotonic_s)
        self.thread.join(timeout=max(0., deadline-time.monotonic()))
        return dict(clean_exit=not self.thread.is_alive(), writer_alive=self.thread.is_alive(),
            published=self.published, dropped=self.dropped, errors=self.errors, error=self.last_error,
            record_errors=self.record_errors, record_error=self.last_record_error,
            retain_all=self.retain_all, accepted=self.accepted,
            capture_errors=self.capture_errors,
            queue_overflows=self.queue_overflows, pending_count=len(self.queue),
            retention_complete=(self.retain_all and not self.thread.is_alive()
                and self.published == self.accepted and not self.dropped and not self.errors
                and not self.record_errors),
            writer_wall_s=self.writer_wall_s, cleanup_completed_monotonic_s=time.monotonic())


def _header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream, max_header_size=1024)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream, max_header_size=1024)
    raise ValueError('unsupported KF numeric component version')


def _small_component(root, descriptor):
    blob = _read_regular(_reference(root, descriptor['path']), 4096)
    if _sha(blob) != _digest(descriptor['sha256']):
        raise ValueError('KF pose/calibration component SHA256 mismatch')
    stream = BytesIO(blob)
    shape, fortran, dtype = _header(stream)
    if (dtype.hasobject or dtype.kind != 'f' or shape not in ((4,), (3, 3), (4, 4))
            or list(shape) != descriptor['shape'] or dtype != np.dtype(descriptor['dtype'])
            or len(blob) - stream.tell() != int(np.prod(shape)) * dtype.itemsize):
        raise ValueError('invalid small KF pose/calibration component')
    return np.load(BytesIO(blob), allow_pickle=False)


def _pixel_provenance(root, descriptor, value):
    """Hash bundle pixels against the native NPY header; never read native pixels."""
    path = _reference(root, descriptor['path'])
    descriptor_fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(descriptor_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError('KF pixel provenance is not a regular owned component')
        with os.fdopen(descriptor_fd, 'rb', closefd=False) as stream:
            shape, fortran, dtype = _header(stream)
            offset = stream.tell()
            stream.seek(0)
            header = stream.read(offset)
        if (list(shape) != descriptor['shape'] or dtype != np.dtype(descriptor['dtype'])
                or shape != value.shape or dtype != value.dtype
                or info.st_size != len(header) + value.nbytes
                or _sha(header + value.tobytes(order='F' if fortran else 'C')) != _digest(descriptor['sha256'])):
            raise ValueError('KF bundle pixel content differs from native component provenance')
    finally:
        os.close(descriptor_fd)


class KfViewReader:
    def __init__(self, episode_root):
        self.root = Path(episode_root).resolve()
        self.latest = self.root / 'method' / 'kf_renderability' / 'latest.json'
        self._pointer = self._cached = None
        self._episode = self._epoch = None
        self._sequence = self._revision = -1
        self.status = dict(state='missing', error=None)

    def poll(self):
        try:
            try:
                pointer_blob = _read_regular(_reference(self.root, str(self.latest)), MAX_JSON)
            except FileNotFoundError:
                self._pointer = self._cached = None
                self.status = dict(state='missing', error=None)
                return None
            if self._pointer == pointer_blob and self._cached is not None:
                return self._cached
            result = self._decode(_parse(pointer_blob))
            self._pointer, self._cached = pointer_blob, result
            self._sequence, self._revision = result['capture_sequence'], result['native_revision']
            self._episode, self._epoch = result['episode_id'], result['epoch_monotonic_s']
            self.status = dict(state='ready', error=None)
            return result
        except Exception as error:
            self._pointer = self._cached = None
            self.status = dict(state='error', error=str(error))
            if isinstance(error, ValueError):
                raise
            raise ValueError('invalid KF view bundle: ' + str(error)) from error

    def _decode(self, pointer):
        if pointer.get('schema') != SCHEMA:
            raise ValueError('unsupported KF bundle pointer')
        path = _reference(self.root, pointer['manifest_path'])
        if path.parent != self.latest.parent:
            raise ValueError('KF manifest outside display directory')
        blob = _read_regular(path, MAX_JSON)
        if _sha(blob) != _digest(pointer['manifest_sha256']):
            raise ValueError('KF manifest SHA256 mismatch')
        manifest = _parse(blob)
        episode, epoch = manifest['episode_id'], _time(manifest['epoch_monotonic_s'])
        sequence, revision = _integer(manifest['capture_sequence']), _integer(manifest['native_revision'])
        if (manifest.get('schema') != SCHEMA or manifest.get('frame_id') != FRAME
                or not isinstance(episode, str) or not episode or episode != pointer.get('episode_id')
                or self._episode not in (None, episode) or self._epoch not in (None, epoch)
                or sequence != pointer.get('capture_sequence') or sequence <= self._sequence or revision < self._revision
                or manifest.get('history_stage') != HISTORY or manifest.get('alpha_threshold') != ALPHA_THRESHOLD):
            raise ValueError('KF bundle identity/revision/history mismatch')
        _time(manifest['completed_monotonic_s'])
        source_blob = _read_regular(_reference(self.root, manifest['native_manifest_path']), MAX_SOURCE)
        if _sha(source_blob) != _digest(manifest['native_manifest_sha256']):
            raise ValueError('KF native source SHA256 mismatch')
        source = _parse(source_blob)
        if (source.get('episode_id') != episode or source.get('revision') != revision
                or source.get('schema') not in ('raum_joint_components_v1', 'raum_joint_components_v2')
                or source.get('finite_state_status') is not True or source.get('metric_initialized') is not True
                or source.get('estimator_world_gauge') != 'native_estimated_world_no_GT_orientation'
                or manifest['estimator_instance_id'] != source.get('estimator_instance_id')
                or manifest['estimator_gauge_generation'] != source.get('estimator_gauge_generation')):
            raise ValueError('KF bundle native identity mismatch')
        _integer(manifest['estimator_gauge_generation'])
        _digest(manifest['geometry_signature'])
        from raum.planning.evidence import gravity_alignment
        gravity = _se3(manifest['gravity_transform'])
        if not np.allclose(gravity, gravity_alignment(source['estimated_gravity_direction']), atol=1e-6, rtol=0.):
            raise ValueError('KF source gravity basis mismatch')
        selected = manifest['selected_keyframe']
        rows = [row for row in source['keyframes'] if type(row['source_id']) is type(selected['source_id']) and row['source_id'] == selected['source_id']]
        if len(rows) != 1:
            raise ValueError('KF bundle source is not retained')
        record = rows[0]
        _integer(selected['source_index'])
        _integer(selected['native_revision'])
        _time(selected['time_s'])
        if (selected['source_index'] != record['source_index'] or selected['time_s'] != record['time_s']
                or selected['native_revision'] != revision or selected['selection'] != 'latest_completed_renderability_kf'
                or selected['image_size'] != record['image_size']
                or type(selected['uncertainty_observed']) is not bool
                or selected['uncertainty_observed'] != record['uncertainty_observed']
                or selected['component_provenance'] != {name: record['components'][name] for name in
                    ('pose_c2w_cv', 'intrinsics_px', 'prepared_rgb', 'static_weight')}):
            raise ValueError('KF source index/time/components mismatch')
        native_pose = _se3(_small_component(self.root, record['components']['pose_c2w_cv']))
        intrinsic = _k(_small_component(self.root, record['components']['intrinsics_px']))
        if (not np.allclose(native_pose, _se3(selected['native_pose_c2w_cv']), atol=1e-6, rtol=0.)
                or not np.allclose(gravity @ native_pose, _se3(selected['pose_c2w_cv']), atol=1e-6, rtol=0.)
                or not np.allclose(intrinsic, _k(selected['intrinsics_px']), atol=1e-6, rtol=0.)):
            raise ValueError('KF source full pose/calibration mismatch')
        width, height = selected['image_size']
        if type(width) is not int or type(height) is not int or min(width, height) <= 0 or max(width, height) > 1024 or width * height > MAX_PIXELS:
            raise ValueError('KF view dimensions exceed bound')
        descriptor = manifest['payload']
        payload_path = _reference(self.root, descriptor['path'])
        if payload_path.parent != self.latest.parent or payload_path.suffix != '.npz':
            raise ValueError('KF payload outside display directory')
        payload = _read_regular(payload_path, MAX_PAYLOAD)
        if len(payload) != _integer(descriptor['bytes'], MAX_PAYLOAD) or _sha(payload) != _digest(descriptor['sha256']):
            raise ValueError('KF payload SHA256/size mismatch')
        shapes = dict(rgb=(height, width, 3), static_weight=(height, width), metric_rgb=(height, width, 3), valid_mask=(height, width))
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            members = archive.infolist()
            if len(members) != 4 or {item.filename for item in members} != {name+'.npy' for name in DTYPES}:
                raise ValueError('invalid KF NPZ member inventory')
            for item in members:
                name = item.filename[:-4]
                if item.file_size > MAX_PAYLOAD or item.flag_bits & 1 or item.compress_type != zipfile.ZIP_STORED:
                    raise ValueError('invalid KF NPZ member bound')
                with archive.open(item) as stream:
                    shape, fortran, dtype = _header(stream)
                    if shape != shapes[name] or fortran or dtype.str != DTYPES[name] or stream.tell()+int(np.prod(shape))*dtype.itemsize != item.file_size:
                        raise ValueError('KF NPZ shape/dtype mismatch')
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            arrays = {name: _owned(archive[name], dtype) for name, dtype in DTYPES.items()}
        weights = arrays['static_weight']
        if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights > 1):
            raise ValueError('invalid KF feature reliability weights')
        for name, field in [('prepared_rgb', 'rgb'), ('static_weight', 'static_weight')]:
            _pixel_provenance(self.root, record['components'][name], arrays[field])
        return dict(manifest, selected_keyframe=dict(selected, rgb=arrays['rgb'], static_weight=weights),
                    metric_rgb=arrays['metric_rgb'], valid_mask=arrays['valid_mask'], available=True)
