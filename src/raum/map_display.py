"""CPU-only, read-only display snapshots of committed native R3CON maps.

The planner owner alone calls ``capture_committed_map``. The writer receives
owned CPU arrays only and never touches a native map, estimator or CUDA object.
"""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import math
import os
import threading
import time
import uuid
import zipfile

import numpy as np

SCHEMA = 'raum_r3con_display_v1'
FRAME = 'map_est_gravity'
MAX_POINTS = 50000
MAX_VOXELS = 2000000
MAX_JSON = 65536
MAX_PAYLOAD = 4 * MAX_POINTS * 3 * 4 + 16384
MAX_SOURCE = 16 * 1024 * 1024
ARRAY_NAMES = ('occupied_xyz', 'free_xyz', 'ambiguous_xyz', 'surface_xyz', 'current_cell_xyz')


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _cpu(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


def _se3(value):
    out = np.asarray(value, dtype=np.float64)
    if (out.shape != (4, 4) or not np.isfinite(out).all()
            or not np.allclose(out[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(out[:3, :3].T @ out[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(out[:3, :3]), 1., atol=1e-4)):
        raise ValueError('display pose is not finite SE(3)')
    return out


def _time(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid display timestamp')
    return float(value)


def _integer(value, maximum=None):
    if type(value) is not int or value < 0 or maximum is not None and value > maximum:
        raise ValueError('invalid display integer')
    return value


def _digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid display SHA256')
    return value


def _path(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError('missing display reference')
    path = Path(value)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(root):
        raise ValueError('display reference escaped episode root')
    return path


def _read(path, maximum):
    with path.open('rb') as stream:
        blob = stream.read(maximum + 1)
    if len(blob) > maximum:
        raise ValueError('display file exceeds size bound')
    return blob


def _parse(blob):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate display JSON key')
            result[key] = value
        return result
    result = json.loads(blob, object_pairs_hook=pairs)
    _json(result)  # reject overflow/nonfinite constants recursively
    if not isinstance(result, dict):
        raise ValueError('display JSON must be an object')
    return result


def _frozen(array):
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError('display points must be finite Nx3')
    return np.frombuffer(value.tobytes(), dtype=np.float32).reshape(value.shape)


def capture_committed_map(maps, *, episode_id, capture_sequence, epoch_monotonic_s,
                          deadline_monotonic_s, max_points=MAX_POINTS,
                          episode_deadline_monotonic_s=None,
                          capture_mode='live', clock=time.monotonic):
    """Copy the exact committed planner pin. All owner CPU/device copy cost is timed.

    Native masks are used directly. Robot-space/path-planner allowances are never
    consulted. Ambiguous means observed but neither native occupied nor free;
    never-observed and excluded/invalid cells remain separate raw counts.
    """
    started = clock()
    def check_deadline():
        if clock() >= deadline_monotonic_s:
            raise TimeoutError('optional map display copy exhausted original decision deadline')
    check_deadline()
    _integer(max_points, MAX_POINTS)
    if max_points == 0:
        raise ValueError('display cap must be positive')
    snapshot, evidence, _ = maps.planning_context()  # enforces planner ownership
    pin = maps.current_pose_pin
    if snapshot.episode_id != episode_id or maps.committed_snapshot is not snapshot:
        raise ValueError('display requires committed same-episode map')
    voxel = evidence.voxel_map
    count = len(voxel.voxel_centers)
    if count > MAX_VOXELS:
        raise ValueError('display voxel inventory exceeds bound')
    centers = _cpu(voxel.voxel_centers)
    check_deadline()
    if centers.shape != (count, 3) or not np.isfinite(centers).all():
        raise ValueError('invalid native voxel centers')
    masks = {}
    for name, attr in [('occupied', 'occ_mask'), ('free', 'free_mask'),
                       ('unobserved', 'unexplored_mask'), ('valid', 'valid_mask')]:
        masks[name] = _cpu(getattr(voxel, attr))
        check_deadline()
        if masks[name].dtype != np.bool_ or masks[name].shape != (count,):
            raise ValueError('invalid native display mask: ' + name)
    valid, unobserved = masks['valid'], masks['unobserved']
    occupied, free = masks['occupied'], masks['free']
    if np.any(occupied & free) or np.any((occupied | free) & ~valid):
        raise ValueError('contradictory native display masks')
    observed = valid & ~unobserved
    layer_masks = dict(occupied=occupied & observed, free=free & observed,
                      ambiguous=observed & ~(occupied | free))
    counts = {name: int(mask.sum()) for name, mask in layer_masks.items()}
    counts.update(unobserved=int((valid & unobserved).sum()), invalid=int((~valid).sum()),
                  raw_occupied=int(occupied.sum()), raw_free=int(free.sum()), total=count)
    arrays, shown = {}, {}
    for name, mask in layer_masks.items():
        indices = np.flatnonzero(mask)
        step = max(1, math.ceil(len(indices) / max_points))
        arrays[name + '_xyz'] = _frozen(centers[indices[::step]][:max_points])
        shown[name] = len(arrays[name + '_xyz'])
    surface = evidence.hash_map.points
    n_surface = len(surface)
    step = max(1, math.ceil(n_surface / max_points))
    arrays['surface_xyz'] = _frozen(_cpu(surface[::step])[:max_points])
    check_deadline()
    counts['surface'] = n_surface
    shown['surface'] = len(arrays['surface_xyz'])
    size, bbox = _cpu(voxel.size), _cpu(voxel.bbox)
    check_deadline()
    if (size.shape != (3,) or bbox.shape != (2, 3) or not np.isfinite(size).all()
            or np.any(size <= 0) or not np.isfinite(bbox).all() or np.any(bbox[1] <= bbox[0])):
        raise ValueError('invalid native grid calibration')
    pose, gravity = _se3(_cpu(evidence.current_pose)), _se3(_cpu(evidence.gravity_transform))
    key = np.floor((pose[:3, 3] - bbox[0]) / size)
    center = bbox[0] + (key + .5) * size
    matches = np.flatnonzero(np.all(np.isclose(centers, center, atol=1e-5), axis=1))
    state = 'outside_grid'
    arrays['current_cell_xyz'] = _frozen(np.empty((0, 3)))
    if len(matches) == 1:
        index = int(matches[0])
        state = ('invalid' if not valid[index] else 'unobserved' if unobserved[index]
                 else 'occupied' if occupied[index] else 'free' if free[index] else 'observed_ambiguous')
        arrays['current_cell_xyz'] = _frozen(centers[index:index+1])
    completed = clock()
    if completed >= deadline_monotonic_s:
        raise TimeoutError('optional map display copy exhausted original decision deadline')
    manifest = dict(schema=SCHEMA, frame_id=FRAME, episode_id=episode_id,
        capture_mode=capture_mode, origin='committed_runtime_map',
        capture_sequence=capture_sequence, native_revision=snapshot.revision,
        source_manifest_path=str(snapshot.manifest_path), source_manifest_sha256=snapshot.manifest_sha256,
        geometry_signature=snapshot.geometry_signature,
        source_time_s=float(evidence.current_pose_time_s),
        geometry_time_s=float(snapshot.metadata['current_pose_time_s']),
        captured_monotonic_s=completed, capture_started_monotonic_s=started,
        owner_copy_wall_s=completed-started, epoch_monotonic_s=epoch_monotonic_s,
        episode_deadline_monotonic_s=(deadline_monotonic_s if episode_deadline_monotonic_s is None
                                     else episode_deadline_monotonic_s),
        gravity_transform=gravity.tolist(), current_pose=pose.tolist(),
        voxel_size=size.tolist(), voxel_origin=bbox[0].tolist(), voxel_bounds=bbox.tolist(),
        surface_cell_size=float(evidence.hash_map.voxel_size), counts=counts, shown_counts=shown,
        truncated_counts={name: counts[name]-shown[name] for name in shown},
        current_cell_state=dict(classification=state, occupied=state == 'occupied'),
        layer_cap=max_points, surface_representation='native_hash_cell_centers_gray')
    if pin is not None:
        manifest.update(host_pose_revision=pin.host_revision,
            host_manifest_path=str(pin.manifest_path), host_manifest_sha256=pin.manifest_sha256)
    return dict(manifest=manifest, arrays=arrays)


class MapDisplayWriter:
    """One latest-only pending slot; retain two immutable completed generations."""
    def __init__(self, method_root, *, episode_id, epoch_monotonic_s,
                 deadline_monotonic_s, record=None, clock=time.monotonic):
        self.root = Path(method_root).resolve() / 'r3con_display'
        self.root.mkdir(parents=True, exist_ok=True)
        self.episode_id = episode_id
        self.epoch = epoch_monotonic_s
        self.deadline = deadline_monotonic_s
        self.clock = clock
        self.record = record
        self.condition = threading.Condition()
        self.pending = None
        self.stopping = False
        self.dropped = self.published = 0
        self.last_error = None
        self._files = []
        self.thread = threading.Thread(target=self._run, name='r3con-display-writer', daemon=True)
        self.thread.start()

    def _record(self, event, **values):
        if self.record:
            try:
                self.record(dict(event=event, **values))
            except Exception:
                pass  # logging cannot break map/control or writer cleanup

    def submit(self, capture):
        # Reject mutable/native buffers at the handoff; capture creates bytes-backed arrays.
        if (capture['manifest']['episode_id'] != self.episode_id
                or any(not isinstance(a, np.ndarray) or a.flags.writeable for a in capture['arrays'].values())):
            raise ValueError('display writer requires owned immutable CPU capture')
        manifest = _parse(_json(capture['manifest']))
        if (manifest['epoch_monotonic_s'] != self.epoch
                or manifest.get('origin') == 'committed_runtime_map'
                and manifest['episode_deadline_monotonic_s'] != self.deadline):
            raise ValueError('display writer clock identity mismatch')
        arrays = capture['arrays']
        if set(arrays) != set(ARRAY_NAMES):
            raise ValueError('display writer array inventory mismatch')
        for name, array in arrays.items():
            maximum = 1 if name == 'current_cell_xyz' else MAX_POINTS
            if (array.dtype != np.float32 or array.ndim != 2 or array.shape[1] != 3
                    or len(array) > maximum or not np.isfinite(array).all()
                    or not isinstance(array.base, (bytes, np.ndarray))):
                raise ValueError('display writer array exceeds owned CPU schema')
            base = array
            while isinstance(base, np.ndarray):
                base = base.base
            if not isinstance(base, bytes):
                raise ValueError('display writer requires immutable bytes-backed ownership')
        capture = dict(manifest=manifest, arrays=dict(arrays))
        with self.condition:
            if self.stopping or self.clock() >= self.deadline:
                self.dropped += 1
                return False
            if self.pending is not None:
                self.dropped += 1
            self.pending = capture
            self.condition.notify()
            return True

    @staticmethod
    def _atomic(path, blob):
        temporary = path.with_name(path.name + '.tmp')
        try:
            with temporary.open('xb') as stream:
                stream.write(blob)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _write(self, capture):
        started = self.clock()
        manifest = dict(capture['manifest'])
        if started >= self.deadline:
            self.dropped += 1
            return
        buffer = BytesIO()
        np.savez(buffer, **capture['arrays'])
        payload = buffer.getvalue()
        if len(payload) > MAX_PAYLOAD:
            raise ValueError('display payload exceeds bound')
        stem = 'display-%08d-%s' % (manifest['capture_sequence'], uuid.uuid4().hex)
        payload_path, manifest_path = self.root / (stem + '.npz'), self.root / (stem + '.json')
        keep = False
        try:
            self._atomic(payload_path, payload)
            available = self.clock()
            manifest.update(payload_ready_monotonic_s=available, writer_started_monotonic_s=started,
                writer_wall_s=available-started,
                payload=dict(path=str(payload_path), sha256=_sha(payload), bytes=len(payload)))
            blob = _json(manifest)
            if len(blob) > MAX_JSON:
                raise ValueError('display manifest exceeds bound')
            self._atomic(manifest_path, blob)
            publication_started = self.clock()
            pointer = _json(dict(schema=SCHEMA, episode_id=self.episode_id,
                capture_sequence=manifest['capture_sequence'], manifest_path=str(manifest_path),
                manifest_sha256=_sha(blob), publication_started_monotonic_s=publication_started))
            pointer_temporary = self.root / (stem + '.pointer.tmp')
            with pointer_temporary.open('xb') as stream:
                stream.write(pointer)
                stream.flush()
                os.fsync(stream.fileno())
            # Lock only publication, not native copying or disk payload writes.
            try:
                with self.condition:
                    if self.stopping or self.clock() >= self.deadline:
                        self.dropped += 1
                        return
                    os.replace(pointer_temporary, self.root / 'latest.json')
                    published = self.clock()
                    if published >= self.deadline:
                        # A slow filesystem may cross cutoff inside replace.
                        # Withdraw that generation; never credit a late export.
                        (self.root / 'latest.json').unlink(missing_ok=True)
                        self.dropped += 1
                        return
                    keep = True
                    self.published += 1
            finally:
                pointer_temporary.unlink(missing_ok=True)
            self._files.append((payload_path, manifest_path))
            while len(self._files) > 2:
                for path in self._files.pop(0):
                    path.unlink(missing_ok=True)
            self._record('map_display_published', capture_sequence=manifest['capture_sequence'],
                native_revision=manifest['native_revision'], payload_ready_monotonic_s=available,
                publication_started_monotonic_s=publication_started, available_monotonic_s=published,
                availability_scope='writer_observed_after_pointer_replace',
                writer_wall_s=self.clock()-started, dropped=self.dropped)
        finally:
            if not keep:
                payload_path.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or self.pending is not None)
                if self.stopping:
                    return
                capture, self.pending = self.pending, None
            try:
                self._write(capture)
            except Exception as error:
                self.last_error = str(error)
                self._record('map_display_write_error', error_type=type(error).__name__, error=str(error))

    def stop_admission(self):
        with self.condition:
            self.stopping = True
            if self.pending is not None:
                self.dropped += 1
            self.pending = None
            self.condition.notify()

    def close(self, *, deadline_monotonic_s):
        self.stop_admission()
        self.thread.join(timeout=max(0., deadline_monotonic_s-self.clock()))
        result = dict(clean_exit=not self.thread.is_alive(), writer_alive=self.thread.is_alive(),
            pending_dropped=True, published=self.published, dropped=self.dropped,
            error=self.last_error, cleanup_completed_monotonic_s=self.clock())
        self._record('map_display_close', **result)
        return result


class MapDisplayReader:
    """Explicit observer plugin. New invalid pointers clear cached geometry and raise."""
    def __init__(self, episode_root):
        self.root = Path(episode_root).resolve()
        self.latest = self.root / 'method' / 'r3con_display' / 'latest.json'
        self.status = dict(state='missing', error=None, age_s=None)
        self._cached = self._pointer = None
        self._episode = None
        self._highwater = -1
        self._native_highwater = -1
        self._host_highwater = -1
        self._source_identity = {}
        self._host_identity = {}

    def clear(self):
        self._cached = self._pointer = None
        self.status = dict(state='missing', error=None, age_s=None)

    def poll(self):
        try:
            try:
                blob = _read(self.latest, MAX_JSON)
            except FileNotFoundError:
                self.clear()
                return None
            pointer = _parse(blob)
            if blob == self._pointer and self._cached is not None:
                self.status['age_s'] = max(0., time.monotonic()-self._cached['epoch_monotonic_s']-self._cached['source_time_s'])
                return self._cached
            decoded = self._decode(pointer)
            self._cached, self._pointer = decoded, blob
            self._episode = decoded['episode_id']
            self._highwater = decoded['capture_sequence']
            self._native_highwater = decoded['native_revision']
            self._host_highwater = decoded.get('host_pose_revision', self._host_highwater)
            self.status = dict(state='ready', error=None,
                origin=decoded['origin'], capture_mode=decoded['capture_mode'],
                age_s=max(0., time.monotonic()-decoded['epoch_monotonic_s']-decoded['source_time_s']))
            return decoded
        except Exception as error:
            self._cached = self._pointer = None
            self.status = dict(state='error', error=str(error), age_s=None)
            if isinstance(error, ValueError):
                raise
            raise ValueError('invalid map display: ' + str(error)) from error

    def _decode(self, pointer):
        if pointer.get('schema') != SCHEMA:
            raise ValueError('unsupported display pointer schema')
        path = _path(self.root, pointer['manifest_path'])
        if path.parent != self.latest.parent.resolve():
            raise ValueError('display manifest outside display directory')
        blob = _read(path, MAX_JSON)
        if _sha(blob) != _digest(pointer['manifest_sha256']):
            raise ValueError('display manifest SHA256 mismatch')
        manifest = _parse(blob)
        episode = manifest.get('episode_id')
        if (not isinstance(episode, str) or not episode or episode != pointer.get('episode_id')
                or self._episode not in (None, episode)):
            raise ValueError('cross-episode display pointer')
        sequence = _integer(manifest['capture_sequence'])
        native_revision = _integer(manifest['native_revision'])
        if (manifest.get('schema') != SCHEMA or manifest.get('frame_id') != FRAME
                or sequence != pointer.get('capture_sequence') or sequence <= self._highwater
                or native_revision < self._native_highwater):
            raise ValueError('invalid or regressed display revision/frame')
        if manifest.get('origin') not in ('committed_runtime_map', 'offline_native_occupancy_replay'):
            raise ValueError('unsupported map display origin')
        _digest(manifest['geometry_signature'])
        for name in ('source_time_s', 'geometry_time_s', 'captured_monotonic_s',
                     'payload_ready_monotonic_s', 'epoch_monotonic_s', 'episode_deadline_monotonic_s'):
            _time(manifest[name])
        epoch, captured, available = (manifest[key] for key in
            ('epoch_monotonic_s', 'captured_monotonic_s', 'payload_ready_monotonic_s'))
        publication_started = _time(pointer['publication_started_monotonic_s'])
        cutoff = manifest['episode_deadline_monotonic_s']
        if not (epoch < cutoff and epoch + max(manifest['source_time_s'], manifest['geometry_time_s']) <= cutoff):
            raise ValueError('display source time is outside original episode clock')
        if manifest['origin'] == 'offline_native_occupancy_replay':
            if manifest.get('capture_mode') != 'recorded-native-replay':
                raise ValueError('offline display requires recorded replay label')
            cutoff = _time(manifest['display_deadline_monotonic_s'])
        if not (epoch + manifest['geometry_time_s'] <= captured <= available <= publication_started < cutoff
                and epoch + manifest['source_time_s'] <= captured):
            raise ValueError('invalid display source/capture/availability order')
        for name in ('gravity_transform', 'current_pose'):
            _se3(manifest[name])
        size, origin, bounds = (np.asarray(manifest[key], dtype=float) for key in
                                 ('voxel_size', 'voxel_origin', 'voxel_bounds'))
        if (size.shape != (3,) or origin.shape != (3,) or bounds.shape != (2, 3)
                or not all(np.isfinite(a).all() for a in (size, origin, bounds))
                or np.any(size <= 0) or np.any(bounds[1] <= bounds[0]) or not np.array_equal(bounds[0], origin)):
            raise ValueError('invalid display grid bounds')
        source_path = _path(self.root, manifest['source_manifest_path'])
        source_blob = _read(source_path, MAX_SOURCE)
        source_sha = _digest(manifest['source_manifest_sha256'])
        if _sha(source_blob) != source_sha:
            raise ValueError('display source SHA256 mismatch')
        source = _parse(source_blob)
        if (source.get('episode_id') != episode or source.get('revision') != native_revision
                or source.get('current_pose_time_s') != manifest['geometry_time_s']
                or source.get('schema') not in ('raum_joint_components_v1', 'raum_joint_components_v2')
                or source.get('finite_state_status') is not True or source.get('metric_initialized') is not True
                or source.get('estimator_world_gauge') != 'native_estimated_world_no_GT_orientation'):
            raise ValueError('display source identity mismatch')
        from raum.planning.evidence import gravity_alignment
        expected_gravity = gravity_alignment(source['estimated_gravity_direction'])
        if not np.allclose(manifest['gravity_transform'], expected_gravity, rtol=0., atol=1e-6):
            raise ValueError('display gravity differs from native source')
        expected_pose = source['current_pose_c2w_cv']
        expected_time = source['current_pose_time_s']
        previous = self._source_identity.get(native_revision)
        identity = (source_sha, manifest['geometry_signature'])
        if previous not in (None, identity):
            raise ValueError('same native revision changed display identity')
        if 'host_pose_revision' in manifest:
            host_revision = _integer(manifest['host_pose_revision'])
            if host_revision < self._host_highwater:
                raise ValueError('host display revision regressed')
            host_blob = _read(_path(self.root, manifest['host_manifest_path']), MAX_SOURCE)
            if _sha(host_blob) != _digest(manifest['host_manifest_sha256']):
                raise ValueError('display host SHA256 mismatch')
            host = _parse(host_blob)
            if (host.get('episode_id') != episode or host.get('host_revision') != host_revision
                    or host.get('native_manifest_sha256') != source_sha):
                raise ValueError('display host identity mismatch')
            host_sha = manifest['host_manifest_sha256']
            if self._host_identity.get(host_revision) not in (None, host_sha):
                raise ValueError('same host revision changed display identity')
            context = host['pose_context']
            received = host['received_context']
            if (context['native_revision'] != native_revision
                    or context['host_revision'] != host_revision
                    or context['native_manifest_sha256'] != source_sha
                    or _path(self.root, context['native_manifest_path']) != source_path
                    or context['geometry_signature'] != manifest['geometry_signature']
                    or received['epoch_monotonic_s'] != epoch
                    or received['deadline_monotonic_s'] != manifest['episode_deadline_monotonic_s']):
                raise ValueError('display host pose/clock identity mismatch')
            expected_pose, expected_time = context['T_world_camera'], context['time_s']
        if (manifest['source_time_s'] != expected_time
                or not np.allclose(_se3(manifest['current_pose']), expected_gravity @ _se3(expected_pose), rtol=0., atol=1e-5)):
            raise ValueError('display current pose/time differs from authenticated source')
        counts, shown, truncated = (manifest[key] for key in ('counts', 'shown_counts', 'truncated_counts'))
        for value in counts.values():
            _integer(value, max(MAX_VOXELS, 100000000))
        if counts['total'] > MAX_VOXELS or sum(counts[k] for k in ('occupied', 'free', 'ambiguous', 'unobserved', 'invalid')) != counts['total']:
            raise ValueError('display occupancy partition mismatch')
        payload = manifest['payload']
        payload_path = _path(self.root, payload['path'])
        if payload_path.parent != self.latest.parent.resolve():
            raise ValueError('display payload outside display directory')
        payload_blob = _read(payload_path, MAX_PAYLOAD)
        if len(payload_blob) != _integer(payload['bytes'], MAX_PAYLOAD) or _sha(payload_blob) != _digest(payload['sha256']):
            raise ValueError('display payload size/SHA256 mismatch')
        # Check expanded bounds before numpy can allocate an adversarial zip member.
        with zipfile.ZipFile(BytesIO(payload_blob)) as archive:
            members = archive.infolist()
            if (len(members) != len(ARRAY_NAMES) or set(i.filename for i in members) != {k+'.npy' for k in ARRAY_NAMES}
                    or sum(i.file_size for i in members) > MAX_PAYLOAD):
                raise ValueError('invalid display array inventory/expanded size')
            for info in members:
                with archive.open(info) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError('unsupported display array header')
                    maximum = 1 if info.filename == 'current_cell_xyz.npy' else MAX_POINTS
                    if dtype != np.float32 or len(shape) != 2 or shape[1] != 3 or not 0 <= shape[0] <= maximum:
                        raise ValueError('invalid display array header bounds')
        arrays = {}
        with np.load(BytesIO(payload_blob), allow_pickle=False) as archive:
            for name in ARRAY_NAMES:
                array = archive[name]
                maximum = 1 if name == 'current_cell_xyz' else MAX_POINTS
                if (array.dtype != np.float32 or array.ndim != 2 or array.shape[1] != 3
                        or len(array) > maximum or not np.isfinite(array).all()):
                    raise ValueError('invalid display point array: ' + name)
                if name not in ('surface_xyz', 'current_cell_xyz'):
                    layer = name[:-4]
                    if len(array) != _integer(shown[layer], MAX_POINTS) or counts[layer]-shown[layer] != truncated[layer]:
                        raise ValueError('display layer counts mismatch')
                    if np.any(array < bounds[0]-1e-5) or np.any(array > bounds[1]+1e-5):
                        raise ValueError('display voxel outside declared grid')
                    keys = (array-origin)/size-.5
                    if not np.allclose(keys, np.rint(keys), atol=1e-3):
                        raise ValueError('display voxel not at native cell center')
                arrays[name] = _frozen(array)
        if len(arrays['surface_xyz']) != shown['surface'] or counts['surface']-shown['surface'] != truncated['surface']:
            raise ValueError('display surface count mismatch')
        state = manifest['current_cell_state']
        classification = state['classification']
        if (classification not in ('outside_grid', 'invalid', 'unobserved', 'occupied', 'free', 'observed_ambiguous')
                or type(state['occupied']) is not bool or state['occupied'] != (classification == 'occupied')):
            raise ValueError('invalid current camera cell classification')
        position = np.asarray(manifest['current_pose'])[:3, 3]
        center = origin + (np.floor((position-origin)/size)+.5)*size
        inside = bool(np.all(center > bounds[0]) and np.all(center < bounds[1]))
        current = arrays['current_cell_xyz']
        if (inside != (classification != 'outside_grid') or len(current) != int(inside)
                or inside and not np.allclose(current[0], center, rtol=0., atol=1e-5)):
            raise ValueError('display current camera cell differs from pose/grid')
        for layer in ('occupied', 'free', 'ambiguous'):
            layer_points = arrays[layer+'_xyz']
            present = bool(len(current) and np.any(np.all(np.isclose(layer_points, current[0], atol=1e-5), axis=1)))
            expected = 'observed_ambiguous' if layer == 'ambiguous' else layer
            if present and classification != expected:
                raise ValueError('display current cell contradicts occupancy layer')
        self._source_identity[native_revision] = identity
        if 'host_pose_revision' in manifest:
            self._host_identity[host_revision] = host_sha
            if len(self._host_identity) > 8:
                del self._host_identity[min(self._host_identity)]
        # Bounded identity history; captures/native highwaters reject regression.
        if len(self._source_identity) > 8:
            del self._source_identity[min(self._source_identity)]
        return dict(manifest, arrays=arrays, available_monotonic_s=time.monotonic(),
                    availability_scope='observer_observed_after_pointer_read',
                    publication_started_monotonic_s=publication_started)
