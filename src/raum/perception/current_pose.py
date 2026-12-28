"""Independent, causal current-pose operands. Never grants action authority.

``load`` is a trusted-caller API: the host must first authenticate its exact
publication and request. The final publication clock lives in that host registry,
not in a self-authenticating disk file. Only create=True may mint input proofs.
"""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from contextlib import nullcontext
import io
import zipfile
import json
import math
import os
import shutil
from pathlib import Path
from types import MappingProxyType
import time
import weakref

import numpy as np

from raum.ports.realtime_protocol import SensorPacket, PlanningAnchor, StatePublication, StateRef
from raum.perception.joint_state import JointSnapshot, is_validated_snapshot, surface_gaussian_count
from raum.perception.handoff import _bytes as native_bytes
from raum.perception.imu_prediction import (calibration_sha256, validate_imu_base, predict_imu_pose,
    IMU_PREDICTION_HORIZON_S, IMU_PREDICTION_MAX_ROWS)

SCHEMA = 'activebench_current_pose_composite_v1'
POSE_SCHEMA = 'activebench_current_pose_context_v1'
_ATTEST = {}
FRONTEND_POLICY = 'frontend_pose_commit_v1'
FRONTEND_PHASE_POLICIES = ('final_only_v1','first_vi_phase_probe_v1','first_vi_phase_v1')
FIRST_VI_BOUNDARY = 'first_vi_phase_complete_before_culling'
_FRONTEND_FIELDS = set(('schema policy boundary episode_id native_child_pid estimator_instance_id estimator_gauge_generation commit_revision target_joint_revision input_source_id input_source_index input_time_s input_rgb_sha256 source_id source_index source_time_s source_rgb_sha256 keyframe_slot retained_keyframe_count imu_count imu_end_s imu_sha256 calibration_sha256 metric_initialized inertial_ba_steps finite_state_status finite_state_scope T_world_camera velocity_world_body_m_s gyro_bias_body_rad_s acc_bias_body_m_s2 gravity_world_m_s2 state_storage_dtype cpu_completed_monotonic_s').split())


def _validate_first_vi_phase(c, snapshot, context, sources, native_store):
    p = c['phase_receipt']; m = snapshot.metadata
    fields = set(('schema input_source_index input_time_s metric_initialized_at_entry gauge_generation_at_entry '
        'inertial_ba_steps_at_entry first_phase_indices regular_updates previous_completed_proof '
        'phase_entered_monotonic_s phase_completed_monotonic_s capture_started_monotonic_s').split())
    _require(isinstance(p, Mapping) and set(p) == fields and p['schema'] == 'activebench_first_vi_phase_v1', 'first VI phase schema')
    _require(p['metric_initialized_at_entry'] is True and type(p['gauge_generation_at_entry']) is int
             and p['gauge_generation_at_entry'] == c['estimator_gauge_generation']
             and type(p['input_source_index']) is int and p['input_source_index'] == c['input_source_index'] == c['source_index']
             and p['input_time_s'] == c['input_time_s'] == c['source_time_s']
             and c['input_source_id'] == c['source_id'] and c['input_rgb_sha256'] == c['source_rgb_sha256']
             and type(p['first_phase_indices']) is list and p['first_phase_indices'] == [0,2], 'first VI phase input/metric/gauge/indices')
    prior = p['previous_completed_proof']
    _require(isinstance(prior, Mapping) and type(prior.get('revision')) is int
             and snapshot.revision <= prior['revision'] == c['target_joint_revision']-1
             and _digest(prior.get('manifest_sha256')), 'first VI phase previous revision/SHA')
    # A two-input ingest publishes native state between tracks, while the host
    # geometry pin remains at batch entry. Authenticate that real newer proof
    # without decoding/reloading its retained arrays or Gaussian surface.
    if prior['revision'] == snapshot.revision:
        _require(prior['manifest_sha256'] == snapshot.manifest_sha256, 'first VI phase previous manifest SHA')
        previous = m
    else:
        path = Path(native_store.root)/'manifests'/('%08d.json' % prior['revision'])
        data = native_store._read(path, native_store.max_manifest_bytes)
        _require(_sha(data) == prior['manifest_sha256'], 'first VI phase previous manifest SHA')
        previous = json.loads(data)
        _require(_canonical(previous) == data and previous.get('schema') == native_store.schema
                 and previous.get('full_inventory') is True
                 and previous.get('revision') == prior['revision']
                 and previous.get('episode_id') == c['episode_id']
                 and previous.get('worker_preset') == 'activebench_sync_v1'
                 and previous.get('online_gaussian_mapping') is True
                 and previous.get('publication_boundary') == m['publication_boundary'], 'first VI phase previous manifest identity')
    _require(previous['estimator_instance_id'] == c['estimator_instance_id']
             and previous['estimator_gauge_generation'] == c['estimator_gauge_generation']
             and previous['metric_initialized'] is True and previous['finite_state_status'] is True
             and previous['inertial_ba_steps'] >= m['inertial_ba_steps']
             and type(previous['completed_monotonic_s']) in (int,float)
             and math.isfinite(previous['completed_monotonic_s'])
             and previous['completed_monotonic_s'] <= p['phase_entered_monotonic_s'], 'first VI phase previous manifest health/gauge/clock')
    expected = dict(revision=prior['revision'], manifest_sha256=prior['manifest_sha256'],
        input_source_index=next((r['source_index'] for r in sources if r['time'] == previous['input_watermark_s']), None),
        input_time_s=previous['input_watermark_s'], metric_initialized=True, finite_state_status=True,
        inertial_ba_steps=previous['inertial_ba_steps'], episode_id=c['episode_id'], native_child_pid=c['native_child_pid'])
    # A prior filtered input can be newer than its retained geometry source. Its
    # index still must precede this input; the manifest watermark is authoritative.
    _require(isinstance(prior,Mapping) and set(prior) == set(expected)
             and expected['input_source_index'] is not None
             and all(type(prior[k]) is type(v) and prior[k] == v for k,v in expected.items())
             and type(prior['input_source_index']) is int and 0 <= prior['input_source_index'] < c['input_source_index']
             and prior['input_time_s'] < c['input_time_s'], 'first VI phase previous completed geometry proof')
    _require(type(p['inertial_ba_steps_at_entry']) is int
             and p['inertial_ba_steps_at_entry'] == prior['inertial_ba_steps'], 'first VI phase entry counter')
    rows = p['regular_updates']
    row_fields = set(('phase original_index modes use_mono inertial_ba_steps_before inertial_ba_steps_after inertial_ba_steps_delta graph_update_calls').split())
    _require(type(rows) is list and len(rows) == 2, 'first VI phase update inventory')
    before = p['inertial_ba_steps_at_entry']
    for row,index in zip(rows,[0,2]):
        _require(isinstance(row,Mapping) and set(row) == row_fields
                 and row['phase'] == 'first' and type(row['original_index']) is int and row['original_index'] == index
                 and row['modes'] in (['inertial'],['inertial_tracking']) and row['use_mono'] is (index == 2)
                 and type(row['graph_update_calls']) is int and row['graph_update_calls'] == 1
                 and all(type(row[k]) is int for k in ('inertial_ba_steps_before','inertial_ba_steps_after','inertial_ba_steps_delta'))
                 and row['inertial_ba_steps_before'] == before and row['inertial_ba_steps_delta'] > 0
                 and row['inertial_ba_steps_after'] == before+row['inertial_ba_steps_delta'], 'first VI phase actual update/mono/counter')
        before = row['inertial_ba_steps_after']
    _require(before == c['inertial_ba_steps'], 'first VI phase completed counter')
    clocks = [p[k] for k in ('phase_entered_monotonic_s','phase_completed_monotonic_s','capture_started_monotonic_s')]
    _require(all(type(t) in (int,float) and math.isfinite(t) for t in clocks)
             and context['epoch_monotonic_s']+c['input_time_s'] <= clocks[0] <= clocks[1] <= clocks[2]
             and clocks[2] == c['local_observation']['cpu_capture_started_monotonic_s']
             and clocks[2] <= c['cpu_completed_monotonic_s'], 'first VI phase causal clocks')


class FrontendPoseAbstained(ValueError):
    """Expected loss of this optional frontend publication's authority."""


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _frontend_local(c, root, context, policy):
    """Authenticate exactly one bounded retained-KF operand; no native authority."""
    if 'local_observation' not in c: return None
    d = c['local_observation']
    fields = set(('schema path sha256 size_bytes image_size prepared_image_size depth_kind depth_validity_policy depth_metric rgb_grid uncertainty_observed arrays cpu_capture_started_monotonic_s cpu_capture_completed_monotonic_s persistence_started_monotonic_s persistence_completed_monotonic_s').split())
    _require(isinstance(d, Mapping) and set(d) == fields and d['schema'] == 'activebench_frontend_local_observation_v1', 'local descriptor schema')
    path = Path(d['path'])
    _require(path.is_absolute() and path.parent == root and not path.is_symlink()
             and path.name == '%08d.local.npz' % c['commit_revision'], 'local owned sidecar path')
    _require(type(d['size_bytes']) is int and 0 < d['size_bytes'] <= 4*1024*1024
             and path.stat().st_size == d['size_bytes'] and _digest(d['sha256']), 'local sidecar bound')
    data = path.read_bytes(); _require(len(data) == d['size_bytes'] and _sha(data) == d['sha256'], 'local sidecar SHA')
    clocks = [d[k] for k in ('cpu_capture_started_monotonic_s','cpu_capture_completed_monotonic_s','persistence_started_monotonic_s','persistence_completed_monotonic_s')]
    _require(all(type(t) in (int,float) and math.isfinite(t) for t in clocks)
             and context['epoch_monotonic_s']+c['input_time_s'] <= clocks[0] <= clocks[1] <= clocks[2] <= clocks[3] <= c['cpu_completed_monotonic_s'], 'local sidecar chronology')
    size, prepared = d['image_size'], d['prepared_image_size']
    _require(type(size) is list and len(size) == 2 and all(type(v) is int and 0 < v <= 4096 for v in size)
             and type(prepared) is list and len(prepared) == 2 and all(type(v) is int for v in prepared)
             and prepared == [size[0]*8,size[1]*8], 'local grid sizes')
    w,h = size
    _require(d['depth_kind'] == 'native_video_inverse_disparity_camera_z'
             and d['rgb_grid'] == 'prepared_RGB_sampled_at_integer_native_disparity_grid_times_8'
             and d['depth_validity_policy'] == policy and type(d['depth_metric']) is bool and d['depth_metric'] is True
             and type(d['uncertainty_observed']) is bool, 'local policy/metric identity')
    expected = dict(pose_c2w_cv=('float32',(4,4)), prepared_rgb=('uint8',(h,w,3)),
        depth=('float32',(h,w)), depth_valid=('bool',(h,w)), static_weight=('float32',(h,w)), intrinsics_px=('float32',(4,)))
    _require(isinstance(d['arrays'],Mapping) and set(d['arrays']) == set(expected), 'local component inventory')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        _require(len(entries) == 6 and {e.filename for e in entries} == {k+'.npy' for k in expected}
                 and all(e.compress_type == zipfile.ZIP_STORED and e.file_size <= 4*1024*1024 for e in entries)
                 and sum(e.file_size for e in entries) <= 4*1024*1024, 'local archive members/compression/bound')
        for name,(dtype,shape) in expected.items():
            with archive.open(name+'.npy') as stream:
                version = np.lib.format.read_magic(stream)
                _require(version == (1,0), 'local NPY version')
                stored_shape, fortran, stored_dtype = np.lib.format.read_array_header_1_0(stream)
                _require(stored_shape == shape and stored_dtype == np.dtype(dtype) and not fortran, 'local NPY header')
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        arrays = {}
        for name,(dtype,shape) in expected.items():
            a = archive[name]; spec = d['arrays'][name]
            _require(isinstance(spec,Mapping) and set(spec) == {'dtype','shape','sha256'}
                     and spec['dtype'] == a.dtype.str and a.dtype == np.dtype(dtype) and spec['shape'] == list(a.shape) == list(shape)
                     and not a.dtype.hasobject and np.isfinite(a).all() and _sha(a.tobytes(order='C')) == spec['sha256'], 'local component '+name)
            arrays[name] = a
    from raum.planning.evidence import validate_depth_mask
    depth, mask = arrays['depth'], arrays['depth_valid']
    if policy == 'strict_positive_v1':
        _require(np.all(depth > 0) and np.all(mask), 'local strict positive depth')
    else: validate_depth_mask(depth, mask, policy)
    _require(np.all((arrays['static_weight'] >= 0) & (arrays['static_weight'] <= 1))
             and (d['uncertainty_observed'] or np.all(arrays['static_weight'] == 1))
             and np.all(arrays['intrinsics_px'][:2] > 0)
             and arrays['pose_c2w_cv'].tobytes() == np.asarray(c['T_world_camera'],dtype=np.float32).tobytes(), 'local pose/intrinsics/weights')
    value = dict(descriptor=d, arrays=arrays, source_id=c['source_id'], time_s=c['source_time_s'],
        input_watermark_s=c['input_time_s'], commit_revision=c['commit_revision'], target_joint_revision=c['target_joint_revision'])
    if c['boundary'] == FIRST_VI_BOUNDARY:
        value.update(frontend_boundary=FIRST_VI_BOUNDARY, frontend_phase_receipt=c['phase_receipt'])
    return _freeze(value)


def _frontend_prefixes(context, sources, rows):
    return _resumable_frontend_prefixes(context, sources, rows)[0]


def _resumable_frontend_prefixes(context, sources, rows, resume=None):
    """Per-source IMU prefix checkpoints. ``resume`` = (count, state, previous)
    continues after ``count`` sources whose checkpoints are final (a later IMU row
    already exists) and returns only the checkpoints of ``sources[count:]``, plus
    the resume point after this call's final checkpoints."""
    rows = np.ascontiguousarray(rows, dtype='<f8'); data = memoryview(rows.reshape(-1)).cast('B')
    first, state, previous = (0, hashlib.sha256(), 0) if resume is None else (resume[0], resume[1].copy(), resume[2])
    checkpoints, final = [], (first, state.copy(), previous)
    for source in sources[first:]:
        found = int(np.searchsorted(rows[:, 0], source['time'], side='left'))
        count = min(len(rows), found + 1)
        state.update(data[previous*56:count*56]); previous = count
        checkpoints.append(dict(source_index=source['source_index'], imu_count=count,
            imu_end_s=float(rows[count-1, 0]) if count else None, imu_sha256=state.copy().hexdigest()))
        if found < len(rows) and final[0] == source['source_index']:
            final = (final[0] + 1, state.copy(), previous)
    state.update(data[previous*56:])
    _require(state.hexdigest() == context['received_imu_sha256'], 'frontend full IMU prefix changed')
    return dict(schema='activebench_frontend_imu_prefixes_v1',
        imu_start_s=float(rows[0, 0]) if len(rows) else None, checkpoints=checkpoints), final


def _validate_frontend_prefixes(value, context, sources):
    _require(isinstance(value, Mapping) and set(value) == {'schema','imu_start_s','checkpoints'}
             and value['schema'] == 'activebench_frontend_imu_prefixes_v1', 'frontend IMU witness schema')
    count = context['received_imu_count']; start = value['imu_start_s']; rows = value['checkpoints']
    number = lambda x: type(x) in (int, float) and math.isfinite(x)
    _require((start is None if count == 0 else number(start) and 0 <= start <= context['received_imu_end_s'])
             and isinstance(rows, (list, tuple)) and len(rows) == len(sources) <= 4096, 'frontend IMU witness bound')
    previous = None
    for source, row in zip(sources, rows):
        _require(isinstance(row, Mapping) and set(row) == {'source_index','imu_count','imu_end_s','imu_sha256'}
                 and type(row['source_index']) is int and row['source_index'] == source['source_index']
                 and type(row['imu_count']) is int and 0 <= row['imu_count'] <= count and _digest(row['imu_sha256']), 'frontend IMU checkpoint fields')
        n = row['imu_count']; end = row['imu_end_s']
        _require((end is None and row['imu_sha256'] == _sha(b'') if n == 0 else number(end) and start <= end <= context['received_imu_end_s']), 'frontend IMU checkpoint end')
        if previous is not None:
            _require(n >= previous['imu_count'] and (n != previous['imu_count'] or dict(row, source_index=0) == dict(previous, source_index=0)), 'frontend IMU checkpoint order')
        if previous is not None and n > previous['imu_count'] and previous['imu_end_s'] is not None:
            _require(end > previous['imu_end_s'], 'frontend IMU checkpoint time order')
        if n == count: _require(row['imu_sha256'] == context['received_imu_sha256'], 'frontend terminal IMU checkpoint SHA')
        previous = row
    return value



def _plain(value):
    if isinstance(value, Mapping): return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [_plain(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    return value


def _canonical(value):
    return json.dumps(_plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sha(value): return hashlib.sha256(value).hexdigest()


def _freeze(value):
    if isinstance(value, Mapping): return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)): return tuple(_freeze(v) for v in value)
    if isinstance(value, np.ndarray): return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    return value


def _require(value, message):
    if not value: raise ValueError(message)


def _check(check):
    if check is not None: check()


def canonical_input_hashes(source_contexts, imu_rows):
    rows = np.asarray(imu_rows, dtype='<f8').reshape(-1, 7)
    return dict(received_rgb_count=len(source_contexts), received_rgb_inventory_sha256=rgb_inventory_sha256(source_contexts),
                received_imu_count=len(rows), received_imu_sha256=_sha(rows.tobytes(order='C')),
                received_imu_end_s=float(rows[-1, 0]) if len(rows) else None)


class ReceivedInputHasher:
    """``canonical_input_hashes`` over append-only sources/IMU rows, hashing only
    what was appended since the previous call (old items are never rehashed)."""
    def __init__(self):
        self._rgb, self._sources, self._imu, self._rows = hashlib.sha256(b'['), 0, hashlib.sha256(), 0

    def __call__(self, source_contexts, imu_rows):
        rows = np.asarray(imu_rows, dtype='<f8').reshape(-1, 7)
        _require(len(source_contexts) >= self._sources and len(rows) >= self._rows, 'received inventory shrank')
        for source in source_contexts[self._sources:]:
            self._rgb.update((b',' if self._sources else b'') + _canonical(source)); self._sources += 1
        self._imu.update(rows[self._rows:].tobytes(order='C')); self._rows = len(rows)
        rgb = self._rgb.copy(); rgb.update(b']')
        return dict(received_rgb_count=len(source_contexts), received_rgb_inventory_sha256=rgb.hexdigest(),
                    received_imu_count=len(rows), received_imu_sha256=self._imu.hexdigest(),
                    received_imu_end_s=float(rows[-1, 0]) if len(rows) else None)


def rgb_inventory_sha256(sources):
    """Canonical received inventory (all exact witnesses, ordered by index)."""
    return _sha(_canonical(sorted((_plain(s) for s in sources), key=lambda s: s['source_index'])))


@dataclass(frozen=True)
class CompositePosePin:
    geometry_snapshot: JointSnapshot
    pose_context: Mapping
    publication: Mapping
    manifest_path: str
    manifest_sha256: str
    host_revision: int
    episode_id: str
    local_observation: Mapping = None


def is_validated_composite(pin):
    entry = _ATTEST.get(id(pin))
    return (type(pin) is CompositePosePin and entry is not None and entry[0]() is pin
            and entry[1] == (id(pin.geometry_snapshot), id(pin.pose_context), id(pin.publication),
                             pin.manifest_path, pin.manifest_sha256, pin.host_revision, pin.episode_id, id(pin.local_observation)))


def _mint(snapshot, context, publication, path, digest, revision, episode, wrapper_bytes, local=None):
    pin = CompositePosePin(snapshot, _freeze(context), _freeze(publication), str(path), digest, revision, episode, local)
    key = id(pin)
    def expired(ref):
        entry = _ATTEST.get(key)
        if entry is not None and entry[0] is ref: _ATTEST.pop(key, None)
    identity = (id(snapshot), id(pin.pose_context), id(pin.publication), str(path), digest, revision, episode, id(local))
    _ATTEST[key] = (weakref.ref(pin, expired), identity, wrapper_bytes)
    return pin


@dataclass(frozen=True)
class _ReceivedProof:
    context: Mapping
    sources: tuple
    rows: np.ndarray
    inventory_path: str
    inventory_sha256: str
    frontend_imu_prefixes: Mapping = None


def _publication_matches(actual, original):
    actual = StatePublication.from_dict(_plain(actual)).to_dict()
    original = StatePublication.from_dict(_plain(original)).to_dict()
    ready = actual.pop('ready_for_planning'); prior = original.pop('ready_for_planning')
    _require(actual == original and (ready == prior or (prior is True and ready is False)),
             'changed publication identity or readiness promotion')


def _publication_span(timing, stage, **metadata):
    return nullcontext() if timing is None else timing.span(stage, **metadata)


# composite_store_policy shared_memory_v1 (2026-11-05 throughput_v1): the store's received-input inventories (one
# growing content-addressed JSON per publication, ~0.5 GB per 300 s run) are written under this tmpfs root during
# the run; the wrappers (the state manifests the platform checks against the host-owned method root) stay in the
# store root on disk and reference the inventories by absolute path. At consumer close the inventories are copied
# into the store root (archive_composite_store) and the root carries an ARCHIVED_FROM marker, so a reader opened
# on the archive resolves the live inventory paths to its own copies (the archive reads like the live store).
SHARED_COMPOSITE_ROOT = Path('/dev/shm/raum-composite')


def shared_composite_root(episode_id):
    return SHARED_COMPOSITE_ROOT / episode_id / 'current_pose'


def archive_composite_store(root, destination):
    """Copy a shared-memory composite root to disk once after the run (temporaries excluded); mark both."""
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    copied = files = 0
    for path in sorted(root.iterdir()):
        if path.is_file() and not path.name.startswith('.') and path.name != 'ARCHIVED':
            shutil.copy2(path, destination / path.name)
            copied += path.stat().st_size
            files += 1
    (destination / 'ARCHIVED_FROM').write_text(str(root.resolve()))
    (root / 'ARCHIVED').write_text(str(destination.resolve()))
    return dict(policy='composite_store_shared_memory_v1', live_root=str(root), archive=str(destination),
                archived_files=files, archived_bytes=copied)


class CompositePoseStore:
    def __init__(self, root, episode_id, native_store, calibration, native_pid, *, create=False,
                 frontend_phase_policy='final_only_v1', timing=None, persistence_policy='per_publication',
                 inventory_root=None):
        _require(frontend_phase_policy in FRONTEND_PHASE_POLICIES, 'unsupported frontend phase policy')
        _require(type(persistence_policy) is str and persistence_policy in ('per_publication', 'end_of_run'),
                 'unsupported host persistence policy')
        # Both policies publish the same authenticated immutable bytes. Buffered
        # publications are process-visible after flush/readback; crash durability
        # requires the existing post-reap full checkpoint to succeed.
        self.persistence_policy = persistence_policy
        self.timing = timing
        self.frontend_phase_policy = frontend_phase_policy
        self.root = Path(root).expanduser().resolve()
        _require(type(episode_id) is str and bool(episode_id), 'episode identity required')
        _require(type(native_pid) is int and native_pid > 0, 'actual native PID required')
        if create: self.root.mkdir(parents=True, exist_ok=True)
        _require(self.root.is_dir(), 'existing composite root required')
        self.inventory_root = self.root if inventory_root is None else Path(inventory_root).expanduser().resolve()
        if create: self.inventory_root.mkdir(parents=True, exist_ok=True)
        _require(self.inventory_root.is_dir(), 'existing composite inventory root required')
        marker = self.root / 'ARCHIVED_FROM'
        self._archived_from = Path(marker.read_text().strip()) if not create and marker.is_file() else None
        self.episode_id = episode_id; self.native_store = native_store
        self.calibration = _freeze(json.loads(_canonical(calibration)))
        self.calibration_sha256 = calibration_sha256(self.calibration)
        self.native_pid = native_pid; self.create = create
        self._proofs = {}; self._sources = {}; self._revision = 0; self._last_sequence = -1
        self.abstentions = []
        # Append-only sealed inventory: each source is canonicalized and validated
        # once; its bytes, plain/frozen forms and the running inventory hash are kept.
        self._sealed_plain = []; self._sealed_frozen = []; self._sealed_canonical = []
        self._rgb_state = hashlib.sha256(b'[')
        self._prefix_resume = None; self._prefix_canonical = []; self._prefix_frozen = []

    def register_validated_input(self, received_context, source_contexts, imu_rows, *, frontend_pose_prefixes=False):
        timing = getattr(self, 'timing', None)
        timing = None if timing is None else timing.bind(operation='register_input',
            sensor_sequence=received_context.get('consumed_packet', {}).get('sequence'))
        with _publication_span(timing, 'validation'):
            _require(self.create, 'read-only composite store cannot register input')
            context = json.loads(_canonical(received_context))
            rows = np.asarray(imu_rows)
            duration = context['deadline_monotonic_s'] - context['epoch_monotonic_s']
            _require(math.isfinite(duration) and 0 < duration <= 3600, 'bounded episode duration required')
            _require(len(source_contexts) <= 4096 and rows.nbytes <= math.ceil(duration*100)*7*8
                     and len(rows) <= math.ceil(duration*100), 'episode input inventory bound')
            _require(rows.ndim == 2 and rows.shape[1] == 7 and rows.dtype == np.float64,
                     'received prefix must be float64 Nx7')
            _require(np.isfinite(rows).all() and (not len(rows) or (rows[0, 0] >= 0 and np.all(np.diff(rows[:, 0]) > 0))), 'invalid received IMU prefix')
            sealed_count = len(self._sealed_plain)
            _require(len(source_contexts) >= sealed_count, 'received RGB inventory shrank')
            for source, plain, canonical in zip(source_contexts, self._sealed_plain, self._sealed_canonical):
                _require(source == plain or _canonical(source) == canonical, 'source witness changed')
            new = [json.loads(_canonical(s)) for s in source_contexts[sealed_count:]]
            new_canonical = [_canonical(s) for s in new]
            sources = self._sealed_plain + new
            rgb = self._rgb_state.copy()
            for index, canonical in enumerate(new_canonical, sealed_count):
                rgb.update((b',' if index else b'') + canonical)
            final_rgb = rgb.copy(); final_rgb.update(b']')
            self._validate_received(context, sources, rows, start=sealed_count, rgb_sha256=final_rgb.hexdigest())
            _require(context['consumed_packet']['sequence'] >= self._last_sequence, 'received sequence regressed')
            if self._proofs:
                previous = next(reversed(self._proofs.values()))
                _require(context['epoch_monotonic_s'] == previous.context['epoch_monotonic_s']
                         and context['deadline_monotonic_s'] == previous.context['deadline_monotonic_s']
                         and context['consumed_packet']['calibration_id'] == previous.context['consumed_packet']['calibration_id']
                         and context['consumed_packet']['measurement_time_s'] >= previous.context['consumed_packet']['measurement_time_s']
                         and context['validated_monotonic_s'] >= previous.context['validated_monotonic_s'], 'received episode clocks/calibration changed or regressed')
                _require(len(rows) >= len(previous.rows) and np.array_equal(rows[:len(previous.rows)], previous.rows), 'received IMU prefix changed')
            _require(len(sources) <= 4096, 'received RGB inventory bound')
            _require(type(frontend_pose_prefixes) is bool, 'frontend prefix opt-in must be boolean')
            prefixes = prefix_canonical = prefix_frozen = None
            if frontend_pose_prefixes:
                resume = self._prefix_resume
                tail, final = _resumable_frontend_prefixes(context, sources, rows, resume)
                stable = 0 if resume is None else resume[0]
                prefix_canonical = self._prefix_canonical[:stable] + [_canonical(c) for c in tail['checkpoints']]
                prefix_frozen = self._prefix_frozen[:stable] + [_freeze(c) for c in tail['checkpoints']]
                prefixes = dict(tail, checkpoints=prefix_frozen)
        # Same bytes as _canonical(dict(frontend_imu_prefixes=..., received_context=..., sources=...)),
        # assembled from the per-item canonical forms.
        with _publication_span(timing, 'canonical'):
            inventory = b'{'
            if prefixes is not None:
                inventory += (b'"frontend_imu_prefixes":{"checkpoints":[' + b','.join(prefix_canonical)
                              + b'],"imu_start_s":' + _canonical(prefixes['imu_start_s'])
                              + b',"schema":' + _canonical(prefixes['schema']) + b'},')
            inventory += (b'"received_context":' + _canonical(context) + b',"sources":['
                          + b','.join(self._sealed_canonical + new_canonical) + b']}')
            digest = _sha(inventory); path = self.inventory_root / ('input-' + digest + '.json')
        if not path.exists():
            temporary = self.inventory_root / ('.input-' + digest + '.tmp')
            with _publication_span(timing, 'open'):
                stream = temporary.open('xb')
            with stream:
                with _publication_span(timing, 'write'):
                    stream.write(inventory)
                with _publication_span(timing, 'flush'):
                    stream.flush()
                if self.persistence_policy == 'per_publication':
                    with _publication_span(timing, 'file_fsync'):
                        os.fsync(stream.fileno())
            with _publication_span(timing, 'rename'):
                os.rename(temporary, path)
            with _publication_span(timing, 'directory_open'):
                directory_fd = os.open(self.root, os.O_RDONLY)
            try:
                if self.persistence_policy == 'per_publication':
                    with _publication_span(timing, 'directory_fsync'):
                        os.fsync(directory_fd)
            finally:
                with _publication_span(timing, 'directory_close'):
                    os.close(directory_fd)
        with _publication_span(timing, 'readback'):
            _require(path.read_bytes() == inventory, 'immutable input inventory changed')
        with _publication_span(timing, 'proof_completion'):
            for source in new:
                frozen = _freeze(source); self._sources[source['source_id']] = frozen; self._sealed_frozen.append(frozen)
            self._sealed_plain = sources; self._sealed_canonical += new_canonical; self._rgb_state = rgb
            if prefixes is not None:
                self._prefix_resume = final
                self._prefix_canonical, self._prefix_frozen = prefix_canonical, prefix_frozen
            proof = _ReceivedProof(_freeze(context), tuple(self._sealed_frozen), _freeze(rows), str(path), digest,
                                   None if prefixes is None else MappingProxyType(dict(prefixes, checkpoints=tuple(prefix_frozen))))
            # Retain only the latest full prefix. Existing proofs remain valid while
            # explicitly held by the consumer; no per-publication prefix copies.
            self._proofs = {id(proof): proof}
            self._last_sequence = context['consumed_packet']['sequence']
        return proof

    def _validate_received(self, context, sources, rows, *, start=0, rgb_sha256=None):
        """``sources[:start]`` were validated against an earlier, not later, received
        context; every source check is an upper bound that later contexts keep."""
        required = {'episode_id','epoch_monotonic_s','deadline_monotonic_s','consumed_packet','validated_monotonic_s',
                    'received_rgb_count','received_rgb_inventory_sha256','received_imu_count','received_imu_sha256','received_imu_end_s'}
        _require(set(context) == required and context['episode_id'] == self.episode_id, 'received context fields/episode')
        packet = SensorPacket.from_dict(context['consumed_packet'])
        epoch = context['epoch_monotonic_s']; deadline = context['deadline_monotonic_s']; validated = context['validated_monotonic_s']
        _require(all(type(v) in (float, int) and math.isfinite(v) for v in (epoch, deadline, validated)), 'received clocks finite')
        _require(epoch <= packet.availability_monotonic_s <= validated <= deadline and epoch + packet.measurement_time_s <= packet.availability_monotonic_s,
                 'received availability/validation chronology')
        expected_calibration = self.calibration.get('calibration_id')
        if expected_calibration is not None: _require(packet.calibration_id == expected_calibration, 'consumed calibration identity')
        _require(type(context['received_imu_count']) is int and context['received_imu_count'] == len(rows)
                 and context['received_imu_sha256'] == _sha(rows.tobytes()), 'received IMU prefix inventory mismatch')
        _require(context['received_imu_end_s'] == (float(rows[-1, 0]) if len(rows) else None), 'received raw support end mismatch')
        if len(rows): _require(rows[-1, 0] <= packet.measurement_time_s, 'raw IMU ahead of consumed packet')
        _require(type(context['received_rgb_count']) is int and context['received_rgb_count'] == len(sources)
                 and context['received_rgb_inventory_sha256'] == (rgb_inventory_sha256(sources) if rgb_sha256 is None else rgb_sha256),
                 'received RGB inventory mismatch')
        _require([s['source_index'] for s in sources[start:]] == list(range(start, len(sources))), 'source indices must be contiguous and ordered')
        tail = sources[max(start - 1, 0):]
        _require(all(a['time'] < b['time'] and a['sequence'] < b['sequence'] for a,b in zip(tail,tail[1:])),
                 'source exposures/sequences must strictly increase')
        seen = set()
        for source in sources[start:]:
            old = self._sources.get(source['source_id'])
            _require(old is None or _canonical(old) == _canonical(source), 'source witness changed')
            self._validate_source(source, packet, context, check_file=old is None)
            _require(source['source_id'] not in seen, 'duplicate source'); seen.add(source['source_id'])

    def _validate_source(self, source, consumed, context, *, check_file=True):
        _require(set(source) == {'source_id','time','source_index','sequence','anchor','rgb_path','rgb_sha256','source_packet','validated_monotonic_s'}, 'source witness fields')
        packet = SensorPacket.from_dict(source['source_packet']); anchor = PlanningAnchor.from_dict(_plain(source['anchor']))
        _require(type(source['source_index']) is int and source['source_index'] >= 0 and source['source_id'] == 'stream:%06d' % source['source_index'], 'source ID/index')
        _require(source['time'] == packet.measurement_time_s == anchor.measurement_time_s and source['sequence'] == packet.sequence <= consumed.sequence,
                 'source packet identity/sequence')
        _require(anchor.controller_anchor_id == packet.controller_anchor_id and anchor.motion_generation == packet.motion_generation, 'original source anchor mismatch')
        _require(packet.calibration_id == consumed.calibration_id and packet.rgb_ref == source['rgb_path'], 'source calibration/RGB path')
        _require(context['epoch_monotonic_s'] + source['time'] <= packet.availability_monotonic_s <= source['validated_monotonic_s'] <= context['validated_monotonic_s']
                 and packet.availability_monotonic_s <= consumed.availability_monotonic_s and source['time'] <= consumed.measurement_time_s, 'source causal chronology')
        digest = source['rgb_sha256']
        _require(type(digest) is str and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'source RGB SHA required')
        path = Path(source['rgb_path'])
        _require(path.is_absolute(), 'absolute source RGB path required')
        if check_file:
            attested = getattr(self, '_rgb_attestations', {}).get(source['rgb_path'])
            if attested is not None and attested[0] == digest:
                # The consuming owner thread read and hashed exactly these bytes
                # (attest_rgb_content); the file must still be there with that size.
                _require(path.is_file() and path.stat().st_size == attested[1], 'source RGB content mismatch')
            else:
                _require(path.is_file() and _sha(path.read_bytes()) == digest, 'source RGB content mismatch')

    def attest_rgb_content(self, rgb_path, sha256, size):
        """Record that the registering owner computed ``sha256`` over ``size`` bytes
        read from ``rgb_path``; _validate_source then verifies the witness against
        this attestation (existence and size) instead of rereading and rehashing."""
        _require(self.create, 'only the registering owner can attest RGB content')
        _require(type(rgb_path) is str and type(sha256) is str and len(sha256) == 64 and type(size) is int and size >= 0,
                 'RGB attestation fields')
        if not hasattr(self, '_rgb_attestations'):
            self._rgb_attestations = {}
        self._rgb_attestations[rgb_path] = (sha256, size)

    def lookup_source(self, source_id):
        return self._sources.get(source_id)

    def _received(self, proof):
        _require(type(proof) is _ReceivedProof and self._proofs.get(id(proof)) is proof, 'private current received proof required')
        return proof

    def _native(self, snapshot):
        _require(type(snapshot) is JointSnapshot and is_validated_snapshot(snapshot) and snapshot.episode_id == self.episode_id, 'authentic native snapshot required')
        # Producer path uses the original store's independently authenticated,
        # detached immutable pin. Disk-reader path has just loaded/rehashed it.
        # Neither path mints or substitutes a native snapshot here.
        native_bytes(snapshot)
        m = snapshot.metadata
        _require('inertial_base' in m, 'opt-in native inertial_base field missing')
        base = m['inertial_base']
        eligible = (m['metric_initialized'] is True and m['finite_state_status'] is True
                    and m['inertial_ba_steps'] > 0 and len(snapshot.keyframes) > 0
                    and m['current_pose_source_id'] is not None and m['current_pose_c2w_cv'] is not None)
        _require((base is not None) == bool(eligible), 'native inertial_base eligibility mismatch')
        if base is not None:
            validate_imu_base(base, calibration=self.calibration)
            _require(base['native_revision'] == snapshot.revision and base['episode_id'] == self.episode_id and base['native_child_pid'] == self.native_pid,
                     'base native revision/episode/PID mismatch')
            m = snapshot.metadata
            _require(base['source_id'] == m['current_pose_source_id'] and base['source_time_s'] == m['current_pose_time_s']
                     and base['input_watermark_s'] == m['input_watermark_s'] and base['inertial_ba_steps'] == m['inertial_ba_steps']
                     and np.array_equal(base['T_world_camera'], m['current_pose_c2w_cv']), 'base/native current state mismatch')
            record = next((r for r in snapshot.keyframes if r['source_id'] == base['source_id']), None)
            _require(record is not None and base['source_index'] == record['source_index'], 'base native source index')
            _require(base['keyframe_slot'] == len(snapshot.keyframes)-1 and snapshot.keyframes[base['keyframe_slot']]['source_id'] == base['source_id'], 'base native keyframe slot')
            _require(np.array_equal(base['gravity_world_m_s2'], m['estimated_gravity_direction']), 'base native gravity mismatch')
        return base

    def select_prediction_target(self, snapshot, received_proof):
        proof = self._received(received_proof); base = self._native(snapshot)
        reason = None
        candidates = [s for s in proof.sources if proof.context['received_imu_end_s'] is not None and s['time'] <= proof.context['received_imu_end_s']]
        source = max(candidates, key=lambda s: (s['time'], s['source_index'])) if candidates else None
        if base is None: reason = 'no_completed_inertial_base'
        elif source is None: reason = 'no_received_RGB_before_raw_support_end'
        elif source['time'] < snapshot.metadata['input_watermark_s']: reason = 'latest_target_precedes_native_input_watermark'
        elif not 0 < source['time'] - base['source_time_s'] <= IMU_PREDICTION_HORIZON_S: reason = 'latest_target_outside_prediction_horizon'
        else:
            times = proof.rows[:, 0]
            start = int(np.searchsorted(times, base['source_time_s'], side='right') - 1)
            stop = int(np.searchsorted(times, source['time'], side='left')) + 1
            if start < 0 or stop > len(times) or stop - start > IMU_PREDICTION_MAX_ROWS: reason = 'missing_or_unbounded_received_bracket'
            else:
                rows = proof.rows[start:stop]
                try: predict_imu_pose(base, rows, target_time_s=source['time'], calibration=self.calibration)
                except ValueError as error: reason = str(error)
                else: return source, rows, start
        self.abstentions.append(dict(reason=reason, native_revision=snapshot.revision,
                                     consumed_sequence=proof.context['consumed_packet']['sequence']))
        del self.abstentions[:-256]
        return None

    def publish_native(self, snapshot, original_publication, received_context, *, check_cancel=None):
        proof = self._received(received_context); self._native(snapshot)
        original = StatePublication.from_dict(_plain(original_publication))
        m = snapshot.metadata
        _require(original.state_ref.revision == snapshot.revision and original.payload_sha256 == snapshot.manifest_sha256
                 and original.state_ref.payload_ref == snapshot.manifest_path and original.state_ref.source_watermark_s == m['input_watermark_s']
                 and original.state_ref.completed_monotonic_s == m['completed_monotonic_s'] and original.payload_format == m['schema'], 'original native publication mismatch')
        source = self.lookup_source(m['current_pose_source_id']) if m['current_pose_source_id'] is not None else None
        _require(m['current_pose_source_id'] is None or source is not None, 'native pose lacks received source witness')
        _require(original.consumed_sensor_sequence <= proof.context['consumed_packet']['sequence']
                 and original.state_ref.completed_monotonic_s <= original.state_ref.published_monotonic_s
                 and original.state_ref.published_monotonic_s <= time.monotonic(), 'native original publication chronology')
        _require(source is not None or original.ready_for_planning is False, 'unavailable native cannot be ready')
        if source is not None:
            _require(source['anchor'] == _freeze(original.planning_anchor.to_dict()) and source['time'] == m['current_pose_time_s']
                     and source['sequence'] <= original.consumed_sensor_sequence
                     and source['source_packet']['availability_monotonic_s'] <= original.state_ref.completed_monotonic_s, 'native original anchor/chronology mismatch')
        return self._publish(snapshot, proof, source, original.ready_for_planning, original.planning_anchor.to_dict(), None, None, original.to_dict(), check_cancel)

    def publish_prediction(self, snapshot, source_context, received_context, imu_rows, *, global_row_start, check_cancel=None):
        proof = self._received(received_context)
        selected = self.select_prediction_target(snapshot, proof)
        _require(selected is not None, 'prediction has no eligible latest target')
        source, rows, start = selected
        _require(source_context is source and type(global_row_start) is int and global_row_start == start
                 and isinstance(imu_rows, np.ndarray) and imu_rows.dtype == rows.dtype and np.array_equal(imu_rows, rows), 'prediction target/received interval identity mismatch')
        result = predict_imu_pose(snapshot.metadata['inertial_base'], rows, target_time_s=source['time'], calibration=self.calibration, check_cancel=check_cancel)
        return self._publish(snapshot, proof, source, True, _plain(source['anchor']), result, start, None, check_cancel)

    def _frontend_commit(self, snapshot, reference, context, sources, prefixes, actual_rows=None):
        _require(isinstance(reference, Mapping) and set(reference) == {'path','sha256','commit_revision'}
                 and type(reference['commit_revision']) is int and reference['commit_revision'] > 0
                 and _digest(reference['sha256']), 'frontend commit reference fields')
        _require(surface_gaussian_count(snapshot) > 0, 'frontend geometry must have a committed surface')
        root = Path(self.native_store.root).parent / 'frontend_pose_commits'
        _require(root.is_dir() and not root.is_symlink(), 'frontend commit root must be owned')
        root = root.resolve()
        path = Path(reference['path'])
        _require(path.is_absolute() and path.parent == root and not path.is_symlink()
                 and path.name == '%08d.json' % reference['commit_revision'] and path.stat().st_size <= 16384, 'frontend commit owned path/bound')
        data = path.read_bytes(); _require(_sha(data) == reference['sha256'], 'frontend commit SHA')
        c = json.loads(data)
        early = c.get('boundary') == FIRST_VI_BOUNDARY
        fields = _FRONTEND_FIELDS | {'local_observation','phase_receipt'} if early else None
        _require(_canonical(c) == data and (set(c) == fields if early else
            set(c) in (_FRONTEND_FIELDS, _FRONTEND_FIELDS | {'local_observation'})), 'frontend commit canonical schema/fields')
        if early:
            _require(self.frontend_phase_policy != 'final_only_v1', 'early frontend boundary requires explicit phase policy')
        fixed = dict(schema='activebench_frontend_pose_commit_v1', policy=FRONTEND_POLICY,
            boundary=FIRST_VI_BOUNDARY if early else 'frontend_complete_before_shared_surface', episode_id=self.episode_id,
            native_child_pid=self.native_pid, estimator_instance_id=self.episode_id+':native:'+str(self.native_pid),
            calibration_sha256=self.calibration_sha256, metric_initialized=True, finite_state_status=True,
            finite_state_scope='all_retained_poses_velocities_biases', state_storage_dtype='float32')
        _require(all(type(c[k]) is type(v) and c[k] == v for k,v in fixed.items()), 'frontend commit producer/finite/calibration identity')
        for key, minimum in (('estimator_gauge_generation',0),('commit_revision',1),('target_joint_revision',1),('input_source_index',0),('source_index',0),('keyframe_slot',0),('retained_keyframe_count',1),('imu_count',1),('inertial_ba_steps',1)):
            _require(type(c[key]) is int and minimum <= c[key] <= 2**31-1, 'frontend commit integer '+key)
        _require(c['commit_revision'] == reference['commit_revision'] and c['keyframe_slot'] == c['retained_keyframe_count']-1
                 and c['target_joint_revision'] > snapshot.revision and c['source_index'] <= c['input_source_index'], 'frontend independent revision/slot identity')
        for key in ('input_time_s','source_time_s','imu_end_s','cpu_completed_monotonic_s'):
            _require(type(c[key]) in (int,float) and math.isfinite(c[key]) and c[key] >= 0, 'frontend finite clock '+key)
        _require(c['source_time_s'] <= c['input_time_s'] <= context['consumed_packet']['measurement_time_s']
                 and context['validated_monotonic_s'] <= c['cpu_completed_monotonic_s'] <= context['deadline_monotonic_s']
                 and context['epoch_monotonic_s']+c['input_time_s'] <= c['cpu_completed_monotonic_s'] <= time.monotonic(), 'frontend causal clock identity')
        source = None; input_source = None
        for row in sources:
            if row['source_index'] == c['source_index']: source = row
            if row['source_index'] == c['input_source_index']: input_source = row
        _require(source is not None and input_source is not None, 'frontend sources missing from sealed proof')
        for row, prefix in ((source,''),(input_source,'input_')):
            _require(c[prefix+'source_id'] == row['source_id'] and c[prefix+('time_s' if prefix else 'source_time_s')] == row['time']
                     and c[prefix+('rgb_sha256' if prefix else 'source_rgb_sha256')] == row['rgb_sha256'], 'frontend sealed RGB/source identity')
        _require(c['retained_keyframe_count'] <= len(sources) and c['inertial_ba_steps'] >= snapshot.metadata['inertial_ba_steps'], 'frontend retained/counter bounds')
        witness = _validate_frontend_prefixes(prefixes, context, sources)
        point = witness['checkpoints'][c['input_source_index']]
        _require(all(c[k] == point[k] for k in ('imu_count','imu_end_s','imu_sha256'))
                 and witness['imu_start_s'] <= c['input_time_s'] <= c['imu_end_s'], 'frontend exact native IMU prefix/right bracket')
        if actual_rows is not None:
            count = min(len(actual_rows), int(np.searchsorted(actual_rows[:, 0], c['input_time_s'], side='left'))+1)
            _require(count == c['imu_count'] and actual_rows[count-1, 0] == c['imu_end_s'] and _sha(np.ascontiguousarray(actual_rows[:count], dtype='<f8').tobytes()) == c['imu_sha256'], 'frontend live raw IMU prefix')
        from raum.planning.evidence import validate_se3
        pose = np.asarray(c['T_world_camera']); _require(pose.dtype.kind in 'fiu', 'frontend pose numeric storage'); validate_se3(pose)
        _require(np.array_equal(pose, pose.astype(np.float32).astype(pose.dtype)), 'frontend pose float32 storage')
        for key in ('velocity_world_body_m_s','gyro_bias_body_rad_s','acc_bias_body_m_s2','gravity_world_m_s2'):
            value = np.asarray(c[key]); _require(value.shape == (3,) and value.dtype.kind in 'fiu' and np.isfinite(value).all(), 'frontend finite vector '+key)
            if key != 'gravity_world_m_s2':
                _require(np.array_equal(value, value.astype(np.float32).astype(value.dtype)), 'frontend vector float32 storage')
        m = snapshot.metadata
        _require(m['metric_initialized'] is True and m['finite_state_status'] is True and m['inertial_base'] is not None, 'frontend geometry health')
        if (c['estimator_instance_id'] != m['estimator_instance_id'] or c['estimator_gauge_generation'] != m['estimator_gauge_generation']):
            raise FrontendPoseAbstained('gauge_mismatch')
        local = _frontend_local(c, root, context, self.native_store.depth_validity_policy)
        if early: _validate_first_vi_phase(c, snapshot, context, sources, self.native_store)
        return c, source, local

    def authenticate_frontend_capture(self, snapshot, commit_reference, received_proof, *, check_cancel=None):
        """Probe authentication only: no wrapper, host revision, pin or publication."""
        _require(self.create and self.frontend_phase_policy == 'first_vi_phase_probe_v1', 'capture requires explicit probe owner')
        _check(check_cancel)
        if snapshot is None: raise FrontendPoseAbstained('no_prior_geometry')
        proof = self._received(received_proof); base = self._native(snapshot)
        if base is None: raise FrontendPoseAbstained('no_prior_geometry')
        if time.monotonic() >= proof.context['deadline_monotonic_s']: raise FrontendPoseAbstained('expired')
        c, source, local = self._frontend_commit(snapshot, commit_reference, proof.context, proof.sources,
            proof.frontend_imu_prefixes, proof.rows)
        _require(c['boundary'] == FIRST_VI_BOUNDARY
                 and c['commit_revision'] > getattr(self, '_frontend_capture_revision', 0), 'capture boundary/sequence')
        completed = time.monotonic()
        _check(check_cancel)
        self._frontend_capture_revision = c['commit_revision']
        return c, completed

    def publish_frontend_pose(self, snapshot, commit_reference, received_proof, *, check_cancel=None,
                              return_authentication=False):
        _check(check_cancel)
        if snapshot is None: raise FrontendPoseAbstained('no_prior_geometry')
        proof = self._received(received_proof); base = self._native(snapshot)
        if base is None or not surface_gaussian_count(snapshot):
            raise FrontendPoseAbstained('no_prior_geometry')
        if time.monotonic() >= proof.context['deadline_monotonic_s']: raise FrontendPoseAbstained('expired')
        c, source, local = self._frontend_commit(snapshot, commit_reference, proof.context, proof.sources, proof.frontend_imu_prefixes, proof.rows)
        authenticated = time.monotonic() if return_authentication else None
        _require(c['boundary'] != FIRST_VI_BOUNDARY or self.frontend_phase_policy == 'first_vi_phase_v1',
                 'probe observation cannot create a publication')
        _require(c['commit_revision'] > getattr(self, '_frontend_commit_revision', 0), 'frontend commit sequence regressed/repeated')
        result = self._publish(snapshot, proof, source, True, _plain(source['anchor']), None, None, None,
            check_cancel, frontend=(c, _plain(commit_reference), local))
        self._frontend_commit_revision = c['commit_revision']
        # Read-only handoff of the authenticated commit record (reactive-layer S3: the reactive-depth child takes
        # its scale anchor from exactly this commit); nothing in the publication path reads it.
        self.last_frontend_commit = c
        return (*result, authenticated) if return_authentication else result

    def _pose(self, snapshot, context, source, prediction, revision, *, frontend=None):
        m = snapshot.metadata
        value = dict(schema=POSE_SCHEMA, kind='imu_prediction' if prediction is not None else ('retained_native' if source is not None else 'unavailable'),
                     T_world_camera=_plain(prediction['T_world_camera']) if prediction is not None else _plain(m['current_pose_c2w_cv']),
                     time_s=source['time'] if source is not None else m['current_pose_time_s'], source_id=source['source_id'] if source is not None else None,
                     source_index=source['source_index'] if source is not None else None, anchor=_plain(source['anchor']) if source is not None else None,
                     host_revision=revision, native_revision=snapshot.revision, native_manifest_path=snapshot.manifest_path,
                     native_manifest_sha256=snapshot.manifest_sha256, geometry_signature=snapshot.geometry_signature,
                     received_input_watermark_s=context['consumed_packet']['measurement_time_s'], received_imu_end_s=context['received_imu_end_s'],
                     native_current_pose_time_s=m['current_pose_time_s'], native_input_watermark_s=m['input_watermark_s'],
                     native_completed_monotonic_s=m['completed_monotonic_s'], native_current_pose_kind=m['current_pose_kind'],
                     native_tracking_watermark_s=m['tracking_watermark_s'], native_imu_watermark_s=m['imu_watermark_s'],
                     native_snapshot_time_s=m.get('snapshot_time_s'))
        if frontend is not None:
            c, reference, _ = frontend
            value.update(kind='frontend_native', T_world_camera=c['T_world_camera'],
                geometry_native_revision=snapshot.revision, pose_commit_revision=c['commit_revision'],
                target_joint_revision=c['target_joint_revision'], frontend_commit_reference=_plain(reference),
                frontend_input_watermark_s=c['input_time_s'], frontend_cpu_completed_monotonic_s=c['cpu_completed_monotonic_s'])
            if c['boundary'] == FIRST_VI_BOUNDARY:
                value.update(frontend_boundary=FIRST_VI_BOUNDARY, frontend_phase_receipt=_plain(c['phase_receipt']))
        if prediction is not None:
            stable = _plain(prediction); stable.pop('diagnostics')
            value.update(prediction=stable, inertial_base=_plain(m['inertial_base']), calibration_sha256=self.calibration_sha256,
                         velocity_world_body_m_s=stable['velocity_world_body_m_s'])
        return value

    def _publish(self, snapshot, proof, source, ready, anchor, prediction, start, original, check, *, frontend=None):
        timing = getattr(self, 'timing', None)
        timing = None if timing is None else timing.bind(operation='publish',
            host_revision=self._revision + 1, sensor_sequence=proof.context['consumed_packet']['sequence'])
        with _publication_span(timing, 'validation'):
            _require(self.create, 'read-only composite store cannot publish')
            _check(check); context = _plain(proof.context)
            _require(snapshot.metadata['input_watermark_s'] <= context['consumed_packet']['measurement_time_s'], 'native input ahead of received watermark')
            self._revision += 1; revision = self._revision
            pose = self._pose(snapshot, context, source, prediction, revision, frontend=frontend)
        with _publication_span(timing, 'canonical'):
            body = dict(schema=SCHEMA, episode_id=self.episode_id, host_revision=revision, native_pid=self.native_pid,
                        calibration=_plain(self.calibration), calibration_sha256=self.calibration_sha256,
                        pose_context=pose, received_context=context, source_context=_plain(source),
                        inventory_path=proof.inventory_path, inventory_sha256=proof.inventory_sha256,
                        native_manifest_path=snapshot.manifest_path, native_manifest_sha256=snapshot.manifest_sha256,
                        original_publication=original, planning_anchor=anchor, ready_for_planning=ready,
                        interval=None if prediction is None else dict(global_row_start=start, rows=_plain(prediction['used_interval_rows']),
                                                                     dtype='<f8', global_row_stop=start+len(prediction['used_interval_rows'])),
                        composition_before_persistence_monotonic_s=time.monotonic())
            if frontend is not None: body['frontend_commit_reference'] = _plain(frontend[1])
            payload = _canonical(body); _require(len(payload) <= 512*1024, 'bounded wrapper exceeded')
        path = self.root / ('composite-%08d.json' % revision)
        temporary = self.root / ('.composite-%08d.tmp' % revision)
        _require(not path.exists(), 'immutable wrapper revision path already exists')
        with _publication_span(timing, 'open'):
            stream = temporary.open('xb')
        with stream:
            with _publication_span(timing, 'write'):
                stream.write(payload)
            with _publication_span(timing, 'flush'):
                stream.flush()
            if self.persistence_policy == 'per_publication':
                with _publication_span(timing, 'file_fsync'):
                    os.fsync(stream.fileno())
        with _publication_span(timing, 'cancellation_check', phase='before_rename'):
            _check(check)
        with _publication_span(timing, 'rename'):
            os.rename(temporary, path)
        with _publication_span(timing, 'directory_open'):
            directory_fd = os.open(self.root, os.O_RDONLY)
        try:
            if self.persistence_policy == 'per_publication':
                with _publication_span(timing, 'directory_fsync'):
                    os.fsync(directory_fd)
        finally:
            with _publication_span(timing, 'directory_close'):
                os.close(directory_fd)
        with _publication_span(timing, 'readback'):
            _require(path.read_bytes() == payload, 'wrapper persistence readback mismatch')
        with _publication_span(timing, 'cancellation_check', phase='after_readback'):
            _check(check)
        completed = time.monotonic()
        with _publication_span(timing, 'publication_completion'):
            if frontend is not None and completed > context['deadline_monotonic_s']:
                raise FrontendPoseAbstained('expired')
            packet = SensorPacket.from_dict(context['consumed_packet'])
            _require(context['validated_monotonic_s'] <= completed <= context['deadline_monotonic_s']
                     and snapshot.metadata['completed_monotonic_s'] <= completed, 'host completion chronology')
            publication = StatePublication(StateRef(revision, packet.measurement_time_s, completed, time.monotonic(), str(path)),
                PlanningAnchor.from_dict(anchor), packet.sequence, SCHEMA, _sha(payload), ready).to_dict()
            pin = _mint(snapshot, pose, publication, path, _sha(payload), revision, self.episode_id, len(payload), frontend[2] if frontend else None)
        return publication, pin

    def _owned_bytes(self, path, digest, limit):
        path = Path(path)
        if self._archived_from is not None and path.parent == self._archived_from:
            path = self.root / path.name  # archived copy of a shared-memory inventory root: same names, this root
        _require(path.is_absolute() and path.parent in (self.root, self.inventory_root) and not path.is_symlink(),
                 'reference outside owned composite root')
        _require(path.stat().st_size <= limit, 'bounded disk reference exceeded')
        data = path.read_bytes(); _require(_sha(data) == digest, 'disk reference SHA mismatch')
        return data

    def _read_owned(self, path, digest, limit):
        return json.loads(self._owned_bytes(path, digest, limit))

    # Reader-side sealed inventory cache. The producer appends sources to an
    # append-only canonical inventory, so a later inventory of the same episode is
    # the previous sources' exact canonical bytes followed by new sources. Keeping
    # the last validated inventory lets a load parse only the new sources, extend
    # the inventory hash and re-validate only new witnesses (every per-source
    # check against the received context is an upper bound a later context keeps,
    # see _validate_received). Anything that does not extend byte-for-byte takes
    # the full path below, unchanged.
    incremental_inventory = True

    def _extend_inventory(self, data, path, digest, cached):
        """Parse ``data`` as the cached inventory plus new sources, or return None."""
        if str(path) == cached['path'] and digest == cached['digest']:
            return cached['fields'], cached['sources'], cached['prefix'], cached['rgb_state'], []
        text = data.decode('ascii')  # canonical JSON is ASCII: byte offsets equal text offsets
        decoder = json.JSONDecoder(); fields = {}; pos = 1
        if text[:1] != '{':
            return None
        while True:
            key, pos = decoder.raw_decode(text, pos)
            if type(key) is not str or text[pos:pos + 1] != ':' or key in fields:
                return None
            pos += 1
            if key == 'sources':
                break
            fields[key], pos = decoder.raw_decode(text, pos)
            if text[pos:pos + 1] != ',':
                return None
            pos += 1
        prefix = cached['prefix']
        if text[pos:pos + 1] != '[' or not text.startswith(prefix, pos + 1):
            return None
        rest = text[pos + 1 + len(prefix):]
        if not rest.endswith(']}'):
            return None
        body = rest[:-2]
        if body:
            if prefix:
                if body[:1] != ',':
                    return None
                body = body[1:]
            new = json.loads('[' + body + ']')
            if type(new) is not list or not new:
                return None
        else:
            new = []
        canonical = [_canonical(source).decode('ascii') for source in new]
        added = ((',' if prefix else '') + ','.join(canonical)) if new else ''
        state = cached['rgb_state'].copy(); state.update(added.encode('ascii'))
        return fields, cached['sources'] + new, prefix + added, state, new

    def _sealed_inventory(self, data, path, digest):
        """(inventory, sources, extension): extension is None on the full path,
        else the cached-prefix state this inventory extends."""
        cached = getattr(self, '_inventory', None) if self.incremental_inventory else None
        if cached is not None and cached['episode_id'] == self.episode_id:
            try:
                parsed = self._extend_inventory(data, path, digest, cached)
            except (ValueError, UnicodeDecodeError, KeyError, TypeError, IndexError):
                parsed = None
            if parsed is not None:
                fields, sources, prefix, state, new = parsed
                return dict(fields, sources=sources), sources, dict(prefix=prefix, rgb_state=state, count=cached['count'],
                    new=new, context=cached['context'], packet=cached['packet'])
        inventory = json.loads(data)
        return inventory, inventory['sources'], None

    def _seal_inventory(self, path, digest, inventory, sources, context, packet, extension):
        if extension is None:
            prefix = ','.join(_canonical(source).decode('ascii') for source in sources)
            state = hashlib.sha256(b'[' + prefix.encode('ascii'))
        else:
            prefix, state = extension['prefix'], extension['rgb_state']
        self._inventory = dict(episode_id=self.episode_id, path=str(path), digest=digest, sources=sources, count=len(sources),
            fields={key: value for key, value in inventory.items() if key != 'sources'},
            prefix=prefix, rgb_state=state, context=context, packet=packet)

    @staticmethod
    def _context_extends(context, packet, previous, previous_packet):
        """The checks of _validate_source that read the received context/packet
        all hold under a later context with the same epoch and calibration and
        nondecreasing validation, sequence, availability and measurement times."""
        try:
            return bool(context['epoch_monotonic_s'] == previous['epoch_monotonic_s']
                        and context['validated_monotonic_s'] >= previous['validated_monotonic_s']
                        and packet.calibration_id == previous_packet.calibration_id
                        and packet.sequence >= previous_packet.sequence
                        and packet.availability_monotonic_s >= previous_packet.availability_monotonic_s
                        and packet.measurement_time_s >= previous_packet.measurement_time_s)
        except (KeyError, TypeError, AttributeError):
            return False

    def load(self, publication, *, check_cancel=None):
        """Load operands AFTER caller verifies exact host publication/request.

        Final completion/publication clocks are authenticated by that caller.
        All persisted references, received witnesses and math are verified here.
        This function grants no readiness or action/source freshness extension.
        """
        _check(check_cancel)
        pub = StatePublication.from_dict(_plain(publication))
        _require(pub.payload_format == SCHEMA, 'composite publication schema')
        body = self._read_owned(pub.state_ref.payload_ref, pub.payload_sha256, 512*1024)
        _require(body['schema'] == SCHEMA and body['episode_id'] == self.episode_id and body['native_pid'] == self.native_pid
                 and body['host_revision'] == pub.state_ref.revision, 'wrapper episode/revision/PID')
        _require(_canonical(body['calibration']) == _canonical(self.calibration) and body['calibration_sha256'] == self.calibration_sha256,
                 'wrapper calibration mismatch')
        data = self._owned_bytes(body['inventory_path'], body['inventory_sha256'], 16*1024*1024)
        inventory, sources, extension = self._sealed_inventory(data, body['inventory_path'], body['inventory_sha256'])
        context = body['received_context']
        start = 0 if extension is None else extension['count']  # leading sources already parsed/ordered/validated
        tail_ordered = [s['source_index'] for s in sources[start:]] == list(range(start, len(sources)))
        if extension is not None and tail_ordered:  # in index order, so the running hash is the sorted canonical hash
            final = extension['rgb_state'].copy(); final.update(b']'); inventory_sha256 = final.hexdigest()
        else:
            inventory_sha256 = rgb_inventory_sha256(sources)
        _require(inventory['received_context'] == context and len(sources) <= 4096
                 and len(sources) == context['received_rgb_count'] and inventory_sha256 == context['received_rgb_inventory_sha256'], 'sealed input inventory mismatch')
        _require(tail_ordered and all(a['time'] < b['time'] and a['sequence'] < b['sequence']
                                      for a,b in zip(sources[max(start-1,0):],sources[max(start,1):])), 'loaded source inventory order')
        duration = context['deadline_monotonic_s'] - context['epoch_monotonic_s']
        _require(math.isfinite(duration) and 0 < duration <= 3600 and type(context['received_imu_count']) is int
                 and 0 <= context['received_imu_count'] <= math.ceil(duration*100), 'loaded episode input bound')
        packet = SensorPacket.from_dict(context['consumed_packet'])
        _require(context['episode_id'] == self.episode_id and context['epoch_monotonic_s'] <= packet.availability_monotonic_s <= context['validated_monotonic_s']
                 <= body['composition_before_persistence_monotonic_s'] <= pub.state_ref.completed_monotonic_s <= pub.state_ref.published_monotonic_s <= context['deadline_monotonic_s']
                 and context['epoch_monotonic_s'] + packet.measurement_time_s <= packet.availability_monotonic_s, 'loaded actual protocol chronology')
        wrapper_source = body['source_context']
        validated = start if start and self._context_extends(context, packet, extension['context'], extension['packet']) else 0
        _check(check_cancel)
        for index, source in enumerate(sources):
            if index < validated and source != wrapper_source:
                continue  # witness validated under a context this one extends
            _check(check_cancel); self._validate_source(source, packet, context, check_file=source == wrapper_source)
        self._seal_inventory(body['inventory_path'], body['inventory_sha256'], inventory, sources, context, packet, extension)
        _require(pub.consumed_sensor_sequence == packet.sequence and pub.state_ref.source_watermark_s == packet.measurement_time_s
                 and pub.planning_anchor.to_dict() == body['planning_anchor'] and pub.planning_anchor.measurement_time_s <= packet.measurement_time_s,
                 'loaded publication/causal witness mismatch')
        _require(pub.ready_for_planning == body['ready_for_planning'] or (body['ready_for_planning'] is True and pub.ready_for_planning is False), 'readiness promotion')
        snapshot = self.native_store.load(body['native_manifest_path'], expected_sha256=body['native_manifest_sha256'])
        base = self._native(snapshot)
        _require(snapshot.metadata['completed_monotonic_s'] <= pub.state_ref.completed_monotonic_s
                 and snapshot.metadata['input_watermark_s'] <= packet.measurement_time_s, 'native/host chronology')
        source = body['source_context']
        if source is not None:
            _require(any(s == source for s in sources), 'source missing from sealed received inventory')
        prediction = None; interval = body['interval']; frontend = None
        if 'frontend_commit_reference' in body:
            _require(interval is None and body['original_publication'] is None and source is not None
                     and body['pose_context']['kind'] == 'frontend_native' and body['ready_for_planning'] is True, 'frontend wrapper dispatch')
            c, selected, local = self._frontend_commit(snapshot, body['frontend_commit_reference'], context, sources, inventory.get('frontend_imu_prefixes'))
            _require(_canonical(selected) == _canonical(source) and _plain(selected['anchor']) == body['planning_anchor'], 'frontend wrapper source/anchor')
            frontend = c, body['frontend_commit_reference'], local
        elif interval is not None:
            _require(base is not None and source is not None and body['original_publication'] is None, 'prediction base/source required')
            candidates = [s for s in sources if context['received_imu_end_s'] is not None and s['time'] <= context['received_imu_end_s']]
            _require(candidates and source == max(candidates, key=lambda s: (s['time'], s['source_index'])), 'prediction did not select latest eligible source')
            _require(source['time'] >= snapshot.metadata['input_watermark_s'], 'prediction target precedes native input watermark')
            _require(0 < source['time'] - base['source_time_s'] <= IMU_PREDICTION_HORIZON_S, 'positive bounded propagation required')
            rows = np.asarray(interval['rows'], dtype='<f8')
            start = interval['global_row_start']; stop = interval['global_row_stop']
            _require(type(start) is int and type(stop) is int and 0 <= start < stop <= context['received_imu_count']
                     and rows.shape == (stop-start, 7) and len(rows) <= IMU_PREDICTION_MAX_ROWS and interval['dtype'] == '<f8'
                     and rows[-1, 0] <= context['received_imu_end_s'], 'bounded causal interval identity')
            prediction = predict_imu_pose(base, rows, target_time_s=source['time'], calibration=self.calibration, check_cancel=check_cancel)
            _require(len(prediction['used_interval_rows']) == len(rows), 'nonminimal bracket interval')
        else:
            original = StatePublication.from_dict(body['original_publication'])
            m = snapshot.metadata
            _require(original.state_ref.revision == snapshot.revision and original.payload_sha256 == snapshot.manifest_sha256
                     and original.state_ref.payload_ref == snapshot.manifest_path and original.payload_format == m['schema']
                     and original.state_ref.completed_monotonic_s == m['completed_monotonic_s'] and original.state_ref.source_watermark_s == m['input_watermark_s']
                     and original.ready_for_planning == body['ready_for_planning'] and original.planning_anchor.to_dict() == body['planning_anchor'], 'loaded original native publication mismatch')
            _require((source is None and m['current_pose_source_id'] is None) or
                     (source is not None and source['source_id'] == m['current_pose_source_id'] and source['time'] == m['current_pose_time_s']
                      and source['anchor'] == body['planning_anchor']), 'loaded native source mismatch')
        pose = self._pose(snapshot, context, source, prediction, body['host_revision'], frontend=frontend)
        _require(_canonical(pose) == _canonical(body['pose_context']), 'recomputed pose context mismatch')
        _check(check_cancel)
        return _mint(snapshot, pose, pub.to_dict(), pub.state_ref.payload_ref, pub.payload_sha256, pub.state_ref.revision, self.episode_id, len(_canonical(body)), frontend[2] if frontend else None)


class CompositeHandoff:
    """Caller serialized, bounded independent pins; no action authority."""
    def __init__(self, episode_id, max_revisions=4, max_bytes=32*1024*1024):
        _require(type(episode_id) is str and episode_id and type(max_revisions) is int and max_revisions > 0
                 and type(max_bytes) is int and max_bytes > 0, 'handoff identity/limits')
        self.episode_id=episode_id; self.max_revisions=max_revisions; self.max_bytes=max_bytes
        self._pins=OrderedDict(); self._retired={}; self._highest=0; self._identities={}
        self._counts=dict(binds=0,hits=0,misses=0,evictions=0,discards=0,overflow=0,rejected=0)

    def _prune(self):
        self._retired={key:value for key,value in self._retired.items() if value[0]() is not None}

    def _live_bytes(self):
        self._prune()
        return sum(item[1] for item in self._pins.values()) + sum(item[1] for item in self._retired.values())

    def _retire(self, pin, size):
        self._retired[id(pin)] = (weakref.ref(pin), size)

    def bind(self, publication, pin):
        try:
            _require(is_validated_composite(pin), 'authenticated composite store-minted pin required')
            _require(pin.episode_id == self.episode_id and is_validated_snapshot(pin.geometry_snapshot), 'handoff episode/native auth')
            _publication_matches(publication, pin.publication)
            p = StatePublication.from_dict(_plain(pin.publication))
            _require(p.payload_format == SCHEMA and p.state_ref.revision == pin.host_revision and p.payload_sha256 == pin.manifest_sha256
                     and p.state_ref.payload_ref == pin.manifest_path, 'pin exact publication identity')
            revision = pin.host_revision
            if revision in self._pins:
                prior = self._pins[revision][0]
                _publication_matches(publication, prior.publication)
                _require(prior is pin, 'same revision requires exact pin identity')
                return True
            _require(revision >= self._highest, 'older evicted revision cannot be rebound')
            if revision in self._identities: _publication_matches(pin.publication, self._identities[revision])
            local_bytes = sum(a.nbytes for a in pin.local_observation['arrays'].values()) if pin.local_observation else 0
            size = local_bytes + native_bytes(pin.geometry_snapshot) + _ATTEST[id(pin)][2] + len(_canonical(pin.pose_context)) + len(_canonical(pin.publication))
        except (ValueError, TypeError, KeyError):
            self._counts['rejected'] += 1; raise
        self._prune()
        extra = 0 if id(pin) in self._retired else size
        if size > self.max_bytes:
            self._counts['overflow'] += 1; return False
        while self._pins and (len(self._pins) >= self.max_revisions or self._live_bytes()+extra > self.max_bytes):
            _, (victim, charge) = self._pins.popitem(last=False)
            self._retire(victim, charge); self._counts['evictions'] += 1
            del victim
        if self._live_bytes()+extra > self.max_bytes:
            self._counts['overflow'] += 1; return False
        self._retired.pop(id(pin), None); self._pins[revision]=(pin,size)
        self._highest = revision; self._identities = {revision: pin.publication}
        self._counts['binds'] += 1; return True

    def lookup(self, publication):
        pub = StatePublication.from_dict(_plain(publication))
        _require(pub.payload_format == SCHEMA, 'composite handoff schema')
        item = self._pins.get(pub.state_ref.revision)
        if item is None: self._counts['misses'] += 1; return None
        _publication_matches(publication, item[0].publication)
        self._counts['hits'] += 1; return item[0]

    def discard(self, publication):
        pin = self.lookup(publication)
        if pin is None: return False
        _,size = self._pins.pop(pin.host_revision); self._retire(pin,size)
        self._counts['discards'] += 1; return True

    def clear(self):
        for pin,size in self._pins.values(): self._retire(pin,size)
        self._pins.clear(); self._prune()

    def stats(self):
        self._prune(); retained=sum(size for _,size in self._pins.values()); external=sum(size for _,size in self._retired.values())
        return dict(self._counts, episode_id=self.episode_id, max_revisions=self.max_revisions, max_bytes=self.max_bytes,
                    retained_revisions=len(self._pins), retained_bytes=retained, externally_held_bytes=external,
                    evicted_or_discarded_pins_still_live=len(self._retired), live_pin_bytes=retained+external,
                    highest_bound_revision=self._highest, readiness_or_authority_granted=False)
