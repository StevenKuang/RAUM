"""Causal native estimator checkpoint perception diagnostic (no acquisition planner).

The synchronous and streaming arms share only this native consumer. Independent
host packet manifests verify its assembly; no manifest/oracle path enters it.
"""
from collections import deque
import copy
import hashlib
import json
import math
import os
import stat
from pathlib import Path
import threading
import time

import numpy as np

from raum.calibration import same_calibration
from raum.ports.api import MethodInfo
from raum.ports.realtime_protocol import (PlanningAnchor, SensorPacket, StatePublication,
                                          StateRef, finite_time)
from raum.ports.errors import UnsupportedCapability
from raum.perception.worker_client import NativeWorkerClient, validate_snapshot

SCHEMA = 'activebench_raum_stream_snapshot_v1'
CAMERA_FIELDS = {'width', 'height', 'fx', 'fy', 'cx', 'cy'}
IMU_FIELDS = {'synthesis', 'imu_is_si_seconds', 'sensor_frame', 'T_camera_body',
    'gravity_world_m_s2', 'time_unit', 'gyro_unit', 'accel_unit', 'seed', 'config',
    'derivative', 'startup', 'phase', 'noise_timing', 'sampling', 'delivery_latency_s',
    'sample_latency_s', 'frequency_hz', 'initial_rest_required_s', 'availability_rule'}
CONFIG_FIELDS = {'frequency', 'accelerometer_noise_density', 'gyroscope_noise_density',
                 'accelerometer_random_walk', 'gyroscope_random_walk', 'synthesis'}
OBS_FIELDS = {'pose', 'time', 'step', 'rgb_path', 'depth_path', 'intrinsics', 'task',
              'stream_frames', 'action_candidates', 'imu_samples', 'imu_calibration'}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(name + ' must be an integer >= ' + str(minimum))
    return value


def _configuration(*, output_dir, initial_calibration, camera_intrinsics, native_cutoffs_s,
                   native_worker_path, native_python_exe, config_path, seed=0, buffer=256,
                   timeout_s=120, init_timeout_s=120, prewarm=True, fill_current_pose=True,
                   preset='activebench_frontend_only_v1', profile_stages=False,
                   rgb_support_policy='none', motion_admission_policy='none',
                   max_pending_messages=2048, max_pending_bytes=8388608):
    values = locals().copy()
    camera = copy.deepcopy(camera_intrinsics)
    calibration = copy.deepcopy(initial_calibration)
    _json(values)  # Configuration is immutable JSON metadata, never live arrays/objects.
    if not isinstance(camera, dict) or set(camera) != CAMERA_FIELDS:
        raise ValueError('camera calibration fields differ from the frozen contract')
    for key in ('width', 'height'):
        _integer(camera[key], key, 1)
    for key in ('fx', 'fy', 'cx', 'cy'):
        finite_time(camera[key], key)
    if camera['fx'] <= 0 or camera['fy'] <= 0:
        raise ValueError('nonpositive focal length')
    if (not isinstance(calibration, dict) or set(calibration) - (IMU_FIELDS | {'intrinsics_px'})
            or not isinstance(calibration.get('config', {}), dict)
            or set(calibration.get('config', {})) - CONFIG_FIELDS
            or calibration.get('synthesis') != 'causal_delayed_centered_v2'
            or calibration.get('imu_is_si_seconds') is not True
            or calibration.get('frequency_hz') != 100
            or calibration.get('intrinsics_px') != [camera[k] for k in ('fx', 'fy', 'cx', 'cy')]):
        raise ValueError('G2 requires matching calibrated delayed-centered 100 Hz IMU')
    cutoffs = [finite_time(c, 'native cutoff') for c in native_cutoffs_s]
    if not cutoffs or cutoffs != [float(i) for i in range(1, len(cutoffs) + 1)] or len(cutoffs) > 90:
        raise ValueError('native cutoffs must be a consecutive integer cadence from 1 through <=90')
    for key in ('seed', 'buffer', 'max_pending_messages', 'max_pending_bytes'):
        _integer(values[key], key, 0 if key == 'seed' else 1)
    for key in ('timeout_s', 'init_timeout_s'):
        if finite_time(values[key], key) <= 0:
            raise ValueError('timeout must be positive')
    if (prewarm is not True or fill_current_pose is not True
            or preset != 'activebench_frontend_only_v1' or profile_stages is not False
            or rgb_support_policy != 'none' or motion_admission_policy != 'none'):
        raise ValueError('unsupported deviation from frozen G2 native recipe')
    for key in ('output_dir', 'native_worker_path', 'native_python_exe', 'config_path'):
        if not isinstance(values[key], str) or not values[key]:
            raise ValueError(key + ' must be an explicit path string')
        path = Path(values[key]).expanduser()
        values[key] = str(path.absolute() if key == 'native_python_exe' else path.resolve())
    root = os.environ.get('ACTIVEBENCH_RUNTIME_STATE_ROOT')
    if root and not Path(values['output_dir']).is_relative_to(Path(root).resolve()):
        raise ValueError('output_dir escaped host-owned method root')
    values.update(initial_calibration=calibration, camera_intrinsics=camera,
                  native_cutoffs_s=cutoffs)
    return values


def _validate_begin(context, config):
    base = {'protocol', 'epoch_monotonic_s', 'deadline_monotonic_s', 'input_contract', 'calibrations'}
    if not isinstance(context, dict) or set(context) not in (base, base | {'embodiment'}):
        raise ValueError('invalid episode context fields')
    if 'embodiment' in context:  # the platform's executable motion limits
        from raum.ports.realtime_protocol import validate_embodiment
        validate_embodiment(context['embodiment'])
    now = time.monotonic()
    epoch = finite_time(context['epoch_monotonic_s'], 'epoch')
    deadline = finite_time(context['deadline_monotonic_s'], 'deadline')
    if context['protocol'] != 'realtime_wall_v1' or not epoch <= now < deadline:
        raise ValueError('invalid episode protocol or chronology')
    if context['input_contract'] != dict(mode='minimal', rgb='simulator',
            intrinsics='simulator_calibration', pose='withheld', depth='withheld',
            imu='causal_executed_kinematic_sensor', oracle_services={}):
        raise ValueError('Estimator sensor estimation forbids GT/scene/service inputs')
    expected = copy.deepcopy(config['initial_calibration'])
    expected.pop('intrinsics_px')
    catalog = context['calibrations']
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError('missing calibration catalog')
    # Floats within 1e-12 relative (the platform's numpy tan differs by one ulp across CPUs), else exact.
    for key, entry in catalog.items():
        if not isinstance(key, str) or not key or not same_calibration(entry, dict(
                camera_intrinsics=config['camera_intrinsics'], imu_calibration=expected)):
            raise ValueError('episode calibration differs from prewarmed native calibration')
    return copy.deepcopy(context)


def _append(path, row):
    # Exclusive creation at initialization; each submitted receipt is fsynced
    # before native code. Completed/publication receipts are equally durable.
    with path.open('ab') as stream:
        stream.write(_json(row) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())


class NativeCheckpointConsumer:
    """One thread owns native initialization, ingest, validation and close."""
    def __init__(self, **options):
        self.config = _configuration(**options)
        self.owner = threading.get_ident()
        self.context = None
        self.last_sequence = -1
        self.last_measurement = -1.
        self.ended = self.closed = self.failed = False
        self.rgb_ordinal = self.call_index = self.sent_imu = 0
        self.last_revision = -1
        self.frames = []
        self.rgb_anchors = {}
        self.rgb_source_ids = {}
        self.anchor_ids = set()
        self.packet_episode_id = None
        self.rows = []
        self.last_received_tick = -1
        self.output_dir = Path(self.config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.states = self.output_dir / 'states'
        self.states.mkdir(exist_ok=False)
        self.inputs_ledger = self.output_dir / 'native-inputs.jsonl'
        self.publications_ledger = self.output_dir / 'native-publications.jsonl'
        for path in (self.inputs_ledger, self.publications_ledger, self.output_dir / 'native-waits.jsonl'):
            with path.open('xb'):
                pass
        cfg = self.config
        self.client = NativeWorkerClient(str(self.output_dir / 'native_client'),
            calibration=copy.deepcopy(cfg['initial_calibration']),
            config_path=cfg['config_path'], python_exe=cfg['native_python_exe'],
            worker_path=cfg['native_worker_path'], buffer=cfg['buffer'], seed=cfg['seed'],
            timeout_s=cfg['timeout_s'], init_timeout_s=cfg['init_timeout_s'],
            prewarm=cfg['prewarm'], fill_current_pose=cfg['fill_current_pose'],
            preset=cfg['preset'], profile_stages=cfg['profile_stages'],
            rgb_support_policy=cfg['rgb_support_policy'],
            motion_admission_policy=cfg['motion_admission_policy'])

    def _owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('native client may only be called by its original owner thread')
        if self.closed or self.failed:
            raise RuntimeError('native consumer is terminal; no retry or restart')

    def begin_episode(self, context):
        self._owner()
        if self.context is not None:
            raise RuntimeError('episode already begun')
        self.context = _validate_begin(context, self.config)

    def _sensor(self, packet):
        if self.context is None or self.ended:
            raise RuntimeError('sensor outside active input stream')
        if not isinstance(packet, dict) or set(packet) != {'schema', 'sequence',
                'measurement_time_s', 'availability_monotonic_s', 'calibration_id', 'rgb_ref',
                'imu_ref', 'controller_anchor_id', 'motion_generation', 'packet_id', 'observation'}:
            raise ValueError('invalid sensor wire fields')
        if len(_json(packet)) > self.config['max_pending_bytes']:
            raise ValueError('sensor metadata exceeds bounded native input bytes')
        sensor = SensorPacket.from_dict({k: v for k, v in packet.items()
                                        if k not in ('packet_id', 'observation')})
        if sensor.sequence != self.last_sequence + 1 or sensor.measurement_time_s < self.last_measurement:
            raise ValueError('sensor sequence missing or measurement regressed')
        if (not isinstance(packet['packet_id'], str) or not packet['packet_id']
                or sensor.calibration_id not in self.context['calibrations']):
            raise ValueError('invalid sensor/calibration identity')
        episode_id, separator, ordinal = packet['packet_id'].rpartition(':sensor:')
        if (not separator or not episode_id or ordinal != str(sensor.sequence)
                or (self.packet_episode_id is not None and episode_id != self.packet_episode_id)
                or sensor.controller_anchor_id in self.anchor_ids):
            raise ValueError('sensor episode/anchor identity changed or reused')
        now = time.monotonic()
        if not self.context['epoch_monotonic_s'] + sensor.measurement_time_s <= sensor.availability_monotonic_s <= now:
            raise ValueError('sensor source availability is noncausal')
        obs = packet['observation']
        if not isinstance(obs, dict) or set(obs) != OBS_FIELDS:
            raise ValueError('invalid observation schema')
        _integer(obs['step'], 'observation step')
        imu = copy.deepcopy(self.config['initial_calibration'])
        imu.pop('intrinsics_px')
        if (obs['time'] != sensor.measurement_time_s
                or not same_calibration(obs['intrinsics'], self.config['camera_intrinsics'])
                or not same_calibration(obs['imu_calibration'], imu) or obs['pose'] is not None
                or obs['depth_path'] is not None or obs['stream_frames'] or obs['action_candidates']
                or obs['task'] is not None or (obs['rgb_path'] or '') != sensor.rgb_ref):
            raise ValueError('observation contains undeclared or mismatched estimation inputs')
        rows = np.asarray(obs['imu_samples'], dtype=np.float64)
        if rows.size == 0:
            rows = np.empty((0, 7), dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all():
            raise ValueError('IMU must be finite Nx7')
        previous = -1.
        new_rows = []
        for row in rows:
            stamp = float(row[0])
            tick = round(stamp * 100)
            if (stamp <= previous or tick < 0 or abs(stamp - tick / 100) > 1e-10
                    or (tick + 1) / 100 > sensor.measurement_time_s):
                raise ValueError('IMU is unordered, off-grid or unavailable at source time')
            previous = stamp
            if tick <= self.last_received_tick:
                if tick >= len(self.rows) or not np.array_equal(row, self.rows[tick]):
                    raise ValueError('conflicting immutable IMU overlap')
            else:
                if tick != self.last_received_tick + len(new_rows) + 1:
                    raise ValueError('missing IMU integration tick')
                new_rows.append(row.copy())
        if len(self.rows) + len(new_rows) > int(self.config['native_cutoffs_s'][-1] * 100):
            raise ValueError('IMU inventory exceeds declared cadence')
        if (len(self.rows) + len(new_rows)) * 7 * 8 + sum(len(_json(f)) for f in self.frames) > self.config['max_pending_bytes']:
            raise ValueError('native assembler exceeds bounded byte inventory')
        self.rows.extend(new_rows)
        self.last_received_tick += len(new_rows)
        self.last_sequence, self.last_measurement = sensor.sequence, sensor.measurement_time_s
        self.packet_episode_id = episode_id
        self.anchor_ids.add(sensor.controller_anchor_id)
        if sensor.rgb_ref:
            path = Path(sensor.rgb_ref)
            if not path.is_absolute() or not path.is_file():
                raise ValueError('RGB requires an existing absolute sensor path')
            if self.rgb_ordinal >= 1200:
                raise ValueError('RGB inventory bound exceeded')
            frame = dict(source_id='stream:%06d' % self.rgb_ordinal, time=sensor.measurement_time_s,
                         rgb_path=str(path.resolve()), role='stream')
            self.rgb_ordinal += 1
            if sensor.measurement_time_s in self.rgb_anchors:
                raise ValueError('RGB source measurement identity reused')
            self.frames.append(frame)
            self.rgb_source_ids[sensor.measurement_time_s] = frame['source_id']
            self.rgb_anchors[sensor.measurement_time_s] = PlanningAnchor(sensor.controller_anchor_id,
                sensor.measurement_time_s, sensor.motion_generation)
            return None
        if (self.call_index >= len(self.config['native_cutoffs_s'])
                or sensor.measurement_time_s != self.config['native_cutoffs_s'][self.call_index]):
            raise ValueError('unexpected or missing exact native cutoff marker')
        if self.last_received_tick != int(sensor.measurement_time_s * 100) - 1:
            raise ValueError('marker lacks causal IMU prefix through cutoff')
        return self._checkpoint(sensor)

    def process_sensor(self, packet):
        self._owner()
        try:
            return self._sensor(packet)
        except Exception:
            self.failed = True
            raise

    def _checkpoint(self, sensor):
        cutoff = sensor.measurement_time_s
        selected = [f for f in self.frames if f['time'] <= cutoff]
        if not selected:
            raise ValueError('native checkpoint has no new causal RGB')
        end_imu = int(cutoff * 100)
        rows = np.asarray(self.rows[max(0, self.sent_imu - 2):end_imu], dtype=np.float64)
        digest = hashlib.sha256(_json(dict(frames=selected, imu_samples=rows.tolist(),
                                           snapshot_time_s=float(cutoff)))).hexdigest()
        submitted = time.monotonic()
        effective_timeout = min(self.config['timeout_s'], max(0., self.context['deadline_monotonic_s'] - submitted))
        record = dict(checkpoint_s=cutoff, native_call_index=self.call_index,
            consumed_sensor_sequence=sensor.sequence, source_ids=[f['source_id'] for f in selected],
            new_rgb_count=len(selected), new_imu_count=end_imu - self.sent_imu, imu_row_count=len(rows),
            native_payload_sha256=digest, submitted_monotonic_s=submitted,
            completed_monotonic_s=None, error=None)
        _append(self.output_dir / 'native-waits.jsonl', dict(native_call_index=self.call_index,
            deadline_monotonic_s=self.context['deadline_monotonic_s'],
            effective_timeout_s=effective_timeout, scope='ordinary blocking reply wait; pipe/preparation not interrupted'))
        _append(self.inputs_ledger, dict(event='native_ingest_submitted', **record))
        try:
            remaining = self.context['deadline_monotonic_s'] - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('diagnostic native deadline exhausted before ingest')
            # Legacy client's recovery-budget argument changes support semantics;
            # this owner instead bounds its ordinary wait without changing inputs.
            self.client.timeout_s = min(self.config['timeout_s'], remaining)
            _append(self.output_dir / 'native-waits.jsonl', dict(native_call_index=self.call_index,
                deadline_monotonic_s=self.context['deadline_monotonic_s'],
                effective_timeout_s=self.client.timeout_s, scope='effective timeout immediately before ingest'))
            snapshot = self.client.ingest(copy.deepcopy(selected), rows.copy(),
                copy.deepcopy(self.config['initial_calibration']), cutoff,
                camera_intrinsics_px=self.config['initial_calibration']['intrinsics_px'])
            validate_snapshot(snapshot, cutoff)
            self._validate_native(snapshot, selected)
            completed = time.monotonic()
            record['completed_monotonic_s'] = completed
            publication = self._publication(snapshot, sensor, selected, cutoff, completed)
        except Exception as exc:
            record['completed_monotonic_s'] = time.monotonic()
            record['error'] = '%s: %s' % (type(exc).__name__, exc)
            _append(self.inputs_ledger, dict(event='native_ingest_failed', **record))
            raise
        _append(self.inputs_ledger, dict(event='native_ingest_completed', **record))
        _append(self.publications_ledger, dict(event='state_prepared', checkpoint_s=cutoff,
            native_call_index=self.call_index, native_payload_sha256=digest, publication=publication,
            native_metric_initialized=snapshot['metric_initialized'],
            actual_inertial_ba_steps=snapshot['inertial_ba_steps'],
            tracked_rgb_count=snapshot.get('processed_rgb_count'),
            pending_rgb_count=snapshot.get('pending_rgb_count'),
            current_pose_kind=snapshot['current_pose_kind'], current_pose_time_s=snapshot['current_pose_time_s']))
        self.frames = [f for f in self.frames if f['time'] > cutoff]
        self.sent_imu = end_imu
        self.call_index += 1
        return publication

    def _validate_native(self, snapshot, selected):
        revision = _integer(snapshot['snapshot_id'], 'native snapshot revision')
        if revision <= self.last_revision:
            raise ValueError('native snapshot revision regressed or reused')
        if type(snapshot['metric_initialized']) is not bool:
            raise ValueError('native initialization flag must be boolean')
        _integer(snapshot['inertial_ba_steps'], 'actual inertial BA steps')
        if snapshot.get('preset') != self.config['preset'] or snapshot.get('online_gaussian_mapping') is not False:
            raise ValueError('native frontend-only preset changed')
        if snapshot.get('profile_stages') is not False:
            raise ValueError('native profiling recipe changed')
        watermark = snapshot['input_watermark_s']
        if watermark not in self.rgb_anchors or watermark != selected[-1]['time']:
            raise ValueError('native input watermark not latest admitted RGB')
        pose = snapshot.get('current_pose_c2w_cv')
        if pose is not None:
            pose = np.asarray(pose, dtype=float)
            if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                    or not np.allclose(pose[3], [0, 0, 0, 1])
                    or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
                    or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)):
                raise ValueError('current pose is not finite full SE3')
            if snapshot['current_pose_time_s'] not in self.rgb_anchors:
                raise ValueError('current estimated pose is not bound to delivered RGB')
            if ('current_pose_source_id' in snapshot and snapshot['current_pose_source_id']
                    != self.rgb_source_ids[snapshot['current_pose_time_s']]):
                raise ValueError('current estimated pose source identity/time mismatch')
        elif (snapshot['current_pose_time_s'] is not None
                or snapshot.get('current_pose_source_id') is not None):
            raise ValueError('unavailable current pose has a fabricated source identity')
        for frame in snapshot['keyframes']:
            if (frame['time_s'] not in self.rgb_source_ids or frame['source_id']
                    != self.rgb_source_ids[frame['time_s']]):
                raise ValueError('native keyframe source identity/time mismatch')
            width, height = frame['image_size']
            _integer(width, 'native image width', 1)
            _integer(height, 'native image height', 1)
            if width * height * 3 > self.config['max_pending_bytes']:
                raise ValueError('native image dimensions exceed bounded payload bytes')
            arrays = {}
            for field in ('prepared_rgb_path', 'depth_path', 'static_weight_path'):
                path = Path(frame[field]).resolve()
                if (not path.is_relative_to(self.output_dir / 'native_client')
                        or not stat.S_ISREG(path.stat().st_mode)
                        or path.stat().st_size > self.config['max_pending_bytes']):
                    raise ValueError('native array escaped owned bounded immutable output')
                if path.suffix == '.npy':
                    array = np.load(path, allow_pickle=False, mmap_mode='r')
                elif field == 'prepared_rgb_path' and path.suffix.lower() == '.png':
                    from PIL import Image
                    with Image.open(path) as image:
                        if image.size != (width, height) or image.mode != 'RGB':
                            raise ValueError('native prepared RGB image dimensions/mode mismatch')
                        array = np.asarray(image)
                else:
                    raise ValueError('native payload requires npy arrays or prepared RGB PNG')
                expected = (height, width, 3) if field == 'prepared_rgb_path' else (height, width)
                if (array.shape != expected or array.nbytes > self.config['max_pending_bytes']
                        or not np.issubdtype(array.dtype, np.number)
                        or np.issubdtype(array.dtype, np.complexfloating)
                        or not np.isfinite(array).all()):
                    raise ValueError('native payload has inconsistent shape or nonfinite values')
                arrays[field] = array
            if np.any(arrays['depth_path'] <= 0):
                raise ValueError('native depth must be finite positive camera depth')
            if np.any(arrays['static_weight_path'] < 0) or np.any(arrays['static_weight_path'] > 1):
                raise ValueError('native reliability weights must be within [0,1]')
            if np.any(arrays['prepared_rgb_path'] < 0) or np.any(arrays['prepared_rgb_path'] > 255):
                raise ValueError('native prepared RGB has invalid pixel range')
        _json(snapshot)

    def _publication(self, snapshot, sensor, selected, cutoff, completed):
        pose = snapshot.get('current_pose_c2w_cv')
        kind = 'estimated_current_pose' if pose is not None else 'input_reference_only'
        stamp = snapshot['current_pose_time_s'] if pose is not None else selected[-1]['time']
        anchor = self.rgb_anchors[stamp]
        ready = bool(pose is not None and snapshot['metric_initialized']
            and snapshot['inertial_ba_steps'] > 0 and snapshot['finite_state_status'] is True
            and snapshot['current_pose_kind'] in ('retained_current', 'causal_filler_current')
            and snapshot['current_pose_time_s'] == snapshot['input_watermark_s']
            and any(f['uncertainty_observed'] for f in snapshot['keyframes']))
        content = _json(dict(schema=SCHEMA, checkpoint_s=cutoff, native_snapshot=snapshot,
                             planning_anchor_kind=kind))
        if len(content) > self.config['max_pending_bytes']:
            raise ValueError('native state manifest exceeds bounded publication size')
        path = self.states / ('revision_%08d.json' % snapshot['snapshot_id'])
        with path.open('xb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        published = time.monotonic()
        state = StateRef(snapshot['snapshot_id'], snapshot['input_watermark_s'], completed,
                         published, str(path.resolve()))
        publication = StatePublication(state, anchor, sensor.sequence, SCHEMA,
                                        hashlib.sha256(content).hexdigest(), ready).to_dict()
        self.last_revision = snapshot['snapshot_id']
        return publication

    def end_input(self, last_sequence):
        self._owner()
        if self.context is None or self.ended or type(last_sequence) is not int or last_sequence != self.last_sequence:
            raise ValueError('EOS must match the actual received sensor prefix')
        self.ended = True  # No extra checkpoint, final RGB, future IMU or export.

    def close(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('native close belongs to the original owner thread')
        if not self.closed:
            self.closed = True
            self.client.close()


class NativeStreamingAgent:
    """Bounded lifecycle queues around one initialized native owner."""
    def __init__(self, **options):
        self.config = _configuration(**options)
        self.condition = threading.Condition()
        self.jobs, self.controls = deque(), deque()
        self.pending_bytes = self.pending_count = 0
        self.ready = threading.Event()
        self.stop = self.started = self.begun = self.eos = False
        self.error = None
        self.last_enqueued = -1
        self.callbacks = None
        self._cleanup_deadline_monotonic_s = None
        self._cleanup_error = None
        self._close_receipt = None

    def info(self):
        return MethodInfo('estimator-streaming-perception-diagnostic', pose_access='none',
            needs_rgb=True, needs_intrinsics=True, needs_imu=True,
            conda_env='r3con', protocol='realtime_wall_v1')

    def realtime_capabilities(self):
        return dict(execution='streaming', streaming_api='activebench_streaming_v1',
                    action_feedback=True, compute_control=True, plan_without_state=False)

    def reset(self, seed, task=None):
        with self.condition:
            if self.started:
                raise RuntimeError('native adapter cannot reset/restart')
            if seed != self.config['seed'] or task is not None:
                raise ValueError('reset seed/task differs from diagnostic configuration')
            self.started = True
            self.thread = threading.Thread(target=self._run, daemon=True, name='estimator-single-native-owner')
            self.thread.start()
        if not self.ready.wait(self.config['init_timeout_s']):
            raise TimeoutError('native setup readiness timeout; no blind restart')
        if self.error is not None:
            raise RuntimeError('native setup failed: ' + self.error)

    def start_streaming(self, *, emit_state, emit_control, emit_error):
        with self.condition:
            if not self.ready.is_set() or self.error or self.callbacks is not None:
                raise RuntimeError('callbacks require one successfully prewarmed native owner')
            if not all(callable(f) for f in (emit_state, emit_control, emit_error)):
                raise ValueError('stream callbacks must be callable')
            self.callbacks = dict(state=emit_state, control=emit_control, error=emit_error)
            self.condition.notify_all()

    def _queue(self, kind, payload, *, control=False):
        detached = copy.deepcopy(payload)
        size = len(_json(detached))
        with self.condition:
            if self.stop or self.error:
                raise RuntimeError('native streaming owner is terminal')
            if (self.pending_count + 1 > self.config['max_pending_messages']
                    or self.pending_bytes + size > self.config['max_pending_bytes']):
                raise RuntimeError('bounded native method input queue overflow')
            self.pending_count += 1
            self.pending_bytes += size
            (self.controls if control else self.jobs).append((kind, detached, size))
            self.condition.notify_all()

    def begin_episode(self, context):
        checked = _validate_begin(context, self.config)
        with self.condition:
            if self.begun or self.callbacks is None:
                raise RuntimeError('begin requires attached callbacks and no previous episode')
            self._queue('begin', checked)
            self.begun = True

    def enqueue_sensor(self, packet):
        with self.condition:
            if not self.begun or self.eos or packet.get('sequence') != self.last_enqueued + 1:
                raise ValueError('sensor must extend the active enqueued prefix')
            self._queue('sensor', packet)
            self.last_enqueued = packet['sequence']

    def set_compute_enabled(self, enabled, control_id):
        if type(enabled) is not bool or not isinstance(control_id, str) or not control_id:
            raise ValueError('invalid compute control')
        with self.condition:
            if not self.begun:
                raise RuntimeError('compute control before begin')
            self._queue('control', dict(compute_enabled=enabled, control_id=control_id), control=True)

    def end_input(self, last_sequence):
        with self.condition:
            if not self.begun or self.eos or type(last_sequence) is not int or last_sequence != self.last_enqueued:
                raise ValueError('EOS must match enqueued sensor prefix')
            self._queue('end', last_sequence)
            self.eos = True

    def plan(self, observation, *, state_ref, request):
        raise UnsupportedCapability('G2a Estimator perception diagnostic has no acquisition planner')

    def on_action_feedback(self, feedback):
        if feedback.get('event') != 'episode_ended':
            raise UnsupportedCapability('G2a perception diagnostic has no action feedback policy')

    def _run(self):
        consumer = None
        enabled = True
        try:
            consumer = NativeCheckpointConsumer(**self.config)
            self.ready.set()
            while True:
                with self.condition:
                    while not self.stop and (self.callbacks is None or
                            (not self.controls and (not self.jobs or not enabled))):
                        self.condition.wait()
                    if self.stop:
                        break
                    item = self.controls.popleft() if self.controls else self.jobs.popleft()
                kind, payload, size = item
                if kind == 'begin':
                    consumer.begin_episode(payload)
                elif kind == 'control':
                    enabled = payload['compute_enabled']
                    self.callbacks['control'](dict(**payload, quiescent=not enabled))
                elif kind == 'sensor':
                    publication = consumer.process_sensor(payload)
                    if publication is not None and not self.stop:
                        self.callbacks['state'](publication)
                elif kind == 'end':
                    consumer.end_input(payload)
                with self.condition:
                    self.pending_count -= 1
                    self.pending_bytes -= size
        except Exception as exc:
            with self.condition:
                self.error = '%s: %s' % (type(exc).__name__, exc)
                callbacks = self.callbacks
                self.condition.notify_all()
            self.ready.set()
            if callbacks:
                callbacks['error'](self.error)
        finally:
            if consumer is not None:
                try:
                    consumer.close()  # Only this owner, including terminal failures.
                except Exception as exc:
                    with self.condition:
                        self._cleanup_error = '%s: %s' % (type(exc).__name__,exc)
                        self.error = self.error or self._cleanup_error
                        self.condition.notify_all()

    # An owner can begin its cleanup before the host's cooperative-shutdown deadline reaches the method: the
    # perception owner stops at the episode deadline, and the RPC planner owner wakes on `closing` just before
    # the host calls cancel. A local 4 s bound taken at that moment ignored the host's (campaign: 58 s) budget
    # and made slower hosts' cleanups unclean. Wait this long for the declared deadline instead.
    CLEANUP_DEADLINE_WAIT_S = 5.
    CLEANUP_LOCAL_BOUND_S = 4.

    def _owner_cleanup_deadline(self, owner):
        """Cleanup deadline for one owner's teardown.

        A host deadline already declared (cancel_streaming) is used unchanged. Otherwise wait up to
        CLEANUP_DEADLINE_WAIT_S for it and take max(declared, start + 4 s); with none, a fresh local 4 s bound.
        Never shorter than the former local bound; never ignores a later host deadline.
        """
        started = time.monotonic()
        condition = getattr(self, 'condition', None)
        if condition is None:  # partially constructed owner (no lifecycle queue): former behaviour, no wait
            return getattr(self, '_cleanup_deadline_monotonic_s', None) or started + self.CLEANUP_LOCAL_BOUND_S
        with condition:
            declared = getattr(self, '_cleanup_deadline_monotonic_s', None)
            if declared is not None:
                deadline, source = declared, 'host_declared'
            else:
                condition.wait_for(lambda: getattr(self, '_cleanup_deadline_monotonic_s', None) is not None,
                                   timeout=self.CLEANUP_DEADLINE_WAIT_S)
                declared = getattr(self, '_cleanup_deadline_monotonic_s', None)
                if declared is None:
                    deadline, source = time.monotonic() + self.CLEANUP_LOCAL_BOUND_S, 'local_bound_no_host_deadline'
                else:
                    deadline = max(declared, started + self.CLEANUP_LOCAL_BOUND_S)
                    source = 'host_declared_after_wait'
        record = getattr(self, '_record', None)
        if callable(record):
            record(dict(event='owner_cleanup_deadline', owner=owner, source=source, deadline_monotonic_s=deadline,
                        host_deadline_monotonic_s=declared, waited_s=time.monotonic() - started))
        return deadline

    def cancel_streaming(self, reason, *, deadline_monotonic_s):
        if isinstance(deadline_monotonic_s,bool) or not np.isfinite(deadline_monotonic_s):
            raise ValueError('cleanup deadline must be finite')
        with self.condition:
            previous = getattr(self,'_cleanup_deadline_monotonic_s',None)
            self._cleanup_deadline_monotonic_s = min(previous,deadline_monotonic_s) if previous is not None else deadline_monotonic_s
            if not hasattr(self,'_cancel_reason'): self._cancel_reason = str(reason)
            self.stop = True
            self.condition.notify_all()

    def close_streaming(self, *, deadline_monotonic_s=None):
        if getattr(self,'_close_receipt',None) is not None:
            return copy.deepcopy(self._close_receipt)
        # Keep the existing direct/no-keyword1s bound; RPC supplies its explicit
        # shared4s deadline for the registered cooperative shutdown protocol.
        deadline = time.monotonic()+1. if deadline_monotonic_s is None else deadline_monotonic_s
        self.cancel_streaming('close',deadline_monotonic_s=deadline)
        deadline = self._cleanup_deadline_monotonic_s
        thread = getattr(self,'thread',None)
        if getattr(self,'started',False) and thread is not None:
            if thread.ident == threading.get_ident(): raise RuntimeError('perception owner cannot join itself')
            thread.join(timeout=max(0.,deadline-time.monotonic()))
        stopped = (not getattr(self,'started',False) or thread is not None and not thread.is_alive())
        watchdog = getattr(self,'watchdog',None)
        if isinstance(watchdog,threading.Thread):
            if watchdog.ident == threading.get_ident(): raise RuntimeError('watchdog owner cannot join itself')
            watchdog.join(timeout=max(0.,deadline-time.monotonic()))
        watchdog_stopped = not isinstance(watchdog,threading.Thread) or not watchdog.is_alive()
        error = getattr(self,'_cleanup_error',None) or getattr(self,'error',None)
        receipt = dict(schema='raum_streaming_owner_shutdown_v1',perception_stopped=stopped,cleanup_error=error,
            watchdog_stopped=watchdog_stopped,method_threads_stopped=stopped and watchdog_stopped,
            cleanup_deadline_monotonic_s=deadline,cleanup_completed_monotonic_s=time.monotonic(),
            native_client_closed_by_receiver=False,queued_messages_censored=getattr(self,'pending_count',0))
        if stopped and watchdog_stopped: self._close_receipt = receipt
        return copy.deepcopy(receipt)


def build(options):
    return NativeStreamingAgent(**options)
