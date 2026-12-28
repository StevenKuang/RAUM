"""Frontend-only joint Estimator estimation and native R3CON acquisition.

One ingestion thread owns the isolated estimator. The existing RPC planner thread
pins immutable completed revisions and owns all derived map/planner mutation.
M1 has no native Gaussian reconstruction/export claim.
"""
from collections import deque
from collections.abc import Mapping
import copy
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from raum.ports.api import AgentAction, MethodInfo
from raum.ports.realtime_protocol import PlanningAnchor, SensorPacket, StatePublication, StateRef, finite_time
from raum.ports.runtime import external_repo
from raum.ports.realtime_takeoff import ALL_PROFILE_IDS as TAKEOFF_PROFILE_IDS, SMALL_RETURN_PROFILE_ID, get_profile
from raum.planning.base_planner import HARNESS_UNUSED, RaumAgent
from raum.planning.operational_volume import normalize_planning_volume, is_default_planning_volume
from raum.perception.joint_state import JointStateStore
from raum.planning.revisioned_map import DerivedMapDeadline, RevisionedR3ConEvidenceMap
from raum.perception.joint_client import JointNativeWorkerClient, JointEpisodeCutoff
from raum.policy.stationary_gate import StationaryGate, CertificateUnavailable, POLICY as MOTION_GATE_POLICY, FORMAT as MOTION_GATE_FORMAT
from raum.calibration import POLICY as CALIBRATION_POLICY, max_relative_difference, same_calibration
from raum.perception.streaming import CAMERA_FIELDS, CONFIG_FIELDS, IMU_FIELDS, OBS_FIELDS, NativeStreamingAgent, _integer, _json, _validate_begin

SCHEMA = 'raum_joint_components_v1'
VOLUME = [[-10., -10., -4.], [10., 10., 4.]]
RGB_TIMING_POLICIES = ('uniform_10hz_v1', 'actual_exposure_bracketed_v1')
# Host wall watchdogs: readiness (first usable metric state) and freshness afterwards.
BOOTSTRAP_WALL_BUDGET_S = 90.
FRESH_STATE_WALL_BUDGET_S = 30.
# The extra stroke issued while the native initializer reports rejected/re-armed after the takeoff
# completed: the smallest return-to-start cycle
# of the existing fallback ladder, so the re-armed initializer sees fresh vertical excitation.
INIT_RETRY_STROKE_PROFILE_ID = SMALL_RETURN_PROFILE_ID
# The native initializer's per-manifest `initialization` field: pending (not
# attempted, or re-armed after a rejection), accepted (metric_initialized as before), rejected (the
# acceptance gate failed and the window was rolled back), failed (no attempts left: the worker
# keeps tracking vision-only). Older publications omit the field.
INITIALIZATION_STATUSES = ('pending', 'accepted', 'rejected', 'failed')
INITIALIZATION_FIELDS = {'status', 'attempts', 'last_attempt', 'next_attempt_after_s'}


def _plain_tree(node):
    if isinstance(node, Mapping):
        return {str(key): _plain_tree(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_plain_tree(value) for value in node]
    return node


def validate_initialization(value):
    """Plain JSON copy of a manifest's `initialization` field, or None when the publication predates
    the contract (the host then behaves exactly as before the field existed)."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or not INITIALIZATION_FIELDS <= set(value):
        raise ValueError('native initialization field must carry status, attempts, last_attempt and next_attempt_after_s')
    if value['status'] not in INITIALIZATION_STATUSES:
        raise ValueError('unknown native initialization status')
    attempts = value['attempts']
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
        raise ValueError('native initialization attempts must be a nonnegative integer')
    if value['next_attempt_after_s'] is not None:
        finite_time(value['next_attempt_after_s'], 'next_attempt_after_s')
    if value['last_attempt'] is not None and not isinstance(value['last_attempt'], Mapping):
        raise ValueError('native initialization last_attempt must be a mapping or null')
    if value['status'] == 'accepted' and attempts < 1:
        raise ValueError('an accepted initialization needs at least one attempt')
    return json.loads(json.dumps(_plain_tree(value), allow_nan=False))


def _pin_kinematics(pin):
    """Position, velocity (None when unknown) and estimator gauge of a published estimate, read
    from the host pin alone: the composite pose context (T_world_camera; a velocity only for IMU
    predictions) and the native inertial base's velocity. No evaluator data enters."""
    context = getattr(pin, 'pose_context', None)
    if not isinstance(context, Mapping) or context.get('T_world_camera') is None:
        return None
    pose = np.asarray(context['T_world_camera'], dtype=float)
    if pose.shape != (4, 4):
        return None
    metadata = getattr(getattr(pin, 'geometry_snapshot', None), 'metadata', None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    velocity = context.get('velocity_world_body_m_s')
    if velocity is None:
        base = metadata.get('inertial_base')
        velocity = base.get('velocity_world_body_m_s') if isinstance(base, Mapping) else None
    velocity = None if velocity is None else np.asarray(velocity, dtype=float).reshape(3)
    gauge = (metadata.get('estimator_instance_id'), metadata.get('estimator_gauge_generation'))
    return pose[:3, 3].copy(), velocity, gauge


def _configuration(*, output_dir, initial_calibration, camera_intrinsics,
        native_worker_path, native_python_exe, config_path, episode_id=None,
        repo_root=external_repo('R3CON'), variant='neutral', device='cuda', seed=0,
        buffer=1024, timeout_s=120., init_timeout_s=120., max_duration_s=300.,
        max_pending_messages=256, max_pending_bytes=8388608, max_rgb_queue=1200,
        rgb_timing_policy='uniform_10hz_v1', max_rgb_inventory=None,
        bootstrap_policy='lr_fb_v1', rgb_queue_policy='fifo', motion_policy='none', depth_validity_policy='strict_positive_v1',
        rgb_bridge_enabled=False, gaussian_surface=False, content_audit_policy='full', persistence_policy='per_publication',
        composite_store_policy='disk_v1'):
    config = copy.deepcopy(locals())
    if type(gaussian_surface) is not bool:
        raise ValueError('gaussian_surface must be a boolean')
    if content_audit_policy not in ('full', 'content_once', 'shared_memory_v1'):
        raise ValueError('unsupported content audit policy')
    if persistence_policy not in ('per_publication', 'end_of_run'):
        raise ValueError('unsupported persistence policy')
    # shared_memory_v1 (2026-11-05 throughput_v1): the host's composite pose store (one wrapper and one growing
    # received-input inventory per publication, ~0.5 GB per 300 s run) lives in RAM and is archived to
    # <output_dir>/current_pose when the consumer closes; disk_v1 writes it there directly (inherited).
    if composite_store_policy not in ('disk_v1', 'shared_memory_v1'):
        raise ValueError('unsupported composite store policy')
    config['episode_id'] = episode_id or os.environ.get('ACTIVEBENCH_RUNTIME_OWNER')
    _json(config)
    if not isinstance(config['episode_id'], str) or not config['episode_id']:
        raise ValueError('joint method requires the runtime episode identity')
    if variant not in ('neutral', 'filtered'):
        raise ValueError('M1 supports only neutral and filtered arms')
    if rgb_timing_policy not in RGB_TIMING_POLICIES:
        raise ValueError('unsupported RGB timing policy')
    if bootstrap_policy not in ('lr_fb_v1', 'panorama_in_place_v1', 'panorama_full_scan_v1', 'panorama_continuous_scan_v1') + TAKEOFF_PROFILE_IDS or rgb_queue_policy not in ('fifo', 'latest_after_metric_init_v1'):
        raise ValueError('unsupported bootstrap/RGB queue policy')
    if depth_validity_policy not in ('strict_positive_v1','native_zero_disparity_unknown_v1','native_solver_bounds_unknown'):
        raise ValueError('unsupported depth validity policy')
    if type(rgb_bridge_enabled) is not bool or rgb_bridge_enabled and rgb_queue_policy != 'latest_after_metric_init_v1':
        raise ValueError('RGB bridge requires a boolean and latest RGB policy')
    if motion_policy not in ('none',MOTION_GATE_POLICY) or motion_policy != 'none' and rgb_queue_policy != 'latest_after_metric_init_v1':
        raise ValueError('motion gating requires latest RGB policy')
    if not isinstance(camera_intrinsics, dict) or set(camera_intrinsics) != CAMERA_FIELDS:
        raise ValueError('camera calibration differs from frozen contract')
    for name in ('width', 'height'):
        _integer(camera_intrinsics[name], name, 1)
    for name in ('fx', 'fy', 'cx', 'cy'):
        finite_time(camera_intrinsics[name], name)
    if camera_intrinsics['fx'] <= 0 or camera_intrinsics['fy'] <= 0:
        raise ValueError('nonpositive focal length')
    c = initial_calibration
    if (not isinstance(c, dict) or set(c) - (IMU_FIELDS | {'intrinsics_px'})
            or not isinstance(c.get('config'), dict) or set(c['config']) - CONFIG_FIELDS
            or c.get('synthesis') != 'causal_delayed_centered_v2'
            or c.get('imu_is_si_seconds') is not True or c.get('frequency_hz') != 100
            or c['config'].get('frequency') != 100
            or c.get('intrinsics_px') != [camera_intrinsics[k] for k in ('fx', 'fy', 'cx', 'cy')]):
        raise ValueError('matching calibrated delayed-centered 100Hz IMU is required')
    for key in ('seed', 'buffer', 'max_pending_messages', 'max_pending_bytes', 'max_rgb_queue'):
        _integer(config[key], key, 0 if key == 'seed' else 1)
    if max_pending_messages > 256 or max_pending_bytes > 8388608 or max_rgb_queue > 1200:
        raise ValueError('queue limits exceed frozen M1 bounds')
    for key in ('timeout_s', 'init_timeout_s', 'max_duration_s'):
        if finite_time(config[key], key) <= 0:
            raise ValueError('timeouts/duration must be positive')
    if max_duration_s > 300:
        raise ValueError('M1 inventory is limited to 300 seconds')
    if max_rgb_inventory is not None:
        _integer(max_rgb_inventory, 'max_rgb_inventory', 1)
        if max_rgb_inventory > 3000:
            raise ValueError('explicit RGB inventory exceeds bounded 3000 captures')
        if max_rgb_inventory > 1200 and rgb_queue_policy != 'latest_after_metric_init_v1':
            raise ValueError('expanded RGB inventory requires latest joint policy')
    # Historical None derives the host bound but never negotiates native expansion.
    config['_native_max_rgb_inventory'] = max_rgb_inventory if max_rgb_inventory is not None and max_rgb_inventory > 1200 else 1200
    config['max_rgb_inventory'] = int(max_duration_s * 10) if max_rgb_inventory is None else max_rgb_inventory
    for key in ('output_dir', 'native_worker_path', 'native_python_exe', 'config_path', 'repo_root'):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(key + ' must be an explicit path')
        path = Path(config[key]).expanduser()
        config[key] = str(path.absolute() if key == 'native_python_exe' else path.resolve())
    root = os.environ.get('ACTIVEBENCH_RUNTIME_STATE_ROOT')
    if root and not Path(config['output_dir']).is_relative_to(Path(root).resolve()):
        raise ValueError('output_dir escaped the host-owned method root')
    return config



def _imu_stationary(imus, start, end, max_rotation_rad=np.radians(1.), max_accel_dev=.15):
    """Mirrors the native stationary-hop rule (no rotation, constant specific force)."""
    rows = imus[(imus[:, 0] >= start) & (imus[:, 0] <= end)]
    if len(rows) < 2 or _gyro_angle(imus, start, end) > max_rotation_rad:
        return False
    accel = rows[:, 4:7]
    return float(np.linalg.norm(accel - np.median(accel, axis=0), axis=1).max()) <= max_accel_dev


def _gyro_angle(imus, start, end):
    """Integrated gyro rotation (rad) over [start, end]; rows are [t, gyro, accel]."""
    rows = imus[(imus[:, 0] >= start) & (imus[:, 0] <= end)]
    if len(rows) < 2:
        return 0.
    return float(np.linalg.norm((rows[1:, 1:4] * np.diff(rows[:, 0])[:, None]).sum(axis=0)))

class JointSensorConsumer:
    """All native calls, input assembly and receipt validation have one owner."""
    client_class = JointNativeWorkerClient

    def __init__(self, config, record):
        self.config, self.record = config, record
        timing_switch = os.environ.get('ACTIVEBENCH_GS_EXPORT_TIMING', '0')
        if timing_switch not in ('0','1'):
            raise ValueError('ACTIVEBENCH_GS_EXPORT_TIMING must be unset, 0 or 1')
        host_timing_switch = os.environ.get('ACTIVEBENCH_HOST_PUBLICATION_TIMING', '0')
        if host_timing_switch not in ('0','1'):
            raise ValueError('ACTIVEBENCH_HOST_PUBLICATION_TIMING must be unset, 0 or 1')
        self._host_publication_timing = host_timing_switch == '1'
        self._gs_export_timing = timing_switch == '1'
        self._gs_publication_timing = None
        self.owner = threading.get_ident()
        self.context = None
        self.ended = self.closed = False
        self.last_sequence = -1
        self.last_measurement = -1.
        self.last_tick = -1
        self.rows = []  # Explicit bounded episode inventory, distinct from queued bytes.
        self.startup_frames = []
        self.sources, self.anchor_ids = {}, set()
        self.rgb_count = self.ingest_count = 0
        self.latest_trigger = None
        self.latest_tracked, self.latest_skipped = set(), set()
        self.motion_gate = None
        self.initialization_sink = None  # host hook: validated native `initialization` field per publication
        timing_options ={'rgb_timing_policy': config['rgb_timing_policy']} if config['rgb_timing_policy'] != 'uniform_10hz_v1' else {}
        if config.get('_native_max_rgb_inventory', 1200) > 1200:
            timing_options['max_rgb_inventory'] = config['_native_max_rgb_inventory']
        if config['rgb_queue_policy'] != 'fifo':
            timing_options['rgb_queue_policy'] = config['rgb_queue_policy']
        if config['motion_policy'] != 'none':
            timing_options['motion_policy'] = config['motion_policy']
        if config.get('depth_validity_policy','strict_positive_v1') != 'strict_positive_v1':
            timing_options['depth_validity_policy'] = config['depth_validity_policy']
        if config.get('content_audit_policy', 'full') != 'full':
            timing_options['content_audit_policy'] = config['content_audit_policy']
        if config.get('persistence_policy', 'per_publication') != 'per_publication':
            timing_options['persistence_policy'] = config['persistence_policy']
        self.client = self.client_class(str(Path(config['output_dir']) / 'native_client'),
            episode_id=config['episode_id'], calibration=copy.deepcopy(config['initial_calibration']),
            config_path=config['config_path'], python_exe=config['native_python_exe'],
            worker_path=config['native_worker_path'], seed=config['seed'], buffer=config['buffer'],
            timeout_s=config['timeout_s'], init_timeout_s=config['init_timeout_s'], prewarm=True,
            preset='activebench_sync_v1' if config.get('gaussian_surface', False) else 'activebench_frontend_only_v1',
            fill_current_pose=False, profile_stages=False, **timing_options)
        try:
            # RAUM_DEFER_SURFACE=1: publication no longer waits for the Gaussian
            # surface payload; its first consumer (the planner) authenticates it.
            self.store = JointStateStore(self.client.joint_state_root, config['episode_id'],
                depth_validity_policy=config.get('depth_validity_policy','strict_positive_v1'),
                gaussian_surface=config.get('gaussian_surface', False),
                content_audit_policy=config.get('content_audit_policy', 'full'),
                defer_surface=os.environ.get('RAUM_DEFER_SURFACE') == '1')
        except Exception:
            self.client.close()
            raise

    def _owner(self):
        if threading.get_ident() != self.owner or self.closed:
            raise RuntimeError('native client must stay with its live original owner')

    def begin_episode(self, context):
        self._owner()
        if self.context is not None:
            raise RuntimeError('joint episode already begun')
        self.context = _validate_begin(context, self.config)
        if context['deadline_monotonic_s'] - context['epoch_monotonic_s'] > self.config['max_duration_s'] + 1e-6:
            raise ValueError('episode budget exceeds configured inventory duration')

    def _validate_sensor(self, packet):
        self._owner()
        if self.context is None or self.ended:
            raise RuntimeError('sensor outside active joint episode')
        fields = {'schema', 'sequence', 'measurement_time_s', 'availability_monotonic_s',
            'calibration_id', 'rgb_ref', 'imu_ref', 'controller_anchor_id', 'motion_generation',
            'packet_id', 'observation'}
        if not isinstance(packet, dict) or set(packet) != fields:
            raise ValueError('invalid joint sensor wire fields')
        sensor = SensorPacket.from_dict({k: v for k, v in packet.items() if k not in ('packet_id', 'observation')})
        if (sensor.sequence != self.last_sequence + 1 or sensor.measurement_time_s < self.last_measurement
                or packet['packet_id'] != '%s:sensor:%d' % (self.config['episode_id'], sensor.sequence)
                or sensor.controller_anchor_id in self.anchor_ids
                or sensor.calibration_id not in self.context['calibrations']):
            raise ValueError('missing/regressed sensor or changed episode/anchor identity')
        now, ctx = time.monotonic(), self.context
        self._check_scheduling_deadline(getattr(self, '_batch_watchdog_deadline', None))
        if not ctx['epoch_monotonic_s'] + sensor.measurement_time_s <= sensor.availability_monotonic_s <= now < ctx['deadline_monotonic_s']:
            raise ValueError('sensor source availability/deadline is noncausal')
        obs = packet['observation']
        imu = copy.deepcopy(self.config['initial_calibration']); imu.pop('intrinsics_px')
        if (not isinstance(obs, dict) or set(obs) != OBS_FIELDS or obs['pose'] is not None
                or obs['depth_path'] is not None or obs['task'] is not None
                or obs['stream_frames'] or obs['action_candidates']
                or obs['time'] != sensor.measurement_time_s
                or not same_calibration(obs['intrinsics'], self.config['camera_intrinsics'])
                or not same_calibration(obs['imu_calibration'], imu)
                or (obs['rgb_path'] or '') != sensor.rgb_ref):
            raise ValueError('joint estimation input contains undeclared privileges or calibration changes')
        _integer(obs['step'], 'observation step')
        rows = np.asarray(obs['imu_samples'], dtype=np.float64)
        if not rows.size:
            rows = np.empty((0, 7), dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all():
            raise ValueError('IMU must be finite Nx7')
        previous, additions = -1., []
        for row in rows:
            t, tick = float(row[0]), round(float(row[0]) * 100)
            if t <= previous or tick < 0 or abs(t - tick / 100) > 1e-10 or (tick + 1) / 100 > sensor.measurement_time_s + 1e-9:
                raise ValueError('IMU unordered, off-grid or unavailable')
            previous = t
            if tick <= self.last_tick:
                if not np.array_equal(row, self.rows[tick]):
                    raise ValueError('conflicting immutable IMU overlap')
            else:
                if tick != self.last_tick + len(additions) + 1:
                    raise ValueError('missing continuous IMU sample')
                additions.append(row.copy())
        if len(self.rows) + len(additions) > int(self.config['max_duration_s'] * 100):
            raise ValueError('episode IMU inventory bound exceeded')
        self.rows.extend(additions)
        self.last_tick += len(additions)
        frames = []
        if sensor.rgb_ref:
            path = Path(sensor.rgb_ref)
            if not path.is_absolute() or not path.is_file():
                raise ValueError('RGB must be an existing absolute file')
            if self.rgb_count >= self.config['max_rgb_inventory']:
                raise ValueError('episode RGB inventory bound exceeded')
            if self.config['rgb_timing_policy'] == 'uniform_10hz_v1' and abs(sensor.measurement_time_s * 10 - round(sensor.measurement_time_s * 10)) > 1e-7:
                raise ValueError('RGB is off the frozen 10Hz grid')
            sid = 'stream:%06d' % self.rgb_count
            frame = dict(source_id=sid, time=sensor.measurement_time_s, rgb_path=str(path.resolve()), role='stream')
            digest = None
            if self.config['rgb_queue_policy'] != 'fifo':
                blob = path.read_bytes(); digest = hashlib.sha256(blob).hexdigest()
                # The owner thread hashed these bytes; an input registry on this
                # consumer may verify the witness against them instead of rereading.
                attest = getattr(getattr(self, 'composite_store', None), 'attest_rgb_content', None)
                if attest is not None:
                    attest(frame['rgb_path'], digest, len(blob))
                del blob
            if self.rgb_count and sensor.measurement_time_s <= next(reversed(self.sources.values()))['time']:
                raise ValueError('RGB timestamp identity reused or regressed')
            self.sources[sid] = dict(time=frame['time'], source_index=self.rgb_count, sequence=sensor.sequence,
                anchor=PlanningAnchor(sensor.controller_anchor_id, sensor.measurement_time_s, sensor.motion_generation),
                rgb_sha256=digest, rgb_path=frame['rgb_path'])
            if getattr(self, 'motion_gate', None) is not None:
                self.sources[sid].update(availability_monotonic_s=sensor.availability_monotonic_s,
                    validated_monotonic_s=time.monotonic())
            frames.append(frame)
            self.rgb_count += 1
        self.last_sequence, self.last_measurement = sensor.sequence, sensor.measurement_time_s
        self.anchor_ids.add(sensor.controller_anchor_id)
        self.record(dict(event='sensor_received', sequence=sensor.sequence, measurement_time_s=sensor.measurement_time_s,
            availability_monotonic_s=sensor.availability_monotonic_s, consumed_monotonic_s=now,
            source_ids=[f['source_id'] for f in frames], new_imu_count=len(additions),
            imu_end_watermark_s=self.last_tick / 100 if self.last_tick >= 0 else None,
            rgb_admission='startup_pending' if self.last_tick < 0 else 'native_fifo', dropped_rgb_count=0))
        if getattr(self, 'motion_gate', None) is not None:
            self.motion_gate.validated(packet)
        # SensorHistory forbids empty IMU. Preserve t=0 RGB until row 0 becomes
        # available at t=.01; never invent a future row or skip the first RGB.
        if self.last_tick < 0:
            self.startup_frames.extend(frames)
            if sensor.measurement_time_s > .02 + 1e-9:
                raise ValueError('startup lacks bounded causal IMU coverage')
            return sensor, [], additions
        frames = self.startup_frames + frames
        self.startup_frames = []
        imu_end = self.last_tick / 100
        if frames and frames[-1]['time'] > imu_end + .02 + 1e-9:
            raise ValueError('RGB exceeds bounded trailing causal IMU coverage')
        return sensor, frames, additions

    def process_sensor(self, packet, watchdog_deadline=None):
        return self.process_sensors([packet], watchdog_deadline)

    def _before_native_ingest(self, sensor, frames, deadline_monotonic_s):
        """Optional causal host work after validation, before the blocking RPC."""
        return None

    def _finalize_native_publication(self, publication, snapshot, sensor):
        """Default native publication and authenticated operand pin are exact."""
        return publication, snapshot

    def _check_scheduling_deadline(self, watchdog_deadline):
        now = time.monotonic(); deadline = self.context['deadline_monotonic_s']
        if watchdog_deadline is not None and watchdog_deadline < deadline and now >= watchdog_deadline:
            raise TimeoutError('joint native watchdog scheduling deadline exhausted')
        if now >= deadline:
            raise JointEpisodeCutoff(dict(schema='raum_joint_episode_cutoff_v1',
                episode_deadline_monotonic_s=deadline, observed_monotonic_s=now,
                pending_request=None, last_completed_revision=getattr(self.client, '_joint_last_revision', None),
                completed_track_count=getattr(self.client, '_joint_processed_count', None),
                validated_sensor_sequences=getattr(self, '_batch_validated_sequences', []),
                unvalidated_sensor_sequences=[s for s in getattr(self, '_batch_sequences', [])
                    if s not in getattr(self, '_batch_validated_sequences', [])],
                late_state_credit=False, custom_drain=False, native_final_counters_available=False,
                **self.cutoff_inventory()))

    def _raw_imu(self):
        """Contiguous float64 (N,7) IMU inventory and its SHA-256 over the C-order
        bytes. Rows are append-only, so the array and the hash extend by the new
        rows only; any other change of ``self.rows`` rebuilds both from scratch."""
        rows, state = self.rows, getattr(self, '_imu_state', None)
        count = len(rows)
        if state is None or state['rows'] is not rows or state['count'] > count:
            state = dict(rows=rows, count=0, hasher=hashlib.sha256(), array=np.empty((max(count, 64), 7), dtype=np.float64))
            self._imu_state = state
        if state['count'] < count:
            new = np.asarray(rows[state['count']:], dtype=np.float64).reshape(-1, 7)
            if count > len(state['array']):
                grown = np.empty((max(count, 2 * len(state['array'])), 7), dtype=np.float64)
                grown[:state['count']] = state['array'][:state['count']]
                state['array'] = grown
            state['array'][state['count']:count] = new
            state['hasher'].update(new.tobytes(order='C'))
            state['count'] = count
        return state['array'][:count], state['hasher'].copy().hexdigest()

    def _selection_state(self):
        """Open (not yet tracked/skipped) sources in arrival order, the newest
        completed track and the last accepted cumulative ledger lists, carried
        across ingests. Valid only for the exact partition sets it was built
        with; otherwise rebuilt by the full comprehension."""
        sources, state = self.sources, getattr(self, '_latest_state', None)
        count = len(sources)
        if (state is None or state['sources'] is not sources or state['tracked'] is not self.latest_tracked
                or state['skipped'] is not self.latest_skipped or state['cursor'] > count):
            closed = self.latest_tracked | self.latest_skipped
            tracked = [s for s in (sources.get(sid) for sid in self.latest_tracked) if s is not None]
            state = dict(sources=sources, tracked=self.latest_tracked, skipped=self.latest_skipped, cursor=count,
                open={sid: source for sid, source in sources.items() if sid not in closed}, prefix={},
                prior=max(tracked, key=lambda s: (s['time'], s['source_index'])) if tracked else None)
            self._latest_state = state
        elif state['cursor'] < count:  # sources are append-only; new ones cannot be closed yet
            state['open'].update(islice(sources.items(), state['cursor'], None))
            state['cursor'] = count
        return state

    def cutoff_inventory(self):
        raw, imu_sha256 = self._raw_imu()
        latest = self.config['rgb_queue_policy'] != 'fifo'
        return dict(received_sources=[dict(source_id=sid, source_index=s['source_index'],
            time_s=s['time'], sequence=s['sequence'], rgb_sha256=s['rgb_sha256'], rgb_path=s['rgb_path'])
            for sid,s in self.sources.items()], received_imu_count=len(raw),
            received_imu_sha256=imu_sha256,
            last_closed_track_partition_available=latest,
            last_closed_tracked_source_ids=sorted(self.latest_tracked) if latest else None,
            last_closed_skipped_source_ids=sorted(self.latest_skipped) if latest else None,
            unresolved_source_ids=sorted(set(self.sources)-self.latest_tracked-self.latest_skipped) if latest else None)

    def process_sensors(self, packets, watchdog_deadline=None):
        self._owner()
        if self.context is None or self.ended:
            raise RuntimeError('sensor outside active joint episode')
        if not packets or len(packets) > self.config['max_pending_messages']:
            raise ValueError('invalid bounded contiguous sensor batch')
        latest = self.config['rgb_queue_policy'] != 'fifo'
        if len(packets) > 1 and (not latest or self.latest_trigger is None):
            raise ValueError('coalescing requires completed host ready trigger')
        frames, additions = [], []
        self._batch_watchdog_deadline = watchdog_deadline
        self._batch_sequences = [packet.get('sequence') for packet in packets]
        self._batch_validated_sequences = []
        for packet in packets:
            self._check_scheduling_deadline(watchdog_deadline)
            sensor, new_frames, new_rows = self._validate_sensor(packet)
            frames.extend(new_frames)
            additions.extend(new_rows)
            self._batch_validated_sequences.append(sensor.sequence)
        if self.last_tick < 0:
            return []
        ctx = self.context
        deadline = ctx['deadline_monotonic_s']
        if watchdog_deadline is not None:
            deadline = min(deadline, watchdog_deadline)
        before_native_submit_check = self._before_native_ingest(sensor, frames, deadline)
        payload = dict(frames=frames, imu_samples=np.asarray(additions).reshape(-1, 7).tolist(), snapshot_time_s=sensor.measurement_time_s)
        selection_request = None
        motion_request = None
        if latest:
            selection_request = dict(schema='raum_latest_selection_request_v1', batch_id=self.ingest_count,
                sequence_range=[packets[0]['sequence'], packets[-1]['sequence']],
                host_trigger_revision=self.latest_trigger['revision'] if self.latest_trigger else None,
                latest_requested=self.latest_trigger is not None)
            if self.config.get('rgb_bridge_enabled', False):
                selection_request['rgb_bridge_enabled'] = True
            payload['selection_request'] = selection_request
        if getattr(self, 'motion_gate', None) is not None:
            with self.motion_gate.condition:
                motion_request = self.motion_gate.request()
                self.record(dict(event='motion_gate_batch_decided',decision_monotonic_s=time.monotonic(),
                    motion_request=copy.deepcopy(motion_request),ingest_index=self.ingest_count,
                    consumed_sensor_sequence=sensor.sequence,
                    sequence_range=[packets[0]['sequence'],packets[-1]['sequence']]))
            payload['motion_request'] = motion_request
        self._batch_motion_request = motion_request
        submitted = time.monotonic()
        if submitted >= deadline:
            self._check_scheduling_deadline(watchdog_deadline)
            raise TimeoutError('joint native scheduling deadline exhausted')
        self.record(dict(event='native_ingest_submitted', ingest_index=self.ingest_count,
            consumed_sensor_sequence=sensor.sequence, native_payload_sha256=hashlib.sha256(_json(payload)).hexdigest(),
            source_ids=[f['source_id'] for f in frames], imu_row_count=len(additions),
            submitted_monotonic_s=submitted, deadline_monotonic_s=deadline,
            effective_timeout_s=min(self.config['timeout_s'], deadline - submitted),
            **({'motion_request':copy.deepcopy(motion_request)} if motion_request is not None else {})))
        host_timing = (dict(event='native_ingest_host_timing', ingest_index=self.ingest_count,
            episode_id=self.config['episode_id'], consumed_sensor_sequence=sensor.sequence,
            submitted_monotonic_s=submitted, client_returned_monotonic_s=None,
            finalization_completed_monotonic_s=None, receipt_identities=[], outcome='failed', error=None)
            if (getattr(self, '_gs_export_timing', False) or getattr(self, '_host_publication_timing', False)) else None)
        try:
            options = dict(deadline_monotonic_s=deadline,
                episode_deadline_monotonic_s=ctx['deadline_monotonic_s'])
            if latest:
                options['selection_request'] = selection_request
            if motion_request is not None:
                options['motion_request'] = motion_request
            if before_native_submit_check is not None:
                before_native_submit_check()
            result = self.client.ingest_joint(frames, np.asarray(additions).reshape(-1, 7),
                copy.deepcopy(self.config['initial_calibration']), sensor.measurement_time_s,
                **options)
            if host_timing is not None:
                host_timing['client_returned_monotonic_s'] = time.monotonic()
                host_timing['receipt_identities'] = [dict(revision=r['revision'], manifest_sha256=r['manifest_sha256'])
                    for r in result['publications']]
            if latest:
                self._validate_selection(result['selection'], selection_request)
                if result['processed_rgb_count'] != result['selection']['completed_track_count']:
                    raise ValueError('native processed count differs from latest partition')
            publications = [publication for receipt in result['publications']
                if (publication := self._publication(receipt, sensor)) is not None]
            if motion_request is not None and motion_request['mode'] == 'stationary_hold':
                if result['motion']['validated_native_pin'] != dict(revision=motion_request['native_pin']['state_ref']['revision'],
                        manifest_sha256=motion_request['native_pin']['manifest_sha256']):
                    raise ValueError('native stationary pin validation mismatch')
                certificate = self.motion_gate.publish(None, None, sensor.sequence, self._motion_ledger_boundary())
                if certificate is not None:
                    publications.append(certificate)
            if host_timing is not None: host_timing['outcome'] = 'completed'
        except JointEpisodeCutoff as exc:
            if host_timing is not None:
                host_timing.update(outcome='cutoff_tail', error=type(exc).__name__+': '+str(exc))
            exc.receipt.update(self.cutoff_inventory(),
                validated_sensor_sequences=list(self._batch_validated_sequences),
                unvalidated_sensor_sequences=[s for s in self._batch_sequences if s not in self._batch_validated_sequences])
            self.record(dict(event='native_ingest_censored', ingest_index=self.ingest_count,
                consumed_sensor_sequence=sensor.sequence, cutoff=exc.receipt))
            raise
        except Exception as exc:
            if host_timing is not None: host_timing['error'] = type(exc).__name__+': '+str(exc)
            self.record(dict(event='native_ingest_failed', ingest_index=self.ingest_count,
                consumed_sensor_sequence=sensor.sequence, completed_monotonic_s=time.monotonic(),
                error='%s: %s' % (type(exc).__name__, exc)))
            raise
        finally:
            if host_timing is not None:
                host_timing['finalization_completed_monotonic_s'] = time.monotonic()
                self.record(host_timing)
        self.record(dict(event='native_ingest_completed', ingest_index=self.ingest_count,
            consumed_sensor_sequence=sensor.sequence, completed_monotonic_s=time.monotonic(),
            processed_rgb_count=result['processed_rgb_count'], publication_count=len(publications),
            **({'motion':copy.deepcopy(result['motion'])} if motion_request is not None else {})))
        self.ingest_count += 1
        return publications

    def _motion_ledger_boundary(self):
        raw, imu_sha256 = self._raw_imu()
        return dict(consumed_sensor_sequence=self.last_sequence, received_rgb_count=len(self.sources),
            received_imu_count=len(raw), received_imu_sha256=imu_sha256,
            completed_track_count=len(self.latest_tracked), skipped_rgb_count=len(self.latest_skipped))

    def _validate_selection(self, ledger, request):
        bridge = request.get('rgb_bridge_enabled', False)
        if (type(bridge) is not bool
                or bridge != getattr(self, 'config', {}).get('rgb_bridge_enabled', False)):
            raise ValueError('native RGB bridge request differs from configured contract')
        if 'rgb_bridge_enabled' in request and type(ledger.get('rgb_bridge_enabled')) is not bool:
            raise ValueError('native RGB bridge result flag is not boolean')
        if ledger.get('schema') != 'raum_latest_selection_v1' or any(ledger.get(k) != v for k,v in request.items() if k != 'schema'):
            raise ValueError('native latest selection request/result mismatch')
        interval = getattr(getattr(self, 'client', None), 'rgb_bridge_interval_s',
                           None if self.config.get('gaussian_surface', False) else 1.)
        if bridge and (type(interval) not in (int, float) or not 0. < interval <= 3.
                or type(ledger.get('rgb_bridge_interval_s')) not in (int, float)
                or ledger['rgb_bridge_interval_s'] != interval):
            raise ValueError('native RGB bridge interval differs from initialized contract')
        max_rotation = getattr(getattr(self, 'client', None), 'rgb_bridge_max_rotation_rad', None)
        if bridge and ledger.get('rgb_bridge_max_rotation_rad') != max_rotation:
            raise ValueError('native RGB bridge rotation bound differs from initialized contract')
        hop = getattr(getattr(self, 'client', None), 'rgb_bridge_stationary_hop', False)
        if bridge and ledger.get('rgb_bridge_stationary_hop', False) is not hop:
            raise ValueError('native RGB bridge stationary hop differs from initialized contract')
        hole = getattr(getattr(self, 'client', None), 'rgb_bridge_input_hole_hop', False)
        if bridge and ledger.get('rgb_bridge_input_hole_hop', False) is not hole:
            raise ValueError('native RGB bridge input-hole hop differs from initialized contract')
        state = self._selection_state()
        partitions, new_entries = [], {}
        for name, closed_before in (('completed_tracked', self.latest_tracked), ('deliberately_skipped', self.latest_skipped), ('pending', None)):
            items, previous = ledger[name], state['prefix'].get(name)
            # The cumulative lists are the last accepted lists plus new entries. An
            # identical prefix was checked against the same immutable sources already;
            # anything else (first ingest, reordered or changed prefix) takes the
            # full per-item path. ``closed_before`` holds exactly the prefix ids.
            if previous is not None and type(items) is list and len(items) >= len(previous) and items[:len(previous)] == previous:
                seen, new = closed_before, items[len(previous):]
            else:
                seen, new = (), items
            ids = set()
            for item in new:
                sid = item['source_id']; source = self.sources.get(sid)
                if (source is None or sid in ids or sid in seen or item['source_index'] != source['source_index']
                        or item['time_s'] != source['time'] or item['rgb_sha256'] != source['rgb_sha256']):
                    raise ValueError('native latest source identity/hash mismatch')
                ids.add(sid)
            if closed_before is not None:
                new_entries[name] = new if seen is closed_before else [item for item in items if item['source_id'] not in closed_before]
            partitions.append(closed_before | ids if seen is closed_before else ids)
        tracked, skipped, pending = partitions
        # Every id is a known source and the three sets are pairwise disjoint, so
        # their union is all sources exactly when the sizes add up.
        if tracked & skipped or tracked & pending or skipped & pending or len(tracked) + len(skipped) + len(pending) != len(self.sources):
            raise ValueError('native latest closed partition mismatch')
        if (ledger['completed_track_count'] != len(tracked) or ledger['skipped_rgb_count'] != len(skipped)
                or ledger['pending_rgb_count'] != len(pending) or ledger['received_rgb_count'] != len(self.sources)):
            raise ValueError('native latest partition counts mismatch')
        if not self.latest_tracked <= tracked or not self.latest_skipped <= skipped:
            raise ValueError('native latest terminal partition regressed')
        raw, imu_sha256 = self._raw_imu()
        if (ledger['raw_imu_count'] != len(raw) or ledger['raw_imu_sha256'] != imu_sha256
                or ledger['raw_imu_interval_s'] != [float(raw[0,0]), float(raw[-1,0])]
                or ledger['snapshot_time_s'] != self.last_measurement):
            raise ValueError('native latest raw IMU inventory mismatch')
        for name in ('selected', 'skipped'):
            for item in ledger[name]:
                source = self.sources.get(item['source_id'])
                if (source is None or item['source_index'] != source['source_index']
                        or item['time_s'] != source['time'] or item['rgb_sha256'] != source['rgb_sha256']):
                    raise ValueError('native latest selected/skipped identity mismatch')
        selected = [f['source_id'] for f in ledger['selected']]
        skipped_delta = [f['source_id'] for f in ledger['skipped']]
        open_sources, raw_start, raw_end = state['open'], raw[0,0], raw[-1,0]  # sources minus latest_tracked/latest_skipped, arrival order
        eligible = [sid for sid, source in open_sources.items() if raw_start <= source['time'] <= raw_end]
        hold = getattr(self, '_batch_motion_request', None) is not None and self._batch_motion_request['mode'] == 'stationary_hold'
        expected_selected = [] if hold else (eligible[-1:] if request['latest_requested'] else eligible)
        selection_reason, completed_gap, expected_steps, remaining_gap = 'initialization_fifo', None, [], None
        if bridge and request['latest_requested']:
            expected_selected = []
            selection_reason = 'stationary_hold' if hold else 'no_eligible_rgb'
            if eligible and not hold:
                newest = eligible[-1]
                prior = state['prior']  # newest (time, index) of latest_tracked
                selection_reason = 'no_completed_track'
                if prior:
                    completed_gap = self.sources[newest]['time'] - prior['time']
                    if completed_gap <= 0:
                        raise ValueError('bridge RGB must follow the last completed track')
                    def step(a, b):  # mirrors the native bridge step rule
                        return 0 < b - a <= interval and (max_rotation is None or _gyro_angle(raw, a, b) <= max_rotation)
                    if step(prior['time'], self.sources[newest]['time']):
                        expected_selected, selection_reason = [newest], 'within_interval'
                    elif hop and _imu_stationary(raw, prior['time'], self.sources[newest]['time']):
                        expected_selected, selection_reason = [newest], 'stationary_hop'
                    if not expected_selected and interval < completed_gap <= 2 * interval:
                        middle = [sid for sid in eligible if prior['time'] < self.sources[sid]['time'] < self.sources[newest]['time']]
                        if middle:
                            midpoint = (prior['time'] + self.sources[newest]['time']) / 2.
                            chosen = min(middle, key=lambda sid: (abs(self.sources[sid]['time'] - midpoint),
                                -self.sources[sid]['time'], -self.sources[sid]['source_index']))
                            if (step(prior['time'], self.sources[chosen]['time'])
                                    and step(self.sources[chosen]['time'], self.sources[newest]['time'])):
                                expected_selected, selection_reason = [chosen, newest], 'midpoint_bridge'
                    end_time = prior['time']
                    if not expected_selected:
                        selection_reason = 'bounded_catchup'
                        for _ in range(2):
                            choices = [sid for sid in eligible if 0 < self.sources[sid]['time'] - end_time <= interval]
                            if not choices:
                                later = [sid for sid in eligible if self.sources[sid]['time'] > end_time] if hole else None
                                if hole and not later:
                                    break
                                if not later:
                                    selection_reason = 'unbridgeable_input_gap'
                                    break
                                # mirrors the native opt-in input-hole hop
                                next_sid = min(later, key=lambda sid: (self.sources[sid]['time'], self.sources[sid]['source_index']))
                                selection_reason = 'input_hole_next_exposure'
                            else:
                                choices = ([sid for sid in choices if step(end_time, self.sources[sid]['time'])]
                                    or [min(choices, key=lambda sid: (self.sources[sid]['time'], self.sources[sid]['source_index']))])
                                next_sid = max(choices, key=lambda sid: (self.sources[sid]['time'], self.sources[sid]['source_index']))
                            expected_selected.append(next_sid)
                            end_time = self.sources[next_sid]['time']
                    end_time = prior['time']
                    for sid in expected_selected:
                        expected_steps.append(self.sources[sid]['time'] - end_time)
                        end_time = self.sources[sid]['time']
                    remaining_gap = self.sources[newest]['time'] - end_time
        if bridge and (not {'selection_reason', 'completed_source_gap_s', 'selected_step_gaps_s', 'remaining_eligible_gap_s'} <= set(ledger)
                or ledger['selection_reason'] != selection_reason
                or ledger['completed_source_gap_s'] != completed_gap
                or completed_gap is not None and type(ledger['completed_source_gap_s']) is not float
                or type(ledger['selected_step_gaps_s']) is not list or ledger['selected_step_gaps_s'] != expected_steps
                or any(type(value) is not float for value in ledger['selected_step_gaps_s'])
                or ledger['remaining_eligible_gap_s'] != remaining_gap
                or remaining_gap is not None and type(ledger['remaining_eligible_gap_s']) is not float):
            raise ValueError('native RGB bridge reason/gap mismatch')
        expected_skips = []
        if request['latest_requested'] and expected_selected:
            excluded, newest_index = set(expected_selected), self.sources[expected_selected[-1]]['source_index']
            expected_skips = [sid for sid, source in open_sources.items() if source['source_index'] < newest_index and sid not in excluded]
        if hold:
            expected_skips = eligible
            if any(f['reason'] != 'stationary_after_native_planning' for f in ledger['skipped']):
                raise ValueError('stationary skip reason mismatch')
        elif bridge and any(f['reason'] != 'superseded_before_tracking' for f in ledger['skipped']):
            raise ValueError('bridge skip reason mismatch')
        if (selected != expected_selected or skipped_delta != expected_skips
                or set(selected) != tracked - self.latest_tracked or len(selected) != len(set(selected))
                or set(skipped_delta) != skipped - self.latest_skipped or len(skipped_delta) != len(set(skipped_delta))):
            raise ValueError('native latest selected/skipped completion mismatch')
        if request['latest_requested'] and (len(ledger['selected']) > (2 if bridge else 1) or ledger['trigger']['revision'] != self.latest_trigger['revision']):
            raise ValueError('native latest activation/selection mismatch')
        if request['latest_requested']:
            trigger = ledger['trigger']
            if (trigger['metric_initialized'] is not True or trigger['finite_state_status'] is not True
                    or trigger['inertial_ba_steps'] != self.latest_trigger['inertial_ba_steps']
                    or trigger['source_id'] != self.latest_trigger['source_id']
                    or trigger['time_s'] != self.latest_trigger['time_s']
                    or not bridge and any(self.sources[sid]['time'] <= raw[-1,0] for sid in pending)):
                raise ValueError('native latest trigger/pending bracket mismatch')
        # Accepted: the newly closed ids leave the open set; the newest completed
        # track and the accepted cumulative lists seed the next ingest's checks.
        for sid in selected:
            candidate = open_sources.pop(sid)
            if state['prior'] is None or (candidate['time'], candidate['source_index']) > (state['prior']['time'], state['prior']['source_index']):
                state['prior'] = candidate
        for sid in skipped_delta:
            open_sources.pop(sid)
        state.update(tracked=tracked, skipped=skipped,
            prefix=dict(completed_tracked=list(ledger['completed_tracked']), deliberately_skipped=list(ledger['deliberately_skipped'])))
        self.latest_tracked, self.latest_skipped = tracked, skipped
        # Journal the ledger as a delta: the two cumulative identity lists become
        # the entries new since the previous accepted row plus their totals.
        row = {key: value for key, value in ledger.items() if key not in ('completed_tracked', 'deliberately_skipped')}
        for name in ('completed_tracked', 'deliberately_skipped'):
            row[name + '_delta'], row[name + '_total'] = new_entries[name], len(ledger[name])
        self.record(dict(event='latest_selection_completed', selection=row))

    def _publication(self, receipt, sensor):
        if not (getattr(self, '_gs_export_timing', False) or getattr(self, '_host_publication_timing', False)):
            return self._publication_impl(receipt, sensor)
        row = dict(event='native_publication_host_timing', episode_id=self.config['episode_id'],
            ingest_index=self.ingest_count, consumed_sensor_sequence=sensor.sequence,
            revision=receipt['revision'], manifest_sha256=receipt['manifest_sha256'],
            spans={k:dict(start=None,end=None) for k in ('store_load','finalize','snapshot_sink')},
            started_monotonic_s=time.monotonic(), outcome='failed', error=None, missing_reasons={})
        self._gs_publication_timing = row
        try:
            result = self._publication_impl(receipt, sensor)
            row['outcome'] = 'prepared' if result is not None else 'not_published'
            return result
        except BaseException as error:
            row['error'] = type(error).__name__+': '+str(error)
            raise
        finally:
            row['completed_monotonic_s'] = time.monotonic()
            row['missing_reasons'] = {k:'not_reached_or_not_applicable' for k,v in row['spans'].items() if v['start'] is None}
            self._gs_publication_timing = None
            self.record(row)

    def _publication_impl(self, receipt, sensor):
        timing = getattr(self, '_gs_publication_timing', None)
        if timing is not None: timing['spans']['store_load']['start'] = time.monotonic()
        snapshot = self.store.load(receipt['manifest_path'], expected_sha256=receipt['manifest_sha256'])
        if timing is not None: timing['spans']['store_load']['end'] = time.monotonic()
        meta = snapshot.metadata
        if timing is not None:
            timing.update(native_input_watermark_s=meta['input_watermark_s'],
                current_pose_source_id=meta['current_pose_source_id'],current_pose_time_s=meta['current_pose_time_s'])
        if snapshot.revision != receipt['revision']:
            raise ValueError('native receipt/manifest revision mismatch')
        for frame in snapshot.keyframes:
            source = self.sources.get(frame['source_id'])
            if (source is None or frame['time_s'] != source['time'] or source['sequence'] > sensor.sequence
                    or frame['source_index'] != source['source_index']):
                raise ValueError('native retained source is not in the consumed RGB prefix')
        watermark = meta['input_watermark_s']
        matching = [s for s in self.sources.values() if s['time'] == watermark]
        if len(matching) != 1 or watermark > sensor.measurement_time_s or meta['imu_watermark_s'] > self.last_tick / 100 + 1e-9:
            raise ValueError('native source/IMU watermark is not a consumed causal prefix')
        pose_sid = meta['current_pose_source_id']
        source = self.sources.get(pose_sid) if pose_sid is not None else matching[0]
        if source is None or (pose_sid is not None and source['time'] != meta['current_pose_time_s']):
            raise ValueError('native current pose has no exact delivered RGB anchor')
        ready = (meta['metric_initialized'] is True and meta['inertial_ba_steps'] > 0
            and meta['finite_state_status'] is True and meta['current_pose_c2w_cv'] is not None
            and meta['current_pose_kind'] in ('retained_current', 'retained_stale'))
        if self.config.get('depth_validity_policy','strict_positive_v1') != 'strict_positive_v1':
            ready = ready and meta['valid_depth_pixel_count'] > 0
        native_ready = ready
        if ready and self.config['variant'] == 'filtered':
            ready = any(k['uncertainty_observed'] and np.any((snapshot.component(k['source_id'], 'static_weight') >= .5) & (snapshot.component(k['source_id'], 'depth_valid') if self.config.get('depth_validity_policy','strict_positive_v1') != 'strict_positive_v1' else True))
                        for k in snapshot.keyframes)
        sink = getattr(self, 'initialization_sink', None)
        if sink is not None:
            # Absent in older native publications: the host then behaves as before the contract.
            sink(validate_initialization(meta.get('initialization')), snapshot.revision, meta['metric_initialized'])
        published = time.monotonic()
        completed = meta['completed_monotonic_s']
        if not self.context['epoch_monotonic_s'] + watermark <= completed <= published:
            raise ValueError('native publication completion chronology is invalid')
        if self.motion_gate is not None and self.config.get('depth_validity_policy','strict_positive_v1') != 'strict_positive_v1' and meta['valid_depth_pixel_count'] == 0:
            self.record(dict(event='all_invalid_native_state_archived', native_revision=snapshot.revision,
                manifest_path=receipt['manifest_path'], manifest_sha256=receipt['manifest_sha256'],
                retained_keyframe_count=len(snapshot.keyframes), valid_depth_pixel_count=0,
                unknown_depth_pixel_count=meta['unknown_depth_pixel_count'],
                metric_initialized=meta['metric_initialized'], inertial_ba_steps=meta['inertial_ba_steps'],
                finite_state_status=meta['finite_state_status'], ready_for_planning=False, host_publication_created=False))
            return None
        state = StateRef(snapshot.revision, watermark, completed, published, receipt['manifest_path'])
        publication = StatePublication(state, source['anchor'], sensor.sequence, meta['schema'],
            receipt['manifest_sha256'], bool(ready)).to_dict()
        if native_ready and self.latest_trigger is None and self.config['rgb_queue_policy'] != 'fifo':
            self.latest_trigger = dict(revision=snapshot.revision, source_id=pose_sid,
                time_s=meta['current_pose_time_s'], inertial_ba_steps=meta['inertial_ba_steps'], available_monotonic_s=published)
            self.record(dict(event='latest_policy_activated', trigger=self.latest_trigger))
        self.record(dict(event='state_prepared', publication=publication, current_pose_kind=meta['current_pose_kind'],
            current_pose_source_id=pose_sid, native_metric_initialized=meta['metric_initialized'],
            actual_inertial_ba_steps=meta['inertial_ba_steps'], publication_lag_s=published-completed,
            current_pose_age_s=published-self.context['epoch_monotonic_s']-source['time']))
        if self.motion_gate is not None and (self.config.get('depth_validity_policy','strict_positive_v1') == 'strict_positive_v1' or meta['valid_depth_pixel_count'] > 0):
            anchor = source['anchor'].to_dict()
            origin = dict(source_id=pose_sid, time_s=meta['current_pose_time_s'], source_index=source['source_index'],
                anchor_id=anchor['controller_anchor_id'], sequence=source['sequence'], motion_generation=anchor['motion_generation'])
            proof = dict(native_state_ref=state.to_dict(), native_manifest_sha256=receipt['manifest_sha256'],
                native_geometry_signature=snapshot.geometry_signature, native_pose_origin=origin,
                native_evidence={k:meta[k] for k in ('metric_initialized','inertial_ba_steps','finite_state_status')})
            self.motion_gate.native(proof)
            confirmation = copy.deepcopy(self.motion_gate.validations[anchor['controller_anchor_id']])
            return self.motion_gate.publish(proof,confirmation,sensor.sequence,self._motion_ledger_boundary())
        if timing is not None: timing['spans']['finalize']['start'] = time.monotonic()
        publication, snapshot = self._finalize_native_publication(publication, snapshot, sensor)
        if timing is not None: timing['spans']['finalize']['end'] = time.monotonic()
        sink = getattr(self, 'snapshot_sink', None)
        if sink is not None:
            if timing is not None: timing['spans']['snapshot_sink']['start'] = time.monotonic()
            sink(publication, snapshot)
            if timing is not None: timing['spans']['snapshot_sink']['end'] = time.monotonic()
        return publication

    def end_input(self, last_sequence):
        self._owner()
        if self.ended or type(last_sequence) is not int or last_sequence != self.last_sequence:
            raise ValueError('EOS must match actually consumed sensor prefix')
        self.ended = True
        self.record(dict(event='end_input', last_sequence=last_sequence,
            startup_pending_rgb_count=len(self.startup_frames), custom_drain=False))

    def close(self, *, deadline_monotonic_s=None):
        self._owner()
        self.closed = True
        if isinstance(self.client, JointNativeWorkerClient) and deadline_monotonic_s is not None:
            self.client.close(deadline_monotonic_s=deadline_monotonic_s)
        else:
            self.client.close()
        process = getattr(self.client, 'process', None)
        if process is None:
            return None  # Injected CPU clients have no native process receipt.
        code = process.poll()
        receipt = dict(schema='joint_native_owner_close_v1', native_pid=process.pid,
            native_returncode=code, native_closed_by_owner_thread=threading.get_ident(),
            signal_free_native_exit=code == 0,
            native_cleanup_receipt=getattr(self.client, 'native_cleanup_receipt', None))
        self.record(dict(event='native_child_close_receipt', **receipt))
        if code != 0:
            raise RuntimeError('native child did not exit cleanly: '+str(code))
        return receipt


class RaumJointAgent(NativeStreamingAgent):
    """Reuse lifecycle queues, adding joint receipts and genuine native planning."""
    consumer_class = JointSensorConsumer
    maps_class = RevisionedR3ConEvidenceMap
    planner_class = RaumAgent
    supports_planning_volume = False
    _diagnostic_fsync_each_record = True

    def __init__(self, **options):
        volume = normalize_planning_volume(options.pop('planning_volume_m', None))
        if not is_default_planning_volume(volume) and not self.supports_planning_volume:
            raise ValueError('nondefault planning_volume_m requires the Room policy family')
        self.planning_volume_m = volume
        self.config = _configuration(**options)
        if not is_default_planning_volume(volume):
            self.config['planning_volume_m'] = normalize_planning_volume(volume)
        self.condition = threading.Condition()
        self.jobs, self.controls = deque(), deque()
        self.pending_bytes = self.pending_count = self.pending_rgb = 0
        self.ready = threading.Event()
        self.stop = self.started = self.begun = self.eos = False
        self.error = None
        self._failure_emitted = False
        self.last_enqueued = -1
        self.callbacks = None
        self.context = None
        self.publications, self.delivered_anchors = {}, {}
        self.latest_motion_generation = 0
        self.ever_ready = False
        self.last_usable_monotonic_s = None
        self.bootstrap_issued = 0
        self.bootstrap_anchors = set()
        self.panorama_pending = None
        self.continuous_scan = None
        self.takeoff_goal = None
        self.panorama_counts = dict(issued=0, accepted=0, completed=0, expired=0, rejected=0)
        self.full_scan_terminal_time_s = None
        self.full_scan_publication_floor = None
        self.full_scan_terminals = {}
        self.feedback_counts = {}
        self.last_feedback_id = -1
        self.planner_owner = self.planner = self.maps = self.planner_store = None
        # Initialization robustness state; the limits are set by the current
        # goal-action method only, so older variants keep exactly their previous behaviour.
        self._init_watchdog = getattr(self, '_init_watchdog', None)
        self._initialization = self._initialization_revision = None
        self._implausible = dict(publication=0, planner_prior_refusal=0)
        self._estimate_unusable = self._takeoff_start = None
        self._init_retry = dict(issued=0, platform_refused=None, skipped=set())
        # displacement_check_v1 state (limits set by the goal-action method; None = off)
        self._displacement_check = getattr(self, '_displacement_check', None)
        self._displacement = dict(pending={}, history=deque(maxlen=max(1, (self._displacement_check or {}).get('history', 20))),
                                  checks=0, flags=0, streak=0, hold_until_monotonic_s=None)
        # bootstrap_release (goal-action method option): the release
        # record once metric readiness opened at the native initializer's acceptance, else None.
        self._bootstrap_release_policy = getattr(self, '_bootstrap_release_policy', 'takeoff_complete_v1')
        self._bootstrap_release = None
        self._diagnostics = {}
        self._log_lock = threading.Lock()
        root = Path(self.config['output_dir'])
        root.mkdir(parents=True, exist_ok=False)
        self.ledger = root / 'joint-events.jsonl'
        self.ledger.touch(exist_ok=False)
        self.motion_gate = (StationaryGate(self.condition, self._record, self.config['episode_id'], root)
            if self.config['motion_policy'] != 'none' else None)

    def _record(self, record):
        with self._log_lock:
            if getattr(self, '_diagnostic_journal_sealed', False):
                raise RuntimeError('diagnostic journal is sealed after owner shutdown')
            with self.ledger.open('ab') as stream:
                stream.write(_json(dict(monotonic_s=time.monotonic(), **record)) + b'\n')
                stream.flush()
                if self._diagnostic_fsync_each_record:
                    os.fsync(stream.fileno())

    def _planning_map_options(self):
        """Additive current-method map options; old adapters keep exact defaults."""
        return {}

    def _planning_volume_options(self):
        volume = normalize_planning_volume(getattr(self, 'planning_volume_m', None))
        return {} if is_default_planning_volume(volume) else dict(planning_volume_m=volume)

    def _planning_volume_info_suffix(self):
        return '-planning_volume_v1' if self._planning_volume_options() else ''

    def info(self):
        name = 'raum_joint_m1_frontend_only_'+self.config['variant']
        if self.config['bootstrap_policy'] != 'lr_fb_v1':
            name += '_'+self.config['bootstrap_policy']
        if self.config['rgb_queue_policy'] != 'fifo':
            name += '_'+self.config['rgb_queue_policy']
        if self.config['motion_policy'] != 'none':
            name += '_'+self.config['motion_policy']
        return MethodInfo(name,
            pose_access='none', needs_rgb=True, needs_intrinsics=True, needs_imu=True,
            conda_env='r3con', protocol='realtime_wall_v1', emits_decision_diagnostics=True,
            required_priors=['estimated_gravity_frame_operational_bounds'])

    def realtime_capabilities(self):
        capabilities = dict(execution='streaming', streaming_api='activebench_streaming_v1',
            action_feedback=True, compute_control=True, plan_without_state=True)
        if self.config['bootstrap_policy'] == 'panorama_continuous_scan_v1':
            capabilities['continuous_scan_control_v1'] = True
        if self.config['bootstrap_policy'] in TAKEOFF_PROFILE_IDS:
            capabilities['continuous_takeoff_control_v1'] = True
        return capabilities

    def _fail(self, reason):
        enclosing_lock = self.condition._is_owned()
        with self.condition:
            if self.error is not None or self.stop:
                return
            self.error = str(reason)
            self.condition.notify_all()
        self._record(dict(event='terminal_failure', error=self.error,
            pending_messages=self.pending_count, pending_bytes=self.pending_bytes, pending_rgb=self.pending_rgb))
        self.ready.set()
        if not enclosing_lock:
            self._emit_failure()

    def _emit_failure(self):
        with self.condition:
            if self.error is None or self._failure_emitted or self.callbacks is None:
                return
            self._failure_emitted = True
            callback, error = self.callbacks['error'], self.error
        callback(error)

    def _queue(self, kind, payload, *, control=False):
        rgb = kind == 'sensor' and bool(payload.get('rgb_ref'))
        with self.condition:
            if self.pending_rgb + int(rgb) > self.config['max_rgb_queue']:
                self._fail('bounded joint RGB queue overflow; no RGB dropped')
                raise RuntimeError(self.error)
            try:
                super()._queue(kind, payload, control=control)
            except RuntimeError as exc:
                self._fail(str(exc))
                raise
            self.pending_rgb += int(rgb)

    def begin_episode(self, context):
        checked = _validate_begin(context, self.config)
        # Declare, never silently absorb, a platform calibration that differs from the prewarmed recipe values
        # within the float tolerance (e.g. fx one ulp apart on AVX-512 hosts); the estimator keeps the recipe values.
        imu = copy.deepcopy(self.config['initial_calibration']); imu.pop('intrinsics_px')
        declared = dict(camera_intrinsics=self.config['camera_intrinsics'], imu_calibration=imu)
        self._record(dict(event='episode_calibration_accepted', policy=CALIBRATION_POLICY, used='recipe',
            max_relative_difference={key: max_relative_difference(entry, declared)
                                     for key, entry in checked['calibrations'].items()}))
        with self.condition:
            super().begin_episode(checked)
            self.context = checked
            if self.motion_gate is not None:
                self.motion_gate.context = checked
        self.watchdog = threading.Thread(target=self._watchdog, daemon=True, name='joint-host-wall-watchdog')
        self.watchdog.start()
        guard = self._init_guard()
        if guard is not None:
            self._record(dict(event='init_watchdog_configured', **guard, retry_profile=INIT_RETRY_STROKE_PROFILE_ID,
                readiness_budget_s=BOOTSTRAP_WALL_BUDGET_S, fresh_state_budget_s=FRESH_STATE_WALL_BUDGET_S,
                basis='initialization robustness: state plausibility watchdog and retry strokes'))

    def enqueue_sensor(self, packet):
        with self.condition:
            super().enqueue_sensor(packet)
            self.delivered_anchors[packet['controller_anchor_id']] = dict(
                measurement_time_s=packet['measurement_time_s'], motion_generation=packet['motion_generation'],
                sequence=packet['sequence'])
            self.latest_motion_generation = packet['motion_generation']
            if self.motion_gate is not None:
                self.motion_gate.delivered(packet)

    def _watchdog_deadline(self):
        if self.context is None:
            return None
        return (self.last_usable_monotonic_s + FRESH_STATE_WALL_BUDGET_S if self.ever_ready
                else self.context['epoch_monotonic_s'] + BOOTSTRAP_WALL_BUDGET_S)

    def _watchdog(self):
        while True:
            with self.condition:
                if self.stop or self.error:
                    break
                now = time.monotonic()
                if now >= self.context['deadline_monotonic_s']:
                    self.condition.notify_all()
                    return
                limit = self._watchdog_deadline()
                failure = now >= limit
                if not failure:
                    self.condition.wait(timeout=min(.1, limit-now))
                    continue
            self._wall_watchdog_failure(now)
            return
        self._emit_failure()

    def _wall_watchdog_failure(self, now):
        if self.ever_ready:
            return self._fail('30s without a usable fresh estimated state')
        field = getattr(self, '_initialization', None)
        if (self._init_guard() is not None and field is not None and (field['status'] in ('rejected', 'failed')
                or field['status'] == 'pending' and field['attempts'] > 0)):
            # The native initializer attempted and did not accept within the readiness budget.
            return self._declare_estimate_unusable('bootstrap_budget_exhausted', now)
        return self._fail('90s bootstrap wall budget exhausted without metric initialization and actual inertial BA')

    def _capture_validated_snapshot(self, publication, snapshot):
        # Internal preparation has no readiness/host admission authority.
        with self.condition:
            self.pending_snapshot_handoff.bind(publication, snapshot)

    def _configure_consumer(self, consumer):
        """Optional named-variant wiring; native defaults require no changes."""
        return None

    def _published(self, publication):
        now = time.monotonic()
        with self.condition:
            pending = getattr(self, 'pending_snapshot_handoff', None)
            snapshot_pin = None if pending is None else pending.lookup(publication)
            if pending is not None:
                pending.discard(publication)
            if now >= self.context['deadline_monotonic_s'] or self.error or self.stop:
                self._record(dict(event='postdeadline_state_diagnostic_only', publication=publication))
                return
            state, anchor = publication['state_ref'], publication['planning_anchor']
            guard = self._init_guard()
            if guard is not None and guard['streak'] and publication['ready_for_planning']:
                # P5: a metric state outside the plausibility limits is never ready for planning.
                publication = self._plausibility_gate(publication, snapshot_pin, now)
            if getattr(self, '_displacement_check', None) is not None and getattr(self, '_displacement', {}).get('pending'):
                self._displacement_published(publication, snapshot_pin, now)
            if self.config['bootstrap_policy'] in ('panorama_full_scan_v1', 'panorama_continuous_scan_v1') + TAKEOFF_PROFILE_IDS and not self.ever_ready:
                complete = (self.continuous_scan is not None and self.continuous_scan['terminal'] == 'command_completed'
                    if self.config['bootstrap_policy'] == 'panorama_continuous_scan_v1'
                    else self.panorama_counts['completed'] == 16)
                if self.config['bootstrap_policy'] in TAKEOFF_PROFILE_IDS:
                    if (getattr(self, '_bootstrap_release_policy', 'takeoff_complete_v1') == 'metric_accepted_v1'
                            and self._bootstrap_release is None and publication['ready_for_planning']):
                        self._release_at_acceptance(state, anchor, now)
                    complete = self._takeoff_settled()
                fresh_post_scan = (complete and state['revision'] > self.full_scan_publication_floor
                    and anchor['measurement_time_s'] >= self.full_scan_terminal_time_s
                    and anchor['motion_generation'] == self.latest_motion_generation
                    and 0 <= now-self.context['epoch_monotonic_s']-anchor['measurement_time_s'] <= 2.)
                if not fresh_post_scan:
                    original = publication
                    publication = copy.deepcopy(publication)
                    publication['ready_for_planning'] = False
                    if original['ready_for_planning']:
                        self._record(dict(event='bootstrap_state_gated', bootstrap_policy=self.config['bootstrap_policy'],
                            reason='scan_incomplete' if not complete else 'awaiting_post_scan_fresh_native_pose',
                            completed_turns=self.panorama_counts['completed'], publication=copy.deepcopy(original),
                            gated_ready_for_planning=False, last_scan_terminal_time_s=self.full_scan_terminal_time_s))
            self.publications[state['revision']] = copy.deepcopy(publication)
            if snapshot_pin is not None and publication['ready_for_planning']:
                self.snapshot_handoff.bind(publication, snapshot_pin)
            if publication['ready_for_planning']:
                if not self.ever_ready:
                    self.ever_ready, self.last_usable_monotonic_s = True, now
                age = now-self.context['epoch_monotonic_s']-anchor['measurement_time_s']
                relaxed_pose = (getattr(self, 'pose_source_age_policy', 'bounded_v1') == 'no_upper_bound_v1'
                    and not self.bootstrap_only and self._takeoff_settled())
                # Continuous motion (anchored runtime) never has a stationary anchor.
                if (np.isfinite(age) and age >= 0. and (relaxed_pose or age <= 2.)
                        and (getattr(self, 'continuous_motion', False)
                             or anchor['motion_generation'] == self.latest_motion_generation)):
                    self.last_usable_monotonic_s = now
            self.condition.notify_all()
        # RPC receiver holds its callback-order lock while enqueue_sensor takes
        # our condition. Never invert that order by calling it under our lock.
        self.callbacks['state'](publication)

    def _run(self):
        consumer = None
        enabled = True
        started = time.monotonic()
        try:
            consumer = self.consumer_class(self.config, self._record)
            consumer.motion_gate = self.motion_gate
            consumer.initialization_sink = self._observe_initialization
            if getattr(self, 'pending_snapshot_handoff', None) is not None:
                consumer.snapshot_sink = self._capture_validated_snapshot
            self._configure_consumer(consumer)
            self.native_state_root = consumer.client.joint_state_root
            self._record(dict(event='setup_completed', setup_wall_s=time.monotonic()-started,
                episode_started=False, estimator_process_owner_thread=threading.get_ident()))
            self.ready.set()
            while True:
                with self.condition:
                    while (not self.stop and not self.error and (self.callbacks is None or
                            (not self.controls and (not self.jobs or not enabled)))):
                        if self.context and time.monotonic() >= self.context['deadline_monotonic_s']:
                            break
                        self.condition.wait(timeout=.1)
                    if self.stop or self.error:
                        break
                    if self.context and time.monotonic() >= self.context['deadline_monotonic_s']:
                        self._record(dict(event='episode_cutoff', pending_messages=self.pending_count,
                            pending_rgb=self.pending_rgb, custom_drain=False))
                        break
                    item = self.controls.popleft() if self.controls else self.jobs.popleft()
                    items = self._take_sensor_items(item, consumer)
                kind, payload, size = item
                if kind == 'begin':
                    consumer.begin_episode(payload)
                elif kind == 'control':
                    enabled = payload['compute_enabled']
                    self._record(dict(event='compute_control', **payload, quiescent=not enabled))
                    self.callbacks['control'](dict(**payload, quiescent=not enabled))
                elif kind == 'sensor':
                    packets = [entry[1] for entry in items]
                    for publication in consumer.process_sensors(packets, self._watchdog_deadline()):
                        self._published(publication)
                elif kind == 'end':
                    consumer.end_input(payload)
                with self.condition:
                    self.pending_count -= len(items)
                    self.pending_bytes -= sum(entry[2] for entry in items)
                    self.pending_rgb -= sum(int(entry[0] == 'sensor' and bool(entry[1].get('rgb_ref'))) for entry in items)
                    self._record(dict(event='queue_progress', pending_messages=self.pending_count,
                        pending_bytes=self.pending_bytes, pending_rgb=self.pending_rgb,
                        oldest_pending_source_age_s=(time.monotonic()-self.context['epoch_monotonic_s']-
                            next((j[1]['measurement_time_s'] for j in self.jobs if j[0]=='sensor'),
                                 time.monotonic()-self.context['epoch_monotonic_s'])) if self.context else None))
        except JointEpisodeCutoff as exc:
            self._record(dict(event='episode_cutoff_censored', cutoff=exc.receipt,
                inflight_sensor_sequences=[entry[1]['sequence'] for entry in items if entry[0] == 'sensor']))
        except Exception as exc:
            self._fail('%s: %s' % (type(exc).__name__, exc))
        finally:
            try:
                self._emit_failure()
            finally:
                if consumer is not None:
                    try:
                        if self.motion_gate is not None:
                            with self.condition:self.motion_gate.invalidate('native_owner_cleanup')
                        cleanup_deadline = self._owner_cleanup_deadline('native_owner')
                        close_receipt = consumer.close(deadline_monotonic_s=cleanup_deadline)
                        self._record(dict(event='native_owner_closed', owner_thread=threading.get_ident(),
                            native_close_receipt=close_receipt))
                        if self.context and time.monotonic() >= self.context['deadline_monotonic_s']:
                            with self.condition:
                                self.stop = True
                                self.condition.notify_all()
                                remaining = [dict(sequence=entry[1]['sequence'],
                                    measurement_time_s=entry[1]['measurement_time_s'], rgb_ref=entry[1]['rgb_ref'])
                                    for entry in self.jobs if entry[0] == 'sensor']
                            self._record(dict(event='episode_cutoff_cleanup',
                                schema='raum_joint_episode_cutoff_cleanup_v1', pending_sensors=remaining,
                                pending_messages=self.pending_count, pending_rgb=self.pending_rgb,
                                last_completed_revision=getattr(consumer.client, '_joint_last_revision', None),
                                native_final_counters_available=False, custom_drain=False,
                                owned_cleanup_completed=True, late_state_credit=False,
                                **consumer.cutoff_inventory()))
                    except Exception as exc:
                        # Cancellation already sets stop=True, which makes
                        # _fail ignore later runtime failures. Cleanup must
                        # still reach the inherited close/outer RPC receipt.
                        with self.condition:
                            self._cleanup_error = 'native owned cleanup failed: '+str(exc)
                            self.error = self.error or self._cleanup_error
                            self.condition.notify_all()
                        self._record(dict(event='native_owner_close_failed', error=self._cleanup_error,
                            native_close_receipt=getattr(exc, 'receipt', None)))

    def _take_sensor_items(self, first, consumer):
        """Called under the queue condition: never cross a control/end boundary."""
        items = [first]
        if (first[0] == 'sensor' and self.config['rgb_queue_policy'] != 'fifo'
                and consumer.latest_trigger is not None and not self.controls):
            while self.jobs and self.jobs[0][0] == 'sensor' and len(items) < self.config['max_pending_messages']:
                items.append(self.jobs.popleft())
        return items

    def _hover(self, reason, request):
        self._diagnostics.update(state='hover', reason=reason, request_id=request['request_id'])
        self._record(dict(event='hover_issued', reason=reason, request_id=request['request_id']))
        return AgentAction.hover(.2)

    def _episode_cutoff_hover(self, request):
        self._diagnostics = dict(request_id=request['request_id'],
            termination_kind='episode_deadline_censorship', online_action_credit=False,
            panorama_pending=copy.deepcopy(self.panorama_pending))
        return self._hover('episode cutoff; response is ineligible for activation', request)

    def _decision_action_ttl_s(self):
        return 2.

    def _decision_source_age_limit_s(self):
        return 2.

    def _usable_anchor(self, request):
        anchor = self.delivered_anchors.get(request['anchor_id'])
        if (anchor is None or anchor['measurement_time_s'] != request['reference_time_s']
                or anchor['motion_generation'] != request['motion_generation']):
            raise ValueError('plan must bind an exact delivered sensor anchor')
        age = time.monotonic()-self.context['epoch_monotonic_s']-request['reference_time_s']
        return age <= self._decision_source_age_limit_s() and age >= -1e-9 and request['motion_generation'] == self.latest_motion_generation

    def _planning_deadline(self, request):
        """Strict joint control retains its original episode work deadline."""
        return self.context['deadline_monotonic_s']

    def cancel_streaming(self, reason='runtime close', *, deadline_monotonic_s=None):
        """Signal owners only; never use the native RPC pipe on the receiver."""
        deadline = time.monotonic()+4. if deadline_monotonic_s is None else deadline_monotonic_s
        NativeStreamingAgent.cancel_streaming(self, reason, deadline_monotonic_s=deadline)
        with self.condition:
            if self.planner is not None:
                self.planner._act_deadline_monotonic_s = time.monotonic()
        self._record(dict(event='joint_cancel_received', reason=reason,
            cleanup_deadline_monotonic_s=self._cleanup_deadline_monotonic_s, late_state_credit=False))

    def close_planning(self):
        """Called by the RPC planner owner after its last request unwinds."""
        if self.planner_owner is not None and self.planner_owner != threading.get_ident():
            raise RuntimeError('joint planner cleanup requires its mutation owner')
        if self.planner is not None:
            self.planner.close()
        self.planner = self.maps = self.planner_store = None
        self._record(dict(event='joint_planner_closed', owner_thread=threading.get_ident(), late_state_credit=False))

    def _motion_ineligible_response(self, request, reason):
        with self.condition:
            started = time.monotonic(); deadline = self.context['deadline_monotonic_s']
            expiry = min(deadline,self.context['epoch_monotonic_s']+request['reference_time_s']+2.001)
            while (time.monotonic()<expiry and request['motion_generation']==self.latest_motion_generation
                    and not self.stop and not self.error):
                self.condition.wait(timeout=expiry-time.monotonic())
            if self.error or self.stop and time.monotonic()<deadline:
                raise RuntimeError('motion-gated request cancelled without replacement')
            self._diagnostics=dict(state='certificate_unavailable',request_id=request['request_id'],
                reason=reason,pending_defer_wall_s=time.monotonic()-started)
            self._record(dict(event='certificate_unavailable_response',request_id=request['request_id'],
                reason=reason,pending_defer_wall_s=time.monotonic()-started,
                reference_time_s=request['reference_time_s'],request_motion_generation=request['motion_generation']))
            return AgentAction.hover(.2)

    def _continuous_scan_reply(self, state_ref, request):
        """One goal with state-free, bounded operational-anchor renewals.

        The runtime alone authenticates scan lineage and commits finite leases.
        This serial planner never waits for its own queued terminal feedback.
        """
        from raum.ports.realtime_scan import ScanControlReply
        now = time.monotonic()
        self._diagnostics = dict(state='continuous_scan_control', request_id=request['request_id'],
            native_qualification=False, mapping_requested=False)
        scan = self.continuous_scan
        if self.stop or now >= self.context['deadline_monotonic_s']:
            return ScanControlReply.no_command()
        if state_ref is not None:
            # An early native publication grants no bootstrap-control authority.
            return ScanControlReply.no_command()
        anchor = self.delivered_anchors.get(request['anchor_id'])
        if (anchor is None or anchor['measurement_time_s'] != request['reference_time_s']
                or anchor['motion_generation'] != request['motion_generation']):
            raise ValueError('scan control must bind an exact delivered sensor anchor')
        age = now-self.context['epoch_monotonic_s']-request['reference_time_s']
        if not 0. <= age <= 2.:
            return ScanControlReply.no_command()
        if scan is None and request['motion_generation'] != self.latest_motion_generation:
            return ScanControlReply.no_command()
        if self.motion_gate is not None:
            self.motion_gate.register_request(request)
        if scan is None:
            scan_id = self.config['episode_id'] + ':panorama'
            self.continuous_scan = dict(scan_id=scan_id, request_id=request['request_id'],
                source_ref=dict(anchor_id=request['anchor_id'],reference_time_s=request['reference_time_s'],state_ref=None),
                command_id=None, accepted=False, started=False, terminal=None,
                renewal_sequence=0, last_sensor_sequence=self.delivered_anchors[request['anchor_id']]['sequence'])
            reply = ScanControlReply.start(scan_id)
            self.bootstrap_issued += 1
            self._record(dict(event='continuous_scan_start_issued', request=copy.deepcopy(request),scan_control=reply.to_dict()))
            return reply
        if scan['terminal'] is not None or not scan['accepted'] or not scan['started']:
            return ScanControlReply.no_command()
        sensor_sequence = self.delivered_anchors[request['anchor_id']]['sequence']
        if sensor_sequence <= scan['last_sensor_sequence']:
            return ScanControlReply.no_command()
        scan['renewal_sequence'] += 1
        scan['last_sensor_sequence'] = sensor_sequence
        reply = ScanControlReply.renew(scan['scan_id'],scan['renewal_sequence'])
        self._record(dict(event='continuous_scan_renew_issued',request=copy.deepcopy(request),scan_control=reply.to_dict()))
        return reply

    def _continuous_scan_feedback(self, feedback):
        scan = self.continuous_scan
        if scan is None or feedback['request_id'] != scan['request_id']:
            return
        if scan['terminal'] is not None:
            raise ValueError('feedback follows terminal continuous scan')
        if feedback['source_ref'] != scan['source_ref']:
            raise ValueError('continuous scan feedback source identity changed')
        command, event = feedback['command_id'], feedback['event']
        if scan['command_id'] is not None and command != scan['command_id']:
            raise ValueError('continuous scan command identity changed')
        if event == 'command_accepted':
            if scan['accepted'] or command is None:
                raise ValueError('invalid continuous scan acceptance')
            scan.update(command_id=command,accepted=True)
        elif event == 'command_started':
            if not scan['accepted'] or scan['started']:
                raise ValueError('invalid continuous scan start')
            scan['started'] = True
        elif event in ('command_completed','command_expired','command_rejected'):
            if event == 'command_completed' and not scan['started']:
                raise ValueError('continuous completion lacks matching actual start')
            scan['terminal'] = event
            self._record(dict(event='continuous_scan_terminal',scan=copy.deepcopy(scan),feedback=copy.deepcopy(feedback),
                actual_rotation_verified=False))
            if event != 'command_completed':
                self._fail('continuous panorama startup '+event+'; no retry or translation fallback')
                raise RuntimeError(self.error)
            self.full_scan_terminal_time_s = feedback['episode_time_s']
            self.full_scan_publication_floor = max(self.publications,default=0)
            self._record(dict(event='bootstrap_continuous_scan_completed',terminal_feedback=copy.deepcopy(feedback),
                publication_floor=self.full_scan_publication_floor,native_ready_released=False))

    def _takeoff_reply(self, state_ref, request):
        """One goal with state-free, bounded operational-anchor renewals.

        The runtime alone authenticates scan lineage and commits finite leases.
        This serial planner never waits for its own queued terminal feedback.
        """
        from raum.ports.realtime_takeoff import TakeoffControlReply
        now = time.monotonic()
        self._diagnostics = dict(state='takeoff_goal_control', request_id=request['request_id'],
            native_qualification=False, mapping_requested=False,
            startup_profile=get_profile(getattr(self, '_takeoff_profile', None) or self.config['bootstrap_policy']).to_dict())
        scan = self.takeoff_goal
        if self.stop or now >= self.context['deadline_monotonic_s']:
            return TakeoffControlReply.no_command()
        if state_ref is not None:
            # An early native publication grants no bootstrap-control authority.
            return TakeoffControlReply.no_command()
        anchor = self.delivered_anchors.get(request['anchor_id'])
        if (anchor is None or anchor['measurement_time_s'] != request['reference_time_s']
                or anchor['motion_generation'] != request['motion_generation']):
            raise ValueError('scan control must bind an exact delivered sensor anchor')
        age = now-self.context['epoch_monotonic_s']-request['reference_time_s']
        if not 0. <= age <= 2.:
            return TakeoffControlReply.no_command()
        if scan is None and request['motion_generation'] != self.latest_motion_generation:
            return TakeoffControlReply.no_command()
        if self.motion_gate is not None:
            self.motion_gate.register_request(request)
        pending_return = getattr(self, '_takeoff_return', None)
        if scan is None and pending_return is not None:
            # goal_actions takeoff_fallback after a stopped stroke: first back to the takeoff origin height, so the
            # fallback profile (relative to its start) starts where the first stroke did.
            self._takeoff_return = None
            self.takeoff_goal = dict(kind='return', trajectory_id=pending_return['trajectory_id'],
                request_id=request['request_id'],
                source_ref=dict(anchor_id=request['anchor_id'],reference_time_s=request['reference_time_s'],state_ref=None),
                command_id=None, accepted=False, started=False, terminal=None,
                renewal_sequence=0, last_sensor_sequence=self.delivered_anchors[request['anchor_id']]['sequence'])
            reply = TakeoffControlReply.return_to_origin(pending_return['trajectory_id'])
            self._record(dict(event='takeoff_return_issued', request=copy.deepcopy(request), takeoff_control=reply.to_dict()))
            return reply
        if scan is not None and scan.get('kind') == 'return':
            return TakeoffControlReply.no_command()   # an ordinary command: no lease to renew
        if scan is None:
            # A fallback profile (goal_actions takeoff_fallback) retries under a new trajectory id.
            profile = getattr(self, '_takeoff_profile', None) or self.config['bootstrap_policy']
            trajectory_id = self.config['episode_id'] + ':takeoff' + ('' if profile == self.config['bootstrap_policy'] else ':' + profile)
            self.takeoff_goal = dict(trajectory_id=trajectory_id, request_id=request['request_id'],
                source_ref=dict(anchor_id=request['anchor_id'],reference_time_s=request['reference_time_s'],state_ref=None),
                command_id=None, accepted=False, started=False, terminal=None,
                renewal_sequence=0, last_sensor_sequence=self.delivered_anchors[request['anchor_id']]['sequence'])
            reply = TakeoffControlReply.start(trajectory_id,profile=profile)
            self.bootstrap_issued += 1
            self._record(dict(event='takeoff_goal_start_issued', request=copy.deepcopy(request),takeoff_control=reply.to_dict()))
            return reply
        if scan['terminal'] == 'command_completed' and self._init_guard() is not None:
            reply = self._init_retry_reply(scan, request, now)
            if reply is not None:
                return reply
        if scan['terminal'] is not None or not scan['accepted'] or not scan['started']:
            return TakeoffControlReply.no_command()
        sensor_sequence = self.delivered_anchors[request['anchor_id']]['sequence']
        if sensor_sequence <= scan['last_sensor_sequence']:
            return TakeoffControlReply.no_command()
        scan['renewal_sequence'] += 1
        scan['last_sensor_sequence'] = sensor_sequence
        reply = TakeoffControlReply.renew(scan['trajectory_id'],scan['renewal_sequence'])
        self._record(dict(event='takeoff_goal_renew_issued',request=copy.deepcopy(request),takeoff_control=reply.to_dict()))
        return reply

    def _takeoff_settled(self):
        """True once the takeoff no longer gates planning: its command completed, or (bootstrap_release
        metric_accepted_v1) readiness was released at the native initializer's acceptance."""
        goal = self.takeoff_goal
        return goal is not None and goal.get('kind') != 'return' and (goal['terminal'] == 'command_completed'
                                     or getattr(self, '_bootstrap_release', None) is not None)

    def _release_at_acceptance(self, state, anchor, now):
        """Release at acceptance: under bootstrap_release metric_accepted_v1 the
        readiness gate opens at the first ready publication whose native `initialization.status` is accepted
        while the started takeoff (or retry stroke) command has not yet ended; the acceptance anchor becomes
        the freshness floor, so this very publication qualifies. A takeoff that already completed keeps the
        ordinary completion floor. Called under self.condition from the publication path, after the
        initialization sink observed the same publication's field."""
        field, goal = self._initialization, self.takeoff_goal
        if field is None or field['status'] != 'accepted' or goal is None or not goal['started'] or goal['terminal'] is not None:
            return
        if goal.get('kind') == 'return':
            return   # a takeoff_return leg is no takeoff to cut: the release waits for the fallback stroke
        episode_time_s = now - self.context['epoch_monotonic_s']
        self._bootstrap_release = dict(policy='metric_accepted_v1', episode_time_s=episode_time_s,
            anchor_measurement_time_s=anchor['measurement_time_s'], native_revision=state['revision'],
            initialization_revision=self._initialization_revision, native_attempts=field['attempts'],
            trajectory_id=goal['trajectory_id'], init_retry=goal.get('init_retry'))
        self.full_scan_terminal_time_s = anchor['measurement_time_s']
        self.full_scan_publication_floor = state['revision'] - 1
        self._record(dict(event='bootstrap_released_at_acceptance', **copy.deepcopy(self._bootstrap_release),
            publication_floor=self.full_scan_publication_floor, terminal_time_floor_s=self.full_scan_terminal_time_s,
            takeoff_cut_pending=True))

    def _takeoff_feedback(self, feedback):
        scan = self.takeoff_goal
        if scan is None or feedback['request_id'] != scan['request_id']:
            return
        if scan['terminal'] is not None:
            raise ValueError('feedback follows terminal takeoff')
        if feedback['source_ref'] != scan['source_ref']:
            raise ValueError('takeoff feedback source identity changed')
        command, event = feedback['command_id'], feedback['event']
        if scan['command_id'] is not None and command != scan['command_id']:
            raise ValueError('takeoff command identity changed')
        if event == 'command_accepted':
            if scan['accepted'] or command != 'takeoff-command-'+scan['trajectory_id']:
                raise ValueError('invalid takeoff acceptance')
            scan.update(command_id=command,accepted=True)
        elif event == 'command_started':
            if not scan['accepted'] or scan['started']:
                raise ValueError('invalid takeoff start')
            scan['started'] = True
        elif event in ('command_completed','command_expired','command_rejected'):
            if event == 'command_completed' and not scan['started']:
                raise ValueError('continuous completion lacks matching actual start')
            scan['terminal'] = event
            self._record(dict(event='takeoff_goal_terminal',goal=copy.deepcopy(scan),feedback=copy.deepcopy(feedback),
                actual_rotation_verified=False))
            if getattr(self, '_bootstrap_release', None) is not None:
                # D1: readiness opened at acceptance; the takeoff's remainder ends by supersession (the first
                # route) or by its lease (no renewals after release). None of these terminals fails the run,
                # and the acceptance floor stays in force.
                self._record(dict(event='bootstrap_takeoff_cut', terminal=event, reason=feedback.get('reason'),
                    episode_time_s=feedback['episode_time_s'], trajectory_id=scan['trajectory_id'],
                    init_retry=scan.get('init_retry'), release=copy.deepcopy(self._bootstrap_release)))
                return
            if scan.get('init_retry'):
                return self._init_retry_terminal(scan, feedback)
            if event != 'command_completed':
                self._fail('takeoff startup '+event+'; no retry or translation fallback')
                raise RuntimeError(self.error)
            self.full_scan_terminal_time_s = feedback['episode_time_s']
            self.full_scan_publication_floor = max(self.publications,default=0)
            self._record(dict(event='bootstrap_takeoff_completed',terminal_feedback=copy.deepcopy(feedback),
                publication_floor=self.full_scan_publication_floor,native_ready_released=False))

    # --- Initialization robustness ---

    def _init_guard(self):
        """The current goal-action method's watchdog/retry limits; None for the older variants."""
        return getattr(self, '_init_watchdog', None)

    def _observe_initialization(self, field, revision, metric_initialized):
        """Consumer hook on the native owner thread: the validated `initialization` field of each
        publication (None when the native predates the contract). Journals changes; a `failed`
        initializer never publishes a metric state, so the run ends instead of waiting 90 s."""
        summary = lambda value: None if value is None else dict(status=value['status'], attempts=value['attempts'],
            next_attempt_after_s=value['next_attempt_after_s'])
        with self.condition:
            previous = self._initialization
            self._initialization, self._initialization_revision = field, revision
        if summary(previous) != summary(field):
            self._record(dict(event='initialization_status_observed', native_revision=revision,
                native_metric_initialized=metric_initialized, initialization=summary(field),
                previous=summary(previous), last_attempt=None if field is None else field['last_attempt']))
        if field is not None and field['status'] == 'failed' and self._init_guard() is not None:
            self._declare_estimate_unusable('native_initialization_failed', time.monotonic())

    def _implausible_streak(self):
        return self._implausible['publication'] + self._implausible['planner_prior_refusal']

    def _plausibility_gate(self, publication, pin, now):
        """P5: after metric initialization every published estimate must stay within
        state_max_excursion_m of the first accepted state (per estimator gauge) and below
        state_max_speed_m_s, judged on the published estimate alone. A violating state is not
        ready for planning; a plausible one clears the publication part of the streak. Called
        under self.condition on the native owner thread."""
        guard = self._init_guard()
        revision = publication['state_ref']['revision']
        kinematics = _pin_kinematics(pin)
        if kinematics is None:
            self._record(dict(event='state_plausibility_unchecked', revision=revision,
                reason='no_pose_pin' if pin is None else 'no_estimated_pose'))
            return publication
        position, velocity, gauge = kinematics
        reference = self._takeoff_start
        if reference is None or reference['gauge'] != gauge:
            reference = self._takeoff_start = dict(position=position.tolist(), gauge=gauge, revision=revision,
                episode_time_s=now - self.context['epoch_monotonic_s'])
            self._record(dict(event='plausibility_reference_recorded', **reference,
                basis='first accepted metric state of this estimator gauge'))
        excursion = float(np.linalg.norm(position - np.asarray(reference['position'])))
        speed = None if velocity is None else float(np.linalg.norm(velocity))
        violation = (not np.isfinite(excursion) or excursion > guard['max_excursion_m']
                     or speed is not None and (not np.isfinite(speed) or speed > guard['max_speed_m_s']))
        if not violation:
            self._implausible['publication'] = 0
            return publication
        self._implausible['publication'] += 1
        streak = self._implausible_streak()
        self._record(dict(event='state_plausibility_violation', source='publication', revision=revision,
            excursion_m=excursion, speed=speed, streak=streak,
            publication_streak=self._implausible['publication'], refusal_streak=self._implausible['planner_prior_refusal'],
            max_excursion_m=guard['max_excursion_m'], max_speed_m_s=guard['max_speed_m_s'],
            reference_revision=reference['revision'], gauge=list(gauge), ready_for_planning=False))
        publication = copy.deepcopy(publication)
        publication['ready_for_planning'] = False
        if streak >= guard['streak'] and self._estimate_unusable is None:
            self._declare_estimate_unusable('state_plausibility_streak', now)
        return publication

    def _observe_catalog_qualification(self, catalog, request):
        """The planner's estimated_pose_outside_declared_operational_prior refusal feeds the same
        streak; an admitted catalog clears the refusal part. Returns the unusable
        record once one is declared (the caller then raises the terminal failure)."""
        guard = self._init_guard()
        if guard is None or not guard['streak'] or not isinstance(catalog, Mapping):
            return None
        qualification = catalog.get('qualification') or {}
        with self.condition:
            if qualification.get('admitted') is True:
                self._implausible['planner_prior_refusal'] = 0
                return self._estimate_unusable
            if qualification.get('reason') != 'estimated_pose_outside_declared_operational_prior':
                return self._estimate_unusable
            self._implausible['planner_prior_refusal'] += 1
            streak = self._implausible_streak()
            now = time.monotonic()
            self._record(dict(event='state_plausibility_violation', source='planner_prior_refusal',
                request_id=request['request_id'], revision=(request.get('state_ref') or {}).get('revision'),
                excursion_m=None, speed=None, streak=streak, publication_streak=self._implausible['publication'],
                refusal_streak=self._implausible['planner_prior_refusal'], max_excursion_m=guard['max_excursion_m'],
                max_speed_m_s=guard['max_speed_m_s'], reason=qualification.get('reason')))
            if streak >= guard['streak'] and self._estimate_unusable is None:
                return self._declare_estimate_unusable('planner_prior_refusal_streak', now)
            return self._estimate_unusable

    def _declare_estimate_unusable(self, trigger, now):
        """Stop idle turns and hover; request re-initialization through a retry stroke when the
        native initializer can still accept one before readiness, else end the run with reason
        estimate_unusable (the terminal_failure journal row and the runtime failure receipt carry it)."""
        guard = self._init_guard()
        with self.condition:
            if self._estimate_unusable is not None:
                return self._estimate_unusable
            field = self._initialization
            retry_refusal = self._init_retry_available(now)
            reinit = retry_refusal is None and not self.ever_ready
            record = dict(trigger=trigger, disposition='reinitialization_requested' if reinit else 'terminal_failure',
                episode_time_s=now - self.context['epoch_monotonic_s'], streak=self._implausible_streak(),
                publication_streak=self._implausible['publication'], refusal_streak=self._implausible['planner_prior_refusal'],
                native_initialization=None if field is None else dict(status=field['status'], attempts=field['attempts'],
                    next_attempt_after_s=field['next_attempt_after_s']),
                retry_strokes_issued=self._init_retry['issued'], retry_refusal=retry_refusal, ever_ready=self.ever_ready)
            self._estimate_unusable = record
        self._record(dict(event='estimate_unusable', **record, limits=dict(guard)))
        if not reinit:
            self._fail('estimate_unusable: ' + self._unusable_detail(record))
        return record

    @staticmethod
    def _unusable_detail(record):
        native = record['native_initialization']
        status = ('no native initialization status' if native is None
                  else 'native initialization %s after %d attempts' % (native['status'], native['attempts']))
        trigger = {
            'state_plausibility_streak': '%d consecutive implausible published states' % record['streak'],
            'planner_prior_refusal_streak': '%d consecutive implausibility signals (%d published states, %d planner prior refusals)'
                % (record['streak'], record['publication_streak'], record['refusal_streak']),
            'native_initialization_failed': 'native initialization failed',
            'bootstrap_budget_exhausted': '90s bootstrap wall budget exhausted without an accepted initialization',
        }.get(record['trigger'], record['trigger'])
        return '%s; %s; %d retry strokes issued' % (trigger, status, record['retry_strokes_issued'])

    def _init_retry_available(self, now):
        """None when a retry stroke may be issued now, else the reason it may not."""
        guard = self._init_guard()
        if guard is None or guard['retry_strokes'] <= 0:
            return 'disabled'
        retry = self._init_retry
        if retry['platform_refused'] is not None:
            return 'platform_refused'
        if retry['issued'] >= guard['retry_strokes']:
            return 'exhausted'
        field = self._initialization
        if field is None:
            return 'no_native_initialization_status'
        if field['status'] in ('accepted', 'failed'):
            return 'native_' + field['status']
        if field['attempts'] < retry['issued'] + 1:
            # pending before any attempt, or before the native re-attempted after the last stroke
            return 'awaiting_native_attempt'
        if now + get_profile(INIT_RETRY_STROKE_PROFILE_ID).duration_s + 2. > self.context['epoch_monotonic_s'] + BOOTSTRAP_WALL_BUDGET_S:
            return 'budget'
        return None

    def _init_retry_reply(self, scan, request, now):
        """P2: one extra takeoff stroke after the completed takeoff while the native initializer
        reports rejected (or pending after an attempt) and the stroke still fits the readiness
        budget; at most init_retry_strokes per run. Called from _takeoff_reply under self.condition."""
        from raum.ports.realtime_takeoff import TakeoffControlReply
        guard = self._init_guard()
        refusal = self._init_retry_available(now)
        field = self._initialization
        wanted = field is not None and field['status'] in ('rejected', 'pending') and field['attempts'] >= 1
        if refusal is not None:
            if wanted and refusal not in self._init_retry['skipped']:
                self._init_retry['skipped'].add(refusal)
                self._record(dict(event='takeoff_retry_skipped', reason=refusal, native_status=field['status'],
                    native_attempts=field['attempts'], strokes_issued=self._init_retry['issued'],
                    max_strokes=guard['retry_strokes'], episode_time_s=now - self.context['epoch_monotonic_s'],
                    platform_refusal=self._init_retry['platform_refused']))
            return None
        if request['motion_generation'] != self.latest_motion_generation:
            return None
        self._init_retry['issued'] += 1
        attempt = self._init_retry['issued']
        profile = INIT_RETRY_STROKE_PROFILE_ID
        trajectory_id = '%s:takeoff:init_retry%d:%s' % (self.config['episode_id'], attempt, profile)
        self.takeoff_goal = dict(trajectory_id=trajectory_id, request_id=request['request_id'],
            source_ref=dict(anchor_id=request['anchor_id'], reference_time_s=request['reference_time_s'], state_ref=None),
            command_id=None, accepted=False, started=False, terminal=None, renewal_sequence=0,
            last_sensor_sequence=self.delivered_anchors[request['anchor_id']]['sequence'],
            init_retry=attempt, completed_goal=scan)
        reply = TakeoffControlReply.start(trajectory_id, profile=profile)
        self.bootstrap_issued += 1
        after_unusable = self._estimate_unusable is not None
        self._implausible = dict(publication=0, planner_prior_refusal=0)
        self._estimate_unusable = None
        self._diagnostics.update(init_retry=attempt, startup_profile=get_profile(profile).to_dict())
        self._record(dict(event='takeoff_retry_issued', attempt=attempt, max_strokes=guard['retry_strokes'],
            native_status=field['status'], native_attempts=field['attempts'],
            next_attempt_after_s=field['next_attempt_after_s'], native_revision=self._initialization_revision,
            episode_time_s=now - self.context['epoch_monotonic_s'],
            readiness_budget_remaining_s=self.context['epoch_monotonic_s'] + BOOTSTRAP_WALL_BUDGET_S - now,
            profile=profile, stroke_duration_s=get_profile(profile).duration_s, trajectory_id=trajectory_id,
            completed_trajectory_id=scan['trajectory_id'], after_estimate_unusable=after_unusable,
            request=copy.deepcopy(request), takeoff_control=reply.to_dict()))
        return reply

    def _init_retry_terminal(self, scan, feedback):
        event = feedback['event']
        if event == 'command_completed':
            self.full_scan_terminal_time_s = feedback['episode_time_s']
            self.full_scan_publication_floor = max(self.publications, default=0)
            self._record(dict(event='takeoff_retry_terminal', attempt=scan['init_retry'], outcome=event,
                reason=feedback.get('reason'), trajectory_id=scan['trajectory_id'],
                episode_time_s=feedback['episode_time_s'], further_strokes=True))
            self._record(dict(event='bootstrap_takeoff_completed', terminal_feedback=copy.deepcopy(feedback),
                publication_floor=self.full_scan_publication_floor, native_ready_released=False,
                init_retry=scan['init_retry']))
            return
        # Refused or expired: the platform admits a further start only within the declared
        # `takeoff_retry_v1` allowance and after the previous takeoff is terminal
        # (takeoff_retry_allowance_exhausted / takeoff_start_already_attempted), and may refuse the
        # stroke on collision preflight. Any of these ends the retries, not the run: the completed
        # takeoff goal is restored so readiness gating continues exactly as before.
        reason = feedback.get('reason') or event
        self._init_retry['platform_refused'] = reason
        self.takeoff_goal = scan['completed_goal']
        self._record(dict(event='takeoff_retry_terminal', attempt=scan['init_retry'], outcome=event,
            reason=feedback.get('reason'), trajectory_id=scan['trajectory_id'],
            episode_time_s=feedback['episode_time_s'], restored_trajectory_id=self.takeoff_goal['trajectory_id'],
            further_strokes=False, retries_terminal_reason=reason, run_failed=False))

    # --- displacement_check_v1: commanded vs estimated displacement per executed route command ---

    def _displacement_issued(self, request, action, pin, snapshot=None):
        """Remember the commanded displacement of a translating camera-frame trajectory: the action's last
        waypoint through the pinned composite pose (the frame the waypoints were expressed in)."""
        if getattr(self, '_displacement_check', None) is None or getattr(self, '_displacement', None) is None:
            return
        info = action.to_dict() if hasattr(action, 'to_dict') else action
        waypoints = info.get('waypoints') or []
        if info.get('kind') != 'trajectory' or info.get('frame') != 'camera' or not waypoints:
            return
        last = np.asarray(waypoints[-1][:3], dtype=float)
        if not np.isfinite(last).all() or np.linalg.norm(last) < 1e-6:
            return   # rotation-only commands carry no translation to check
        kinematics = _pin_kinematics(pin)
        if kinematics is not None:
            T, gauge = np.asarray(pin.pose_context['T_world_camera'], dtype=float), list(kinematics[2])
        else:
            metadata = getattr(snapshot, 'metadata', None) or {}
            if metadata.get('current_pose_c2w_cv') is None:
                self._record(dict(event='displacement_consistency_skipped', request_id=request['request_id'], reason='no_anchor_pose'))
                return
            T = np.asarray(metadata['current_pose_c2w_cv'], dtype=float)
            gauge = [metadata.get('estimator_instance_id'), metadata.get('estimator_gauge_generation')]
        with self.condition:
            self._displacement['pending'][request['request_id']] = dict(
                anchor_position=T[:3, 3].tolist(), d_cmd=(T[:3, :3] @ last).tolist(), gauge=gauge,
                reference_time_s=float(request['reference_time_s']), issued_monotonic_s=time.monotonic(), done_time_s=None)

    def _displacement_feedback(self, feedback):
        if getattr(self, '_displacement_check', None) is None or getattr(self, '_displacement', None) is None:
            return
        entry = self._displacement['pending'].get(feedback.get('request_id'))
        if entry is None:
            return
        event = feedback['event']
        if event == 'command_completed':
            entry['done_time_s'] = float(feedback['episode_time_s'])
        elif event in ('command_rejected', 'command_cancelled', 'command_expired', 'command_failed', 'command_aborted'):
            self._displacement['pending'].pop(feedback['request_id'], None)
            self._record(dict(event='displacement_consistency_skipped', request_id=feedback['request_id'], reason=event))

    def _displacement_limit(self, d_cmd_norm):
        check = self._displacement_check
        history = [m for m in self._displacement['history']]
        base = check['threshold_m']
        if len(history) >= 10:
            median = float(np.median(history))
            mad = float(np.median(np.abs(np.asarray(history) - median)))
            base = max(base, median + check['adaptive_k'] * mad)
        return base + check['threshold_frac'] * d_cmd_norm, base

    def _displacement_published(self, publication, pin, now):
        """On a metric publication at or after a command's completion: mismatch of the estimated and commanded
        displacement; a flag holds routes for hold_s and counts toward unusable_streak. Under self.condition."""
        check = self._displacement_check
        kinematics = _pin_kinematics(pin)
        measurement = publication['planning_anchor']['measurement_time_s']
        for rid, entry in list(self._displacement['pending'].items()):
            if entry['done_time_s'] is None:
                if now - entry['issued_monotonic_s'] > 60.:
                    self._displacement['pending'].pop(rid)
                    self._record(dict(event='displacement_consistency_skipped', request_id=rid, reason='no_completion'))
                continue
            if measurement < entry['done_time_s'] - 1e-6:
                continue
            self._displacement['pending'].pop(rid)
            if measurement > entry['done_time_s'] + 2.:
                self._record(dict(event='displacement_consistency_skipped', request_id=rid, reason='no_state_within_2s',
                                  done_time_s=entry['done_time_s'], measurement_time_s=measurement))
                continue
            if kinematics is None or list(kinematics[2]) != entry['gauge']:
                self._record(dict(event='displacement_consistency_skipped', request_id=rid,
                                  reason='no_pose' if kinematics is None else 'gauge_changed'))
                continue
            d_est = kinematics[0] - np.asarray(entry['anchor_position'])
            d_cmd = np.asarray(entry['d_cmd'])
            mismatch = float(np.linalg.norm(d_est - d_cmd))
            limit, base = self._displacement_limit(float(np.linalg.norm(d_cmd)))
            flagged = mismatch > limit
            self._displacement['checks'] += 1
            if flagged:
                self._displacement['flags'] += 1
                self._displacement['streak'] += 1
                self._displacement['hold_until_monotonic_s'] = now + check['hold_s']
            else:
                self._displacement['streak'] = 0
                self._displacement['history'].append(mismatch)
            self._record(dict(event='displacement_consistency', request_id=rid, revision=publication['state_ref']['revision'],
                reference_time_s=entry['reference_time_s'], done_time_s=entry['done_time_s'], measurement_time_s=measurement,
                d_cmd_m=float(np.linalg.norm(d_cmd)), d_est_m=float(np.linalg.norm(d_est)), mismatch_m=mismatch,
                limit_m=limit, base_m=base, flagged=flagged, streak=self._displacement['streak'],
                checks=self._displacement['checks'], flags=self._displacement['flags'],
                hold_s=check['hold_s'] if flagged else 0.))
            if flagged and check['unusable_streak'] and self._displacement['streak'] >= check['unusable_streak']:
                self._declare_estimate_unusable('displacement_inconsistency_streak', now)

    def _observe_plan_publication(self, publication, request):
        """Small admission witness hook, called under the queue condition."""
        return None

    def _resolve_planning_snapshot(self, state, publication, snapshot_pin):
        wrapper = None
        if self.motion_gate is not None:
            wrapper = self.motion_gate.unwrap(state.payload_ref, publication['payload_sha256'])
            native_state = StateRef.from_dict(wrapper['native_state_ref'])
            snapshot = self.planner_store.load(native_state.payload_ref, expected_sha256=wrapper['native_manifest_sha256'])
            if snapshot.geometry_signature != wrapper['native_geometry_signature']:
                raise ValueError('wrapper/native geometry signature mismatch')
        else:
            snapshot = snapshot_pin if snapshot_pin is not None else self.planner_store.load(state.payload_ref, expected_sha256=publication['payload_sha256'])
        return snapshot, wrapper

    def _update_planning_map(self, snapshot, deadline_monotonic_s):
        return self.maps.update(snapshot, deadline_monotonic_s=deadline_monotonic_s)

    def plan(self, observation, *, state_ref, request):
        owner = threading.get_ident()
        if self.planner_owner is None:
            self.planner_owner = owner
        if owner != self.planner_owner:
            raise RuntimeError('map/planner mutation must stay on the RPC planner owner')
        with self.condition:
            if self.context is None or self.error:
                raise RuntimeError('joint planner is outside a live episode: '+str(self.error))
            deadline = self.context['deadline_monotonic_s']
            if request['deadline_monotonic_s'] != deadline or request['state_ref'] != state_ref:
                raise ValueError('plan request changed episode deadline or pinned state')
            if self.config['bootstrap_policy'] in TAKEOFF_PROFILE_IDS and not self.ever_ready:
                return self._takeoff_reply(state_ref, request)
            if self.config['bootstrap_policy'] == 'panorama_continuous_scan_v1' and not self.ever_ready:
                return self._continuous_scan_reply(state_ref, request)
            unusable = getattr(self, '_estimate_unusable', None)
            if unusable is not None:
                # P5: no routes or idle turns from an estimate declared unusable; hover until the
                # run ends (terminal failure) or a retry stroke re-initializes the estimator.
                return self._hover('estimate unusable: ' + unusable['trigger'], request)
            hold = (self._displacement['hold_until_monotonic_s'] if getattr(self, '_displacement_check', None) is not None
                    and getattr(self, '_displacement', None) else None)
            if hold is not None and time.monotonic() < hold:
                self._record(dict(event='displacement_hold', request_id=request['request_id'], remaining_s=hold - time.monotonic()))
                return self._hover('displacement inconsistency hold', request)
            if self.motion_gate is not None:
                self.motion_gate.register_request(request)
                if self.motion_gate.planning_entered and self.motion_gate.unresolved() and not self.stop:
                    expiry = min(deadline,self.context['epoch_monotonic_s']+request['reference_time_s']+2.001)
                    started = time.monotonic()
                    while time.monotonic()<expiry and not self.stop and not self.error:
                        self.condition.wait(timeout=expiry-time.monotonic())
                    if self.error or self.stop and time.monotonic()<deadline:
                        raise RuntimeError('unresolved movement plan cancelled without replacement')
                    self._diagnostics=dict(state='unresolved_movement_source_expired',request_id=request['request_id'],
                        pending_defer_wall_s=time.monotonic()-started,unresolved_motion_requests=self.motion_gate.unresolved())
                    return AgentAction.hover(.2)
            if self.stop:
                if time.monotonic() >= deadline:
                    return self._episode_cutoff_hover(request)
                raise RuntimeError('joint planner stopped before episode deadline')
            if self.config['bootstrap_policy'] in ('panorama_in_place_v1','panorama_full_scan_v1') and self.panorama_pending is not None:
                # Feedback is queued on THIS planner owner. Waiting for feedback
                # would deadlock. Delay only until this request is inadmissible.
                expiry = min(deadline, self.context['epoch_monotonic_s'] + request['reference_time_s'] + 2.001)
                defer_started = time.monotonic()
                while time.monotonic() < expiry and not self.stop and not self.error:
                    self.condition.wait(timeout=expiry - time.monotonic())
                if self.error:
                    raise RuntimeError('panorama pending plan cancelled without issuing a superseding action')
                if time.monotonic() >= deadline:
                    return self._episode_cutoff_hover(request)
                if self.stop:
                    raise RuntimeError('panorama pending plan stopped before episode deadline')
                self._diagnostics = dict(state='pending_source_age_expired', request_id=request['request_id'],
                    panorama_pending=copy.deepcopy(self.panorama_pending), rejection_basis='source_age_or_episode_deadline',
                    pending_defer_wall_s=time.monotonic()-defer_started)
                self._record(dict(event='panorama_pending_source_age_expired', request_id=request['request_id'],
                    reference_time_s=request['reference_time_s'], expiry_monotonic_s=expiry,
                    pending_defer_wall_s=time.monotonic()-defer_started,
                    panorama_pending=copy.deepcopy(self.panorama_pending)))
                return AgentAction.hover(.2)
            self._diagnostics = dict(request_id=request['request_id'], pinned_revision=None,
                method='raum' if self.config.get('gaussian_surface', False) else 'raum_joint_m1_frontend_only',
                Gaussian_output_available=False)
            if time.monotonic() >= deadline:
                return self._hover('episode deadline exhausted', request)
            if not self._usable_anchor(request):
                return self._hover('stale or changed stationary anchor', request)
            if state_ref is None:
                if self.ever_ready:
                    return self._hover('state-free bootstrap disabled after metric readiness', request)
                if (time.monotonic()-self.context['epoch_monotonic_s'] >= 90. or self.bootstrap_issued >= 60):
                    self._fail('bounded bootstrap exhausted without metric initialization and actual inertial BA')
                    raise RuntimeError(self.error)
                if request['anchor_id'] in self.bootstrap_anchors:
                    return self._hover('bootstrap requires a fresh delivered anchor', request)
                offsets = [[-.35, 0., 0.], [.35, 0., 0.], [0., 0., .35], [0., 0., -.35]]
                if self.config['bootstrap_policy'] in ('panorama_in_place_v1','panorama_full_scan_v1'):
                    if self.panorama_counts['completed'] >= 16:
                        return self._hover('panorama completed; awaiting native readiness', request)
                    action = AgentAction.move_rel([0., 0., 0.], dyaw=float(np.pi / 8), dpitch=0.)
                    self.panorama_pending = dict(request_id=request['request_id'], command_id=None,
                        issued_source_time_s=request['reference_time_s'], accepted=False,
                        commanded_yaw_rad=float(np.pi / 8))
                    if self.config['bootstrap_policy'] == 'panorama_full_scan_v1':
                        self.panorama_pending['source_ref'] = dict(anchor_id=request['anchor_id'],
                            reference_time_s=request['reference_time_s'],state_ref=copy.deepcopy(request['state_ref']))
                    self.panorama_counts['issued'] += 1
                else:
                    action = AgentAction.move_rel(offsets[self.bootstrap_issued % 4])
                self.bootstrap_issued += 1
                self.bootstrap_anchors.add(request['anchor_id'])
                self._diagnostics.update(state='bootstrap', bootstrap_issued=self.bootstrap_issued,
                    commanded_motion_is_measured_excitation=False, speed_m_s=.5)
                self._record(dict(event='bootstrap_issued', request_id=request['request_id'],
                    issued_index=self.bootstrap_issued, anchor_id=request['anchor_id'], action=action.to_dict(),
                    bootstrap_policy=self.config['bootstrap_policy'], panorama_counts=copy.deepcopy(self.panorama_counts)))
                if self.motion_gate is not None:
                    self.motion_gate.issue(request,action)
                return action
            state = StateRef.from_dict(state_ref)
            publication = copy.deepcopy(self.publications.get(state.revision))
            if publication is None or publication['state_ref'] != state_ref or not publication['ready_for_planning']:
                raise ValueError('plan must pin an exact ready published state')
            anchor = publication['planning_anchor']
            if (request['anchor_id'] != anchor['controller_anchor_id']
                    or request['reference_time_s'] != anchor['measurement_time_s']
                    or request['motion_generation'] != anchor['motion_generation']):
                raise ValueError('plan source differs from pinned estimated-pose anchor')
            self._observe_plan_publication(publication, request)
            handoff = getattr(self, 'snapshot_handoff', None)
            snapshot_pin = None if handoff is None else handoff.lookup(publication)
            # Capture the existing registries at lookup, under their owner lock;
            # no operands are copied and later fallback work cannot alter this view.
            pending = getattr(self, 'pending_snapshot_handoff', None)
            snapshot_handoff = dict(hit=snapshot_pin is not None,
                pending=pending.stats() if callable(getattr(pending, 'stats', None)) else None,
                ready=handoff.stats() if callable(getattr(handoff, 'stats', None)) else None)
            self._diagnostics['snapshot_handoff'] = snapshot_handoff
        deadline = self._planning_deadline(request)
        decision_context = dict(scope='planning_decision',
            reference_time_s=request['reference_time_s'],
            reference_monotonic_s=self.context['epoch_monotonic_s']+request['reference_time_s'],
            submitted_monotonic_s=request['submitted_monotonic_s'],
            source_age_limit_s=self._decision_source_age_limit_s(), action_ttl_s=self._decision_action_ttl_s(),
            pose_source_age_policy=getattr(self, 'pose_source_age_policy', 'bounded_v1'),
            source_age_upper_bound_enforced=not getattr(self, '_unbounded_estimated_request', lambda _: False)(request),
            transport_reserve_s=(.1 if getattr(self, 'room_runtime_policy', None) == 'causal_room_runtime_v1' else 0.),
            deadline_monotonic_s=deadline)
        self._diagnostics['decision_deadline'] = decision_context
        if self.planner is not None:
            # A map failure must never inherit another request's catalog receipt.
            self.planner._diagnostics = {}
        if time.monotonic() >= deadline:
            return self._hover('original source decision deadline exhausted before map work', request)
        phase_started = time.monotonic()
        if self.planner_store is None:
            self.planner_store = JointStateStore(self.native_state_root, self.config['episode_id'], depth_validity_policy=self.config.get('depth_validity_policy','strict_positive_v1'))
            self.maps = self.maps_class(repo_root=self.config['repo_root'], volume=normalize_planning_volume(self.planning_volume_m),
                device=self.config['device'], variant=self.config['variant'], **self._planning_map_options())
            self.planner = self.planner_class(variant=self.config['variant'], repo_root=self.config['repo_root'],
                device=self.config['device'], seed=self.config['seed'], speed=.5,
                preset='activebench_frontend_only_v1', output_dir=None)
            np.random.seed(self.config['seed'])
        self._record(dict(event='joint_planner_phase', phase='lazy_setup', request_id=request['request_id'],
            wall_s=time.monotonic()-phase_started, decision_deadline_monotonic_s=deadline,
            original_source_time_s=request['reference_time_s']))
        phase_started = time.monotonic()
        try:
            snapshot, wrapper = self._resolve_planning_snapshot(state, publication, snapshot_pin)
            if self.config.get('gaussian_surface', False):
                self._diagnostics['Gaussian_output_available'] = snapshot.gaussian_surface is not None
        except DerivedMapDeadline as error:
            now = time.monotonic()
            if now < deadline or error.deadline_monotonic_s != deadline:
                self._record(dict(event='joint_planner_phase', phase='immutable_snapshot_load',
                    request_id=request['request_id'], wall_s=now-phase_started, success=False,
                    error_type=type(error).__name__, snapshot_handoff=snapshot_handoff,
                    decision_deadline_monotonic_s=deadline, original_source_time_s=request['reference_time_s']))
                raise
            loss = dict(phase=error.phase, deadline_monotonic_s=deadline,
                type=type(error).__name__, message=str(error))
            self._diagnostics.update(deadline_loss=True, deadline_error=loss,
                noninterruptible_overshoot_s=now-deadline)
            self._record(dict(event='joint_planner_phase', phase='immutable_snapshot_load',
                request_id=request['request_id'], wall_s=now-phase_started, success=False,
                deadline_loss=True, deadline_error=loss, decision_deadline_monotonic_s=deadline,
                snapshot_handoff=snapshot_handoff,
                original_source_time_s=request['reference_time_s']))
            return self._hover('original source decision deadline exhausted during snapshot load', request)
        except CertificateUnavailable as error:
            self._record(dict(event='joint_planner_phase', phase='immutable_snapshot_load',
                request_id=request['request_id'], wall_s=time.monotonic()-phase_started, success=False,
                error_type=type(error).__name__, snapshot_handoff=snapshot_handoff,
                decision_deadline_monotonic_s=deadline, original_source_time_s=request['reference_time_s']))
            return self._motion_ineligible_response(request, str(error))
        except BaseException as error:
            self._record(dict(event='joint_planner_phase', phase='immutable_snapshot_load',
                request_id=request['request_id'], wall_s=time.monotonic()-phase_started, success=False,
                error_type=type(error).__name__, snapshot_handoff=snapshot_handoff,
                decision_deadline_monotonic_s=deadline, original_source_time_s=request['reference_time_s']))
            raise
        self._record(dict(event='joint_planner_phase', phase='immutable_snapshot_load', request_id=request['request_id'],
            wall_s=time.monotonic()-phase_started, decision_deadline_monotonic_s=deadline,
            original_source_time_s=request['reference_time_s'], pinned_revision=snapshot.revision,
            success=True, snapshot_handoff=snapshot_handoff,
            authenticated_handoff_used=wrapper is None and snapshot_pin is not None))
        self._diagnostics.update(pinned_revision=snapshot.revision, geometry_signature=snapshot.geometry_signature)
        try:
            if self.motion_gate is not None:
                self.motion_gate.planning_entry(self.motion_gate.proofs[snapshot.revision])
                self._diagnostics.update(host_publication_revision=state.revision,native_geometry_revision=snapshot.revision,
                    validity_basis=wrapper['validity_basis'],native_pose_origin_time_s=wrapper['native_pose_origin']['time_s'])
            map_identity = dict(schema='native_map_update_interval_v1', request_id=request['request_id'],
                pinned_revision=int(snapshot.revision), manifest_sha256=snapshot.manifest_sha256,
                source_time_s=float(request['reference_time_s']),
                native_source_time_s=float(snapshot.metadata['current_pose_time_s']),
                began_monotonic_s=time.monotonic(),
                interval_semantics='host map update and atomic commit; not a native kernel span')
            self._record(dict(event='native_map_update_begin', **map_identity))
            try:
                diagnostics = self._update_planning_map(snapshot, deadline)
            except BaseException as error:
                pending = False
                if self.config.get('gaussian_surface', False):
                    from raum.planning.gaussian_map import GaussianCachePending
                    pending = isinstance(error, GaussianCachePending)
                ended = dict(event='native_map_update_end', **map_identity,
                    ended_monotonic_s=time.monotonic(), success=False,
                    status='pending' if pending else 'failed', map_diagnostics=copy.deepcopy(self.maps.diagnostics))
                if pending:
                    ended['pending_reason'] = str(error)
                else:
                    ended['error'] = dict(type=type(error).__name__, message=str(error))
                self._record(ended)
                if pending:
                    self._diagnostics.update(gaussian_cache_pending=True, map=copy.deepcopy(self.maps.diagnostics))
                    return self._hover('Gaussian query cache pending in this coordinate generation', request)
                raise
            self._record(dict(event='native_map_update_end', **map_identity,
                ended_monotonic_s=time.monotonic(), success=True, status='completed',
                committed_revision=getattr(self.maps, 'committed_derived_revision', None), map_diagnostics=diagnostics))
            self.planner._evidence = self.maps.evidence
            self.planner._metric_initialized = True
            with self.condition:
                if self.stop:
                    deadline = min(deadline, time.monotonic())
                self.planner._act_deadline_monotonic_s = deadline
                self.planner._act_deadline_context = decision_context
            self.planner._deadline_last_check_s = None
            self.planner._diagnostics = {}
            self.planner._ensure_planner()
            self.planner._check_recovery_deadline('joint_planner_setup_completed')
            action = self.planner._plan(request['reference_time_s'])
            self.planner._sync()
            self._diagnostics.update(map=diagnostics, native_planner=self.planner.decision_diagnostics())
        except Exception as error:
            if time.monotonic() >= deadline:
                self._diagnostics.update(deadline_loss=True, noninterruptible_overshoot_s=time.monotonic()-deadline,
                    deadline_error=dict(type=type(error).__name__, message=str(error)),
                    native_planner=self.planner.decision_diagnostics())
                return self._hover('native map/planning decision authority exhausted; diagnostic only', request)
            raise
        with self.condition:
            if self.stop:
                return self._hover('runtime cancelled native planning; diagnostic only', request)
            if time.monotonic() >= deadline:
                self._diagnostics.update(deadline_loss=True, noninterruptible_overshoot_s=time.monotonic()-deadline)
                return self._hover('native action completed after deadline; diagnostic only', request)
            if not self._usable_anchor(request):
                return self._hover('anchor expired or motion changed during native planning', request)
            if time.monotonic()-request['submitted_monotonic_s'] >= self._decision_action_ttl_s():
                return self._hover('native planning action TTL exhausted', request)
            qualifier = getattr(self, '_map_action_qualified', None)
            if qualifier is not None and not qualifier():
                return self._hover('estimator coordinate generation changed during planning', request)
        action = self._cap_issued_rotation(action)
        self._record(dict(event='native_action_issued', request_id=request['request_id'],
            pinned_revision=snapshot.revision, action=action.to_dict(), diagnostics=self._diagnostics))
        self._displacement_issued(request, action, snapshot_pin, snapshot)
        if self.motion_gate is not None:
            self.motion_gate.issue(request,action)
        return action

    def _cap_issued_rotation(self, action):
        """Method-side rotation-rate cap (policy/rotation_cap.py): no camera-frame trajectory leg turns faster. The
        cap is the agent's option (goal_actions.py); the admission planner never carries it (an earlier version read it
        from self.planner, so untimed idle turns kept the embodiment's 60 deg/s in three stop-and-go steps)."""
        cap = getattr(self, 'rotation_rate_cap_rad_s', None)
        if cap is None:
            return action
        from raum.policy.rotation_cap import cap_rotation_rate
        action, capped = cap_rotation_rate(action, cap_rad_s=cap, speed_m_s=float(self.planner.speed))
        if capped is not None:
            self._diagnostics['rotation_cap'] = capped
        return action

    def decision_diagnostics(self):
        return copy.deepcopy(self._diagnostics)

    def on_action_feedback(self, feedback):
        # Same audited wire allowlist: no actual/evaluator position can enter.
        from raum.ports.feedback import validate_feedback as _validate_feedback
        _validate_feedback(feedback, self.last_feedback_id)
        if len(_json(feedback)) > 16384:
            raise ValueError('action feedback exceeds bounded metadata')
        self.last_feedback_id = feedback['feedback_id']
        if self.motion_gate is not None:
            self.motion_gate.feedback(feedback)
        event = feedback['event']
        with self.condition:
            if self.config['bootstrap_policy'] in TAKEOFF_PROFILE_IDS:
                self._takeoff_feedback(feedback)
            if self.config['bootstrap_policy'] == 'panorama_continuous_scan_v1':
                self._continuous_scan_feedback(feedback)
            full_scan = self.config['bootstrap_policy'] == 'panorama_full_scan_v1'
            if full_scan and feedback['request_id'] in self.full_scan_terminals:
                raise ValueError('feedback follows completed/failed full-scan sector')
            pending = self.panorama_pending
            if pending is not None and feedback['request_id'] == pending['request_id']:
                if full_scan and feedback['source_ref'] != pending['source_ref']:
                    raise ValueError('full-scan sector feedback source identity changed')
                command = feedback['command_id']
                if pending['command_id'] is not None and command is not None and command != pending['command_id']:
                    raise ValueError('panorama command identity changed')
                if event == 'command_accepted':
                    if pending['accepted']:
                        raise ValueError('duplicate panorama command acceptance')
                    pending.update(command_id=command, accepted=True)
                    self.panorama_counts['accepted'] += 1
                elif event in ('command_completed', 'command_expired', 'command_rejected'):
                    if event == 'command_completed' and (not pending['accepted'] or command != pending['command_id']):
                        raise ValueError('panorama completion lacks matching accepted command')
                    self.panorama_counts[{'command_completed':'completed', 'command_expired':'expired', 'command_rejected':'rejected'}[event]] += 1
                    self._record(dict(event='panorama_turn_terminal', pending=copy.deepcopy(pending),
                        feedback=copy.deepcopy(feedback), panorama_counts=copy.deepcopy(self.panorama_counts),
                        actual_rotation_verified=False))
                    if full_scan:
                        self.full_scan_terminals[feedback['request_id']] = copy.deepcopy(feedback)
                        if event != 'command_completed':
                            self.panorama_pending = None
                            self._fail('full panorama startup sector '+event+'; no retry or translation fallback')
                            raise RuntimeError(self.error)
                        if self.panorama_counts['completed'] == 16:
                            self.full_scan_terminal_time_s = feedback['episode_time_s']
                            self.full_scan_publication_floor = max(self.publications,default=0)
                            self._record(dict(event='bootstrap_full_scan_completed',completed_turns=16,
                                accepted_turns=self.panorama_counts['accepted'],terminal_feedback=copy.deepcopy(feedback),
                                publication_floor=self.full_scan_publication_floor, native_ready_released=False))
                    self.panorama_pending = None
                self.condition.notify_all()
        self._displacement_feedback(feedback)
        self.feedback_counts[event] = self.feedback_counts.get(event, 0) + 1
        self._record(dict(event='action_feedback', feedback=copy.deepcopy(feedback),
            feedback_counts=copy.deepcopy(self.feedback_counts), bootstrap_issued=self.bootstrap_issued))


def build(options):
    options = dict(options)
    if options.pop('input_mode', 'minimal') != 'minimal':
        raise ValueError('joint method requires minimal sensor-only input mode')
    for key in HARNESS_UNUSED:
        options.pop(key, None)
    return RaumJointAgent(**options)


build.activebench_factory_inputs = {'schema': 'activebench_factory_inputs_v1', 'requires': []}
