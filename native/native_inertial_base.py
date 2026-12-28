"""Opt-in immutable completed inertial state; no estimator/native imports."""
import copy
import hashlib
import json
import os
from pathlib import Path
import weakref
import tempfile
import time
import threading

import numpy as np

POLICY = 'completed_inertial_base_v1'
SCHEMA = 'activebench_completed_inertial_base_v1'
NOISE = ('frequency', 'gyroscope_noise_density', 'accelerometer_noise_density',
         'gyroscope_random_walk', 'accelerometer_random_walk')
CONVENTION = ('T_ab_maps_b_to_a; camera_opencv; seconds; gyro_rad_s; '
              'accel_m_s2; velocity_world_body')


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def calibration_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def detached(value):
    """Only called by the existing completed-state CUDA owner."""
    if isinstance(value, np.ndarray):
        return value.copy()
    return value.detach().cpu().numpy().copy()


def finite(value, shape, name):
    value = np.asarray(value)
    require(value.shape == shape and value.dtype.kind == 'f' and np.isfinite(value).all(),
            'invalid inertial ' + name)
    return value


def rotation(value, name):
    value = finite(value, (3, 3), name)
    require(np.allclose(value.T @ value, np.eye(3), atol=1e-4, rtol=0)
            and np.isclose(np.linalg.det(value), 1., atol=1e-4, rtol=0),
            'invalid inertial rotation ' + name)
    return value


def pose(value, name):
    value = finite(value, (4, 4), name)
    rotation(value[:3, :3], name)
    require(np.array_equal(value[3], [0, 0, 0, 1]), 'invalid inertial pose row ' + name)
    return value


def settings(owner):
    calibration = owner.history.calibration
    require(calibration.get('sensor_frame') == 'camera_opencv'
            and calibration.get('time_unit') == 'seconds'
            and calibration.get('gyro_unit') == 'rad/s'
            and calibration.get('accel_unit') == 'm/s^2'
            and calibration.get('imu_is_si_seconds') is True,
            'inertial calibration units changed')
    extrinsic = np.asarray(calibration.get('T_camera_body'))
    require(extrinsic.shape == (4, 4) and np.array_equal(extrinsic, np.eye(4)),
            'inertial bridge calibration extrinsics changed')
    imu = owner.config['IMU']
    noise = {key: imu[key] for key in NOISE}
    for key, value in noise.items():
        require(type(value) in (int, float) and np.isfinite(value)
                and (value > 0 if key == 'frequency' else value >= 0)
                and value == calibration['config'][key], 'inertial noise/calibration mismatch: ' + key)
    require(imu.get('imu_scale') == 1. and imu.get('imu_time_offset') == 0.
            and imu.get('imu_in_nanoseconds') is False
            and np.array_equal(np.asarray(imu.get('Tcb_np')), extrinsic),
            'inertial native calibration transform/time mismatch')
    return calibration, noise


FRONTEND_POLICY = 'frontend_pose_commit_v1'
FRONTEND_PHASE_POLICIES = ('final_only_v1', 'first_vi_phase_probe_v1', 'first_vi_phase_v1')
FIRST_VI_BOUNDARY = 'first_vi_phase_complete_before_culling'


def first_vi_phase_receipt(owner, frame, phase_entry, capture_started):
    """Qualify the actual completed first loop, without changing native operands."""
    from dataclasses import asdict
    import native_post_metric as post_metric
    video = owner.slam.video
    state = post_metric._state(video)
    require(state is not None, 'first VI phase lacks the original postmetric entry')
    entry = state['entry']
    require(entry.active and entry.settings.policy == 'completed_balanced_v1'
            and entry.metric_initialized_at_entry is True and video.IMU_initialized is True
            and state['frontend_path'] == 'regular_update' and state['motion_consumed']
            and state['frontend_deleted_penultimate'] is None and not state['initializer_paths'],
            'first VI phase requires a stable regular metric update before culling')
    require(set(phase_entry) == {'metric_initialized_at_entry','gauge_generation_at_entry',
                'phase_entered_monotonic_s','phase_completed_monotonic_s'}
            and phase_entry['metric_initialized_at_entry'] is True
            and type(phase_entry['gauge_generation_at_entry']) is int
            and phase_entry['gauge_generation_at_entry'] == video.dynamics_geometry_generation,
            'first VI phase metric/gauge at entry changed')
    clocks = [phase_entry['phase_entered_monotonic_s'], phase_entry['phase_completed_monotonic_s'], capture_started]
    require(all(type(t) in (int,float) and np.isfinite(t) for t in clocks)
            and 0 <= clocks[0] <= clocks[1] <= clocks[2], 'first VI phase clock identity')
    rows = state['regular_updates']
    require(len(rows) == 2 and [r['original_index'] for r in rows] == [0,2]
            and all(r['phase'] == 'first' and r['modes'] in (['inertial'],['inertial_tracking'])
                and r['graph_update_calls'] == 1 and r['inertial_ba_steps_delta'] > 0
                and r['inertial_ba_steps_after']-r['inertial_ba_steps_before'] == r['inertial_ba_steps_delta']
                for r in rows)
            and rows[0]['use_mono'] is False and rows[1]['use_mono'] is True
            and rows[0]['inertial_ba_steps_before'] == entry.inertial_ba_steps_at_entry
            and rows[0]['inertial_ba_steps_after'] == rows[1]['inertial_ba_steps_before']
            and rows[1]['inertial_ba_steps_after'] == video.solver_stats['inertial_ba_steps'],
            'first VI phase actual original indices/modes/mono/counters differ')
    prior = asdict(entry.previous_completed_proof)
    require(prior == owner.post_metric_previous_completed and prior['revision'] == owner.joint_publisher.revision
            and prior['metric_initialized'] is True and prior['finite_state_status'] is True
            and prior['inertial_ba_steps'] == entry.inertial_ba_steps_at_entry
            and prior['episode_id'] == owner.joint_publisher.episode_id and prior['native_child_pid'] == os.getpid(),
            'first VI phase previous completed proof changed')
    k = video.counter.value-1
    require(k >= 0 and entry.input_source_index == frame['source_index'] == video.kf_source_indices[k]
            and entry.input_time_s == frame['time'] == video.kf_stamps[k],
            'first VI phase input is not the current retained source')
    return json.loads(canonical(dict(schema='activebench_first_vi_phase_v1',
        input_source_index=entry.input_source_index, input_time_s=entry.input_time_s,
        inertial_ba_steps_at_entry=entry.inertial_ba_steps_at_entry,
        first_phase_indices=[0,2], regular_updates=rows, previous_completed_proof=prior,
        capture_started_monotonic_s=capture_started, **phase_entry)))


def frontend_pose_record(owner, all_frames, input_frame, imus, arrays, current):
    """Qualify detached actual native operands; no fabricated joint transaction."""
    video, state = owner.slam.video, owner._frontend_pose
    n, steps = video.counter.value, video.solver_stats['inertial_ba_steps']
    require(type(n) is int and n > 0 and video.IMU_initialized is True
            and type(steps) is int and steps > 0, 'frontend pose is not metric/inertial ready')
    poses, velocities, biases, indices = arrays
    for value, shape, name in ((poses,(n,7),'poses'), (velocities,(n,3),'velocities'),
                               (biases,(n,6),'biases'), (indices,(n,),'indices')):
        finite(value, shape, name)
        require(value.dtype == np.float32, 'frontend native state dtype changed')
    calibration, noise = settings(owner)
    require(all(video.config['IMU'][key] == value for key, value in noise.items())
            and video.args.imu_is_si_seconds is True, 'frontend actual IMU config changed')
    require(np.array_equal(np.asarray(video.init_g), np.asarray(owner.config['IMU']['init_g']))
            and np.array_equal(pose(detached(video.Tcb.matrix()).reshape(4,4), 'frontend Tcb'),
                               np.asarray(calibration['T_camera_body'])), 'frontend live calibration changed')
    calibration_sha = calibration_hash(calibration)
    require(calibration_sha == owner._inertial_calibration_sha256, 'frontend calibration changed')
    require(type(video.dynamics_geometry_generation) is int and video.dynamics_geometry_generation >= 0,
            'invalid frontend gauge generation')
    previous = (-1., -1)
    for slot, index in enumerate(indices):
        require(index == int(index) and 0 <= index < len(all_frames), 'frontend source index invalid')
        source = all_frames[int(index)]
        require(source['source_index'] == int(index) == video.kf_source_indices[slot]
                and source['time'] == video.kf_stamps[slot] and source['time'] > previous[0]
                and int(index) > previous[1] and source['time'] <= input_frame['time']
                and int(index) <= input_frame['source_index'], 'frontend source slot/order mismatch')
        previous = (source['time'], int(index))
    require(all_frames[input_frame['source_index']] == input_frame, 'frontend input source mismatch')
    current = pose(current, 'frontend current camera pose')
    require(current.dtype == np.float32, 'frontend current pose dtype changed')
    velocity, bias = velocities[n-1], biases[n-1]
    gravity = rotation(np.array(video.Rwg, copy=True), 'frontend Rwg') @ finite(np.array(video.init_g, copy=True), (3,), 'frontend init_g')
    require(np.isfinite(gravity).all() and np.linalg.norm(gravity)>0, 'invalid frontend gravity')
    rows = np.ascontiguousarray(imus, dtype='<f8')
    require(rows.ndim == 2 and rows.shape[1] == 7 and len(rows)>0
            and rows[0,0] <= input_frame['time'] <= rows[-1,0], 'frontend IMU prefix does not bracket input')
    episode = owner.joint_publisher.episode_id
    return dict(schema='activebench_frontend_pose_commit_v1', policy=FRONTEND_POLICY,
        boundary='frontend_complete_before_shared_surface', episode_id=episode, native_child_pid=os.getpid(),
        estimator_instance_id=episode+':native:'+str(os.getpid()), estimator_gauge_generation=video.dynamics_geometry_generation,
        commit_revision=state['revision']+1, target_joint_revision=owner.joint_publisher.revision+1,
        input_source_id=input_frame['source_id'], input_source_index=input_frame['source_index'],
        input_time_s=input_frame['time'], input_rgb_sha256=input_frame['rgb_sha256'],
        source_id=source['source_id'], source_index=source['source_index'], source_time_s=source['time'],
        source_rgb_sha256=source['rgb_sha256'], keyframe_slot=n-1, retained_keyframe_count=n,
        imu_count=len(rows), imu_end_s=float(rows[-1,0]), imu_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
        calibration_sha256=calibration_sha, metric_initialized=True, inertial_ba_steps=steps,
        finite_state_status=True, finite_state_scope='all_retained_poses_velocities_biases',
        T_world_camera=current.tolist(), velocity_world_body_m_s=velocity.tolist(),
        gyro_bias_body_rad_s=bias[:3].tolist(), acc_bias_body_m_s2=bias[3:].tolist(),
        gravity_world_m_s2=gravity.tolist(), state_storage_dtype='float32', cpu_completed_monotonic_s=time.monotonic())


def frontend_persistence_policy(state):
    policy = state.get('persistence_policy', 'per_publication')
    require(type(policy) is str and policy in ('per_publication', 'end_of_run'),
            'invalid frontend persistence policy')
    return policy


def persist_frontend_local_observation(state, record, arrays, observed, policy,
                                       prepared_size, capture_started, capture_completed):
    """Exclusive one-KF operands; explicit end_of_run defers durability barriers."""
    from native_joint_state import STRICT_POLICY, UNKNOWN_POLICIES, validate_depth_validity
    names = ('pose_c2w_cv', 'prepared_rgb', 'depth', 'depth_valid', 'static_weight', 'intrinsics_px')
    require(set(arrays) == set(names) and type(observed) is bool,
            'frontend local component inventory/observed changed')
    require(policy in (STRICT_POLICY,) + UNKNOWN_POLICIES, 'frontend local depth policy')
    arrays = {key: np.ascontiguousarray(arrays[key]) for key in names}
    depth, valid, weight = (arrays[key] for key in ('depth', 'depth_valid', 'static_weight'))
    require(depth.ndim == 2 and depth.size > 0, 'frontend local depth grid')
    h, w = depth.shape
    specs = dict(pose_c2w_cv=(np.dtype('float32'), (4, 4)),
        prepared_rgb=(np.dtype('uint8'), (h, w, 3)), depth=(np.dtype('float32'), (h, w)),
        depth_valid=(np.dtype('bool'), (h, w)), static_weight=(np.dtype('float32'), (h, w)),
        intrinsics_px=(np.dtype('float32'), (4,)))
    require(prepared_size == [w*8, h*8], 'frontend local prepared/native grid mismatch')
    require(sum(value.nbytes for value in arrays.values()) <= 4*1024*1024,
            'frontend local content exceeds bound')
    for key, value in arrays.items():
        require(value.dtype == specs[key][0] and value.shape == specs[key][1]
                and np.isfinite(value).all(), 'frontend local shape/dtype/finite ' + key)
    require(arrays['pose_c2w_cv'].tobytes() == np.asarray(record['T_world_camera'], dtype=np.float32).tobytes(),
            'frontend local pose differs from containing commit')
    require(np.all(arrays['intrinsics_px'][:2] > 0)
            and np.all((weight >= 0) & (weight <= 1)), 'frontend local calibration/reliability')
    validate_depth_validity(depth, valid, policy)
    require(policy != STRICT_POLICY or bool(valid.all()), 'frontend local strict depth unknown')
    require(observed or bool(np.all(weight == 1)), 'frontend local unobserved reliability changed')
    started = time.monotonic()
    require(record['input_time_s'] >= record['source_time_s'] >= 0
            and 0 <= capture_started <= capture_completed <= started,
            'frontend local capture chronology')
    durable = frontend_persistence_policy(state) == 'per_publication'
    revision, root = record['commit_revision'], state['root']
    require(revision == state['revision'] + 1, 'frontend local revision changed')
    path = root / ('%08d.local.npz' % revision)
    require(root.is_absolute() and root == root.resolve() and not root.is_symlink()
            and not path.exists() and not path.is_symlink(), 'frontend local exclusive owned path')
    with tempfile.NamedTemporaryFile(dir=root, prefix='.partial-local-', delete=False) as stream:
        temporary = Path(stream.name)
        np.savez(stream, **arrays)
        stream.flush()
        if durable: os.fsync(stream.fileno())
    size = temporary.stat().st_size
    require(0 < size <= 4*1024*1024, 'frontend local archive exceeds bound')
    payload = temporary.read_bytes()
    os.link(temporary, path)
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if durable: os.fsync(directory)
    finally: os.close(directory)
    require(not path.is_symlink() and path.read_bytes() == payload,
            'frontend local durable readback mismatch')
    with np.load(path, allow_pickle=False) as loaded:
        require(len(loaded.files) == len(names) and set(loaded.files) == set(names),
                'frontend local durable archive inventory mismatch')
        for key in names:
            value = loaded[key]
            require(value.dtype == arrays[key].dtype and value.shape == arrays[key].shape
                    and value.tobytes(order='C') == arrays[key].tobytes(order='C'),
                    'frontend local durable component mismatch ' + key)
    # Keep temporary/orphan payloads if any validation fails; never remove final evidence.
    temporary.unlink()
    completed = time.monotonic()
    return dict(schema='activebench_frontend_local_observation_v1', path=str(path),
        sha256=hashlib.sha256(payload).hexdigest(), size_bytes=size, image_size=[w, h],
        prepared_image_size=list(prepared_size), depth_kind='native_video_inverse_disparity_camera_z',
        depth_validity_policy=policy, depth_metric=True,
        rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
        uncertainty_observed=observed,
        arrays={key: dict(dtype=value.dtype.str, shape=list(value.shape),
                         sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest())
                for key, value in arrays.items()},
        cpu_capture_started_monotonic_s=capture_started,
        cpu_capture_completed_monotonic_s=capture_completed,
        persistence_started_monotonic_s=started, persistence_completed_monotonic_s=completed)


def persist_frontend_pose(state, record, *, return_result=False):
    """Exclusive commit; default durable, failed temporary files remain as evidence."""
    durable = frontend_persistence_policy(state) == 'per_publication'
    revision, root = state['revision']+1, state['root']
    require(record['commit_revision'] == revision, 'frontend commit sequence changed')
    data = canonical(record).encode()
    require(len(data) <= 16384, 'frontend commit exceeds bounded JSON size')
    path = root / ('%08d.json' % revision)
    with tempfile.NamedTemporaryFile(dir=root, prefix='.partial-', delete=False) as output:
        output.write(data); output.flush()
        if durable: os.fsync(output.fileno())
        temporary = Path(output.name)
    os.link(temporary, path)
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if durable: os.fsync(directory)
    finally: os.close(directory)
    require(not path.is_symlink() and path.read_bytes() == data, 'frontend committed bytes changed')
    temporary.unlink()
    state['revision'] = revision
    reference = dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), commit_revision=revision)
    result = state['sink'](reference)
    probe = (record.get('boundary') == FIRST_VI_BOUNDARY
        and state.get('frontend_phase_policy') == 'first_vi_phase_probe_v1')
    require(type(result) is dict and (result == {'status':'forwarded'} or (
        probe and result == {'status':'validated_capture'}) or (
        set(result) == {'status','reason'} and result['status'] == 'abstained'
        and result['reason'] in ('no_prior_geometry','no_admission','admission_changed','gauge_mismatch','expired'))),
        'invalid frontend pose sink result')
    return (reference, result) if return_result else reference



_CAPTURE_SEAL = object()


def _owned_cpu(value):
    value = np.asarray(value)
    order = 'F' if value.flags.f_contiguous and not value.flags.c_contiguous else 'C'
    return np.frombuffer(value.tobytes(order=order), dtype=value.dtype).reshape(value.shape, order=order)


def _live_completed_aux(video, n):
    """Copy actual live operands together only when dtype/device exactly agree."""
    values = (video.velos_w[n-1], video.biass_w[n-1], video.Tcb.matrix())
    shapes = [tuple(value.shape) for value in values]
    if all(not isinstance(value, np.ndarray) for value in values):
        import torch
        groups = {}
        for i, value in enumerate(values):
            groups.setdefault((value.dtype, value.device), []).append(i)
        result = [None] * len(values)
        for indices in groups.values():
            if len(indices) == 1:
                i = indices[0]
                result[i] = _owned_cpu(detached(values[i]))
            else:
                packed = detached(torch.cat([values[i].reshape(-1) for i in indices]))
                offset = 0
                for i in indices:
                    size = int(np.prod(shapes[i]))
                    result[i] = _owned_cpu(packed[offset:offset+size].reshape(shapes[i]))
                    offset += size
        return tuple(result)
    return tuple(_owned_cpu(detached(value)) for value in values)


class CompletedCaptureScope:
    """Capability confined to one synchronous completed-publication call.

    Sole native owner control flow (not tensor version counters) excludes a
    track/BA/cull between capture and consumption. There is no cross-call cache.
    """
    def __init__(self, owner, wrapper):
        require(type(wrapper) is InertialPublisher and wrapper._owner() is owner,
                'completed capture requires the actual inertial publisher')
        self.owner, self.wrapper, self.active, self.token = owner, wrapper, False, None
        self.closed = False
        self.thread, self.pid = threading.get_ident(), os.getpid()

    def __enter__(self):
        require(not self.active and not self.closed, 'completed capture scope already active or expired')
        self.active = True
        return self

    def __exit__(self, *exc):
        self.active = False
        self.closed = True
        if self.token is not None:
            self.token.expired = True
            self.token.operands = self.token.refs = None
            self.token.input_frame = self.token.all_frames = None
        self.owner = self.wrapper = None

    def __reduce__(self):
        raise TypeError('completed capture scopes cannot be serialized')

    def binding(self):
        owner = self.owner
        require(self.active and owner is not None and threading.get_ident() == self.thread and os.getpid() == self.pid
                and self.wrapper._owner() is owner and owner.joint_publisher is self.wrapper
                and getattr(owner, '_frontend_pose_owner', None) == self.thread,
                'completed capture inactive or wrong owner')
        video = owner.slam.video
        require(not owner.slam.pgba and not owner.slam._gs_parallel,
                'completed capture requires the synchronous native owner')
        n = video.counter.value
        refs = tuple(getattr(video, name) for name in ('poses','tstamp','velos_w','biass_w','Tcb'))
        tensors = tuple((id(value), str(getattr(value, 'dtype', None)), tuple(getattr(value, 'shape', ()))) for value in refs)
        identity = (id(owner), id(owner.slam), id(video), n, video.IMU_initialized,
            video.dynamics_geometry_generation, video.dynamics_geometry_revision,
            video.solver_stats['inertial_ba_steps'], video.solver_stats.get('visual_ba_steps'),
            self.wrapper._publisher.revision + 1, self.wrapper._publisher.episode_id,
            tuple(video.kf_source_indices[i] for i in range(n)),
            tuple(video.kf_stamps[i] for i in range(n)), tensors)
        return identity, refs

    def capture(self, timestamps, all_frames, input_frame):
        require(self.token is None, 'completed capture already created')
        binding, refs = self.binding()
        video, n = self.owner.slam.video, self.owner.slam.video.counter.value
        require(n > 0 and timestamps.shape == (n,) and np.isfinite(timestamps).all(),
                'completed capture timestamp shape/finite mismatch')
        inventory = []
        for slot, index in enumerate(timestamps):
            require(index == int(index) and 0 <= index < len(all_frames), 'completed capture source index invalid')
            source = all_frames[int(index)]
            require(source['source_index'] == int(index) == video.kf_source_indices[slot]
                    and source['time'] == video.kf_stamps[slot], 'completed capture source inventory mismatch')
            inventory.append((source['source_id'], source['source_index'], source['time']))
        require(all_frames[input_frame['source_index']] == input_frame, 'completed capture input source mismatch')
        operands = (_owned_cpu(timestamps),) + _live_completed_aux(video, n)
        self.token = _CompletedCapture(_CAPTURE_SEAL, self, binding, refs, tuple(inventory),
            (input_frame['source_id'], input_frame['source_index'], input_frame['time']), operands, all_frames, input_frame)
        return self.token


class _CompletedCapture:
    def __init__(self, seal, scope, binding, refs, inventory, source, operands, all_frames, input_frame):
        require(seal is _CAPTURE_SEAL, 'invalid completed capture construction')
        self.scope, self.binding, self.refs = scope, binding, refs
        self.inventory, self.source, self.operands = inventory, source, operands
        self.all_frames, self.input_frame = all_frames, input_frame
        self.used = self.expired = False

    def __reduce__(self):
        raise TypeError('completed captures cannot be serialized')

    def take(self, owner, publisher, metadata, frames):
        require(not self.used and not self.expired, 'completed capture already consumed or expired')
        self.used = True  # A failed validation must never authorize a retry.
        scope = self.scope
        require(owner is scope.owner and publisher is scope.wrapper._publisher,
                'completed capture wrong owner/publisher')
        binding, refs = scope.binding()
        require(binding == self.binding and all(a is b for a,b in zip(refs,self.refs)),
                'completed capture native phase changed')
        require(tuple(self.input_frame[k] for k in ('source_id','source_index','time')) == self.source
                and self.all_frames[self.source[1]] is self.input_frame, 'completed capture input reference changed')
        require(metadata['input_watermark_s'] == self.source[2]
                and metadata['tracking_watermark_s'] == self.source[2]
                and tuple((f['source_id'], f['source_index'], f['time_s']) for f in frames) == self.inventory,
                'completed capture input/source identity changed')
        values, self.operands = self.operands, None
        return values

def completed_base(owner, publisher, metadata, frames, *, _capture=None):
    """Build JSON before the original atomic publisher; never write native state."""
    require(_capture is None or type(_capture) is _CompletedCapture, 'invalid completed capture capability')
    captured = None if _capture is None else _capture.take(owner, publisher, metadata, frames)
    video = owner.slam.video
    initialized = metadata['metric_initialized']
    steps = metadata['inertial_ba_steps']
    require(type(initialized) is bool and initialized is video.IMU_initialized
            and type(steps) is int and steps >= 0
            and steps == video.solver_stats['inertial_ba_steps']
            and metadata['finite_state_status'] is True,
            'inertial completed flag/counter mismatch')
    n = video.counter.value
    require(type(n) is int and n >= 0 and len(frames) == n
            and metadata['retained_keyframe_count'] == n,
            'inertial retained count mismatch')
    require(metadata['input_watermark_s'] == metadata['tracking_watermark_s'],
            'inertial input watermark mismatch')
    calibration, noise = settings(owner)
    require(calibration_hash(calibration) == owner._inertial_calibration_sha256,
            'inertial calibrated setup bytes changed')
    if not initialized or steps == 0 or not frames:
        return None
    require(all(video.config['IMU'][key] == value for key, value in noise.items()),
            'inertial actual video noise changed')
    indices = detached(video.tstamp[:n]) if captured is None else captured[0]
    require(indices.shape == (n,) and np.isfinite(indices).all(), 'inertial slot identity unavailable')
    previous = (-1., -1)
    for slot, frame in enumerate(frames):
        require(type(frame['source_id']) is str and bool(frame['source_id'])
                and type(frame['source_index']) is int and frame['source_index'] >= 0
                and indices[slot] == frame['source_index']
                and frame['time_s'] == video.kf_stamps[slot]
                and np.isfinite(frame['time_s']) and frame['time_s'] >= 0
                and frame['time_s'] > previous[0] and frame['source_index'] > previous[1],
                'inertial source/slot order mismatch')
        previous = (frame['time_s'], frame['source_index'])
    frame = frames[-1]
    current = pose(frame['arrays']['pose_c2w_cv'], 'current camera pose')
    require(current.dtype == np.float32
            and str(video.poses.dtype) in ('float32', 'torch.float32'),
            'inertial native pose storage dtype changed')
    stamp = metadata['current_pose_time_s']
    require(metadata['current_pose_source_id'] == frame['source_id']
            and stamp == frame['time_s'] and stamp <= metadata['input_watermark_s']
            and metadata['current_pose_kind'] == ('retained_current' if stamp == metadata['input_watermark_s'] else 'retained_stale')
            and np.array_equal(np.asarray(metadata['current_pose_c2w_cv']), current),
            'inertial authoritative current pose/source mismatch')
    velocity = finite(detached(video.velos_w[n-1]) if captured is None else captured[1], (3,), 'velocity')
    biases = finite(detached(video.biass_w[n-1]) if captured is None else captured[2], (6,), 'bias')
    require(velocity.dtype == biases.dtype == np.float32, 'inertial state storage dtype changed')
    rwg = rotation(np.array(video.Rwg, copy=True), 'Rwg')
    initial = finite(np.array(video.init_g, copy=True), (3,), 'initial gravity')
    require(np.array_equal(initial, np.asarray(owner.config['IMU']['init_g'])),
            'inertial initial gravity/config mismatch')
    gravity = rwg @ initial
    require(np.isfinite(gravity).all() and np.linalg.norm(gravity) > 0
            and np.array_equal(gravity, np.asarray(metadata['estimated_gravity_direction'])),
            'inertial authoritative gravity mismatch')
    tcb_raw = detached(video.Tcb.matrix()) if captured is None else captured[3]
    require(tcb_raw.shape in ((4, 4), (1, 1, 4, 4)), 'inertial extrinsic shape changed')
    tcb = pose(tcb_raw.reshape(4, 4), 'Tcb')
    require(np.array_equal(tcb, np.asarray(calibration['T_camera_body'])),
            'inertial live extrinsic/calibration mismatch')
    require(type(video.fix_bias_after_init) is bool and type(video.use_uniform_imu_weights) is bool
            and video.args.imu_is_si_seconds is True, 'inertial native options changed')
    base = dict(schema=SCHEMA, native_revision=publisher.revision+1,
        episode_id=publisher.episode_id, native_child_pid=os.getpid(), keyframe_slot=n-1,
        source_id=frame['source_id'], source_index=frame['source_index'], source_time_s=stamp,
        input_watermark_s=metadata['input_watermark_s'], inertial_ba_steps=steps,
        T_world_camera=current.tolist(), velocity_world_body_m_s=velocity.tolist(),
        gyro_bias_body_rad_s=biases[:3].tolist(), acc_bias_body_m_s2=biases[3:].tolist(),
        T_camera_body=tcb.tolist(), R_world_gravity=rwg.tolist(),
        gravity_initial_m_s2=initial.tolist(), gravity_world_m_s2=gravity.tolist(),
        calibration_sha256=calibration_hash(calibration), noise=copy.deepcopy(noise),
        native_options=dict(use_uniform_imu_weights=video.use_uniform_imu_weights,
            fix_bias_after_init=video.fix_bias_after_init, imu_is_si_seconds=True),
        state_storage_dtype='float32', native_aux_dtypes=dict(R_world_gravity=str(rwg.dtype),
            gravity_initial_m_s2=str(initial.dtype), gravity_world_m_s2=str(gravity.dtype),
            T_camera_body=str(tcb.dtype)), base_covariance_available=False, convention=CONVENTION)
    # Detach from every source container and forbid nonfinite JSON; no view escapes.
    return json.loads(canonical(base))


class InertialPublisher:
    """Delegate the original transaction, preserving its exact receipt/properties."""
    def __init__(self, publisher, owner):
        self._publisher, self._owner = publisher, weakref.ref(owner)

    def __getattr__(self, name):
        return getattr(self._publisher, name)

    def publish(self, metadata, frames, *, _capture=None):
        owner = self._owner()
        require(owner is not None, 'inertial publisher owner expired')
        require('inertial_base' not in metadata, 'inertial metadata already decorated')
        revision, episode = self._publisher.revision + 1, self._publisher.episode_id
        decorated = copy.deepcopy(metadata)
        decorated['inertial_base'] = completed_base(owner, self._publisher, metadata, frames, _capture=_capture)
        receipt = self._publisher.publish(decorated, frames)
        # A committed file remains historical evidence on any receipt failure;
        # never retry, roll back, republish or manufacture a successful ACK here.
        require(type(receipt) is dict and set(receipt) == {'revision', 'manifest_path', 'manifest_sha256'}
                and type(receipt['revision']) is int and receipt['revision'] == revision
                and self._publisher.revision == revision and self._publisher.episode_id == episode
                and Path(receipt['manifest_path']) == self._publisher.root / 'manifests' / ('%08d.json' % revision)
                and type(receipt['manifest_sha256']) is str and len(receipt['manifest_sha256']) == 64
                and all(c in '0123456789abcdef' for c in receipt['manifest_sha256']),
                'inertial committed publication receipt mismatch')
        base = decorated['inertial_base']
        require(base is None or base['native_revision'] == receipt['revision']
                and base['episode_id'] == episode, 'inertial committed base identity mismatch')
        return receipt


def worker_class(original):
    class InertialWorker(original):
        def init(self, request):
            selected = request.get('kinematic_export_policy', 'none')
            require(type(selected) is str and selected in ('none', POLICY), 'unknown kinematic export policy')
            if selected != 'none':
                require(request.get('publication_mode') == 'joint_components_v1'
                        and request.get('preset') in ('activebench_frontend_only_v1', 'activebench_sync_v1')
                        and request.get('fill_current_pose') is False,
                        'inertial export requires joint frontend-only boundary')
            result = super().init(request)
            if selected == 'none':
                return result
            calibration, _ = settings(self)
            self._inertial_calibration_sha256 = calibration_hash(calibration)
            require(not isinstance(self.joint_publisher, InertialPublisher), 'inertial publisher already installed')
            self.joint_publisher = InertialPublisher(self.joint_publisher, self)
            result = copy.deepcopy(result)
            result['kinematic_export_policy'] = POLICY
            result.setdefault('capabilities', {})[POLICY] = True
            return result
    return InertialWorker
