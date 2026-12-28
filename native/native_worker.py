#!/usr/bin/env python3
"""Persistent sensor-only ActiveBench JSONL bridge to the native estimator.

No estimator dependencies are imported at module import time. stdout is protocol
only, including native-library prints redirected at the file-descriptor level.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import threading

import numpy as np

ROOT = Path(__file__).resolve().parent
NOISE_FIELDS = ('frequency', 'accelerometer_noise_density', 'gyroscope_noise_density',
                'accelerometer_random_walk', 'gyroscope_random_walk')
PRESETS = ('activebench_sync_v1', 'activebench_frontend_only_v1')
RGB_SUPPORT_POLICIES = ('none', 'exact_zero_recovery_v1')
PUBLICATION_MODES = ('legacy_snapshots_v1', 'joint_components_v1')
MOTION_ADMISSION_POLICIES = ('none', 'reference_exact_zero_unknown_v1')
RGB_TIMING_POLICIES = ('uniform_10hz_v1', 'actual_exposure_bracketed_v1')


def online_mapping(preset):
    if preset not in PRESETS:
        raise ValueError('unsupported worker preset: ' + str(preset))
    return preset == 'activebench_sync_v1'


def profile_sidecar_path(output, revision):
    directory = Path(output) / 'profiles'
    directory.mkdir(exist_ok=True)
    return directory / ('%08d.json' % revision)


def gs_export_timing_enabled():
    value = os.environ.get('ACTIVEBENCH_GS_EXPORT_TIMING', '0')
    if value not in ('0', '1'):
        raise ValueError('ACTIVEBENCH_GS_EXPORT_TIMING must be unset, 0 or 1')
    return value == '1'


INITIALIZATION_STATUSES = ('pending', 'accepted', 'rejected', 'failed')


def initialization_metadata(video):
    """init_gate_v1 (the contract of the initialization gate): the frontend's inertial initialization
    status for every completed-state manifest: status pending|accepted|rejected|failed, attempts, the last
    attempt's journal row and the re-arm time. 'accepted' holds exactly when the native metric flag is set."""
    initialized = bool(video.IMU_initialized)
    state = getattr(video, 'initialization', None)
    if state is None:  # frontend without the gate bookkeeping: derive the status from the metric flag
        return dict(status='accepted' if initialized else 'pending', attempts=1 if initialized else 0,
                    last_attempt=None, next_attempt_after_s=None)
    value = copy.deepcopy(dict(status=state['status'], attempts=state['attempts'], last_attempt=state['last_attempt'],
                               next_attempt_after_s=state['next_attempt_after_s']))
    if value['status'] not in INITIALIZATION_STATUSES or type(value['attempts']) is not int or value['attempts'] < 0:
        raise ValueError('invalid native initialization state')
    if (value['status'] == 'accepted') != initialized:
        raise ValueError('initialization status and metric flag disagree')
    return value


PUBLICATION_POLICIES = ('every_tracked_frame', 'last_selected_v1')


def publication_policy(config):
    """Publication.per_batch (throughput_v1, 2026-11-05): every_tracked_frame (inherited; the key absent) publishes one
    joint state per tracked frame; last_selected_v1 publishes once per ingest batch, after its last selected frame.
    The earlier frames of a batch are still tracked (and their frontend pose commits still flow); their joint
    publications only ever reached the host as superseded entries of the same ingest reply (bounded catch-up
    selects two frames per batch late in a run, so the publication path ran twice per batch). The completed-state
    postmetric proof carries the post-track native state of the skipped frames (CompletedProof.tracked_since_commit)."""
    section = config.get('Publication', {}) if isinstance(config, dict) else {}
    if section is None:
        section = {}
    if not isinstance(section, dict) or set(section) - {'per_batch'}:
        raise ValueError('Publication must be a mapping with keys among per_batch')
    policy = section.get('per_batch', 'every_tracked_frame')
    if policy not in PUBLICATION_POLICIES:
        raise ValueError('Publication.per_batch must be one of %s' % (PUBLICATION_POLICIES,))
    return policy


class StageProfiler:
    """Opt-in boundary observer; sync wall includes GPU drain and observer cost.

    Inclusive timings contain nested calls; exclusive timings subtract child
    wrapper wall. Do not sum inclusive stage times. Normal calls are unwrapped
    when profiling is disabled, preserving the default estimator path.
    """
    def __init__(self, synchronize, clock=time.monotonic):
        self.synchronize, self.clock = synchronize, clock
        self.stages, self.stack = {}, []
        self.sync_wall_s, self.sync_calls, self.python_observer_wall_s = 0., 0, 0.

    def sync(self):
        start = self.clock()
        self.synchronize()
        elapsed = self.clock()-start
        self.sync_wall_s += elapsed
        self.sync_calls += 1
        return elapsed

    def run(self, name, function, *args, **kwargs):
        outer = self.clock()
        entry_sync = self.sync()
        started = self.clock()
        frame = dict(child_wall_s=0.)
        parent = self.stack[-1]['name'] if self.stack else None
        frame['name'] = name
        self.stack.append(frame)
        failed = False
        try:
            return function(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            exit_sync = self.sync()
            inclusive = self.clock()-started
            self.stack.pop()
            stage = self.stages.setdefault(name, dict(calls=0, failures=0,
                inclusive_wall_s=0., exclusive_wall_s=0., boundary_sync_wall_s=0., parents=[]))
            stage['calls'] += 1
            stage['failures'] += int(failed)
            stage['inclusive_wall_s'] += inclusive
            stage['exclusive_wall_s'] += max(0.,inclusive-frame['child_wall_s'])
            stage['boundary_sync_wall_s'] += entry_sync+exit_sync
            if parent not in stage['parents']:
                stage['parents'].append(parent)
            wall = self.clock()-outer
            if self.stack:
                self.stack[-1]['child_wall_s'] += wall
            self.python_observer_wall_s += max(0.,wall-inclusive-entry_sync)

    def report(self):
        return dict(stages=copy.deepcopy(self.stages), synchronization_calls=self.sync_calls,
            synchronization_wall_s=self.sync_wall_s,
            python_observer_wall_s=self.python_observer_wall_s,
            synchronization_semantics='GPU completion waits plus observer cost; not pure profiling overhead',
            synchronization_scope='profiler-added boundaries only; native internal waits remain inside stage wall',
            nesting_semantics='inclusive contains children; exclusive subtracts child wrapper wall; never sum inclusive',
            report_serialization='profile sidecar write and protocol serialization excluded from stage timers; charged in RPC')


class ProfiledCallable:
    """Forward all attributes of native callable objects unchanged."""
    def __init__(self, target, run):
        self.target, self.run = target, run

    def __call__(self, *args, **kwargs):
        return self.run(self.target, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.target, name)


def immutable_rgb_bytes(frame):
    data = Path(frame['rgb_path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != frame['rgb_sha256']:
        raise ValueError('received RGB bytes changed before native processing')
    return np.frombuffer(data, dtype=np.uint8)


def validate_calibration(calibration, legacy=False):
    c = copy.deepcopy(calibration)
    if not isinstance(c, dict):
        raise ValueError('calibration must be a sensor-only dictionary')
    forbidden = {'pose', 'start_pose', 'scene_bbox', 'depth', 'mask', 'scene_path'}
    if forbidden & c.keys():
        raise ValueError('privileged data in calibration')
    for field, value in [('sensor_frame', 'camera_opencv'), ('time_unit', 'seconds'),
                         ('gyro_unit', 'rad/s'), ('accel_unit', 'm/s^2')]:
        if c.get(field) != value:
            raise ValueError('unsupported IMU calibration: ' + field)
    if not np.array_equal(np.asarray(c.get('T_camera_body')), np.eye(4)):
        raise ValueError('bridge requires identity camera/IMU extrinsics')
    if c.get('synthesis') not in ('causal_backward_v1', 'causal_delayed_centered_v2') and not legacy:
        raise ValueError('production bridge requires causal_backward_v1 or causal_delayed_centered_v2')
    for field in NOISE_FIELDS:
        value = float(c.get('config', {}).get(field, float('nan')))
        if not math.isfinite(value) or value < 0 or (field == 'frequency' and value == 0):
            raise ValueError('invalid IMU calibration: ' + field)
    if c.get('synthesis') == 'causal_delayed_centered_v2' and float(c['config']['frequency']) != 100.0:
        raise ValueError('v2 native 10Hz tracking preset requires exactly 100Hz IMU')
    k = np.asarray(c.get('intrinsics_px'), dtype=float)
    if k.shape != (4,) or not np.isfinite(k).all() or np.any(k[:2] <= 0):
        raise ValueError('intrinsics_px must be finite [fx,fy,cx,cy]')
    # gravity_world_m_s2 is simulator metadata, never an estimator orientation.
    return c


def synchronous_config(config, calibration):
    cfg = copy.deepcopy(config)
    cfg.setdefault('Training', {})['parallel'] = False
    cfg.setdefault('Tracking', {}).setdefault('pgba', {})['active'] = False
    cfg['Tracking'].setdefault('backend', {}).update(final_ba=False, final_ba_inertial=False)
    cfg.setdefault('Mapping', {}).update(final_frames='keyframes', final_refinement=False, final_reseed_ratio=0)
    cfg.setdefault('LivePreview', {}).update(enabled=False, defer_mapping_until_imu=False)
    cfg.setdefault('Dynamics', {})['enabled'] = True
    imu = cfg.setdefault('IMU', {})
    imu.update({field: float(calibration['config'][field]) for field in NOISE_FIELDS})
    imu.update(imu_in_nanoseconds=False, rgb_file_in_nanoseconds=False, imu_time_offset=0.0,
               imu_scale=1.0, Tcb_np=np.eye(4).tolist(), init_g=[0.0, 0.0, -9.81],
               init_bg=[0.0, 0.0, 0.0], init_ba=[0.0, 0.0, 0.0])
    return cfg


def motion_admission_config(config, requested='none'):
    """The explicit worker request controls admission, never an inherited opt-in."""
    if requested not in MOTION_ADMISSION_POLICIES:
        raise ValueError('unsupported motion_admission_policy: ' + str(requested))
    cfg = copy.deepcopy(config)
    tracking = cfg.setdefault('Tracking', {})
    tracking.setdefault('motion_filter', {})['admission_support_policy'] = requested
    if requested != 'none':
        frontend = tracking.setdefault('frontend', {})
        for key in ('first_pure_tracking', 'first_pure_tracking_after_imu'):
            if frontend.get(key, False) is not False:
                raise ValueError('motion admission candidate requires ' + key + '=false')
            frontend[key] = False
    return cfg


def empty_motion_admission(policy):
    return dict(policy=policy, frames_seen_total=0, admitted_total=0,
        flow_triggered_total=0, time_triggered_total=0, empty_reference_total=0,
        nonfinite_used_score_total=0, last=None)


class RgbSupport:
    """Explicit input selection only; raw sensor identities/IMU are untouched."""
    def __init__(self, policy='none'):
        if policy not in RGB_SUPPORT_POLICIES:
            raise ValueError('unsupported rgb_support_policy: ' + str(policy))
        self.policy, self.excluded = policy, set()
        self.excluded_delta, self.gaps_delta = [], []
        self.longest_gap = None

    def classify(self, frame, decoded):
        if self.policy == 'none':
            return True
        if decoded is None or decoded.dtype != np.uint8 or decoded.ndim != 3 or decoded.shape[2] != 3:
            raise ValueError('visual support requires decoded uint8 RGB')
        index = frame['source_index']
        if not np.any(decoded) and index not in self.excluded:
            self.excluded.add(index)
            self.excluded_delta.append(frame['source_id'])
        return index not in self.excluded

    def usable(self, frame):
        return frame['source_index'] not in self.excluded


def rotation_angle_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2,-1.,1.))))


def temporary_gyro_integral(rows, begin, end, bias, calibration):
    """Native C++ preintegration in a new object; never native video/cache state."""
    first = max(0, int(np.searchsorted(rows[:,0],begin,side='right'))-1)
    last = min(len(rows)-1, int(np.searchsorted(rows[:,0],end,side='left')))
    packet = rows[first:last+1]
    if len(packet)<3 or packet[0,0]>begin or packet[-1,0]<end:
        raise ValueError('recovery interval lacks exact received IMU brackets')
    sys.path.insert(0,str(ROOT / 'estimator/imu_cpp/build'))
    from imu_integrator_cpp import IMUIntegrator
    c = calibration['config']
    integral = IMUIntegrator(begin,end,np.asarray(bias[:3]),np.asarray(bias[3:]),
        np.array([0.,0.,-9.81]),float(c['frequency']),float(c['gyroscope_noise_density']),
        float(c['accelerometer_noise_density']),float(c['gyroscope_random_walk']),float(c['accelerometer_random_walk']))
    integral.integrate(packet)
    return np.asarray(integral.get_updated_dR_matrix()).copy(), float(integral.dT)


class RecoveryProbe:
    """Frozen completed-snapshot anchor and read-only causal consistency probe."""
    def __init__(self):
        self.epoch, self.active, self.anchor, self.passed = None, False, None, False

    def set_epoch(self, epoch, snapshot_time):
        if epoch is None:
            self.active = False
            return
        if isinstance(epoch,bool) or not math.isfinite(float(epoch)) or not 0<=float(epoch)<=snapshot_time:
            raise ValueError('recovery_epoch_start_s must be finite causal metadata')
        epoch = float(epoch)
        if self.epoch is not None and (epoch<self.epoch or (epoch>self.epoch and not self.passed)):
            raise ValueError('cannot reset an unfinished or decreasing recovery epoch')
        if epoch != self.epoch:
            self.epoch, self.anchor, self.passed = epoch, None, False
        self.active = True

    def evaluate(self, candidate, bias, rows, calibration, now, current_fresh, integrator=temporary_gyro_integral):
        report = dict(epoch_start_s=self.epoch if self.active else None,status='inactive',
            anchor_source_id=None,anchor_time_s=None,anchor_inertial_ba_steps=None,
            anchor_pose_c2w_cv=None,anchor_bias_gyro_accel=None,
            candidate_source_id=None,candidate_time_s=None,candidate_inertial_ba_steps=None,
            candidate_age_s=None,interval_s=None,imu_coverage=False,integrated_dt_s=None,
            translation_m=None,visual_gyro_rotation_error_deg=None,gyro_rotation_deg=None,
            anchor_uncertainty_observed=None,candidate_uncertainty_observed=None,
            **{'pass':False})
        if not self.active:
            return report
        self.passed = False
        report['status'] = 'awaiting_supported_anchor'
        if self.anchor:
            report.update(anchor_source_id=self.anchor['source_id'],anchor_time_s=self.anchor['time_s'],
                anchor_inertial_ba_steps=self.anchor['inertial_ba_steps'],
                anchor_pose_c2w_cv=self.anchor['pose_c2w_cv'],anchor_bias_gyro_accel=self.anchor['bias'],
                anchor_uncertainty_observed=self.anchor['uncertainty_observed'])
        if candidate is None or candidate['time_s']<self.epoch:
            return report
        age = now-candidate['time_s']
        report.update(candidate_source_id=candidate['source_id'],candidate_time_s=candidate['time_s'],
            candidate_inertial_ba_steps=candidate['inertial_ba_steps'],candidate_age_s=age,
            candidate_uncertainty_observed=candidate['uncertainty_observed'])
        if not current_fresh:
            report['status']='current_visual_support_unavailable_or_stale'; return report
        if age<0 or age>.5 or (self.anchor is not None and not candidate['uncertainty_observed']):
            report['status']='retained_support_stale_or_unobserved'; return report
        if self.anchor is None:
            self.anchor = copy.deepcopy(dict(candidate,bias=np.asarray(bias,dtype=float).tolist()))
            report.update(status='anchor_frozen',anchor_source_id=candidate['source_id'],anchor_time_s=candidate['time_s'],
                anchor_inertial_ba_steps=candidate['inertial_ba_steps'],anchor_pose_c2w_cv=self.anchor['pose_c2w_cv'],
                anchor_bias_gyro_accel=self.anchor['bias'],anchor_uncertainty_observed=candidate['uncertainty_observed'])
            return report
        anchor = self.anchor
        interval = candidate['time_s']-anchor['time_s']
        report['interval_s']=interval
        if candidate['source_id']==anchor['source_id'] or interval<.1:
            report['status']='awaiting_distinct_retained_interval'; return report
        if candidate['inertial_ba_steps']<=anchor['inertial_ba_steps']:
            report['status']='awaiting_inertial_ba'; return report
        if (not len(rows) or rows[0,0]>anchor['time_s'] or rows[-1,0]<candidate['time_s']
                or not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0)
                or np.any(np.diff(rows[:,0])>1.5/calibration['config']['frequency']+1e-9)):
            report['status']='missing_imu_coverage'; return report
        rotation, dt = integrator(rows,anchor['time_s'],candidate['time_s'],anchor['bias'],calibration)
        report.update(imu_coverage=True,integrated_dt_s=dt)
        if not np.isfinite(rotation).all() or rotation.shape!=(3,3) or not math.isfinite(dt) or abs(dt-interval)>1e-9:
            report['status']='invalid_native_integration'; return report
        first, last = np.asarray(anchor['pose_c2w_cv']), np.asarray(candidate['pose_c2w_cv'])
        translation = float(np.linalg.norm(last[:3,3]-first[:3,3]))
        error = rotation_angle_deg(rotation.T @ (first[:3,:3].T @ last[:3,:3]))
        angle = rotation_angle_deg(rotation)
        passed = translation<=.10 and error<=5. and angle>=15.
        report.update(status='consistent' if passed else 'inconsistent',translation_m=translation,
            visual_gyro_rotation_error_deg=error,gyro_rotation_deg=angle,**{'pass':bool(passed)})
        self.passed = passed
        return report


class SensorHistory:
    """Immutable causal packet validation, independently testable on CPU."""
    def __init__(self, calibration, rgb_timing_policy='uniform_10hz_v1'):
        if rgb_timing_policy not in RGB_TIMING_POLICIES:
            raise ValueError('unsupported RGB timing policy')
        if rgb_timing_policy != 'uniform_10hz_v1' and (calibration.get('synthesis') != 'causal_delayed_centered_v2'
                or calibration.get('config', {}).get('frequency') != 100):
            raise ValueError('actual exposure requires delayed calibrated 100Hz IMU')
        self.rgb_timing_policy = rgb_timing_policy
        self.calibration = copy.deepcopy(calibration)
        self.imus = np.empty((0, 7), dtype=np.float64)
        self.frames = []
        self.by_time = {}
        self.source_times = {}
        self.watermark = None

    @property
    def delayed(self):
        return self.calibration.get('synthesis') == 'causal_delayed_centered_v2'

    def trackable(self, frames, imus, tracked):
        """Only received-IMU-bracketed stream frames enter tracking in v2."""
        return [frame for frame in frames if frame['source_index'] not in tracked
                and (not self.delayed or frame['role'] == 'stream')
                and imus[0, 0] <= frame['time'] <= imus[-1, 0]]

    def pending(self, frames, imus, tracked):
        return [frame for frame in frames if frame['source_index'] not in tracked
                and (not self.delayed or frame['role'] == 'stream')
                and frame['time'] > imus[-1, 0]]

    def stage(self, frames, rows, snapshot_time):
        stamp = float(snapshot_time)
        if not math.isfinite(stamp) or (self.watermark is not None and stamp < self.watermark):
            raise ValueError('snapshot time must be finite and monotonic')
        delta = np.array(rows, dtype=np.float64, copy=True)
        if not delta.size:
            delta = np.empty((0, 7), dtype=np.float64)
        if delta.ndim != 2 or delta.shape[1] != 7 or not np.isfinite(delta).all():
            raise ValueError('IMU packet requires finite Nx7 rows')
        if len(delta) and (np.any(np.diff(delta[:, 0]) <= 0) or delta[-1, 0] > stamp):
            raise ValueError('IMU packet timestamps must increase and not be future data')
        old = {float(row[0]): row for row in self.imus}
        additions = []
        for row in delta:
            t = float(row[0])
            if t in old:
                if not np.array_equal(old[t], row):
                    raise ValueError('conflicting immutable IMU overlap')
            elif len(self.imus) and t <= self.imus[-1, 0]:
                raise ValueError('cannot insert past IMU samples')
            else:
                additions.append(row)
        imus = np.concatenate([self.imus, np.asarray(additions).reshape(-1, 7)])
        if not len(imus) or np.any(np.diff(imus[:, 0]) > 1.5 / self.calibration['config']['frequency'] + 1e-9):
            raise ValueError('missing or gapped IMU coverage')
        h = 1.0 / self.calibration['config']['frequency']
        if self.delayed and (np.any(np.abs(imus[:, 0]/h - np.round(imus[:, 0]/h)) > 1e-7)
                             or imus[-1, 0] + h > stamp + 1e-9):
            raise ValueError('v2 IMU must be uniform grid rows available one period later')
        accepted, aliases, staged, promotions = [], {}, {}, {}
        previous = -float('inf')
        for frame in frames:
            if set(frame) - {'source_id', 'time', 'rgb_path', 'role'} or not {'source_id', 'time', 'rgb_path'} <= set(frame):
                raise ValueError('frame accepts only source_id, time, rgb_path, optional role')
            role = frame.get('role', 'stream')
            if role not in ('stream', 'decision'):
                raise ValueError('frame role must be stream or decision')
            sid, t = frame['source_id'], float(frame['time'])
            if not isinstance(sid, (str, int)) or isinstance(sid, bool):
                raise ValueError('source_id must be an integer or string')
            if not math.isfinite(t) or t < previous or t > stamp:
                raise ValueError('RGB times must be ordered and not future data')
            previous = t
            if t < imus[0, 0] or (t > imus[-1, 0] and not self.delayed):
                raise ValueError('RGB timestamp is not bracketed by received IMU')
            if self.delayed and t > imus[-1, 0] + 2*h + 1e-9:
                raise ValueError('RGB exceeds bounded delayed IMU coverage')
            if self.delayed and self.rgb_timing_policy == 'uniform_10hz_v1' and role == 'stream' and abs(t*10-round(t*10)) > 1e-7:
                raise ValueError('v2 stream frames require declared uniform 10Hz cadence')
            if sid in self.source_times and self.source_times[sid] != t:
                raise ValueError('source_id moved to a different timestamp')
            if sid in aliases and aliases[sid] != t:
                raise ValueError('duplicate source_id at different timestamps')
            path = Path(frame['rgb_path']).resolve()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            known = self.by_time.get(t, staged.get(t))
            if known:
                if digest != known['rgb_sha256']:
                    raise ValueError('conflicting RGB at an immutable timestamp')
                if role == 'stream' and known['role'] != 'stream':
                    promoted = dict(known, role='stream')
                    promotions[t] = promoted
                    if t in staged:
                        accepted[known['source_index']-len(self.frames)] = promoted
                        staged[t] = promoted
            else:
                last = self.frames[-1]['time'] if self.frames else -float('inf')
                if accepted:
                    last = accepted[-1]['time']
                if t <= last:
                    raise ValueError('cannot insert past RGB frames')
                item = dict(source_id=sid, time=t, rgb_path=str(path), rgb_sha256=digest,
                            source_index=len(self.frames) + len(accepted), role=role)
                accepted.append(item)
                staged[t] = item
            aliases[sid] = t
        return imus, accepted, aliases, stamp, promotions

    def commit(self, staged):
        self.imus, frames, aliases, self.watermark, promotions = staged
        self.frames.extend(frames)
        for frame in promotions.values():
            self.frames[frame['source_index']] = frame
        self.by_time.update({frame['time']: frame for frame in frames})
        self.by_time.update(promotions)
        self.source_times.update(aliases)


def transactional_pose_query(slam, source_index, image, synchronize):
    """Native motion-only query with exact restoration of scratch/cache writes.

    Native fill updates retained disps_up via upsample, and leaves scratch slot
    N populated. Neither is a tracking update. Restore these known side effects;
    every other retained video/dynamic/Gaussian tensor must remain bitwise equal.
    Real visual BA call counters are preserved because that work actually ran.
    """
    import torch
    started = time.monotonic()
    video = slam.video
    n = video.counter.value
    if n < 1:
        raise RuntimeError('cannot fill a pose without retained keyframes')
    video.ensure_capacity(n + 1)
    synchronize()
    storage = {name:value for name,value in vars(video).items()
               if isinstance(value,torch.Tensor) and value.ndim and value.shape[0] >= n + 1}
    retained = {name:value[:n].detach().clone() for name,value in storage.items()}
    tail = {name:value[n:n+1].detach().clone() for name,value in storage.items()}
    dynamics = video.dynamics
    dynamic_tensors = {name:value.detach().clone() for name,value in vars(dynamics).items()
                       if isinstance(value,torch.Tensor)} if dynamics else {}
    dynamic_stats = copy.deepcopy(dynamics.last_stats) if dynamics else None
    dynamic_updates = dynamics.updates if dynamics else None
    dynamic_caches = {name:{key:value.detach().clone() for key,value in getattr(dynamics,name).items()}
                      for name in ('features','cache')} if dynamics else {}
    gs = getattr(slam, 'gs', None)
    gaussian_model = getattr(gs, 'gaussians', None)
    gaussian_tensors = {name:value.detach().clone() for name,value in vars(gaussian_model).items()
                        if isinstance(value,torch.Tensor)} if gaussian_model is not None else {}
    stamps = dict(video.kf_stamps)
    ba_before = video.solver_stats['visual_ba_steps']
    guard_setup_s = time.monotonic() - started
    query_start = time.monotonic()
    failure = None
    result = None
    try:
        result = slam.traj_filler.fill([source_index],[image])[0].inv().matrix()[0].detach().cpu().numpy()
    except BaseException as exc:
        failure = exc
    finally:
        synchronize()
        counter_after = video.counter.value
        cache_changed = not torch.equal(video.disps_up[:n],retained['disps_up'])
        with torch.no_grad():
            video.disps_up[:n].copy_(retained['disps_up'])
            for name,array in tail.items():
                getattr(video,name)[n:n+1].copy_(array)
            video.counter.value = n
        synchronize()
    query_wall_s = time.monotonic() - query_start
    violations = [name for name,array in retained.items() if not torch.equal(getattr(video,name)[:n],array)]
    if failure is None and counter_after != n:
        violations.append('counter_not_restored_by_native_fill')
    if video.kf_stamps != stamps:
        violations.append('keyframe_sensor_timestamps')
    if dynamics:
        for name,array in dynamic_tensors.items():
            if not torch.equal(getattr(dynamics,name),array):
                violations.append('dynamics.'+name)
        if dynamics.updates != dynamic_updates or dynamics.last_stats != dynamic_stats:
            violations.append('dynamics.update_metadata')
        for name,cache in dynamic_caches.items():
            now = getattr(dynamics,name)
            if list(now) != list(cache) or any(not torch.equal(now[key],array) for key,array in cache.items()):
                violations.append('dynamics.'+name)
    if getattr(getattr(slam,'gs',None),'gaussians',None) is not gaussian_model:
        violations.append('gaussians.model_identity')
    for name,array in gaussian_tensors.items():
        if not torch.equal(getattr(gaussian_model,name),array):
            violations.append('gaussians.'+name)
    if violations:
        raise RuntimeError('native current-pose query mutated retained state: ' + ', '.join(violations)) from failure
    if failure is not None:
        raise failure
    if result.shape != (4,4) or not np.isfinite(result).all():
        raise FloatingPointError('native current-pose fill is nonfinite')
    return result,dict(current_pose_filler_wall_s=time.monotonic()-started,
        current_pose_filler_native_and_restore_wall_s=query_wall_s,
        current_pose_filler_guard_setup_wall_s=guard_setup_s,
        current_pose_filler_visual_ba_steps=video.solver_stats['visual_ba_steps']-ba_before,
        retained_state_bitwise_unchanged=True, restored_native_disps_up_cache=cache_changed,
        scratch_slot_restored=True, query_source_index=source_index,
        gaussian_guard_present=gaussian_model is not None)


def _batched_joint_arrays(video, count, se3):
    """Materialize actual native contents once per field; no dirty-bit shortcut."""
    import torch
    def cpu(value):
        return value.detach().cpu().numpy()
    return dict(poses=cpu(se3(video.poses[:count]).inv().matrix()),
        disparities=cpu(video.disps[:count]),
        rgb=cpu(video.images[:count, :, ::8, ::8].permute(0, 2, 3, 1)),
        intrinsics=cpu(video.intrinsics[:count]),
        weights=cpu(video.dynamics.weights(torch.arange(count, device=video.poses.device), mapping=True)),
        observed=cpu(video.dynamics.observed[:count]), timestamps=cpu(video.tstamp[:count]))


class NativeWorker:
    def __init__(self):
        self.history = self.slam = self.output = None
        self._frontend_pose_owner = threading.get_ident()
        self._frontend_pose = None
        self._frontend_pose_ingested = False
        self.revision = 0
        self.previous_ids = set()
        self.payloads = {}
        self.last_snapshot = None
        self.failed = False
        self.tracked_source_indices = set()
        self.preset,self.online_gaussian_mapping,self.profile_stages = 'activebench_sync_v1',True,False
        self.gs_export_timing = gs_export_timing_enabled()
        self._gs_timing_batch_index = 0
        self._gs_timing_current = self._gs_timing_batch = None
        self.rgb_support = RgbSupport()
        self.recovery = RecoveryProbe()
        self.received_source_ids_delta = []
        self.motion_admission_policy = 'none'
        self.publication_mode = 'legacy_snapshots_v1'
        self.content_audit_policy = 'full'
        self.persistence_policy = 'per_publication'
        self.rgb_timing_policy = 'uniform_10hz_v1'
        self.rgb_queue_policy = 'fifo'
        self.max_rgb_inventory = 1200
        self.motion_policy = 'none'
        self.publish_surface_depth = False
        self.completed_joint_receipts = {}
        self.last_completed_pose_time_s = None
        self.joint_publisher = None
        self.config = {'Tracking': {'motion_filter': {'admission_support_policy': 'none'}}}
        self.post_metric_settings = None
        self.rgb_bridge_interval_s = 1.
        self.rgb_bridge_max_rotation_rad = None
        self.rgb_bridge_stationary_hop = False
        self.rgb_bridge_input_hole_hop = False
        self.post_metric_previous_completed = None
        self.post_metric_report = None
        self.shared_surface = False
        self.acquisition_deadline_monotonic_s = None
        self.last_surface_export = None
        self._committed_surface_cache = None
        self.shared_export_report = None
        self.surface_export_sealed = False

    def register_frontend_pose_sink(self, *, policy, sink, frontend_phase_policy='final_only_v1', early_admission=None):
        from native_inertial_base import FRONTEND_POLICY, FRONTEND_PHASE_POLICIES, calibration_hash, settings, require
        require(policy == FRONTEND_POLICY and callable(sink), 'unsupported frontend pose registration')
        require(frontend_phase_policy in FRONTEND_PHASE_POLICIES
                and (early_admission is None if frontend_phase_policy == 'final_only_v1' else callable(early_admission)),
                'invalid first VI phase registration')
        if frontend_phase_policy != 'final_only_v1':
            require(self.post_metric_settings is not None
                    and self.post_metric_settings.policy == 'completed_balanced_v1',
                    'first VI phase requires the completed-balanced schedule')
        require(threading.get_ident() == self._frontend_pose_owner and self._frontend_pose is None,
                'duplicate or wrong-owner frontend pose registration')
        require(self.history is not None and not self.failed and self.slam is None and not self._frontend_pose_ingested
                and not self.history.frames and not self.tracked_source_indices,
                'frontend pose registration must precede first ingest')
        require(self.publication_mode == 'joint_components_v1' and self.shared_surface
                and self.preset == 'activebench_sync_v1' and not self.fill_current_pose
                and not self.config['Tracking']['pgba']['active'] and not self.config['Training']['parallel'],
                'frontend pose registration requires qualified shared owner')
        calibration, _ = settings(self)
        require(calibration_hash(calibration) == getattr(self, '_inertial_calibration_sha256', None),
                'frontend pose registration requires completed inertial export')
        persistence_policy = getattr(self, 'persistence_policy', 'per_publication')
        require(type(persistence_policy) is str and persistence_policy in ('per_publication', 'end_of_run')
                and persistence_policy == self.joint_publisher.persistence_policy,
                'frontend persistence policy differs from initialized publisher')
        # Beside the joint-state root (in RAM with shared_memory_v1; archived at close).
        publication_root = getattr(self.joint_publisher, 'root', None)
        root = ((Path(publication_root).parent if publication_root is not None else Path(self.output))
                / 'frontend_pose_commits').absolute()
        require(not root.exists() and root == root.resolve(), 'frontend pose commit root already exists or aliases')
        root.mkdir()
        self._frontend_pose = dict(root=root, revision=0, sink=sink, active=False, persistence_policy=persistence_policy)
        if frontend_phase_policy != 'final_only_v1':
            self._frontend_pose.update(frontend_phase_policy=frontend_phase_policy, early_admission=early_admission)
        episode = self.joint_publisher.episode_id
        ack = dict(schema='activebench_frontend_pose_registration_v1', policy=policy,
            episode_id=episode, native_pid=os.getpid(), estimator_instance_id=episode+':native:'+str(os.getpid()),
            commit_root=str(root))
        if persistence_policy != 'per_publication': ack['persistence_policy'] = persistence_policy
        if frontend_phase_policy != 'final_only_v1': ack['frontend_phase_policy'] = frontend_phase_policy
        return ack

    def _commit_first_vi_phase(self, all_frames, frame, imus, phase_entry):
        """One owner, one real phase boundary; the receipt spans the actual sink."""
        from native_inertial_base import require, canonical
        started = time.monotonic()
        state = self._frontend_pose
        require(threading.get_ident() == self._frontend_pose_owner and state is not None
                and not state['active'] and state.get('frontend_phase_policy') in
                ('first_vi_phase_probe_v1','first_vi_phase_v1'), 'invalid first VI phase owner/registration')
        revision_before = state['revision']
        event = dict(event='frontend_first_phase_callback', episode_id=self.joint_publisher.episode_id,
            estimator_instance_id=self.joint_publisher.episode_id+':native:'+str(os.getpid()),
            estimator_gauge_generation=self.slam.video.dynamics_geometry_generation,
            input_source_id=frame['source_id'], input_source_index=frame['source_index'], input_time_s=frame['time'],
            frontend_phase_policy=state['frontend_phase_policy'], target_joint_revision=self.joint_publisher.revision+1,
            outcome='failed', reason=None, commit_reference=None, phase_receipt=None,
            hook_started_monotonic_s=started)
        try:
            admitted = state['early_admission']()
            require(type(admitted) is bool, 'first VI phase admission must be Boolean')
            if not admitted:
                event.update(outcome='skipped', reason='no_current_host_admission')
                return
            import native_post_metric as post_metric
            trace = post_metric._state(self.slam.video)
            if trace is None or not trace['entry'].active:
                event.update(outcome='skipped', reason='no_previous_metric_completed_proof')
                return
            result = self._commit_frontend_pose(all_frames, frame, imus, phase_entry=phase_entry, phase_event=event)
            require(result is not None, 'qualified first VI phase produced no tuple')
            reference, response, receipt = result
            event.update(commit_reference=reference, phase_receipt=receipt,
                outcome=response['status'] if response['status'] != 'abstained' else 'skipped',
                reason=response.get('reason'))
        except BaseException as error:
            event['reason'] = type(error).__name__+': '+str(error)
            raise
        finally:
            event['hook_completed_monotonic_s'] = time.monotonic()
            if event['commit_reference'] is None and state['revision'] > revision_before:
                path = state['root']/('%08d.json' % state['revision'])
                event['commit_reference'] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    commit_revision=state['revision'])
            row = canonical(event)
            require(len(row.encode()) <= 16384, 'first VI phase event exceeds bound')
            with (Path(self.output)/'frontend-phase-events.jsonl').open('a') as stream:
                stream.write(row+'\n'); stream.flush()

    def _commit_frontend_pose(self, all_frames, frame, imus, *, phase_entry=None, phase_event=None):
        from native_inertial_base import frontend_pose_record, persist_frontend_pose, persist_frontend_local_observation, detached, require
        require(threading.get_ident() == self._frontend_pose_owner and not self._frontend_pose['active'],
                'wrong-owner or reentrant frontend pose commit')
        video = self.slam.video
        require(self.shared_surface and self.preset == 'activebench_sync_v1'
                and self.publication_mode == 'joint_components_v1' and self.online_gaussian_mapping
                and not self.fill_current_pose and not self.slam.pgba and not self.slam._gs_parallel
                and self.slam.gsmapping and self.slam.args.gsmapping, 'frontend pose live mode changed')
        n = video.counter.value
        if not video.IMU_initialized or video.solver_stats['inertial_ba_steps'] <= 0 or not n:
            return
        from lietorch import SE3
        self._frontend_pose['active'] = True
        try:
            capture_started = time.monotonic()
            receipt = None
            if phase_entry is not None:
                from native_inertial_base import first_vi_phase_receipt
                receipt = first_vi_phase_receipt(self, frame, phase_entry, capture_started)
                phase_event['phase_receipt'] = receipt
            arrays = [detached(value[:n]) for value in (video.poses, video.velos_w, video.biass_w, video.tstamp)]
            current = detached(SE3(video.poses[n-1]).inv().matrix())
            record = frontend_pose_record(self, all_frames, frame, imus, arrays, current)
            if receipt is not None:
                record.update(boundary='first_vi_phase_complete_before_culling', phase_receipt=receipt)
            from native_joint_state import disparity_depth
            import torch
            k = n - 1
            depth, valid = disparity_depth(detached(video.disps[k]), self.depth_validity_policy)
            local = dict(pose_c2w_cv=current,
                prepared_rgb=detached(video.images[k, :, ::8, ::8].permute(1, 2, 0)),
                depth=depth, depth_valid=valid,
                static_weight=detached(video.dynamics.weights(
                    torch.tensor([k], device=video.poses.device), mapping=True)[0]),
                intrinsics_px=detached(video.intrinsics[k]))
            observed = bool(video.dynamics.observed[k].item())
            capture_completed = time.monotonic()
            record['local_observation'] = persist_frontend_local_observation(
                self._frontend_pose, record, local, observed, self.depth_validity_policy,
                [video.wd, video.ht], capture_started, capture_completed)
            record['cpu_completed_monotonic_s'] = time.monotonic()
            if receipt is None:
                persist_frontend_pose(self._frontend_pose, record)
            else:
                reference, response = persist_frontend_pose(self._frontend_pose, record, return_result=True)
                return reference, response, receipt
        finally:
            self._frontend_pose['active'] = False

    def init(self, request):
        if self.history is not None:
            raise ValueError('worker already initialized')
        calibration = validate_calibration(request['calibration'], request.get('replay_legacy_imu', False))
        self.preset = request.get('preset', 'activebench_sync_v1')
        self.online_gaussian_mapping = online_mapping(self.preset)
        self.publication_mode = request.get('publication_mode', 'legacy_snapshots_v1')
        if self.publication_mode not in PUBLICATION_MODES:
            raise ValueError('unsupported publication_mode')
        joint = self.publication_mode == 'joint_components_v1'
        self.persistence_policy = request.get('persistence_policy', 'per_publication')
        if (type(self.persistence_policy) is not str or self.persistence_policy not in ('per_publication', 'end_of_run')
                or self.persistence_policy != 'per_publication' and not joint):
            raise ValueError('unsupported persistence policy/publication mode')
        self.content_audit_policy = request.get('content_audit_policy', 'full')
        if self.content_audit_policy not in ('full', 'content_once', 'shared_memory_v1') or self.content_audit_policy != 'full' and not joint:
            raise ValueError('unsupported content audit policy/publication mode')
        self.depth_validity_policy = request.get('depth_validity_policy', 'strict_positive_v1')
        if self.depth_validity_policy not in ('strict_positive_v1', 'native_zero_disparity_unknown_v1', 'native_solver_bounds_unknown') or self.depth_validity_policy != 'strict_positive_v1' and not joint:
            raise ValueError('unsupported depth validity policy/publication mode')
        self.rgb_timing_policy = request.get('rgb_timing_policy', 'uniform_10hz_v1')
        self.rgb_queue_policy = request.get('rgb_queue_policy', 'fifo')
        inventory = request.get('max_rgb_inventory', 1200)
        if type(inventory) is not int or not 1 <= inventory <= 3000:
            raise ValueError('max_rgb_inventory must be an integer in [1,3000]')
        self.max_rgb_inventory = max(1200, inventory)
        if self.max_rgb_inventory > 1200 and (not joint or self.rgb_queue_policy != 'latest_after_metric_init_v1'):
            raise ValueError('expanded RGB inventory requires latest joint policy')
        self.motion_policy = request.get('motion_policy', 'none')
        if self.motion_policy not in ('none', 'motion_gated_after_planning_v1'):
            raise ValueError('unsupported motion policy')
        if self.motion_policy != 'none' and (not joint or self.rgb_queue_policy != 'latest_after_metric_init_v1'):
            raise ValueError('motion gating requires latest joint mode')
        if self.rgb_queue_policy not in ('fifo', 'latest_after_metric_init_v1'):
            raise ValueError('unsupported RGB queue policy')
        if self.rgb_queue_policy != 'fifo' and (not joint or request.get('rgb_support_policy', 'none') != 'none'):
            raise ValueError('latest RGB requires joint mode without RGB support filtering')
        from native_frame_selection import LatestRgbSelection
        self.latest_selection = LatestRgbSelection()
        if self.rgb_timing_policy not in RGB_TIMING_POLICIES:
            raise ValueError('unsupported RGB timing policy')
        if self.rgb_timing_policy != 'uniform_10hz_v1' and (not joint
                or calibration.get('synthesis') != 'causal_delayed_centered_v2'
                or calibration.get('config', {}).get('frequency') != 100
                or request.get('replay_legacy_imu', False)):
            raise ValueError('actual exposure requires sensor-only delayed joint mode')
        if joint:
            if self.preset not in PRESETS or request.get('fill_current_pose', False) is not False:
                raise ValueError('joint mode requires a synchronous preset and fill_current_pose=False')
            episode_id = request.get('episode_id')
            if not isinstance(episode_id, str) or not episode_id.strip():
                raise ValueError('joint mode requires nonempty episode_id')
        self.profile_stages = bool(request.get('profile_stages', False))
        if self.gs_export_timing and self.profile_stages:
            raise ValueError('GS/export host timing is incompatible with profile_stages synchronization')
        self.rgb_support = RgbSupport(request.get('rgb_support_policy','none'))
        self.motion_admission_policy = request.get('motion_admission_policy', 'none')
        if self.motion_admission_policy not in MOTION_ADMISSION_POLICIES:
            raise ValueError('unsupported motion_admission_policy: ' + str(self.motion_admission_policy))
        self.output = Path(request['output_dir']).resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.history = SensorHistory(calibration, self.rgb_timing_policy)
        self.legacy = bool(request.get('replay_legacy_imu', False))
        self.fill_current_pose = bool(request.get('fill_current_pose', not joint))
        self.buffer, self.seed = int(request.get('buffer', 1024)), int(request.get('seed', 0))
        if self.buffer < 32:
            raise ValueError('native buffer must be >=32')
        import yaml
        from reconstruct import load_config
        self.config = motion_admission_config(synchronous_config(load_config(request.get('config_path') or ROOT / 'config/iphone_omnidata_paper_online.yaml'), calibration), self.motion_admission_policy)
        self.shared_surface = self.config.get('Mapping', {}).get('shared_surface', False)
        # Mapping.local_updates publishes changed birth-source blocks (native_surface_blocks).
        self.surface_blocks = None
        if self.config.get('Mapping', {}).get('local_updates', False) is True:
            if not self.shared_surface:
                raise ValueError('Mapping.local_updates requires the shared surface')
            self.surface_blocks = True
        if type(self.shared_surface) is not bool or joint and self.shared_surface != self.online_gaussian_mapping:
            raise ValueError('joint Gaussian preset and shared-surface recipe must agree')
        # Mapping.publish_surface_depth (2026-11-08): each keyframe's MoGe surface depth, as mapped, joins the
        # joint-state components (native_joint_state.SURFACE_COMPONENTS); joint shared-surface publication only.
        self.publish_surface_depth = self.config.get('Mapping', {}).get('publish_surface_depth', False)
        if self.publish_surface_depth is not False and (self.publish_surface_depth is not True or not joint or not self.shared_surface):
            raise ValueError('Mapping.publish_surface_depth requires the joint shared-surface publication')
        from native_post_metric import validate_config
        self.post_metric_settings = validate_config(self.config)
        # throughput_v1 (2026-11-05): Publication.per_batch (see publication_policy).
        self.publication_policy = publication_policy(self.config)
        if self.post_metric_settings is not None and (
                not joint or self.motion_policy != 'none' or self.profile_stages
                or self.rgb_support.policy != 'none' or self.motion_admission_policy != 'none'):
            raise ValueError('completed-state postmetric variant requires unprofiled sensor-only joint frontend')
        self.rgb_bridge_interval_s = (self.post_metric_settings.gap_threshold_s
            if self.shared_surface and self.post_metric_settings is not None else 1.)
        # Optional wider bridge than the keyframe cadence: while flying, bridging
        # every 1 s gap doubled per-batch work and kept the newest frame queued.
        bridge = self.config['Tracking']['motion_filter'].get('rgb_bridge_interval_s')
        if bridge is not None:
            self.rgb_bridge_interval_s = float(bridge)
        rotation = self.config['Tracking']['motion_filter'].get('rgb_bridge_max_rotation_deg')
        self.rgb_bridge_max_rotation_rad = None if rotation is None else math.radians(float(rotation))
        hop = self.config['Tracking']['motion_filter'].get('rgb_bridge_stationary_hop', False)
        if type(hop) is not bool:
            raise ValueError('Tracking.motion_filter.rgb_bridge_stationary_hop must be Boolean')
        self.rgb_bridge_stationary_hop = hop
        # Opt-in: an input hole longer than the bridge interval continues from the next
        # exposure instead of leaving every later latest batch unbridgeable.
        hole = self.config['Tracking']['motion_filter'].get('rgb_bridge_input_hole_hop', False)
        if type(hole) is not bool:
            raise ValueError('Tracking.motion_filter.rgb_bridge_input_hole_hop must be Boolean')
        self.rgb_bridge_input_hole_hop = hole
        if joint:
            from native_joint_state import ComponentPublisher, shared_memory_root
            # shared_memory_v1: publications in RAM (tmpfs); the run's archive is written at close.
            publication_root = (shared_memory_root(episode_id) if self.content_audit_policy == 'shared_memory_v1'
                                else self.output / 'joint_state')
            self.joint_publisher = ComponentPublisher(publication_root, episode_id,
                depth_validity_policy=self.depth_validity_policy, gaussian_surface=self.shared_surface,
                content_audit_policy=self.content_audit_policy, persistence_policy=self.persistence_policy,
                **({'surface_depth': True} if self.publish_surface_depth else {}))
        self.config_path = self.output / 'effective_config.yaml'
        self.config_path.write_text(yaml.safe_dump(self.config, sort_keys=False))
        (self.output / 'calibration.json').write_text(json.dumps(calibration, indent=2))
        settings = dict(preset=self.preset, online_gaussian_mapping=self.online_gaussian_mapping,
            profile_stages=self.profile_stages, rgb_support_policy=self.rgb_support.policy,
            motion_admission_policy=self.motion_admission_policy,
            effective_motion_admission_policy=self.config['Tracking']['motion_filter']['admission_support_policy'])
        if joint:
            settings.update(publication_mode=self.publication_mode, episode_id=episode_id,
                            fill_current_pose=False, joint_state_root=str(self.joint_publisher.root),
                            content_audit_policy=self.content_audit_policy)
            if self.shared_surface:
                settings['rgb_bridge_interval_s'] = self.rgb_bridge_interval_s
                if self.rgb_bridge_max_rotation_rad is not None:
                    settings['rgb_bridge_max_rotation_rad'] = self.rgb_bridge_max_rotation_rad
                if self.rgb_bridge_stationary_hop:
                    settings['rgb_bridge_stationary_hop'] = True
                if self.rgb_bridge_input_hole_hop:
                    settings['rgb_bridge_input_hole_hop'] = True
        if getattr(self, 'persistence_policy', 'per_publication') != 'per_publication':
            settings['persistence_policy'] = self.persistence_policy
        if self.rgb_timing_policy != 'uniform_10hz_v1':
            settings['rgb_timing_policy'] = self.rgb_timing_policy
        if self.rgb_queue_policy != 'fifo':
            settings['rgb_queue_policy'] = self.rgb_queue_policy
        if self.max_rgb_inventory > 1200:
            settings['max_rgb_inventory'] = self.max_rgb_inventory
        if self.motion_policy != 'none':
            settings['motion_policy'] = self.motion_policy
        if self.depth_validity_policy != 'strict_positive_v1':
            settings.update(depth_validity_policy=self.depth_validity_policy, component_schema='raum_joint_components_v2', capabilities={'estimated_valid_depth_mask_v1': True})
        (self.output / 'worker_settings.json').write_text(json.dumps(settings, indent=2))
        sys.path.insert(0, str(ROOT / 'estimator'))
        os.chdir(ROOT)
        import torch
        torch.multiprocessing.set_start_method('spawn', force=True)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        self.prewarmed = None
        if request.get('prewarm', True):
            from streaming.prewarm import prepare_models
            self.prewarmed = prepare_models(self.config, ROOT)
        torch.cuda.synchronize()
        result = dict(preset=self.preset, online_gaussian_mapping=self.online_gaussian_mapping,
                    profile_stages=self.profile_stages, output_dir=str(self.output), pgba=False,
                    pgba_synchronous=bool(self.config.get('Tracking', {}).get('pgba', {}).get('synchronous', False)),
                    parallel_mapping=False, replay_legacy_imu=self.legacy,
                    final_optimization=False, setup_prewarmed=self.prewarmed is not None,
                    fill_current_pose=self.fill_current_pose,rgb_support_policy=self.rgb_support.policy,
                    motion_admission_policy=self.motion_admission_policy,
                    effective_motion_admission_policy=self.config['Tracking']['motion_filter']['admission_support_policy'])
        if joint:
            result.update(publication_mode=self.publication_mode, episode_id=episode_id,
                          joint_state_root=str(self.joint_publisher.root),
                          content_audit_policy=self.content_audit_policy)
            if self.shared_surface:
                result['rgb_bridge_interval_s'] = self.rgb_bridge_interval_s
                if self.rgb_bridge_max_rotation_rad is not None:
                    result['rgb_bridge_max_rotation_rad'] = self.rgb_bridge_max_rotation_rad
                if self.rgb_bridge_stationary_hop:
                    result['rgb_bridge_stationary_hop'] = True
                if self.rgb_bridge_input_hole_hop:
                    result['rgb_bridge_input_hole_hop'] = True
        if getattr(self, 'persistence_policy', 'per_publication') != 'per_publication':
            result['persistence_policy'] = self.persistence_policy
        if self.depth_validity_policy != 'strict_positive_v1':
            result.update(depth_validity_policy=self.depth_validity_policy, component_schema='raum_joint_components_v2', capabilities={'estimated_valid_depth_mask_v1': True})
        if self.rgb_timing_policy != 'uniform_10hz_v1':
            result['rgb_timing_policy'] = self.rgb_timing_policy
        if self.rgb_queue_policy != 'fifo':
            result['rgb_queue_policy'] = self.rgb_queue_policy
        if self.max_rgb_inventory > 1200:
            result['max_rgb_inventory'] = self.max_rgb_inventory
        if self.motion_policy != 'none':
            result['motion_policy'] = self.motion_policy
        return result

    def motion_admission_report(self):
        effective = self.config['Tracking']['motion_filter']['admission_support_policy']
        if effective != self.motion_admission_policy:
            raise ValueError('requested/effective motion admission policy mismatch')
        if self.slam is None:
            return empty_motion_admission(effective)
        if self.slam.filterx.admission_support_policy != effective:
            raise ValueError('effective/native motion admission policy mismatch')
        report = self.slam.filterx.admission_report()
        if report['frames_seen_total'] != len(self.tracked_source_indices):
            raise ValueError('motion admission tracking/input accounting mismatch')
        return report

    def measured(self, name, function, *args, **kwargs):
        return self.profiler.run(name,function,*args,**kwargs) if self.profile_stages else function(*args,**kwargs)

    def attach_stage_observers(self):
        if not self.profile_stages:
            return
        def wrap(owner, attribute, stage):
            native = getattr(owner,attribute)
            setattr(owner,attribute,ProfiledCallable(native,
                lambda function,*args,**kwargs:self.measured(stage,function,*args,**kwargs)))
        wrap(self.slam.filterx,'track','motion_filter')
        wrap(self.slam.filterx,'prior_extractor','monocular_priors')
        wrap(self.slam,'frontend','frontend')
        wrap(self.slam,'call_gs','GS_dispatch')
        if getattr(self.slam,'gs',None) is not None:
            wrap(self.slam.gs,'process_track_data','GS_mapping')
        if self.slam.video.dynamics is not None:
            wrap(self.slam.video.dynamics,'_encode','FiT3D_encode')
            wrap(self.slam.video.dynamics,'update','uncertainty_update')

    def ingest(self, request):
        if self.publication_mode == 'joint_components_v1':
            return self.ingest_joint(request)
        return self._ingest(request)

    def ingest_joint(self, request):
        if self.publication_mode != 'joint_components_v1' or self.joint_publisher is None:
            raise ValueError('ingest_joint requires initialized joint publication mode')
        try:
            return self._ingest(request, joint=True)
        except Exception:
            self.failed = True
            raise

    def _gs_timing_append(self, row):
        started = time.monotonic()
        payload = json.dumps(row, allow_nan=False, separators=(',', ':'))
        if len(payload.encode()) > 32768:
            raise ValueError('GS/export timing row exceeds bound')
        with (self.output / 'gs-export-timing.jsonl').open('a') as stream:
            stream.write(payload+'\n'); stream.flush()
        return dict(start=started, end=time.monotonic())

    def _ingest(self, request, joint=False):
        if not getattr(self, 'gs_export_timing', False):
            return self._ingest_impl(request, joint=joint)
        batch = dict(schema='activebench_gs_export_batch_host_timing_v1', kind='batch',
            episode_id=self.joint_publisher.episode_id if self.joint_publisher is not None else None,
            native_pid=os.getpid(), batch_index=self._gs_timing_batch_index,
            entry_monotonic_s=time.monotonic(), snapshot_time_s=request['snapshot_time_s'],
            original_deadline_monotonic_s=request.get('acquisition_deadline_monotonic_s'),
            selection_request=request.get('selection_request'), selected=[], entered_count=0, outcome='failed', error=None,
            spans={}, record_append_spans=[], self_append_interval='not_self_measured; included in client service')
        self._gs_timing_batch_index += 1
        self._gs_timing_batch = batch
        try:
            result = self._ingest_impl(request, joint=joint)
            batch['outcome'] = 'completed'
            return result
        except BaseException as error:
            batch['error'] = type(error).__name__+': '+str(error)
            raise
        finally:
            batch['native_return_ready_monotonic_s'] = time.monotonic()
            batch['unattempted_selected'] = batch['selected'][batch['entered_count']:]
            self._gs_timing_current = self._gs_timing_batch = None
            if self.slam is not None: self.slam._gs_export_timing = None
            self._gs_timing_append(batch)

    def _ingest_impl(self, request, joint=False):
        self._frontend_pose_ingested = True
        if self.surface_export_sealed:
            raise RuntimeError('shared surface terminal export already sealed estimation')
        if self.history is None or self.failed:
            raise RuntimeError('worker is uninitialized or failed; no automatic retry')
        start = time.monotonic()
        if self.shared_surface and 'acquisition_deadline_monotonic_s' in request:
            deadline = request['acquisition_deadline_monotonic_s']
            if type(deadline) not in (float, int) or not math.isfinite(deadline):
                raise ValueError('invalid acquisition deadline')
            if self.acquisition_deadline_monotonic_s is not None and self.acquisition_deadline_monotonic_s != deadline:
                raise ValueError('acquisition deadline changed')
            self.acquisition_deadline_monotonic_s = float(deadline)
        staged = self.history.stage(request['frames'], request['imu_samples'], request['snapshot_time_s'])
        imus, frames, _, _, promotions = staged
        all_frames = [promotions.get(frame['time'], frame) for frame in self.history.frames] + frames
        epoch = request.get('recovery_epoch_start_s')
        if epoch is not None and self.rgb_support.policy == 'none':
            raise ValueError('recovery metadata requires explicit RGB support policy')
        self.recovery.set_epoch(epoch,request['snapshot_time_s'])
        motion = None
        if joint and self.motion_policy != 'none':
            motion = self.validate_motion_request(request['motion_request'])
            if motion['mode'] == 'stationary_hold':
                if len(all_frames) > self.max_rgb_inventory:
                    raise ValueError(f'stationary history exceeds {self.max_rgb_inventory} exposures')
                _, selection = self.latest_selection.choose(all_frames, imus, self.tracked_source_indices,
                    request['selection_request'], stationary_hold=True, interval_s=self.rgb_bridge_interval_s)
                self.history.commit(staged)
                if self.slam is not None:
                    self.slam.video.imus = imus
                self.latest_selection.complete(selection, all_frames, self.tracked_source_indices)
                selection.update(snapshot_time_s=request['snapshot_time_s'], motion_mode='stationary_hold',
                    previous_tracked_time_s=max((f['time'] for f in all_frames if f['source_index'] in self.tracked_source_indices), default=None),
                    current_tracked_time_s=max((f['time'] for f in all_frames if f['source_index'] in self.tracked_source_indices), default=None),
                    previous_retained_time_s=self.last_completed_pose_time_s,
                    current_retained_time_s=self.last_completed_pose_time_s)
                selection['deliberately_skipped'] = [dict(f,reason=self.latest_selection.skip_reasons[f['source_index']])
                    for f in selection['deliberately_skipped']]
                with (self.output / 'latest-selection.jsonl').open('a') as stream:
                    stream.write(json.dumps(selection, allow_nan=False)+'\n')
                return dict(publications=[], processed_rgb_count=len(self.tracked_source_indices),
                    selection=selection, motion=motion)
        import cv2
        import torch
        from reconstruct import prepare_image
        from estimator import Estimator
        self.profiler = StageProfiler(torch.cuda.synchronize) if self.profile_stages else None
        publications = []
        publications_skipped = []
        selection = None
        try:
            if self.rgb_support.policy != 'none' and not joint:
                for frame in frames:
                    bgr = cv2.imdecode(immutable_rgb_bytes(frame),cv2.IMREAD_COLOR)
                    self.rgb_support.classify(frame,bgr)
            track_frames = [frame for frame in self.history.trackable(all_frames, imus, self.tracked_source_indices)
                            if self.rgb_support.usable(frame)]
            if joint and self.rgb_queue_policy != 'fifo':
                if len(all_frames) > self.max_rgb_inventory:
                    raise ValueError(f'latest RGB history exceeds bounded {self.max_rgb_inventory} exposures')
                track_frames, selection = self.latest_selection.choose(all_frames, imus,
                    self.tracked_source_indices, request['selection_request'], interval_s=self.rgb_bridge_interval_s,
                    max_rotation_rad=self.rgb_bridge_max_rotation_rad, stationary_hop=self.rgb_bridge_stationary_hop,
                    input_hole_hop=self.rgb_bridge_input_hole_hop)
                selection.update(snapshot_time_s=request['snapshot_time_s'],
                    previous_tracked_time_s=max((f['time'] for f in all_frames if f['source_index'] in self.tracked_source_indices), default=None),
                    previous_retained_time_s=(all_frames[int(self.slam.video.tstamp[self.slam.video.counter.value-1].item())]['time']
                        if self.slam is not None and self.slam.video.counter.value else None))
            if self.tracked_source_indices and any(frame['source_index']<=max(self.tracked_source_indices) for frame in track_frames):
                raise ValueError('cannot promote an old visual query behind native tracking watermark')
            if getattr(self, 'gs_export_timing', False):
                self._gs_timing_batch['selected'] = [dict(source_id=f['source_id'],source_index=f['source_index'],time_s=f['time']) for f in track_frames]
            for frame in track_frames:
                timing = None
                if getattr(self, 'gs_export_timing', False):
                    batch = self._gs_timing_batch
                    stages = ('input_prepare','track','motion_filter','frontend','frontend_callback','gs_dispatch',
                        'existing_track_sync','publication','retained_materialization','surface_snapshot',
                        'surface_archive_hash','component_publish','publication_finalize')
                    timing = dict(schema='activebench_gs_export_host_timing_v1', kind='input',
                        episode_id=self.joint_publisher.episode_id if joint else None, native_pid=os.getpid(),
                        batch_index=batch['batch_index'], input_source_id=frame['source_id'],
                        input_source_index=frame['source_index'], input_time_s=frame['time'],
                        selected_position=batch['entered_count'], target_revision=self.joint_publisher.revision+1 if joint else None,
                        completed_revision=None, manifest_sha256=None,
                        original_deadline_monotonic_s=self.acquisition_deadline_monotonic_s,
                        spans={name:dict(start=None,end=None) for name in stages}, missing_reasons={},
                        outcome='failed', error=None, gs_outcome='not_called', surface_reused=None, gs_subspans={})
                    batch['entered_count'] += 1
                    timing['spans']['input_prepare']['start'] = time.monotonic()
                    self._gs_timing_current = timing
                try:
                    if self.post_metric_settings is not None:
                        post_metric_phase_marks = [time.monotonic()]
                    bgr = cv2.imdecode(immutable_rgb_bytes(frame), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError('cannot decode RGB: ' + frame['rgb_path'])
                    if joint and not self.rgb_support.classify(frame, bgr):
                        if timing is not None:
                            timing.update(outcome='completed', input_classification='rgb_support_excluded')
                            timing['spans']['input_prepare']['end'] = time.monotonic()
                        continue
                    native_imus = imus[:int(np.searchsorted(imus[:, 0], frame['time'], side='left'))+1] if joint else imus
                    image, intrinsics = prepare_image(bgr, self.history.calibration['intrinsics_px'])
                    if self.slam is None:
                        args = argparse.Namespace(config=str(self.config_path), imagedir=str(self.output / 'received_rgb'),
                            imus=native_imus, imu_is_si_seconds=True, weights=str(ROOT / 'pretrained_models/droid.pth'),
                            output=str(self.output), buffer=self.buffer, IMU_poseinit_after=20, gsmapping=self.online_gaussian_mapping,
                            droidvis=False, rerunvis=False, rerun_record=False, gsvis=False, gtdepthdir=None,
                            online_surface_only=self.shared_surface, skip_render_eval=True, image_size=list(image.shape[-2:]), prewarmed_models=self.prewarmed)
                        self.slam = self.measured('estimator_construction',Estimator,args)
                        # shared_memory_v1 with block surfaces: device snapshots + per-source
                        # fingerprints; only changed sources are copied to the host and written.
                        self.slam.incremental_surface = (self.content_audit_policy == 'shared_memory_v1'
                            and getattr(self, 'surface_blocks', None) is not None)
                        if self.slam.filterx.admission_support_policy != self.motion_admission_policy:
                            raise ValueError('effective/native motion admission policy mismatch')
                        if self.slam._gs_parallel or self.slam.pgba:
                            raise RuntimeError('background estimator work is forbidden')
                        if joint and not self.shared_surface and (self.slam.gsmapping or self.slam.args.gsmapping or self.online_gaussian_mapping):
                            raise RuntimeError('joint publication requires native Gaussian mapping disabled')
                        if self.post_metric_settings is not None:
                            self.slam.video._activebench_postmetric_episode_id = self.joint_publisher.episode_id
                        self.attach_stage_observers()
                    if list(image.shape[-2:]) != self.slam.args.image_size:
                        raise ValueError('camera image dimensions changed')
                    previous = None
                    before_steps = int(self.slam.video.solver_stats['inertial_ba_steps']) if self.rgb_support.policy!='none' else None
                    if self.rgb_support.policy != 'none' and self.slam.video.counter.value:
                        previous = all_frames[int(self.slam.video.tstamp[self.slam.video.counter.value-1].item())]
                    self.slam.video.imus = native_imus
                    # Publication.per_batch (throughput_v1): a frame that will not publish leaves the committed
                    # revision in force; a surface or diagnostic built after its track is stamped with that
                    # revision (asynchronous surfaces are accepted for earlier revisions by the host).
                    publish_now = joint and (getattr(self, 'publication_policy', 'every_tracked_frame') == 'every_tracked_frame'
                                             or frame is track_frames[-1])
                    next_revision = self.joint_publisher.revision + (1 if publish_now else 0)
                    if self.shared_surface:
                        self.slam.surface_source_lookup = {f['source_index']: dict(source_id=f['source_id'], time_s=f['time'])
                                                           for f in all_frames}
                        self.slam.surface_context = dict(native_revision=next_revision,
                            depth_validity_policy=self.depth_validity_policy,
                            input_source_index=frame['source_index'], input_time_s=frame['time'])
                    dynamics = self.slam.video.dynamics
                    if dynamics is not None and dynamics.config.get('diagnostics', False):
                        dynamics.journal_path = self.output / 'uncertainty_updates.jsonl'
                        dynamics.source_lookup = {f['source_index']: dict(source_id=f['source_id'], time_s=f['time'])
                                                  for f in all_frames}
                        dynamics.context = dict(input_source_index=frame['source_index'],
                            input_source_id=frame['source_id'], input_time_s=frame['time'],
                            publication_revision=next_revision if joint else None)
                    if self.post_metric_settings is not None:
                        from native_post_metric import begin_track
                        self.post_metric_report = None
                        begin_track(self.slam.video, self.post_metric_settings,
                            frame['source_index'], frame['time'], self.post_metric_previous_completed)
                        post_metric_phase_marks.append(time.monotonic())
                    if timing is not None:
                        timing['spans']['input_prepare']['end'] = time.monotonic()
                        timing['spans']['track']['start'] = time.monotonic()
                        self.slam._gs_export_timing = timing
                    if self._frontend_pose is None:
                        self.slam.track(frame['source_index'], frame['time'], image, intrinsics, is_last=False)
                    else:
                        commit = lambda: self._commit_frontend_pose(all_frames, frame, native_imus)
                        if self._frontend_pose.get('frontend_phase_policy', 'final_only_v1') == 'final_only_v1':
                            self.slam.track(frame['source_index'], frame['time'], image, intrinsics, is_last=False,
                                frontend_commit=commit)
                        else:
                            self.slam.track(frame['source_index'], frame['time'], image, intrinsics, is_last=False,
                                frontend_commit=commit, first_phase_commit=lambda phase: self._commit_first_vi_phase(
                                    all_frames, frame, native_imus, phase))
                    if timing is not None: timing['spans']['track']['end'] = time.monotonic()
                    if self.post_metric_settings is not None:
                        post_metric_phase_marks.append(time.monotonic())
                        from native_post_metric import finish_track
                        self.post_metric_report = finish_track(self.slam.video)
                    self.tracked_source_indices.add(frame['source_index'])
                    if previous and self.slam.video.counter.value and int(self.slam.video.tstamp[self.slam.video.counter.value-1].item())==frame['source_index']:
                        excluded_times=[all_frames[index]['time'] for index in self.rgb_support.excluded
                                        if previous['source_index']<index<frame['source_index']]
                        if excluded_times:
                            gap=dict(from_source_id=previous['source_id'],from_time_s=previous['time'],
                                to_source_id=frame['source_id'],to_time_s=frame['time'],gap_s=frame['time']-previous['time'],
                                excluded_rgb_count=len(excluded_times),excluded_time_span_s=[min(excluded_times),max(excluded_times)],
                                excluded_observation_span_s=max(excluded_times)-min(excluded_times),
                                post_gap_inertial_ba_steps_delta=int(self.slam.video.solver_stats['inertial_ba_steps'])-before_steps,
                                post_gap_inertial_ba_steps_total=int(self.slam.video.solver_stats['inertial_ba_steps']),
                                native_3s_admission_guard_bypassed_for_excluded_inputs=frame['time']-previous['time']>3.)
                            self.rgb_support.gaps_delta.append(gap)
                            if self.rgb_support.longest_gap is None or gap['gap_s']>self.rgb_support.longest_gap['gap_s']:
                                self.rgb_support.longest_gap=copy.deepcopy(gap)
                    if joint and not publish_now:
                        # Publication.per_batch last_selected_v1: this frame's joint publication would only have
                        # reached the host as a superseded entry of the same ingest reply; the batch's last
                        # selected frame publishes the state that includes it. The completed-state postmetric
                        # proof records the post-track native state so the next entry check stays truthful.
                        publications_skipped.append(dict(source_id=frame['source_id'], source_index=frame['source_index'],
                            time_s=frame['time'], reason='per_batch_last_selected_v1'))
                        prior = self.post_metric_previous_completed if self.post_metric_settings is not None else None
                        if prior is not None:
                            self.post_metric_previous_completed = dict(prior,
                                tracked_since_commit=int(prior.get('tracked_since_commit', 0)) + 1,
                                entry_inertial_ba_steps=int(self.slam.video.solver_stats['inertial_ba_steps']),
                                entry_metric_initialized=bool(self.slam.video.IMU_initialized))
                    if publish_now:
                        if timing is not None: timing['spans']['existing_track_sync']['start'] = time.monotonic()
                        torch.cuda.synchronize()
                        if timing is not None: timing['spans']['existing_track_sync']['end'] = time.monotonic()
                        if self.post_metric_settings is not None:
                            post_metric_phase_marks.append(time.monotonic())
                            post_metric_receipt = self.publish_joint_completed(all_frames, frame, native_imus)
                            post_metric_phase_marks.append(time.monotonic())
                            intervals = [b-a for a,b in zip(post_metric_phase_marks, post_metric_phase_marks[1:])]
                            post_metric_timing = dict(schema='activebench_postmetric_host_phases_v1',
                                episode_id=self.joint_publisher.episode_id, native_child_pid=os.getpid(),
                                input_source_id=frame['source_id'], input_source_index=frame['source_index'],
                                input_time_s=frame['time'], revision=post_metric_receipt['revision'],
                                manifest_sha256=post_metric_receipt['manifest_sha256'],
                                boundary_monotonic_s=post_metric_phase_marks,
                                pretrack_host_s=intervals[0], track_host_s=intervals[1],
                                posttrack_to_existing_sync_end_host_s=intervals[2], publication_host_s=intervals[3],
                                extra_CUDA_reads=False, extra_CUDA_fences=False,
                                scope='inclusive host boundaries; pretrack includes decode/prepare/construction/entry; not pure BA/kernel')
                            with (self.output / 'postmetric-host-timing.jsonl').open('a') as stream:
                                stream.write(json.dumps(post_metric_timing, allow_nan=False) + '\n')
                            publications.append(post_metric_receipt)
                        else:
                            publications.append(self.publish_joint_completed(all_frames, frame, native_imus))
                    if timing is not None:
                        timing['outcome'] = ('cutoff_tail' if timing['original_deadline_monotonic_s'] is not None
                            and time.monotonic() > timing['original_deadline_monotonic_s'] else 'completed')
                except BaseException as error:
                    if timing is not None: timing['error'] = type(error).__name__+': '+str(error)
                    raise
                finally:
                    if timing is not None:
                        timing['selected_input_completed_monotonic_s'] = time.monotonic()
                        for name, span in timing['spans'].items():
                            if span['start'] is None and name not in timing['missing_reasons']:
                                timing['missing_reasons'][name] = 'not_reached_or_not_applicable'
                        self._gs_timing_batch['record_append_spans'].append(self._gs_timing_append(timing))
                        self._gs_timing_current = None
                        if self.slam is not None: self.slam._gs_export_timing = None
            if getattr(self, 'gs_export_timing', False):
                self._gs_timing_batch['selected_loop_completed_monotonic_s'] = time.monotonic()
            if self.slam is not None and not joint:
                self.slam.video.imus = imus
            if getattr(self, 'gs_export_timing', False):
                self._gs_timing_batch['spans']['existing_final_sync'] = dict(start=time.monotonic(),end=None)
            torch.cuda.synchronize()
            if getattr(self, 'gs_export_timing', False):
                self._gs_timing_batch['spans']['existing_final_sync']['end'] = time.monotonic()
                self._gs_timing_batch['spans']['history_selection_finalize'] = dict(start=time.monotonic(),end=None)
            self.history.commit(staged)
            if joint:
                result = dict(publications=publications, processed_rgb_count=len(self.tracked_source_indices))
                if selection is not None:
                    self.latest_selection.complete(selection, all_frames, self.tracked_source_indices)
                    selection.update(publication_policy=getattr(self, 'publication_policy', 'every_tracked_frame'),
                                     publications_skipped=publications_skipped)
                    selection.update(current_tracked_time_s=max((f['time'] for f in all_frames if f['source_index'] in self.tracked_source_indices), default=None),
                        current_retained_time_s=(all_frames[int(self.slam.video.tstamp[self.slam.video.counter.value-1].item())]['time']
                            if self.slam is not None and self.slam.video.counter.value else None))
                    if motion is not None:
                        selection['motion_mode'] = 'tracking'
                        selection['deliberately_skipped'] = [dict(f,reason=self.latest_selection.skip_reasons[f['source_index']])
                            for f in selection['deliberately_skipped']]
                    with (self.output / 'latest-selection.jsonl').open('a') as stream:
                        stream.write(json.dumps(selection, allow_nan=False) + '\n')
                    result['selection'] = selection
                if motion is not None:
                    motion['native_recomputed'] = bool(track_frames)
                    result['motion'] = motion
                if getattr(self, 'gs_export_timing', False):
                    self._gs_timing_batch['spans']['history_selection_finalize']['end'] = time.monotonic()
                return result
            self.received_source_ids_delta = [frame['source_id'] for frame in frames]
            snapshot = self.measured('snapshot_materialization',self.snapshot,start)
            torch.cuda.synchronize()
            snapshot['timing']['ingest_wall_s'] = time.monotonic() - start
            snapshot['timing']['service_completed_monotonic_s'] = time.monotonic()
            path = self.output / 'snapshots' / ('%08d.json' % self.revision)
            path.parent.mkdir(exist_ok=True)
            if self.profile_stages:
                profile_path = profile_sidecar_path(self.output, self.revision)
                snapshot['timing']['stage_profile_path'] = str(profile_path)
            def write_snapshot():
                with path.open('x') as stream:
                    json.dump(snapshot, stream, allow_nan=False)
            self.measured('snapshot_JSON_serialization',write_snapshot)
            if self.profile_stages:
                with profile_path.open('x') as stream:
                    json.dump(self.profiler.report(),stream,allow_nan=False)
            self.last_snapshot = snapshot
            return dict(snapshot_path=str(path), snapshot_id=snapshot['snapshot_id'],
                        ingest_total_wall_s=time.monotonic()-start,
                        ingest_completed_monotonic_s=time.monotonic())
        except Exception:
            if selection is not None:
                selection.update(outcome='failed', inflight=selection['selected'],
                    completed_track_count=len(self.tracked_source_indices))
                with (self.output / 'latest-selection.jsonl').open('a') as stream:
                    stream.write(json.dumps(selection, allow_nan=False) + '\n')
            self.failed = True
            raise

    def validate_motion_request(self, request):
        if (set(request) != {'schema','mode','native_pin','control_evidence'}
                or request['schema'] != 'raum_motion_gate_request_v1'
                or request['mode'] not in ('tracking','stationary_hold')):
            raise ValueError('invalid motion-gate request')
        result = dict(schema='raum_motion_gate_result_v1', mode=request['mode'],
            native_recomputed=False, validated_native_pin=None)
        evidence = request['control_evidence']
        if (set(evidence) != {'policy','planning_entered','terminal_boundary','last_feedback_id','unresolved_motion_requests','confirmation_anchor'}
                or evidence['policy'] != self.motion_policy or type(evidence['planning_entered']) is not bool):
            raise ValueError('invalid motion control evidence schema')
        if request['mode'] == 'tracking':
            if request['native_pin'] is not None:
                raise ValueError('tracking request cannot claim a held pin')
            return result
        if self.latest_selection.trigger is None:
            raise ValueError('stationary hold lacks completed native ready latch')
        if (evidence['policy'] != self.motion_policy or evidence['planning_entered'] is not True
                or evidence['unresolved_motion_requests'] or evidence['confirmation_anchor'] is None):
            raise ValueError('stationary hold lacks declared control proof')
        pin = request['native_pin']; state = pin['state_ref']
        if set(pin) != {'state_ref','manifest_sha256'} or state['revision'] not in self.completed_joint_receipts:
            raise ValueError('stationary pin was never completed by this native owner')
        completed = self.completed_joint_receipts[state['revision']]
        if completed['manifest_sha256'] != pin['manifest_sha256']:
            raise ValueError('stationary pin differs from original completed native receipt')
        path = Path(state['payload_ref']).resolve(strict=True)
        if path != self.joint_publisher.root / 'manifests' / ('%08d.json' % state['revision']):
            raise ValueError('stationary pin is outside original completed native manifests')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != pin['manifest_sha256']:
            raise ValueError('stationary native manifest hash mismatch')
        metadata = json.loads(data)
        if (metadata['revision'] != state['revision'] or metadata['episode_id'] != self.joint_publisher.episode_id
                or metadata['metric_initialized'] is not True or metadata['finite_state_status'] is not True
                or metadata['inertial_ba_steps'] <= 0 or metadata['current_pose_c2w_cv'] is None
                or metadata['current_pose_kind'] not in ('retained_current','retained_stale')
                or metadata['input_watermark_s'] != state['source_watermark_s']
                or metadata['completed_monotonic_s'] != state['completed_monotonic_s']):
            raise ValueError('stationary pin is not an actual completed ready native state')
        terminal = evidence['terminal_boundary']
        if terminal is not None and metadata['current_pose_time_s'] < terminal['episode_time_s']:
            raise ValueError('stationary pin precedes actual movement terminal boundary')
        result.update(validated_native_pin=dict(revision=state['revision'],manifest_sha256=pin['manifest_sha256']),
            native_pose_origin_time_s=metadata['current_pose_time_s'])
        return result

    def publish_joint_completed(self, all_frames, completed_frame, imus):
        timing = getattr(self, '_gs_timing_current', None)
        if timing is None:
            return self._publish_joint_completed(all_frames, completed_frame, imus)
        timing['spans']['publication']['start'] = time.monotonic()
        try:
            receipt = self._publish_joint_completed(all_frames, completed_frame, imus)
            timing.update(completed_revision=receipt['revision'], manifest_sha256=receipt['manifest_sha256'])
            return receipt
        finally:
            completed = time.monotonic()
            if timing['spans']['publication_finalize']['start'] is not None:
                timing['spans']['publication_finalize']['end'] = completed
            timing['spans']['publication']['end'] = completed

    def _publish_joint_completed(self, all_frames, completed_frame, imus):
        inertial = sys.modules.get('native_inertial_base')
        if (self.content_audit_policy in ('content_once', 'shared_memory_v1') and inertial is not None
                and type(self.joint_publisher) is inertial.InertialPublisher):
            with inertial.CompletedCaptureScope(self, self.joint_publisher) as scope:
                return self._publish_joint_completed_impl(all_frames, completed_frame, imus, _capture_scope=scope)
        return self._publish_joint_completed_impl(all_frames, completed_frame, imus)

    def _publish_joint_completed_impl(self, all_frames, completed_frame, imus, *, _capture_scope=None):
        """CUDA owner detaches one full inventory after a synchronized track.

        content_once batches materialization and compares current content against
        the publisher's immutable last committed inventory. Native state is still
        scanned: tensor version counters cannot prove absence of native BA writes.
        """
        previous_surface = self._committed_surface_cache
        self._committed_surface_cache = None
        committed_surface = None
        import torch
        from lietorch import SE3
        from native_joint_state import BOUNDARY, GAUSSIAN_BOUNDARY, disparity_depth
        slam = self.slam
        shared_surface = getattr(self, 'shared_surface', False)
        if (self.preset != ('activebench_sync_v1' if shared_surface else 'activebench_frontend_only_v1')
                or self.online_gaussian_mapping is not shared_surface
                or self.fill_current_pose or slam.pgba or slam._gs_parallel
                or bool(slam.gsmapping) != shared_surface or bool(slam.args.gsmapping) != shared_surface):
            raise RuntimeError('joint completed-state writer settings changed')
        video = slam.video
        timing = getattr(self, '_gs_timing_current', None)
        if timing is not None: timing['spans']['retained_materialization']['start'] = time.monotonic()
        n = video.counter.value
        if not all(bool(torch.isfinite(array).all()) for array in
                   (video.poses[:n], video.velos_w[:n], video.biass_w[:n])):
            raise FloatingPointError('nonfinite native inertial state')
        def detached(array):
            return array.detach().cpu().numpy().copy()
        initialized = bool(video.IMU_initialized)
        batched = (_batched_joint_arrays(video, n, SE3)
                   if self.content_audit_policy in ('content_once', 'shared_memory_v1') and n else None)
        capture = (_capture_scope.capture(batched['timestamps'], all_frames, completed_frame)
                   if _capture_scope is not None and batched is not None and initialized
                   and video.solver_stats['inertial_ba_steps'] > 0 else None)
        frames = []
        for index in range(n):
            stamp_index = int(batched['timestamps'][index]) if batched is not None else int(video.tstamp[index].item())
            source = all_frames[stamp_index]
            if source['source_index'] not in self.tracked_source_indices:
                raise ValueError('retained keyframe has unprocessed RGB source')
            policy = getattr(self, 'depth_validity_policy', 'strict_positive_v1')
            if batched is None:
                pose = detached(SE3(video.poses[index]).inv().matrix())
                disparity = detached(video.disps[index])
                rgb = detached(video.images[index, :, ::8, ::8].permute(1, 2, 0))
                intrinsics = detached(video.intrinsics[index])
                weight = detached(video.dynamics.weights(torch.tensor([index], device=video.poses.device), mapping=True)[0])
                observed = bool(video.dynamics.observed[index].item())
            else:
                pose, disparity, rgb, intrinsics, weight, observed = (
                    batched[name][index] for name in ('poses', 'disparities', 'rgb', 'intrinsics', 'weights', 'observed'))
                observed = bool(observed)
            depth, depth_valid = disparity_depth(disparity, policy)
            frames.append(dict(source_id=source['source_id'], source_index=source['source_index'],
                time_s=source['time'], image_size=[depth.shape[1], depth.shape[0]],
                prepared_image_size=[video.wd, video.ht],
                depth_kind='native_video_inverse_disparity_camera_z', depth_metric=initialized,
                rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
                uncertainty_observed=observed,
                arrays=dict(pose_c2w_cv=pose, prepared_rgb=rgb, depth=depth,
                            static_weight=weight, intrinsics_px=intrinsics)))
            if policy != 'strict_positive_v1':
                frames[-1]['arrays']['depth_valid'] = depth_valid
            if self.publish_surface_depth:
                # The keyframe's MoGe surface depth as its newest mapping dispatch handed it to the map
                # (estimator._moge_surface_depths, keyed like the MoGe scale cache); a placeholder until one scales it.
                published = video.surface_published.get(stamp_index)
                if published is None:
                    published = (np.zeros(depth.shape, np.float32), np.zeros(depth.shape, bool))
                frames[-1]['arrays'].update(surface_depth=published[0], surface_valid=published[1])
                frames[-1]['surface_depth_state'] = 'pending' if stamp_index not in video.surface_published else 'exact'
        if timing is not None: timing['spans']['retained_materialization']['end'] = time.monotonic()
        current = max(frames, key=lambda frame: frame['time_s']) if frames else None
        current_time = current['time_s'] if current else None
        watermark = completed_frame['time']
        gravity = (np.asarray(video.Rwg) @ np.asarray(video.init_g)).tolist() if initialized and video.Rwg is not None else None
        metadata = dict(worker_preset=self.preset, online_gaussian_mapping=self.online_gaussian_mapping,
            publication_boundary=GAUSSIAN_BOUNDARY if shared_surface else BOUNDARY, completed_monotonic_s=time.monotonic(),
            input_watermark_s=watermark, tracking_watermark_s=watermark,
            imu_watermark_s=float(imus[-1, 0]), metric_initialized=initialized,
            inertial_ba_steps=int(video.solver_stats['inertial_ba_steps']), finite_state_status=True,
            initialization=initialization_metadata(video),
            estimated_gravity_direction=gravity,
            estimator_world_gauge='native_estimated_world_no_GT_orientation',
            current_pose_c2w_cv=current['arrays']['pose_c2w_cv'].tolist() if current else None,
            current_pose_time_s=current_time, current_pose_source_id=current['source_id'] if current else None,
            current_pose_kind=('retained_current' if current_time == watermark else 'retained_stale') if current else 'unavailable',
            processed_rgb_count=len(self.tracked_source_indices), retained_keyframe_count=n,
            pose_filler='disabled_truthful_stale_pose',
            materialization=('batched_CPU_materialization_exact_committed_component_reuse'
                if self.content_audit_policy in ('content_once', 'shared_memory_v1') else
                'full_retained_CPU_copies_and_hashes_component_serialization_reused'),
            content_audit_policy=self.content_audit_policy)
        if getattr(self, 'persistence_policy', 'per_publication') != 'per_publication':
            metadata['persistence_policy'] = self.persistence_policy
        if self.publish_surface_depth:
            from native_joint_state import surface_depth_declaration
            metadata['surface_depth_publication'] = surface_depth_declaration(self.config.get('Mapping', {}))
        if shared_surface:
            metadata.update(estimator_instance_id=self.joint_publisher.episode_id + ':native:' + str(os.getpid()),
                estimator_gauge_generation=video.dynamics_geometry_generation)
            metadata['gaussian_surface'] = None
            latest = getattr(slam, 'latest_surface', None) if getattr(slam, 'async_surface', False) else None
            if getattr(slam, 'async_surface', False) and latest is None:
                pass  # no completed asynchronous transaction yet
            elif initialized and video.solver_stats['inertial_ba_steps'] > 0 and len(slam.gs.gaussians.get_xyz):
                token = getattr(slam, '_surface_content_token', None) if getattr(slam, 'online_surface_only', False) else None
                if latest is not None:
                    token = latest[0]  # the mapping thread's newest completed surface
                reused = token is not None and previous_surface is not None and previous_surface[0] is token
                context = dict(native_revision=self.joint_publisher.revision + 1)
                if timing is not None: timing['surface_reused'] = bool(reused)
                if reused:
                    if timing is not None:
                        timing['missing_reasons']['surface_snapshot'] = 'immutable_surface_artifact_reused'
                        timing['spans']['surface_archive_hash']['start'] = time.monotonic()
                    descriptor = copy.deepcopy(previous_surface[1])
                    if self.content_audit_policy == 'full' and hashlib.sha256(Path(descriptor['path']).read_bytes()).hexdigest() != descriptor['sha256']:
                        raise ValueError('committed Gaussian surface bytes changed')
                    if latest is None:  # an asynchronous surface keeps the revision it was built for
                        descriptor['metadata']['native_context'] = context
                    if timing is not None: timing['spans']['surface_archive_hash']['end'] = time.monotonic()
                else:
                    if timing is not None: timing['spans']['surface_snapshot']['start'] = time.monotonic()
                    incremental = getattr(slam, 'incremental_surface', False)
                    surface = latest[1] if latest is not None else slam.gs.surface_snapshot(
                        native_context=context, **({'device_copy': True} if incremental else {}))
                    if timing is not None:
                        timing['spans']['surface_snapshot']['end'] = time.monotonic()
                        timing['spans']['surface_archive_hash']['start'] = time.monotonic()
                    if getattr(self, 'surface_blocks', None) is not None:
                        if self.surface_blocks is True:
                            from native_surface_blocks import SurfaceBlockWriter
                            self.surface_blocks = SurfaceBlockWriter(self.joint_publisher.root,
                                fsync=getattr(self, 'persistence_policy', 'per_publication') == 'per_publication',
                                shared_memory=self.content_audit_policy == 'shared_memory_v1')
                        written = (self.surface_blocks.write_device(self.joint_publisher.revision + 1, surface)
                                   if 'device' in surface else
                                   self.surface_blocks.write(self.joint_publisher.revision + 1, surface['arrays']))
                        descriptor = dict(path=written['path'], sha256=written['sha256'],
                            metadata=dict(surface['metadata'], surface_format='gaussian_surface_blocks_v1',
                                          surface_blocks=written['stats']))
                    else:
                        if self.content_audit_policy == 'shared_memory_v1':
                            raise ValueError('shared_memory_v1 requires changed-block surfaces (Mapping.local_updates)')
                        directory = self.joint_publisher.root / 'surfaces'
                        directory.mkdir(exist_ok=True)
                        path = directory / ('%08d.npz' % (self.joint_publisher.revision + 1))
                        with path.open('xb') as stream:
                            np.savez(stream, **surface['arrays'])
                            stream.flush()
                            if getattr(self, 'persistence_policy', 'per_publication') == 'per_publication':
                                os.fsync(stream.fileno())
                        descriptor = dict(path=str(path),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), metadata=surface['metadata'])
                    if timing is not None: timing['spans']['surface_archive_hash']['end'] = time.monotonic()
                metadata['gaussian_surface'] = descriptor
                if getattr(slam, 'online_surface_only', False):
                    metadata['surface_publication'] = dict(reused_artifact=bool(reused),
                        prepared_monotonic_s=time.monotonic())
                if token is not None:
                    committed_surface = (token, copy.deepcopy(descriptor))
        if video.dynamics.config.get('diagnostics', False):
            last_update = video.dynamics.last_diagnostic or {}
            metadata['uncertainty_diagnostics'] = dict(
                journal_path=str(video.dynamics.journal_path),
                completed_update_count=video.dynamics.diagnostic_count,
                last_update={key: copy.deepcopy(last_update[key]) for key in (
                    'update_id', 'phase', 'geometry_generation', 'geometry_revision',
                    'started_monotonic_s', 'completed_monotonic_s', 'edge_count',
                    'status', 'skip_reason') if key in last_update})
        if hasattr(video, 'keyframe_coverage'):
            metadata['keyframe_coverage'] = copy.deepcopy(video.keyframe_coverage)
        if self.config['Tracking']['motion_filter'].get('post_metric_temporal_policy', 'native_3s_v1') == 'post_metric_1s_v1':
            admission = self.motion_admission_report()
            last = admission.get('last')
            if (not isinstance(last, dict) or last.get('input_source_index') != completed_frame['source_index']
                    or last.get('input_time_s') != watermark
                    or admission.get('post_metric_temporal', {}).get('policy') != 'post_metric_1s_v1'):
                raise ValueError('joint temporal admission/completed source identity mismatch')
            metadata['motion_admission'] = admission
        elif self.post_metric_settings is not None:
            admission = self.motion_admission_report()
            report = self.post_metric_report
            cadence = self.config['Tracking']['motion_filter']['post_metric_temporal_policy']
            last = admission.get('last')
            if (not isinstance(last, dict) or last.get('input_source_index') != completed_frame['source_index']
                    or last.get('input_time_s') != watermark
                    or admission.get('post_metric_temporal', {}).get('policy') != cadence
                    or not isinstance(report, dict)
                    or report.get('schema') != 'activebench_postmetric_schedule_v1'
                    or report.get('input_source_index') != completed_frame['source_index']
                    or report.get('input_time_s') != watermark
                    or report.get('cadence_policy') != cadence
                    or report.get('policy') != self.config['Tracking']['post_metric_backend_policy']
                    or report.get('inertial_ba_steps_after') != metadata['inertial_ba_steps']
                    or report.get('previous_completed_proof') != self.post_metric_previous_completed):
                raise ValueError('completed-state postmetric/current publication binding mismatch')
            metadata['motion_admission'] = admission
            metadata['post_metric_backend'] = copy.deepcopy(report)
        if timing is not None:
            timing['retained_keyframe_count'] = n
            timing['current_pose_source_id'] = metadata['current_pose_source_id']
            timing['current_pose_time_s'] = metadata['current_pose_time_s']
            timing['native_input_watermark_s'] = metadata['input_watermark_s']
            timing['metric_initialized'] = metadata['metric_initialized']
            timing['inertial_ba_steps'] = metadata['inertial_ba_steps']
            timing['spans']['component_publish']['start'] = time.monotonic()
        receipt = (self.joint_publisher.publish(metadata, frames, _capture=capture) if capture is not None
                   else self.joint_publisher.publish(metadata, frames))
        if timing is not None:
            timing['spans']['component_publish']['end'] = time.monotonic()
            timing['spans']['publication_finalize']['start'] = time.monotonic()
        if shared_surface and metadata.get('gaussian_surface') is not None:
            available = time.monotonic()
            if self.acquisition_deadline_monotonic_s is None or available <= self.acquisition_deadline_monotonic_s:
                self.last_surface_export = dict(descriptor=copy.deepcopy(metadata['gaussian_surface']),
                    publication=copy.deepcopy(receipt), available_monotonic_s=available,
                    source_time_s=watermark, estimator_instance_id=metadata['estimator_instance_id'],
                    estimator_gauge_generation=metadata['estimator_gauge_generation'])
        self.revision = receipt['revision']
        self.last_completed_pose_time_s = metadata['current_pose_time_s']
        if self.motion_policy != 'none':
            self.completed_joint_receipts[self.revision] = dict(manifest_sha256=receipt['manifest_sha256'])
        if self.rgb_queue_policy != 'fifo' and (getattr(self,'depth_validity_policy','strict_positive_v1') == 'strict_positive_v1' or any(np.any(frame['arrays']['depth_valid']) for frame in frames)):
            self.latest_selection.observe_completed(metadata, self.revision)
        if self.post_metric_settings is not None:
            self.post_metric_previous_completed = dict(revision=self.revision,
                manifest_sha256=receipt['manifest_sha256'],
                input_source_index=completed_frame['source_index'], input_time_s=watermark,
                metric_initialized=initialized, finite_state_status=True,
                inertial_ba_steps=metadata['inertial_ba_steps'],
                episode_id=self.joint_publisher.episode_id, native_child_pid=os.getpid(),
                tracked_since_commit=0, entry_inertial_ba_steps=metadata['inertial_ba_steps'],
                entry_metric_initialized=initialized)
        self._committed_surface_cache = committed_surface
        return receipt

    def snapshot(self, started):
        materialization_started = time.monotonic()
        import torch
        from lietorch import SE3
        self.revision += 1
        slam = self.slam
        n = slam.video.counter.value if slam else 0
        frames = []
        inventory = set()
        finite = True
        for i in range(n):
            source = self.history.frames[int(slam.video.tstamp[i].item())]
            pose = SE3(slam.video.poses[i]).inv().matrix().detach().cpu().numpy()
            disp = slam.video.disps[i].detach().cpu().numpy()
            if not np.isfinite(disp).all() or np.any(disp <= 0):
                raise FloatingPointError('nonfinite or nonpositive estimated disparity')
            depth = 1.0 / disp
            rgb = slam.video.images[i, :, ::8, ::8].permute(1, 2, 0).numpy()
            k = slam.video.intrinsics[i].detach().cpu().numpy()
            dynamics = slam.video.dynamics
            weight = dynamics.weights(torch.tensor([i], device='cuda'), mapping=True)[0].detach().cpu().numpy()
            observed = bool(dynamics.observed[i].item())
            if rgb.shape[:2] != depth.shape or weight.shape != depth.shape:
                raise ValueError('native low-resolution RGB/depth/weight grid mismatch')
            arrays = [pose, depth, weight, k]
            if not all(np.isfinite(a).all() for a in arrays):
                raise FloatingPointError('nonfinite retained keyframe payload')
            digest = hashlib.sha256(b''.join(a.tobytes() for a in [*arrays, rgb]) + bytes([observed])).hexdigest()
            sid = source['source_id']
            inventory.add(sid)
            payload = self.payloads.get(sid)
            if payload is None or payload['hash'] != digest:
                directory = self.output / 'keyframes' / ('source_%08d' % source['source_index']) / ('revision_%08d' % self.revision)
                directory.mkdir(parents=True, exist_ok=False)
                paths = {}
                for name, array in [('prepared_rgb', rgb), ('depth', depth), ('static_weight', weight)]:
                    path = directory / (name + '.npy')
                    self.measured('snapshot_array_serialization',np.save,path,array,allow_pickle=False)
                    paths[name + '_path'] = str(path)
                payload = dict(hash=digest, payload_revision=self.revision, **paths)
                self.payloads[sid] = payload
            frames.append(dict(source_id=sid, source_index=source['source_index'], time_s=source['time'],
                pose_c2w_cv=pose.tolist(), intrinsics_px=k.tolist(), image_size=[depth.shape[1], depth.shape[0]],
                prepared_image_size=[slam.video.wd, slam.video.ht],
                depth_kind='native_video_inverse_disparity_camera_z', depth_metric=bool(slam.video.IMU_initialized),
                rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
                uncertainty_observed=observed, **{key:value for key,value in payload.items() if key != 'hash'}))
        if slam:
            finite = all(bool(torch.isfinite(a).all()) for a in [slam.video.poses[:n], slam.video.velos_w[:n], slam.video.biass_w[:n]])
        if not finite:
            raise FloatingPointError('nonfinite native inertial state')
        removed = sorted(self.previous_ids - inventory, key=str)
        self.previous_ids = inventory
        current = frames[-1] if frames else None
        latest_time = self.history.frames[-1]['time'] if self.history.frames else None
        initialized = bool(slam and slam.video.IMU_initialized)
        pose = current['pose_c2w_cv'] if current else None
        pose_time = current['time_s'] if current else None
        pose_kind = ('retained_current' if current and pose_time == latest_time else 'retained_stale') if current else 'unavailable'
        latest = self.history.frames[-1] if self.history.frames else None
        current_usable = self.rgb_support.usable(latest) if latest else None
        filler_timing = {'current_pose_filler_wall_s':0.0}
        if self.fill_current_pose and initialized and current and pose_time != latest_time and current_usable:
            if latest['source_index'] in self.tracked_source_indices:
                image = slam.images[latest['source_index']]
            else:
                import cv2
                from reconstruct import prepare_image
                bgr = cv2.imdecode(immutable_rgb_bytes(latest), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError('cannot decode current query RGB')
                image, _ = prepare_image(bgr, self.history.calibration['intrinsics_px'])
                if list(image.shape[-2:]) != slam.args.image_size:
                    raise ValueError('current query camera dimensions changed')
            estimate, filler_timing = self.measured('filler_query',transactional_pose_query,slam,latest['source_index'],
                image,torch.cuda.synchronize)
            pose, pose_time, pose_kind = estimate.tolist(), latest_time, 'causal_filler_current'
        if current_usable is False:
            pose, pose_time, pose_kind = None,None,'visual_support_unavailable'
        candidate = dict(current,inertial_ba_steps=int(slam.video.solver_stats['inertial_ba_steps'])) if current and initialized else None
        bias = slam.video.biass_w[n-1].detach().cpu().numpy().copy() if candidate and self.recovery.active else None
        recovery = self.measured('recovery_readonly_consistency',self.recovery.evaluate,candidate,bias,
            self.history.imus,self.history.calibration,self.history.watermark,
            bool(current_usable and initialized and pose_time==latest_time))
        support_report = dict(policy=self.rgb_support.policy,current_usable=current_usable,
            received_source_ids_delta=list(self.received_source_ids_delta),
            excluded_source_ids_delta=list(self.rgb_support.excluded_delta),
            excluded_count_total=len(self.rgb_support.excluded),
            accepted_visual_gaps_delta=list(self.rgb_support.gaps_delta),
            longest_accepted_visual_gap=copy.deepcopy(self.rgb_support.longest_gap),
            exclusion_reason='exact_zero_rgb' if self.rgb_support.policy!='none' else None,recovery=recovery)
        self.rgb_support.excluded_delta.clear()
        self.rgb_support.gaps_delta.clear()
        self.received_source_ids_delta.clear()
        gravity = (np.asarray(slam.video.Rwg) @ np.asarray(slam.video.init_g)).tolist() if initialized and slam.video.Rwg is not None else None
        pending = [frame for frame in self.history.pending(self.history.frames,self.history.imus,self.tracked_source_indices)
                   if self.rgb_support.usable(frame)]
        support_report.update(usable_count_total=len(self.history.frames)-len(self.rgb_support.excluded),
            native_processed_count_total=len(self.tracked_source_indices),pending_sensor_count_total=len(pending),
            usable_query_only_count_total=sum(frame['role']=='decision' and self.rgb_support.usable(frame)
                for frame in self.history.frames) if self.history.delayed else 0,
            accounting_rule='received = permanently_excluded + usable; usable = native_processed + pending_sensor + query_only; processed includes native motion-filter rejections')
        tracking_times = [frame['time'] for frame in self.history.frames if frame['source_index'] in self.tracked_source_indices]
        return dict(schema_version=1, preset=self.preset, worker_preset=self.preset,
            online_gaussian_mapping=self.online_gaussian_mapping,profile_stages=self.profile_stages,
            rgb_support=support_report,
            motion_admission=self.motion_admission_report(),
            snapshot_id=self.revision, map_revision=self.revision,
            input_watermark_s=latest_time, snapshot_time_s=self.history.watermark,
            tracking_watermark_s=max(tracking_times) if tracking_times else None,
            imu_watermark_s=float(self.history.imus[-1, 0]),
            current_pose_c2w_cv=pose, current_pose_time_s=pose_time, current_pose_kind=pose_kind,
            metric_initialized=initialized, inertial_ba_steps=int(slam.video.solver_stats['inertial_ba_steps']) if slam else 0,
            initialization=initialization_metadata(slam.video) if slam else dict(status='pending', attempts=0, last_attempt=None, next_attempt_after_s=None),
            image_size=current['image_size'] if current else None, intrinsics_px=current['intrinsics_px'] if current else None,
            prepared_image_size=current['prepared_image_size'] if current else None,
            estimated_gravity_direction=gravity, estimator_world_gauge='native_estimated_world_no_GT_orientation',
            keyframes=frames, removed_source_ids=removed, received_rgb_count=len(self.history.frames),
            processed_rgb_count=len(self.tracked_source_indices), pending_rgb_count=len(pending),
            pending_sensor_rgb_count=len(pending), pending_sensor_rgb_times_s=[frame['time'] for frame in pending],
            pending_gpu_count=0, sensor_queue_max_lag_s=2.0/self.history.calibration['config']['frequency'],
            query_only_rgb_count=sum(frame['role']=='decision' for frame in self.history.frames) if self.history.delayed else 0,
            current_pose_source_id=(None if current_usable is False else
                (self.history.frames[-1]['source_id'] if pose_time==latest_time else (current['source_id'] if current else None))),
            retained_keyframe_count=n,
            timing={'snapshot_wall_s':time.monotonic()-started,
                'snapshot_wall_s_semantics':'cumulative ingest entry through snapshot; not snapshot-only',
                'snapshot_materialization_wall_s':time.monotonic()-materialization_started,
                'background_GPU_work':False, **filler_timing},
            uncertainty_updates=int(slam.video.dynamics.updates) if slam else 0,
            finite_state_status=finite, replay_legacy_imu=self.legacy,
            pose_filler='native_transactional_motion_only' if self.fill_current_pose else 'disabled_truthful_stale_pose')

    def export(self, request):
        if not getattr(self, 'gs_export_timing', False): return self._export(request)
        row = dict(schema='activebench_gs_export_terminal_host_timing_v1', kind='terminal_export',
            native_pid=os.getpid(), start=time.monotonic(), end=None, outcome='failed', error=None)
        try:
            result = self._export(request)
            row['outcome'] = 'completed'
            return result
        except BaseException as error:
            row['error'] = type(error).__name__+': '+str(error)
            raise
        finally:
            row['end'] = time.monotonic()
            self._gs_timing_append(row)

    def _export(self, request):
        if getattr(self, 'shared_surface', False):
            if self.shared_export_report is not None and not request.get('directory'):
                return copy.deepcopy(self.shared_export_report)
            if self.last_surface_export is None:
                raise RuntimeError('no completed qualified shared Gaussian surface to export')
            reference = self.last_surface_export
            descriptor = reference['descriptor']
            if descriptor['metadata'].get('surface_format') == 'gaussian_surface_blocks_v1':
                from native_surface_blocks import read_surface
                arrays = read_surface(descriptor['path'], descriptor['sha256'],
                    root=self.joint_publisher.root if self.content_audit_policy == 'shared_memory_v1' else None)
            else:
                raw = Path(descriptor['path']).read_bytes()
                if hashlib.sha256(raw).hexdigest() != descriptor['sha256']:
                    raise ValueError('completed Gaussian export bytes changed')
                from io import BytesIO
                with np.load(BytesIO(raw), allow_pickle=False) as stored:
                    arrays = {name: stored[name] for name in stored.files}
            if not len(arrays['centers']) or not all(np.isfinite(value).all() for value in arrays.values()):
                raise FloatingPointError('completed Gaussian export empty or nonfinite')
            directory = Path(request.get('directory') or self.output / 'online_gaussians').resolve()
            directory.mkdir(parents=True, exist_ok=False)
            arrays['quats_wxyz'] = arrays['rotations']
            np.savez_compressed(directory/'gaussians.npz', **arrays)
            report = dict(preset=self.preset, native_gaussian_export_available=True, online_gaussian_mapping=True,
                gaussians_path=str(directory/'gaussians.npz'), gaussian_count=len(arrays['centers']),
                finite_gaussians=True, final_optimization=False, source=copy.deepcopy(reference),
                acquisition_deadline_monotonic_s=self.acquisition_deadline_monotonic_s,
                available_within_acquisition_budget=self.acquisition_deadline_monotonic_s is not None
                    and reference['available_monotonic_s'] <= self.acquisition_deadline_monotonic_s,
                export_semantics='terminal copy of completed online surface; no cleanup optimization',
                availability_scope='native durable publication; host receipt/consumption remain separate')
            if getattr(self, 'persistence_policy', 'per_publication') != 'per_publication':
                report.update(persistence_policy=self.persistence_policy,
                    availability_scope='native flushed publication; external end-of-run checkpoint required for durability')
            (directory/'export.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            if not request.get('directory'):
                self.shared_export_report = copy.deepcopy(report)
                self.surface_export_sealed = True
            return report
        if not self.online_gaussian_mapping:
            return dict(preset=self.preset,online_gaussian_mapping=False,profile_stages=self.profile_stages,
                rgb_support_policy=self.rgb_support.policy,
                native_gaussian_export_available=False,gaussians_path=None,gaussian_count=None,
                finite_gaussians=None,final_optimization=False,
                eligibility='unavailable: frontend-only preset does not construct an online native Gaussian map',
                state_snapshot_available=self.last_snapshot is not None,
                snapshot_id=self.last_snapshot['snapshot_id'] if self.last_snapshot else None)
        if not self.slam or self.failed or not self.last_snapshot:
            raise RuntimeError('no completed native map available to export')
        import torch
        start = time.monotonic()
        directory = Path(request.get('directory') or self.output / ('export_%08d' % self.revision)).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        torch.cuda.synchronize()
        model, video = self.slam.gs.gaussians, self.slam.video
        def cpu(value):
            return value.detach().float().cpu().numpy()
        sh0 = cpu(model._features_dc)
        arrays = dict(centers=cpu(model.get_xyz), scales=cpu(model.get_scaling),
            quats_wxyz=cpu(model.get_rotation), opacities=cpu(model.get_opacity).reshape(-1),
            colors=np.clip(sh0[:, 0] * 0.28209479177387814 + 0.5, 0, 1), sh0=sh0,
            sh_rest=cpu(model._features_rest), sh_degree=np.array(model.active_sh_degree))
        if not len(arrays['centers']) or not all(np.isfinite(x).all() for x in arrays.values()):
            raise FloatingPointError('native Gaussian map empty or nonfinite')
        np.savez_compressed(directory / 'gaussians.npz', **arrays)
        n = video.counter.value
        states = dict(poses_cw=cpu(video.poses[:n]), velocities_w=cpu(video.velos_w[:n]), biases=cpu(video.biass_w[:n]),
                      source_indices=cpu(video.tstamp[:n]), intrinsics_px=cpu(video.intrinsics[:n]))
        if not all(np.isfinite(x).all() for x in states.values()):
            raise FloatingPointError('nonfinite native state export')
        np.savez_compressed(directory / 'states.npz', **states)
        torch.cuda.synchronize()
        report = dict(schema_version=1,preset=self.preset,online_gaussian_mapping=True,
            profile_stages=self.profile_stages,native_gaussian_export_available=True,
            directory=str(directory), snapshot_id=self.revision,
            gaussians_path=str(directory / 'gaussians.npz'), states_path=str(directory / 'states.npz'),
            gaussian_count=len(arrays['centers']), finite_gaussians=True, finite_states=True,
            metric_initialized=bool(video.IMU_initialized), inertial_ba_steps=int(video.solver_stats['inertial_ba_steps']),
            input_watermark_s=self.last_snapshot['input_watermark_s'],
            snapshot_service_completed_monotonic_s=self.last_snapshot['timing']['service_completed_monotonic_s'],
            export_wall_s=time.monotonic()-start, final_optimization=False,
            strict_deadline_snapshot=False, eligibility='completed_current_map; caller must check policy deadline',
            replay_legacy_imu=self.legacy, estimator_world_gauge='native_estimated_world_no_GT_orientation')
        (directory / 'export.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        return report

    def close(self, request):
        exported = None
        try:
            if getattr(self, 'shared_surface', False) and self.last_surface_export is not None:
                exported = self.export({})
        finally:
            try:
                if self.slam:
                    try:
                        stop = getattr(self.slam, 'stop_surface_worker', None)
                        if stop is not None:
                            stop()
                        if getattr(self.slam, 'gs', None) is not None:
                            self.slam.gs.close_gui(wait=False)
                    finally:
                        self.slam.images.close()
            finally:
                self.slam = self.prewarmed = None
        result = {'closed':True, 'final_optimization':False}
        if exported is not None:
            result['gaussian_export'] = exported
        if getattr(self, 'content_audit_policy', 'full') == 'shared_memory_v1' and getattr(self, 'joint_publisher', None) is not None:
            # One disk write after the run: manifests, components and the final surface.
            from native_joint_state import archive_shared_memory
            final = (self.last_surface_export or {}).get('descriptor', {}).get('path') if getattr(self, 'last_surface_export', None) else None
            started = time.monotonic()
            commits = Path(self.joint_publisher.root).parent / 'frontend_pose_commits'
            if commits.is_dir() and not (self.output / 'frontend_pose_commits').exists():
                import shutil
                shutil.copytree(commits, self.output / 'frontend_pose_commits')
            archive = archive_shared_memory(self.joint_publisher.root, self.output / 'joint_state', final)
            archive['archive_wall_s'] = time.monotonic() - started
            (self.output / 'shared-memory-archive.json').write_text(json.dumps(archive, indent=2))
            result['shared_memory_archive'] = archive
        return result


def serve(worker, input_stream, output_stream):
    for line in input_stream:
        request = None
        start = time.monotonic()
        try:
            request = json.loads(line)
            op = request.get('op')
            if op not in ('init', 'ingest', 'ingest_joint', 'export', 'close'):
                raise ValueError('unsupported worker operation')
            result = getattr(worker, op)(request)
            response = dict(id=request.get('id'), ok=True, result=result, service_wall_s=time.monotonic()-start)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            response = dict(id=request.get('id') if isinstance(request,dict) else None, ok=False,
                            error=type(exc).__name__ + ': ' + str(exc), service_wall_s=time.monotonic()-start)
        output_stream.write(json.dumps(response, allow_nan=False) + '\n')
        output_stream.flush()
        if isinstance(request,dict) and request.get('op') == 'close':
            break


if __name__ == '__main__':
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    worker = NativeWorker()
    try:
        serve(worker, sys.stdin, protocol)
    finally:
        worker.close({})
