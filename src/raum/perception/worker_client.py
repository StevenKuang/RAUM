"""Persistent isolated native estimator worker client; sensor protocol only, no planner.

Legacy request timeouts remain pending and can be reconciled by wait_pending().
An explicit remaining recovery budget instead terminally cancels the owned
worker on timeout; preparation/serialization/wait share its host deadline.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import queue
import subprocess
import threading
import time

import numpy as np

from raum.ports.runtime import conda_python, external_repo


class NativeWorkerError(RuntimeError):
    pass


class NativeWorkerTimeout(TimeoutError):
    pass



MOTION_ADMISSION_POLICIES = ('none','reference_exact_zero_unknown_v1')
MOTION_ADMISSION_COUNTERS = ('frames_seen_total','admitted_total','flow_triggered_total',
    'time_triggered_total','empty_reference_total','nonfinite_used_score_total')


def validate_motion_admission(snapshot, expected='none'):
    """Bounded native declaration; historical default-none snapshots may omit it."""
    block = snapshot.get('motion_admission')
    if block is None:
        if expected!='none':
            raise NativeWorkerError('candidate snapshot lacks motion_admission')
        return None
    if (not isinstance(block,dict) or set(block)!=set(MOTION_ADMISSION_COUNTERS)|{'policy','last'}
            or block.get('policy')!=expected):
        raise NativeWorkerError('invalid or mismatched motion_admission declaration')
    for key in MOTION_ADMISSION_COUNTERS:
        if type(block[key]) is not int or block[key]<0 or block[key]>block['frames_seen_total']:
            raise NativeWorkerError('invalid motion_admission counters')
    seen,admitted=block['frames_seen_total'],block['admitted_total']
    if admitted<max(block['flow_triggered_total'],block['time_triggered_total']):
        raise NativeWorkerError('motion triggers exceed admission count')
    if 'processed_rgb_count' in snapshot and seen!=snapshot['processed_rgb_count']:
        raise NativeWorkerError('motion admission counter differs from processed RGB')
    last=block['last']
    if seen==0:
        if last is not None or any(block[k] for k in MOTION_ADMISSION_COUNTERS):
            raise NativeWorkerError('empty motion admission has fabricated last/counters')
        return block
    keys={'input_source_index','input_time_s','reference_source_index','reference_time_s','initial_frame',
        'supported_pixels','total_pixels','raw_mean_flow','used_mean_flow','motion_known','time_gap_s',
        'flow_triggered','time_triggered','admitted'}
    if not isinstance(last,dict) or set(last)!=keys:
        raise NativeWorkerError('invalid bounded motion_admission last schema')
    for key in ('initial_frame','motion_known','flow_triggered','time_triggered','admitted'):
        if type(last[key]) is not bool:
            raise NativeWorkerError('invalid motion_admission flags')
    if type(last['input_source_index']) is not int or last['input_source_index']<0:
        raise NativeWorkerError('invalid motion source identity')
    def finite(value):
        return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    if not finite(last['input_time_s']) or last['input_time_s']>snapshot['snapshot_time_s']:
        raise NativeWorkerError('future or invalid motion source time')
    for key in ('raw_mean_flow','used_mean_flow','time_gap_s'):
        if last[key] is not None and (not finite(last[key]) or last[key]<0):
            raise NativeWorkerError('invalid motion admission scalar')
    if last['initial_frame']:
        if (any(last[k] is not None for k in ('reference_source_index','reference_time_s','supported_pixels',
                    'total_pixels','raw_mean_flow','used_mean_flow','time_gap_s'))
                or last['motion_known'] or last['flow_triggered'] or last['time_triggered'] or not last['admitted']):
            raise NativeWorkerError('invalid initial motion admission')
    else:
        if (type(last['reference_source_index']) is not int or not 0<=last['reference_source_index']<last['input_source_index']
                or not finite(last['reference_time_s']) or last['reference_time_s']>last['input_time_s']
                or last['time_gap_s'] is None
                or abs(last['time_gap_s']-(last['input_time_s']-last['reference_time_s']))>1e-9):
            raise NativeWorkerError('invalid motion reference binding')
        if last['admitted'] != (last['flow_triggered'] or last['time_triggered']):
            raise NativeWorkerError('motion admission disagrees with triggers')
        if last['time_triggered'] != (last['time_gap_s']>3.):
            raise NativeWorkerError('motion admission changed temporal guard')
        if expected!='none':
            if (type(last['supported_pixels']) is not int or type(last['total_pixels']) is not int
                    or not 0<=last['supported_pixels']<=last['total_pixels'] or last['total_pixels']<=0):
                raise NativeWorkerError('invalid motion reference support counts')
            known=last['supported_pixels']>0
            if (last['motion_known']!=known or (known and not finite(last['used_mean_flow']))
                    or (not known and (last['used_mean_flow'] is not None or last['flow_triggered']))):
                raise NativeWorkerError('motion unknown/reference score disagreement')
        elif (last['supported_pixels'] is not None or last['total_pixels'] is not None
                or last['used_mean_flow']!=last['raw_mean_flow']):
            raise NativeWorkerError('default-none motion admission changed raw score semantics')
    return block

def validate_snapshot(snapshot, snapshot_time_s, *, motion_admission_policy='none'):
    required = ('schema_version', 'snapshot_id', 'keyframes', 'input_watermark_s', 'imu_watermark_s',
                'metric_initialized', 'inertial_ba_steps', 'current_pose_time_s', 'current_pose_kind',
                'removed_source_ids', 'pending_rgb_count', 'finite_state_status')
    if any(k not in snapshot for k in required) or snapshot['schema_version'] != 1:
        raise NativeWorkerError('invalid worker snapshot schema')
    for field in ('input_watermark_s', 'imu_watermark_s', 'current_pose_time_s', 'tracking_watermark_s'):
        t = snapshot.get(field)
        if t is not None and (not math.isfinite(t) or t > snapshot_time_s):
            raise NativeWorkerError('snapshot has future or nonfinite source time')
    if snapshot['finite_state_status'] is not True or snapshot.get('pending_gpu_count', snapshot['pending_rgb_count']) != 0:
        raise NativeWorkerError('snapshot states invalid or worker not drained')
    pending = snapshot.get('pending_sensor_rgb_times_s', [])
    count = snapshot.get('pending_sensor_rgb_count', 0)
    if count != len(pending) or snapshot['pending_rgb_count'] != count:
        raise NativeWorkerError('invalid pending sensor queue inventory')
    lag = snapshot.get('sensor_queue_max_lag_s', 0)
    for t in pending:
        if (not math.isfinite(t) or t > snapshot_time_s or t <= snapshot['imu_watermark_s']
                or snapshot_time_s-t > lag+1e-9):
            raise NativeWorkerError('unbounded or incorrectly bracketed pending sensor queue')
    ids = set()
    for frame in snapshot['keyframes']:
        sid, stamp = frame['source_id'], frame['time_s']
        pose = np.asarray(frame['pose_c2w_cv'], dtype=float)
        k = np.asarray(frame['intrinsics_px'], dtype=float)
        if sid in ids or not math.isfinite(stamp) or stamp > snapshot_time_s:
            raise NativeWorkerError('duplicate keyframe identity or invalid source time')
        ids.add(sid)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0,0,0,1])
                or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(pose[:3,:3]), 1, atol=1e-4)):
            raise NativeWorkerError('keyframe pose is not finite full SE3')
        if k.shape != (4,) or not np.isfinite(k).all() or np.any(k[:2] <= 0):
            raise NativeWorkerError('invalid keyframe calibration')
        width, height = frame['image_size']
        if not isinstance(width,int) or not isinstance(height,int) or min(width,height) <= 0:
            raise NativeWorkerError('invalid keyframe dimensions')
        if not isinstance(frame['uncertainty_observed'], bool):
            raise NativeWorkerError('uncertainty observation flag is missing')
        for field in ('prepared_rgb_path', 'depth_path', 'static_weight_path'):
            if not Path(frame[field]).is_file():
                raise NativeWorkerError('missing worker payload: ' + field)
    current = snapshot.get('current_pose_c2w_cv')
    if current is not None:
        pose = np.asarray(current,dtype=float)
        if pose.shape != (4,4) or not np.isfinite(pose).all():
            raise NativeWorkerError('invalid current estimated pose')
    if snapshot['current_pose_kind'] in ('retained_current','causal_filler_current') and snapshot['current_pose_time_s'] != snapshot['input_watermark_s']:
        raise NativeWorkerError('stale pose mislabeled as current')
    support = snapshot.get('rgb_support')
    if support is not None:
        if support.get('policy') not in ('none','exact_zero_recovery_v1'):
            raise NativeWorkerError('invalid RGB support policy')
        delta = support.get('excluded_source_ids_delta')
        total = support.get('excluded_count_total')
        if (not isinstance(delta,list) or len(set(delta))!=len(delta)
                or not isinstance(total,int) or isinstance(total,bool) or total<len(delta)):
            raise NativeWorkerError('invalid RGB exclusion inventory')
        if any(sid in ids for sid in delta):
            raise NativeWorkerError('excluded RGB entered retained keyframes')
        if support.get('current_usable') is False and (current is not None or snapshot['current_pose_time_s'] is not None
                or snapshot.get('current_pose_source_id') is not None or snapshot['current_pose_kind']!='visual_support_unavailable'):
            raise NativeWorkerError('unsupported RGB has a fabricated current pose')
        if support.get('current_usable') is not None and not isinstance(support['current_usable'],bool):
            raise NativeWorkerError('invalid current RGB support flag')
        recovery = support.get('recovery')
        if not isinstance(recovery,dict) or not isinstance(recovery.get('pass'),bool):
            raise NativeWorkerError('invalid read-only recovery probe')
        for name in ('epoch_start_s','anchor_time_s','candidate_time_s'):
            t = recovery.get(name)
            if t is not None and (not math.isfinite(t) or t>snapshot_time_s):
                raise NativeWorkerError('recovery probe contains future data')
        if recovery['pass']:
            numeric=('candidate_age_s','interval_s','translation_m','visual_gyro_rotation_error_deg',
                'gyro_rotation_deg','integrated_dt_s','candidate_inertial_ba_steps','anchor_inertial_ba_steps')
            if any(not isinstance(recovery.get(k),(int,float)) or isinstance(recovery[k],bool)
                   or not math.isfinite(recovery[k]) for k in numeric):
                raise NativeWorkerError('recovery pass lacks finite evidence')
        if recovery['pass'] and (support.get('current_usable') is not True or not snapshot['metric_initialized']
                or snapshot['current_pose_time_s']!=snapshot['input_watermark_s']
                or recovery.get('status')!='consistent' or recovery.get('imu_coverage') is not True
                or any(recovery.get(k) is None for k in ('epoch_start_s','anchor_time_s','candidate_time_s','anchor_source_id','candidate_source_id'))
                or recovery.get('anchor_source_id')==recovery.get('candidate_source_id')
                or not 0<=recovery.get('candidate_age_s',float('inf'))<=.5
                or recovery.get('interval_s',0)<.1
                or abs(recovery['integrated_dt_s']-recovery['interval_s'])>1e-9
                or recovery.get('candidate_uncertainty_observed') is not True
                or recovery.get('candidate_inertial_ba_steps',0)<=recovery.get('anchor_inertial_ba_steps',0)
                or not 0<=recovery.get('translation_m',float('inf'))<=.10
                or not 0<=recovery.get('visual_gyro_rotation_error_deg',float('inf'))<=5.
                or recovery.get('gyro_rotation_deg',0)<15.):
            raise NativeWorkerError('recovery pass does not meet declared checks')
    # Some historical snapshots omit snapshot_time_s; source boundary is caller supplied.
    validate_motion_admission(dict(snapshot,snapshot_time_s=snapshot_time_s),motion_admission_policy)
    return snapshot


class NativeWorkerClient:
    def __init__(self, output_dir, *, config_path=None, python_exe=None, worker_path=None,
                 buffer=1024, seed=0, calibration=None, replay_legacy_imu=False,
                 timeout_s=120, init_timeout_s=600, prewarm=True, fill_current_pose=True,
                 preset='activebench_sync_v1', profile_stages=False,rgb_support_policy='none',motion_admission_policy='none'):
        if preset not in ('activebench_sync_v1','activebench_frontend_only_v1'):
            raise ValueError('unsupported worker preset: '+str(preset))
        if rgb_support_policy not in ('none','exact_zero_recovery_v1'):
            raise ValueError('unsupported rgb_support_policy: '+str(rgb_support_policy))
        if motion_admission_policy not in MOTION_ADMISSION_POLICIES:
            raise ValueError('unsupported motion_admission_policy: '+str(motion_admission_policy))
        self.motion_admission_policy=motion_admission_policy
        self._motion_admission_counts=None
        self.rgb_support_policy = rgb_support_policy
        self._excluded_source_ids = set()
        self._recovery_epoch = None
        self._recovery_passed = False
        self.preset,self.profile_stages = preset,bool(profile_stages)
        self.online_gaussian_mapping = preset=='activebench_sync_v1'
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.config_path = str(Path(config_path).resolve()) if config_path else None
        self.worker_path = Path(worker_path or Path(external_repo('raum-native')) / 'activebench_worker.py').resolve()
        self.python_exe = str(python_exe or conda_python('raum-native'))
        self.buffer, self.seed = buffer, seed
        self.replay_legacy_imu, self.prewarm = replay_legacy_imu, prewarm
        self.fill_current_pose = fill_current_pose
        self.timeout_s, self.init_timeout_s = timeout_s, init_timeout_s
        self.calibration = None
        self._rows = {}
        self._last_imu_time = None
        self._snapshot_time = None
        self._sequence = 0
        self._pending = None
        self._closed = False
        self.initialized = False
        self._stderr = (self.output_dir / 'worker.stderr.log').open('w')
        self._log = (self.output_dir / 'rpc.jsonl').open('w')
        self._start_worker()
        self._record({'event':'start', 'pid':self.native_pid, 'python':self.python_exe,
            'worker':str(self.worker_path), 'worker_sha256':hashlib.sha256(self.worker_path.read_bytes()).hexdigest(),
            'replay_legacy_imu':replay_legacy_imu, 'init_phase':'caller-controlled; lazy init occurs inside first ingest',
            'first_image_estimator_construction':'inside ingest', 'fill_current_pose':fill_current_pose,
            'preset':self.preset,'online_gaussian_mapping':self.online_gaussian_mapping,'profile_stages':self.profile_stages,
            'rgb_support_policy':self.rgb_support_policy,'motion_admission_policy':self.motion_admission_policy})
        if calibration is not None:
            self._initialize(calibration)

    @property
    def native_pid(self):
        """Actual estimator owner PID; direct variants need no synthetic child."""
        return self.process.pid

    def _start_worker(self):
        self.process = subprocess.Popen([self.python_exe, '-u', str(self.worker_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            text=True, bufsize=1, start_new_session=True)
        self._replies = queue.Queue()
        self._reader = threading.Thread(target=self._read_replies, daemon=True)
        self._reader.start()

    def _record(self, item):
        self._log.write(json.dumps(dict(monotonic_s=time.monotonic(), **item),allow_nan=False) + '\n')
        self._log.flush()

    def _read_replies(self):
        try:
            for line in self.process.stdout:
                try:
                    self._replies.put(json.loads(line))
                except ValueError:
                    self._replies.put(NativeWorkerError('non-JSON worker stdout: ' + line[:200]))
        finally:
            self._replies.put(NativeWorkerError('worker stdout closed'))

    def _check_budget(self, deadline, phase):
        if deadline is None:
            return
        self._budget_phase = phase
        if time.monotonic() >= deadline:
            raise NativeWorkerTimeout('remaining recovery budget exhausted during '+phase)

    def _cancel_for_budget(self, deadline, started, error):
        """Terminate only this client's child; never send a new native request."""
        cancelled = time.monotonic()
        pending = self._pending
        self._record(dict(event='recovery_budget_terminal_timeout', worker_pid=self.process.pid,
            pending_request=list(pending) if pending else None, deadline_monotonic_s=deadline,
            elapsed_s=cancelled-started, overshoot_before_cleanup_s=max(0.,cancelled-deadline),
            phase=getattr(self,'_budget_phase',None), error=str(error), retry_allowed=False,
            limitation='in-flight pipe/native work and owned-child termination are noninterruptible granularity; outer RPC unknown'))
        cleanup_error = None
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2.)
        except Exception as exc:
            cleanup_error = f'{type(exc).__name__}: {exc}'
            if self.process.poll() is None:
                try:
                    self.process.kill()
                    self.process.wait(timeout=2.)
                except Exception as fallback:
                    cleanup_error += f'; owned kill fallback: {type(fallback).__name__}: {fallback}'
        finally:
            self._closed = True
            stopped = self.process.poll() is not None
            self._record(dict(event='recovery_budget_owned_child_cancelled', worker_pid=self.process.pid,
                returncode=self.process.poll(), cleanup_error=cleanup_error,
                cleanup_wall_s=time.monotonic()-cancelled, owned_worker_stopped=stopped,
                overshoot_after_cleanup_s=max(0.,time.monotonic()-deadline),
                pending_continuation_allowed=False))
            # Closing a pipe being read by a thread can block if termination
            # failed. Preserve that explicit failure instead of blocking here.
            streams = (self.process.stdin,self.process.stdout,self._stderr) if stopped else (self._stderr,)
            for stream in streams:
                try:
                    stream.close()
                except (OSError,ValueError) as exc:
                    self._record(dict(event='recovery_budget_pipe_close_error', error=str(exc)))
            self._log.close()
        return stopped

    def _request(self, op, payload, timeout=None, deadline=None):
        if self._closed:
            raise NativeWorkerError('client is closed')
        if self._pending is not None:
            raise NativeWorkerError('prior request still pending; reconcile with wait_pending or close')
        self._sequence += 1
        request = dict(id=self._sequence,op=op,**payload)
        self._check_budget(deadline, op+'_serialization_entry')
        serialized = json.dumps(request,allow_nan=False)
        self._check_budget(deadline, op+'_serialization_completed')
        self._pending = (self._sequence,op,time.monotonic())
        self._record({'event':'request','id':self._sequence,'op':op,'request_bytes':len(serialized),
                      'snapshot_time_s':payload.get('snapshot_time_s'),'rgb_count':len(payload.get('frames',[])),
                      'imu_count':len(payload.get('imu_samples',[]))})
        try:
            self.process.stdin.write(serialized + '\n')
            self.process.stdin.flush()
        except (BrokenPipeError,OSError) as exc:
            raise NativeWorkerError('worker request pipe failed; inspect stderr') from exc
        self._check_budget(deadline, op+'_pipe_write_completed')
        wait = self.timeout_s if timeout is None else timeout
        if deadline is not None:
            wait = min(wait, max(0.,deadline-time.monotonic()))
            self._budget_phase = op+'_native_reply_wait'
        result = self.wait_pending(wait)
        self._check_budget(deadline, op+'_native_reply_completed')
        return result

    def wait_pending(self, timeout_s=None):
        if self._closed:
            raise NativeWorkerError('client is closed; no pending continuation allowed')
        if self._pending is None:
            raise NativeWorkerError('no pending worker request')
        identity,op,started = self._pending
        try:
            reply = self._replies.get(timeout=self.timeout_s if timeout_s is None else timeout_s)
        except queue.Empty as exc:
            self._record({'event':'timeout','id':identity,'op':op,'worker_pid':self.process.pid,
                          'worker_running':self.process.poll() is None})
            raise NativeWorkerTimeout('worker request timed out; worker remains pending, no restart') from exc
        self._pending = None
        if isinstance(reply,Exception):
            raise reply
        if reply.get('id') != identity:
            raise NativeWorkerError('worker reply identity mismatch')
        self._record({'event':'reply','id':identity,'op':op,'ok':reply.get('ok'),
                      'rpc_wall_s':time.monotonic()-started,'service_wall_s':reply.get('service_wall_s')})
        if not reply.get('ok'):
            raise NativeWorkerError(reply.get('error','unspecified worker failure'))
        return reply['result']

    def _initialize(self, calibration):
        c = copy.deepcopy(calibration)
        if c.get('synthesis') not in ('causal_backward_v1','causal_delayed_centered_v2') and not self.replay_legacy_imu:
            raise ValueError('production bridge requires causal_backward_v1 or causal_delayed_centered_v2')
        if c.get('synthesis') == 'causal_delayed_centered_v2' and float(c.get('config',{}).get('frequency',0)) != 100.0:
            raise ValueError('v2 native 10Hz tracking preset requires exactly 100Hz IMU')
        result = self._request('init',dict(output_dir=str(self.output_dir / 'native'), config_path=self.config_path,
            calibration=c, buffer=self.buffer, seed=self.seed, replay_legacy_imu=self.replay_legacy_imu,
            prewarm=self.prewarm,fill_current_pose=self.fill_current_pose,
            preset=self.preset,profile_stages=self.profile_stages,rgb_support_policy=self.rgb_support_policy,
            **({'motion_admission_policy':self.motion_admission_policy} if self.motion_admission_policy!='none' else {})), self.init_timeout_s)
        for field in ('motion_admission_policy','effective_motion_admission_policy'):
            if ((self.motion_admission_policy!='none' and result.get(field)!=self.motion_admission_policy)
                    or (field in result and result[field]!=self.motion_admission_policy)):
                raise NativeWorkerError('init motion admission declaration differs from requested policy')
        self.calibration = c
        self.initialized = True
        return result

    def ingest(self, frames, imu_samples, imu_calibration, snapshot_time_s, camera_intrinsics_px=None,
               recovery_epoch_start_s=None, remaining_budget_s=None):
        started = time.monotonic()
        if self._closed:
            raise NativeWorkerError('client is closed; no restart allowed')
        deadline = None
        if remaining_budget_s is not None:
            if (isinstance(remaining_budget_s,bool) or not isinstance(remaining_budget_s,(int,float))
                    or not math.isfinite(remaining_budget_s)):
                raise ValueError('remaining_budget_s must be a finite scalar')
            if not self.initialized or recovery_epoch_start_s is None or self.rgb_support_policy=='none':
                raise ValueError('remaining_budget_s requires initialized active support recovery')
            deadline = started+remaining_budget_s
            self._record(dict(event='recovery_budget_start',snapshot_time_s=snapshot_time_s,
                recovery_epoch_start_s=recovery_epoch_start_s,remaining_budget_s=remaining_budget_s,
                deadline_monotonic_s=deadline,scope='host preparation/serialization/native wait; no worker protocol change'))
        try:
            self._check_budget(deadline,'preparation_entry')
            return self._ingest(frames,imu_samples,imu_calibration,snapshot_time_s,camera_intrinsics_px,
                                recovery_epoch_start_s,deadline)
        except NativeWorkerTimeout as exc:
            if deadline is not None:
                stopped = self._cancel_for_budget(deadline,started,exc)
                if not stopped:
                    raise NativeWorkerTimeout('recovery timeout; owned-worker cancellation failed; terminal client, no continuation or retry') from exc
                raise NativeWorkerTimeout('recovery request timeout; owned worker terminally cancelled; no continuation or retry') from exc
            raise

    def _ingest(self, frames, imu_samples, imu_calibration, snapshot_time_s, camera_intrinsics_px,
                recovery_epoch_start_s, deadline):
        calibration = copy.deepcopy(imu_calibration)
        if camera_intrinsics_px is not None:
            calibration['intrinsics_px'] = np.asarray(camera_intrinsics_px,dtype=float).tolist()
        elif self.calibration is not None:
            calibration['intrinsics_px'] = self.calibration['intrinsics_px']
        if self.calibration is not None and calibration != self.calibration:
            raise ValueError('immutable sensor calibration changed')
        stamp = float(snapshot_time_s)
        if not math.isfinite(stamp) or self._snapshot_time is not None and stamp < self._snapshot_time:
            raise ValueError('invalid or regressing snapshot timestamp')
        epoch = recovery_epoch_start_s
        if epoch is not None:
            if (self.rgb_support_policy=='none' or isinstance(epoch,bool) or not math.isfinite(float(epoch))
                    or not 0<=float(epoch)<=stamp):
                raise ValueError('recovery_epoch_start_s requires supported policy and finite causal metadata')
            epoch=float(epoch)
            if self._recovery_epoch is not None and (epoch<self._recovery_epoch or
                    (epoch>self._recovery_epoch and not self._recovery_passed)):
                raise ValueError('cannot reset an unfinished or decreasing recovery epoch')
        rows = np.array(imu_samples,dtype=np.float64,copy=True)
        if not rows.size:
            rows = np.empty((0,7),dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all():
            raise ValueError('IMU packet must be finite Nx7')
        if len(rows) and (np.any(np.diff(rows[:,0]) <= 0) or rows[-1,0] > stamp):
            raise ValueError('IMU packet includes future or unordered samples')
        for i,row in enumerate(rows):
            if i%64==0:
                self._check_budget(deadline,'IMU_validation')
            t = float(row[0])
            if t in self._rows and not np.array_equal(self._rows[t], row):
                raise ValueError('conflicting immutable IMU overlap')
            if self._last_imu_time is not None and t <= self._last_imu_time and t not in self._rows:
                raise ValueError('cannot insert past IMU samples')
        frames = [dict(frame) for frame in frames]
        previous = -float('inf')
        for frame in frames:
            self._check_budget(deadline,'RGB_validation')
            if set(frame)-{'source_id','time','rgb_path','role'} or not {'source_id','time','rgb_path'} <= set(frame):
                raise ValueError('frame accepts only source_id, time, rgb_path, optional role')
            if frame.get('role','stream') not in ('stream','decision'):
                raise ValueError('frame role must be stream or decision')
            t = float(frame['time'])
            if not math.isfinite(t) or t < previous or t > stamp:
                raise ValueError('future or unordered RGB frame')
            frame['time'],frame['rgb_path'] = t,str(Path(frame['rgb_path']).resolve())
            previous = t
        if not self.initialized:
            self._initialize(calibration)
        self._check_budget(deadline,'preparation_completed')
        payload=dict(frames=frames,imu_samples=rows.tolist(),snapshot_time_s=stamp)
        if self.rgb_support_policy!='none':
            payload['recovery_epoch_start_s']=epoch
        result = self._request('ingest',payload,deadline=deadline)
        path = Path(result['snapshot_path']).resolve()
        if not path.is_relative_to(self.output_dir / 'native'):
            raise NativeWorkerError('snapshot escaped worker output directory')
        snapshot = validate_snapshot(json.loads(path.read_text()),stamp,motion_admission_policy=self.motion_admission_policy)
        admission=snapshot.get('motion_admission')
        if admission is not None:
            counts={k:admission[k] for k in MOTION_ADMISSION_COUNTERS}
            if self._motion_admission_counts is not None and any(counts[k]<self._motion_admission_counts[k] for k in counts):
                raise NativeWorkerError('motion admission counters decreased')
            self._motion_admission_counts=counts
        self._check_budget(deadline,'snapshot_validation_completed')
        if snapshot.get('online_gaussian_mapping') is not self.online_gaussian_mapping or snapshot.get('preset') != self.preset:
            raise NativeWorkerError('worker snapshot preset/mapping contract mismatch')
        if snapshot.get('profile_stages') is not self.profile_stages:
            raise NativeWorkerError('worker snapshot profiling contract mismatch')
        support=snapshot.get('rgb_support')
        if self.rgb_support_policy!='none' and (support is None or support['policy']!=self.rgb_support_policy):
            raise NativeWorkerError('worker RGB support policy mismatch')
        if support is not None:
            if support['policy']!=self.rgb_support_policy:
                raise NativeWorkerError('worker RGB support policy mismatch')
            excluded=self._excluded_source_ids | set(support['excluded_source_ids_delta'])
            if len(excluded)!=support['excluded_count_total'] or any(k['source_id'] in excluded for k in snapshot['keyframes']):
                raise NativeWorkerError('permanent RGB exclusion inventory mismatch')
            if support['recovery']['epoch_start_s']!=epoch:
                raise NativeWorkerError('worker recovery epoch mismatch')
            self._excluded_source_ids=excluded
            if epoch is not None:
                if epoch!=self._recovery_epoch:
                    self._recovery_passed=False
                self._recovery_epoch=epoch
                self._recovery_passed=support['recovery']['pass']
        if self.profile_stages:
            profile_path=Path(snapshot['timing']['stage_profile_path']).resolve()
            if not profile_path.is_relative_to(self.output_dir/'native'):
                raise NativeWorkerError('profile escaped worker output directory')
            snapshot['timing']['stage_profile']=json.loads(profile_path.read_text())
        if 'ingest_total_wall_s' in result:
            snapshot.setdefault('timing',{}).update(ingest_total_wall_s=result['ingest_total_wall_s'],
                ingest_completed_monotonic_s=result['ingest_completed_monotonic_s'])
        if snapshot['snapshot_id'] != result['snapshot_id']:
            raise NativeWorkerError('snapshot identity mismatch')
        for row in rows:
            self._rows[float(row[0])] = row.copy()
        if len(rows):
            self._last_imu_time = max(self._last_imu_time if self._last_imu_time is not None else -float('inf'),float(rows[-1,0]))
        self._snapshot_time = stamp
        self._record({'event':'snapshot','snapshot_id':snapshot['snapshot_id'],'snapshot_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'input_watermark_s':snapshot['input_watermark_s'],'current_pose_time_s':snapshot['current_pose_time_s'],
            'current_pose_kind':snapshot['current_pose_kind'],'retained_keyframe_count':len(snapshot['keyframes']),
            'tracking_watermark_s':snapshot.get('tracking_watermark_s'),
            'pending_sensor_rgb_count':snapshot.get('pending_sensor_rgb_count',0),
            'pending_gpu_count':snapshot.get('pending_gpu_count',0),
            'preset':self.preset,'online_gaussian_mapping':self.online_gaussian_mapping,
            'profile_stages':self.profile_stages,'stage_profile':snapshot.get('timing',{}).get('stage_profile'),
            'rgb_support':snapshot.get('rgb_support'),
            'metric_initialized':snapshot['metric_initialized'],'inertial_ba_steps':snapshot['inertial_ba_steps']})
        self._check_budget(deadline,'snapshot_return')
        return snapshot

    def export(self, directory=None):
        result=self._request('export',{'directory':str(Path(directory).resolve())} if directory else {})
        if self.initialized and (result.get('online_gaussian_mapping') is not self.online_gaussian_mapping
                                 or result.get('preset') != self.preset):
            raise NativeWorkerError('worker export preset/mapping contract mismatch')
        if self.initialized and not self.online_gaussian_mapping and (
            result.get('native_gaussian_export_available') is not False or result.get('gaussians_path') is not None
            or result.get('finite_gaussians') is not None or result.get('gaussian_count') is not None):
            raise NativeWorkerError('frontend-only worker mislabeled Gaussian export')
        return result

    def close(self):
        if self._closed:
            return
        try:
            if self.process.poll() is None and self._pending is None:
                self._request('close',{},min(self.timeout_s,10))
                self.process.wait(timeout=10)
        finally:
            if self.process.poll() is None:
                self._record({'event':'owned_worker_terminate','pid':self.process.pid,'pending':self._pending is not None})
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
            self._closed = True
            for stream in (self.process.stdin,self.process.stdout,self._stderr,self._log):
                stream.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
