"""Joint publication RPC client; native process ownership stays in the caller.

Reuses the audited client's pipe, reply identity, timeout and owned-child cleanup.
It never invokes legacy ingest/snapshot/export or starts a second estimator.
"""
import copy
import math
import time
from pathlib import Path

import numpy as np

from raum.perception.worker_client import NativeWorkerClient, NativeWorkerError, NativeWorkerTimeout

# Same location as the native publisher's SHARED_MEMORY_ROOT (native_joint_state.py).
SHARED_MEMORY_ROOT = Path('/dev/shm/raum-joint-state')


class JointEpisodeCutoff(TimeoutError):
    """Expected absolute episode censorship, never an earlier RPC timeout."""
    def __init__(self, receipt):
        super().__init__('joint episode deadline censored pending native work')
        self.receipt = receipt


class JointNativeWorkerClient(NativeWorkerClient):
    def __init__(self, output_dir, *, episode_id, rgb_timing_policy='uniform_10hz_v1', rgb_queue_policy='fifo', motion_policy='none', depth_validity_policy='strict_positive_v1', kinematic_export_policy='none', content_audit_policy='full', persistence_policy='per_publication', max_rgb_inventory=1200, **options):
        if type(max_rgb_inventory) is not int or not 1 <= max_rgb_inventory <= 3000:
            raise ValueError('max_rgb_inventory must be an integer in [1,3000]')
        self.max_rgb_inventory = max(1200, max_rgb_inventory)
        if self.max_rgb_inventory > 1200 and rgb_queue_policy != 'latest_after_metric_init_v1':
            raise ValueError('expanded RGB inventory requires latest joint policy')
        if content_audit_policy not in ('full', 'content_once', 'shared_memory_v1'):
            raise ValueError('unsupported content audit policy')
        self.content_audit_policy = content_audit_policy
        if persistence_policy not in ('per_publication', 'end_of_run'):
            raise ValueError('unsupported persistence policy')
        self.persistence_policy = persistence_policy
        if type(kinematic_export_policy) is not str or kinematic_export_policy not in ('none', 'completed_inertial_base_v1'):
            raise ValueError('unsupported kinematic export policy')
        self.kinematic_export_policy = kinematic_export_policy
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError('joint worker requires a nonempty episode_id')
        if options.get('preset') not in ('activebench_frontend_only_v1', 'activebench_sync_v1') or options.get('fill_current_pose') is not False:
            raise ValueError('joint worker requires a supported synchronous preset without pose filling')
        if rgb_timing_policy not in ('uniform_10hz_v1', 'actual_exposure_bracketed_v1'):
            raise ValueError('unsupported RGB timing policy')
        self.rgb_timing_policy = rgb_timing_policy
        if rgb_queue_policy not in ('fifo', 'latest_after_metric_init_v1'):
            raise ValueError('unsupported RGB queue policy')
        self.rgb_queue_policy = rgb_queue_policy
        if motion_policy not in ('none','motion_gated_after_planning_v1') or motion_policy != 'none' and rgb_queue_policy != 'latest_after_metric_init_v1':
            raise ValueError('motion gating requires latest policy')
        if depth_validity_policy not in ('strict_positive_v1','native_zero_disparity_unknown_v1','native_solver_bounds_unknown'):
            raise ValueError('unsupported depth validity policy')
        self.depth_validity_policy = depth_validity_policy
        self.motion_policy = motion_policy
        self.episode_id = episode_id
        self.joint_state_root = None
        self._joint_last_revision = 0
        self._joint_processed_count = 0
        try:
            super().__init__(output_dir, **options)
        except Exception:
            # The base constructor may have spawned a child before init failed.
            # Retain ownership even though the caller never receives this client.
            if hasattr(self, 'process'):
                try:
                    self.close()
                except Exception:
                    pass  # Preserve the original setup failure and its receipt.
            raise

    def _initialize(self, calibration):
        c = copy.deepcopy(calibration)
        if (c.get('synthesis') != 'causal_delayed_centered_v2'
                or c.get('config', {}).get('frequency') != 100):
            raise ValueError('joint worker requires calibrated delayed 100Hz IMU')
        timing_options = {'rgb_timing_policy': self.rgb_timing_policy} if self.rgb_timing_policy != 'uniform_10hz_v1' else {}
        if getattr(self, 'max_rgb_inventory', 1200) > 1200:
            timing_options['max_rgb_inventory'] = self.max_rgb_inventory
        if self.rgb_queue_policy != 'fifo':
            timing_options['rgb_queue_policy'] = self.rgb_queue_policy
        if self.motion_policy != 'none':
            timing_options['motion_policy'] = self.motion_policy
        if self.depth_validity_policy != 'strict_positive_v1':
            timing_options['depth_validity_policy'] = self.depth_validity_policy
        if self.kinematic_export_policy != 'none':
            timing_options['kinematic_export_policy'] = self.kinematic_export_policy
        if getattr(self, 'content_audit_policy', 'full') != 'full':
            timing_options['content_audit_policy'] = self.content_audit_policy
        if getattr(self, 'persistence_policy', 'per_publication') != 'per_publication':
            timing_options['persistence_policy'] = self.persistence_policy
        result = self._request('init', dict(output_dir=str(self.output_dir / 'native'),
            config_path=self.config_path, calibration=c, buffer=self.buffer, seed=self.seed,
            replay_legacy_imu=False, prewarm=True, fill_current_pose=False,
            preset=self.preset, profile_stages=False, rgb_support_policy='none',
            publication_mode='joint_components_v1', episode_id=self.episode_id, **timing_options), self.init_timeout_s)
        reported_inventory = result.get('max_rgb_inventory', 1200)
        if type(reported_inventory) is not int or reported_inventory != getattr(self, 'max_rgb_inventory', 1200):
            raise NativeWorkerError('joint native RGB inventory negotiation mismatch')
        if self.rgb_timing_policy != 'uniform_10hz_v1' and result.get('rgb_timing_policy') != self.rgb_timing_policy:
            raise NativeWorkerError('joint native RGB timing policy mismatch')
        if result.get('content_audit_policy', 'full') != getattr(self, 'content_audit_policy', 'full'):
            raise NativeWorkerError('joint native content audit negotiation mismatch')
        if result.get('persistence_policy', 'per_publication') != getattr(self, 'persistence_policy', 'per_publication'):
            raise NativeWorkerError('joint native persistence negotiation mismatch')
        if self.kinematic_export_policy != 'none' and (result.get('kinematic_export_policy') != self.kinematic_export_policy or result.get('capabilities', {}).get('completed_inertial_base_v1') is not True):
            raise NativeWorkerError('joint native kinematic export negotiation mismatch')
        if self.rgb_queue_policy != 'fifo' and result.get('rgb_queue_policy') != self.rgb_queue_policy:
            raise NativeWorkerError('joint native RGB queue policy mismatch')
        if self.motion_policy != 'none' and result.get('motion_policy') != self.motion_policy:
            raise NativeWorkerError('joint native motion policy mismatch')
        if (result.get('depth_validity_policy', 'strict_positive_v1') != self.depth_validity_policy
                or self.depth_validity_policy != 'strict_positive_v1' and (result.get('component_schema') != 'raum_joint_components_v2' or result.get('capabilities',{}).get('estimated_valid_depth_mask_v1') is not True)):
            raise NativeWorkerError('joint native depth validity negotiation mismatch')
        # shared_memory_v1: the native publishes in RAM (tmpfs) and archives to
        # output_dir/native/joint_state at close (native/native_joint_state.py).
        root = (SHARED_MEMORY_ROOT / self.episode_id / 'joint_state'
                if getattr(self, 'content_audit_policy', 'full') == 'shared_memory_v1'
                else self.output_dir / 'native' / 'joint_state')
        if (result.get('publication_mode') != 'joint_components_v1'
                or result.get('episode_id') != self.episode_id
                or result.get('preset') != self.preset
                or result.get('online_gaussian_mapping') is not self.online_gaussian_mapping
                or result.get('pgba') is not False or result.get('parallel_mapping') is not False
                or result.get('fill_current_pose') is not False or result.get('setup_prewarmed') is not True
                or Path(result.get('joint_state_root', '')).resolve() != root.resolve()):
            raise NativeWorkerError('joint native init contract mismatch')
        interval = result.get('rgb_bridge_interval_s') if self.online_gaussian_mapping else 1.
        if type(interval) not in (int, float) or not 0. < interval <= 3.:
            raise NativeWorkerError('joint native RGB bridge interval negotiation mismatch')
        self.rgb_bridge_interval_s = float(interval)
        rotation = result.get('rgb_bridge_max_rotation_rad')
        if rotation is not None and (type(rotation) is not float or not 0. < rotation <= math.pi):
            raise NativeWorkerError('joint native RGB bridge rotation negotiation mismatch')
        self.rgb_bridge_max_rotation_rad = rotation
        hop = result.get('rgb_bridge_stationary_hop', False)
        if type(hop) is not bool:
            raise NativeWorkerError('joint native RGB bridge stationary-hop negotiation mismatch')
        self.rgb_bridge_stationary_hop = hop
        hole = result.get('rgb_bridge_input_hole_hop', False)
        if type(hole) is not bool:
            raise NativeWorkerError('joint native RGB bridge input-hole negotiation mismatch')
        self.rgb_bridge_input_hole_hop = hole
        self.joint_state_root = str(root.resolve())
        self.calibration, self.initialized = c, True
        return result

    def ingest_joint(self, frames, imu_samples, calibration, snapshot_time_s, *, deadline_monotonic_s,
                     episode_deadline_monotonic_s=None, selection_request=None, motion_request=None):
        if not self.initialized or calibration != self.calibration:
            raise ValueError('joint worker calibration is immutable and must be initialized')
        stamp = float(snapshot_time_s)
        if (not math.isfinite(stamp) or stamp < 0
                or self._snapshot_time is not None and stamp < self._snapshot_time):
            raise ValueError('joint input time regressed')
        rows = np.array(imu_samples, dtype=np.float64, copy=True).reshape(-1, 7)
        if not np.isfinite(rows).all() or len(rows) and (np.any(np.diff(rows[:, 0]) <= 0) or rows[-1, 0] + .01 > stamp + 1e-9):
            raise ValueError('joint input IMU must be ordered and causally available')
        frames = copy.deepcopy(frames)
        last = -1.
        for frame in frames:
            if set(frame) != {'source_id', 'time', 'rgb_path', 'role'} or frame['role'] != 'stream':
                raise ValueError('joint input accepts only causal stream frame fields')
            if not last <= frame['time'] <= stamp:
                raise ValueError('joint input RGB must be ordered and causal')
            last = frame['time']
        payload = dict(frames=frames, imu_samples=rows.tolist(), snapshot_time_s=stamp)
        if self.online_gaussian_mapping and episode_deadline_monotonic_s is not None:
            payload['acquisition_deadline_monotonic_s'] = episode_deadline_monotonic_s
        latest = self.rgb_queue_policy != 'fifo'
        if latest:
            if selection_request is None:
                raise ValueError('latest policy requires versioned selection request')
            payload['selection_request'] = copy.deepcopy(selection_request)
        elif selection_request is not None:
            raise ValueError('FIFO forbids latest selection request')
        gated = getattr(self, 'motion_policy', 'none') != 'none'
        if gated:
            if motion_request is None:
                raise ValueError('motion policy requires versioned request')
            payload['motion_request'] = copy.deepcopy(motion_request)
        elif motion_request is not None:
            raise ValueError('default motion policy forbids request')
        started = time.monotonic()
        try:
            result = self._request('ingest_joint', payload, deadline=deadline_monotonic_s)
        except NativeWorkerTimeout:
            if (episode_deadline_monotonic_s is not None and deadline_monotonic_s == episode_deadline_monotonic_s
                    and started + self.timeout_s >= episode_deadline_monotonic_s
                    and time.monotonic() >= episode_deadline_monotonic_s
                    and self.process.poll() is None):
                receipt = dict(schema='raum_joint_episode_cutoff_v1',
                    episode_deadline_monotonic_s=episode_deadline_monotonic_s,
                    observed_monotonic_s=time.monotonic(), pending_request=list(self._pending) if self._pending else None,
                    last_completed_revision=self._joint_last_revision,
                    completed_track_count=self._joint_processed_count, late_state_credit=False,
                    custom_drain=False, native_final_counters_available=False)
                self._record(dict(event='joint_episode_cutoff', **receipt))
                raise JointEpisodeCutoff(receipt)
            raise
        fields = {'publications', 'processed_rgb_count'} | ({'selection'} if latest else set()) | ({'motion'} if gated else set())
        if not isinstance(result, dict) or set(result) != fields:
            raise NativeWorkerError('invalid joint ingest result')
        if latest and (not isinstance(result['selection'], dict) or result['selection'].get('schema') != 'raum_latest_selection_v1'):
            raise NativeWorkerError('invalid latest selection result')
        if gated and (result['motion'].get('schema') != 'raum_motion_gate_result_v1'
                or result['motion'].get('mode') != motion_request['mode']
                or type(result['motion'].get('native_recomputed')) is not bool
                or motion_request['mode'] == 'stationary_hold' and (result['publications'] or result['motion']['native_recomputed'])):
            raise NativeWorkerError('invalid motion-gate result')
        processed = result['processed_rgb_count']
        if type(processed) is not int or processed < self._joint_processed_count:
            raise NativeWorkerError('joint processed count regressed')
        # throughput_v1 (2026-11-05): under the native's Publication.per_batch last_selected_v1 the earlier frames of a
        # batch are tracked without a joint publication and declared in the selection ledger; each track is then
        # accounted for by exactly one receipt or one declared skip.
        skipped = result['selection'].get('publications_skipped', []) if latest else []
        if (not isinstance(skipped, list) or any(not isinstance(item, dict)
                or set(item) != {'source_id', 'source_index', 'time_s', 'reason'}
                or item['reason'] != 'per_batch_last_selected_v1' or type(item['source_index']) is not int for item in skipped)):
            raise NativeWorkerError('invalid skipped publication ledger')
        if not isinstance(result['publications'], list) or processed - self._joint_processed_count != len(result['publications']) + len(skipped):
            raise NativeWorkerError('every completed track requires exactly one joint receipt or one declared per-batch skip')
        self._joint_skipped_publications = getattr(self, '_joint_skipped_publications', 0) + len(skipped)
        for receipt in result['publications']:
            if not isinstance(receipt, dict) or set(receipt) != {'manifest_path', 'revision', 'manifest_sha256'}:
                raise NativeWorkerError('invalid joint receipt fields')
            revision, digest = receipt['revision'], receipt['manifest_sha256']
            if type(revision) is not int or revision != self._joint_last_revision + 1:
                raise NativeWorkerError('joint receipt revision is not continuous')
            path = Path(receipt['manifest_path'])
            if not path.is_absolute() or not path.resolve().is_relative_to(Path(self.joint_state_root)):
                raise NativeWorkerError('joint manifest escaped native output')
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise NativeWorkerError('invalid joint receipt hash')
            self._joint_last_revision = revision
        self._joint_processed_count, self._snapshot_time = processed, stamp
        return result

    def close(self, *, deadline_monotonic_s=None):
        """Owner-only terminal reconciliation; late native results earn no credit."""
        if deadline_monotonic_s is None:
            return super().close()
        import subprocess
        import threading

        deadline = float(deadline_monotonic_s)
        if not math.isfinite(deadline):
            raise ValueError('native cleanup deadline must be finite')
        previous = getattr(self, 'native_cleanup_receipt', None)
        if self._closed:
            if previous is None:
                raise NativeWorkerError('native client already closed without bounded cleanup proof')
            if not previous['clean_exit']:
                error = NativeWorkerError(previous['cleanup_error'])
                error.receipt = previous
                raise error
            return previous

        def counters():
            return dict(last_completed_revision=self._joint_last_revision,
                        completed_track_count=self._joint_processed_count,
                        snapshot_time_s=self._snapshot_time)

        started = time.monotonic()
        work_deadline = deadline - .1
        receipt = dict(schema='raum_joint_native_cleanup_v1', worker_pid=self.process.pid,
            owner_thread_ident=threading.get_ident(), started_monotonic_s=started,
            deadline_monotonic_s=deadline, work_deadline_monotonic_s=work_deadline,
            pending_request=list(self._pending) if self._pending else None,
            pending_reply_censored=False, late_state_credit=False, late_publication_credit=False,
            native_disk_publications_may_exist=self._pending is not None,
            late_discarded_publication_refs=[], discarded_refs_authenticated=False,
            input_drain=False, online_counters_before=counters(), forced_signals=[],
            close_request_id=None, close_rpc_completed=False, cleanup_error=None)
        phase = 'entry'
        try:
            if self._pending is not None:
                phase = 'pending_reply'
                receipt['pending_reply_started_monotonic_s'] = time.monotonic()
                if time.monotonic() >= work_deadline:
                    raise NativeWorkerTimeout('native cleanup budget exhausted before pending reply')
                # The held reply parser checks the original ID/error. No joint
                # result validator, publication loader or counter update runs.
                pending_result = self.wait_pending(max(0., work_deadline-time.monotonic()))
                if isinstance(pending_result, dict) and isinstance(pending_result.get('publications'), list):
                    receipt['late_discarded_publication_refs'] = [
                        {k: item.get(k) for k in ('manifest_path', 'revision', 'manifest_sha256')}
                        for item in pending_result['publications'] if isinstance(item, dict)]
                del pending_result
                receipt['pending_reply_censored'] = True
                receipt['pending_reply_completed_monotonic_s'] = time.monotonic()
                if time.monotonic() >= work_deadline:
                    raise NativeWorkerTimeout('native pending reply arrived after cleanup work deadline')
            phase = 'close_rpc'
            if time.monotonic() >= work_deadline:
                raise NativeWorkerTimeout('native cleanup budget exhausted before close RPC')
            receipt['close_request_id'] = self._sequence + 1
            receipt['close_request_started_monotonic_s'] = time.monotonic()
            result = self._request('close', {}, timeout=max(0., work_deadline-time.monotonic()), deadline=work_deadline)
            if (not isinstance(result, dict) or result.get('closed') is not True
                    or result.get('final_optimization') is not False):
                raise NativeWorkerError('invalid terminal native close acknowledgement')
            receipt['close_rpc_completed'] = True
            receipt['close_reply_completed_monotonic_s'] = time.monotonic()
            phase = 'reap'
            self.process.wait(timeout=max(0., work_deadline-time.monotonic()))
            receipt['native_reaped_monotonic_s'] = time.monotonic()
            if self.process.returncode != 0:
                raise NativeWorkerError('native child exited with code '+str(self.process.returncode))
        except Exception as exc:
            receipt['cleanup_error'] = f'{phase}: {type(exc).__name__}: {exc}'
        finally:
            receipt['teardown_started_monotonic_s'] = time.monotonic()
            if self.process.poll() is None:
                if receipt['cleanup_error'] is None:
                    receipt['cleanup_error'] = 'native child remained running after close'
                self.process.terminate()
                receipt['forced_signals'].append('TERM')
                receipt['terminate_monotonic_s'] = time.monotonic()
                try:
                    self.process.wait(timeout=min(.04, max(0., deadline-time.monotonic())))
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    receipt['forced_signals'].append('KILL')
                    receipt['kill_monotonic_s'] = time.monotonic()
                    try:
                        self.process.wait(timeout=max(0., deadline-time.monotonic()))
                    except subprocess.TimeoutExpired:
                        receipt['cleanup_error'] += '; native child not reaped within cleanup deadline'
            self._closed = True
            self._reader.join(timeout=max(0., deadline-time.monotonic()))
            receipt.update(returncode=self.process.poll(), stdout_reader_stopped=not self._reader.is_alive(),
                           online_counters_after=counters(), completed_monotonic_s=time.monotonic())
            receipt['online_counters_unchanged'] = receipt['online_counters_before'] == receipt['online_counters_after']
            if not receipt['stdout_reader_stopped'] or not receipt['online_counters_unchanged']:
                receipt['cleanup_error'] = (receipt['cleanup_error'] or '') + '; reader/counter cleanup invariant failed'
            if receipt['completed_monotonic_s'] > deadline:
                receipt['cleanup_error'] = (receipt['cleanup_error'] or '') + '; shared cleanup deadline exceeded'
            receipt['clean_exit'] = (receipt['cleanup_error'] is None and receipt['close_rpc_completed']
                and receipt['returncode'] == 0 and not receipt['forced_signals'])
            self.native_cleanup_receipt = receipt
            self._record(dict(event='joint_native_cleanup', **receipt))
            # Do not close stdout while its reader is still alive: that can block
            # indefinitely. An unstopped reader is already a failed receipt.
            streams = [self._stderr, self._log]
            if receipt['returncode'] is not None:
                streams.append(self.process.stdin)
            if receipt['stdout_reader_stopped']:
                streams.append(self.process.stdout)
            for stream in streams:
                stream.close()
        if not receipt['clean_exit']:
            error = NativeWorkerError(receipt['cleanup_error'] or 'native cleanup did not prove clean exit')
            error.receipt = receipt
            raise error
        return receipt
