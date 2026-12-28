"""Opt-in single-process current-pose room method; native math is unchanged."""
from dataclasses import replace
import copy
import hashlib
import math
import os
from pathlib import Path
import threading
import time

import numpy as np

from raum.planning.base_planner import HARNESS_UNUSED
from raum.policy.current_pose import CurrentPoseConsumer, RaumCurrentPoseAgent
from raum.policy.joint import VOLUME
from raum.planning.operational_volume import normalize_planning_volume
from raum.perception.joint_state import JointStateStore
from raum.perception.direct_client import DirectCurrentPoseClient
from raum.planning.evidence import validate_occupancy_resolution


NAME = 'raum-room-unified'


class UnifiedCurrentPoseConsumer(CurrentPoseConsumer):
    client_class = DirectCurrentPoseClient

    def enable_frontend_pose(self, policy, frontend_phase_policy='final_only_v1'):
        self._frontend_phase_policy = frontend_phase_policy
        extra = ({} if frontend_phase_policy == 'final_only_v1' else
            dict(frontend_phase_policy=frontend_phase_policy, early_admission=self._early_frontend_admission))
        self.client.register_frontend_pose_sink(policy=policy, sink=self._frontend_pose_sink, **extra)
        self._frontend_pose_enabled = True

    def close(self, *, deadline_monotonic_s=None):
        self._owner()
        self.closed = True
        result = self.client.close(deadline_monotonic_s=deadline_monotonic_s)
        receipt = dict(schema='joint_direct_native_owner_close_v1', native_pid=self.client.native_pid,
            native_closed_by_owner_thread=threading.get_ident(), native_child_created=False,
            native_cleanup_receipt=result, native_close_completed=result['clean_exit'],
            method_process_exit_observed=False)
        self.record(dict(event='native_direct_close_receipt', **receipt))
        return receipt


class RaumUnifiedAgent(RaumCurrentPoseAgent):
    consumer_class = UnifiedCurrentPoseConsumer

    def realtime_capabilities(self):
        capabilities = super().realtime_capabilities()
        capabilities['periodic_endpoint_capture_v1'] = True
        guard = getattr(self, '_init_watchdog', None)
        if guard and guard['retry_strokes'] > 0 and capabilities.get('continuous_takeoff_control_v1') is True:
            # Declared, counted retry strokes (policy/joint.py P2, init_retry_strokes): the platform
            # admits this many further takeoff starts, each only after the previous takeoff is
            # terminal and no command is active (realtime_runner takeoff_retry_v1).
            capabilities['takeoff_retry_v1'] = guard['retry_strokes']
        return capabilities

    # Diagnostics stay OS-visible on each append. Immutable state/proof files
    # retain their own durability boundaries, independent of this journal.
    _diagnostic_fsync_each_record = False

    def finalize_diagnostics(self, *, deadline_monotonic_s):
        """RPC-only final durability barrier after all method owners stop.

        Seal under the append lock, sync the complete journal and return an
        external receipt. Never append a self-success row after the barrier.
        The caller keeps the original shared cleanup deadline and marks a late
        or failed barrier nonnormal; exceptions carry the full failed receipt.
        """
        if (isinstance(deadline_monotonic_s, bool) or not isinstance(deadline_monotonic_s, (int,float))
                or not math.isfinite(deadline_monotonic_s)):
            raise ValueError('diagnostic finalization requires a finite original cleanup deadline')
        owned_deadline = getattr(self, '_cleanup_deadline_monotonic_s', None)
        deadline = deadline_monotonic_s if owned_deadline is None else min(deadline_monotonic_s, owned_deadline)
        previous = getattr(self, '_diagnostic_finalization_receipt', None)
        if previous is not None:
            if previous['clean']:
                return copy.deepcopy(previous)
            error = RuntimeError('diagnostic finalization previously failed')
            error.receipt = copy.deepcopy(previous)
            raise error
        receipt = dict(schema='unified_diagnostic_journal_finalization_v1', status='running',
            clean=False, sealed=False, path=str(self.ledger), rows=0, bytes=0, sha256=None,
            started_monotonic_s=time.monotonic(), original_deadline_monotonic_s=deadline,
            file_fsync=False, directory_fsync=False,
            durability='OS-visible append during acquisition; full journal durability only at successful owner shutdown')
        publication_timing = getattr(self, '_publication_timing', None)
        if publication_timing is not None:
            receipt['publication_timing'] = dict(status='not_exported',
                path=str(self.ledger.parent / 'publication-timing.json'),
                max_events=publication_timing.max_events)
        locked = False
        error = None
        try:
            live = [name for name in ('thread','watchdog','consumer')
                if isinstance(getattr(self,name,None),threading.Thread) and getattr(self,name).is_alive()]
            planner_owner = getattr(self, 'planner_owner', None)
            if any(thread.ident == planner_owner and thread.is_alive() for thread in threading.enumerate()):
                live.append('planner_owner')
            if live or getattr(self, 'planner', None) is not None:
                raise RuntimeError('diagnostic finalization requires stopped owners: '+str(live))
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('diagnostic finalization original deadline exhausted')
            locked = self._log_lock.acquire(timeout=remaining)
            if not locked:
                raise TimeoutError('diagnostic finalization lock exceeded original deadline')
            self._diagnostic_journal_sealed = True
            receipt['sealed'] = True
            if time.monotonic() >= deadline:
                raise TimeoutError('diagnostic finalization original deadline exhausted before sync')
            digest = hashlib.sha256()
            tail = b''
            with self.ledger.open('rb') as stream:
                os.fsync(stream.fileno())
                receipt['file_fsync'] = True
                for chunk in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(chunk)
                    receipt['bytes'] += len(chunk)
                    receipt['rows'] += chunk.count(b'\n')
                    tail = chunk[-1:]
                    if time.monotonic() >= deadline:
                        raise TimeoutError('diagnostic finalization exceeded original deadline while hashing')
            if receipt['bytes'] and tail != b'\n':
                raise RuntimeError('diagnostic journal has an incomplete final row')
            receipt['sha256'] = digest.hexdigest()
            descriptor = os.open(self.ledger.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
                receipt['directory_fsync'] = True
            finally:
                os.close(descriptor)
            if publication_timing is not None:
                try:
                    timing_receipt = publication_timing.export(
                        self.ledger.parent / 'publication-timing.json',
                        episode_id=self.config['episode_id'], deadline_monotonic_s=deadline)
                    receipt['publication_timing'] = dict(timing_receipt, status='completed')
                    if timing_receipt.get('complete') is not True:
                        raise RuntimeError('publication timing export is incomplete')
                except BaseException as caught:
                    receipt['publication_timing'].update(status='failed',
                        error_type=type(caught).__name__, error=str(caught))
                    failure_receipt = getattr(caught, 'receipt', None)
                    if failure_receipt is not None:
                        receipt['publication_timing']['failure_receipt'] = copy.deepcopy(failure_receipt)
                    raise
        except BaseException as caught:
            error = caught
            receipt.update(status='failed', error_type=type(caught).__name__, error=str(caught))
        finally:
            receipt['completed_monotonic_s'] = time.monotonic()
            receipt['within_deadline'] = receipt['completed_monotonic_s'] <= deadline
            if error is None and not receipt['within_deadline']:
                error = TimeoutError('diagnostic finalization exceeded original cleanup deadline')
                receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
            if error is None:
                receipt.update(status='completed', clean=True)
            self._diagnostic_finalization_receipt = copy.deepcopy(receipt)
            if locked:
                self._log_lock.release()
        if error is not None:
            error.receipt = copy.deepcopy(receipt)
            raise error
        return copy.deepcopy(receipt)

    def __init__(self, **options):
        publication_timing_max_events = options.pop('publication_timing_max_events', 0)
        if (type(publication_timing_max_events) is not int
                or not 0 <= publication_timing_max_events <= 200000):
            raise ValueError('publication_timing_max_events must be an integer in [0, 200000]')
        action_prefix = options.pop('action_execution_prefix_s', None)
        # Executed route prefix per decision; the launcher keeps it 0.5 s inside the action TTL.
        if action_prefix is not None and (type(action_prefix) not in (int, float)
                or not 0 < action_prefix <= 8.):
            raise ValueError('explicit action prefix must be in (0, 8] seconds')
        pose_policy = options.pop('native_pose_publication_policy', 'none')
        explicit_phase = 'frontend_phase_policy' in options
        phase_policy = options.pop('frontend_phase_policy', 'final_only_v1')
        if phase_policy not in ('final_only_v1','first_vi_phase_probe_v1','first_vi_phase_v1'):
            raise ValueError('unsupported frontend phase policy')
        if phase_policy != 'final_only_v1' and (pose_policy != 'frontend_pose_commit_v1'
                or options.get('gaussian_surface') is not True or options.get('local_obstacle_safety') is not True):
            raise ValueError('first VI phase requires qualified shared frontend and local safety')
        if pose_policy not in ('none', 'frontend_pose_commit_v1'):
            raise ValueError('unsupported native pose publication policy')
        if pose_policy != 'none' and options.get('gaussian_surface') is not True:
            raise ValueError('frontend pose publication requires the shared Gaussian path')
        # This planner-only option must never reach the native worker's kwargs.
        self._occupancy_resolution_m = validate_occupancy_resolution(options.pop('occupancy_resolution_m', None))
        self._local_obstacle_safety = options.pop('local_obstacle_safety', False)
        if type(self._local_obstacle_safety) is not bool:
            raise ValueError('local_obstacle_safety must be an explicit boolean')
        self._current_start_prior = options.pop('current_start_prior', False)
        if type(self._current_start_prior) is not bool:
            raise ValueError('current_start_prior must be an explicit boolean')
        if self._current_start_prior and not self._local_obstacle_safety:
            raise ValueError('current_start_prior requires local_obstacle_safety')
        observer_map_export = options.pop('observer_map_export', False)
        if type(observer_map_export) is not bool:
            raise ValueError('observer_map_export must be an explicit boolean')
        observer_debug_recording = options.pop('observer_debug_recording', False)
        if type(observer_debug_recording) is not bool:
            raise ValueError('observer_debug_recording must be an explicit boolean')
        if options.get('planner_timing_policy', 'roi_timing_graph_keys_v1') != 'roi_timing_graph_keys_v1':
            raise ValueError('unified method requires prepared deterministic current-pose room planning')
        super().__init__(**options)
        if action_prefix is not None:
            if self.room_runtime_policy != 'causal_room_runtime_v1':
                raise ValueError('short-action experiment requires the actual-wall room policy')
            self.max_execution_prefix_s = float(action_prefix)
        if pose_policy != 'none': self.config['native_pose_publication_policy'] = pose_policy
        if explicit_phase: self.config['frontend_phase_policy'] = phase_policy
        if options.get('gaussian_surface', False):
            from raum.planning.gaussian_map import GaussianRoomMap
            self.maps_class = GaussianRoomMap
        self._unified_prepared = False
        self._unified_reset_request = None
        self._observer_map_export = observer_map_export
        self._observer_debug_recording = observer_debug_recording
        self._display_writer = None
        self._query_display_writer = None
        self._kf_view_writer = None
        self._display_last_capture_s = float('-inf')
        self._display_capture_sequence = 0
        self._display_lock = threading.Lock()
        self._display_cancelled = False
        self._latest_native_identity = None
        self._publication_timing = None
        if publication_timing_max_events:
            from raum.perception.publication_timing import BoundedPublicationTiming
            self._publication_timing = BoundedPublicationTiming(publication_timing_max_events)

    def _capture_validated_snapshot(self, publication, snapshot):
        if self.config.get('gaussian_surface', False):
            from raum.perception.current_pose import is_validated_composite
            from raum.planning.gaussian_map import gauge_identity
            if not is_validated_composite(snapshot):
                raise ValueError('native coordinate identity requires an authenticated composite pin')
            native = snapshot.geometry_snapshot
            with self.condition:
                previous = self._latest_native_identity
                if previous is None or native.revision > previous[0]:
                    self._latest_native_identity = native.revision, gauge_identity(native)
        return super()._capture_validated_snapshot(publication, snapshot)

    def _planning_map_options(self):
        resolution = self._occupancy_resolution_m
        options = {} if resolution is None else dict(occupancy_resolution_m=resolution)
        if getattr(self, '_local_obstacle_safety', False):
            options['local_obstacle_safety'] = True
        if getattr(self, 'config', {}).get('gaussian_surface', False):
            if self.context is not None:
                options['episode_deadline_monotonic_s'] = self.context['deadline_monotonic_s']
            if (getattr(self, '_observer_map_export', False)
                    and getattr(self, '_observer_debug_recording', False)):
                options['kf_view_sink'] = self._capture_kf_view
        return options

    def planner_class(self, **options):
        if getattr(self, '_local_obstacle_safety', False):
            options['local_obstacle_safety'] = True
        if getattr(self, '_current_start_prior', False):
            options['current_start_prior'] = True
        planner = super().planner_class(**options)
        if getattr(self, '_observer_map_export', False):
            planner.display_sink = self._capture_query_display
        if getattr(self, 'config', {}).get('gaussian_surface', False):
            planner.independent_map_sources = True
            planner.local_observation_provider = self._fresh_local_observation
        return planner

    def _query_display_exporter(self):
        if self.stop or self._display_cancelled:
            return
        from raum.query_display import QueryDisplayWriter
        with self._display_lock:
            if self.stop or self._display_cancelled:
                return
            if self._query_display_writer is None:
                self._query_display_writer = QueryDisplayWriter(self.config['output_dir'],
                    episode_id=self.config['episode_id'], epoch_monotonic_s=self.context['epoch_monotonic_s'],
                    retain_all=getattr(self, '_observer_debug_recording', False))
            return self._query_display_writer

    def _capture_query_display(self, snapshot, evidence, catalog, arrays, request):
        writer = self._query_display_exporter()
        if writer is None:
            return
        began = time.monotonic()
        submitted = writer.capture(snapshot, evidence, catalog, arrays, request)
        self._record(dict(event='query_display_capture', submitted=submitted,
            owner_copy_wall_s=time.monotonic()-began, request_id=request.get('request_id'),
            source_time_s=request['reference_time_s']))

    def _capture_query_evaluation(self, snapshot, evidence, poses, records, request):
        writer = self._query_display_exporter()
        if writer is None:
            return
        began = time.monotonic()
        submitted = writer.capture_evaluation(snapshot, evidence, poses, records, request)
        self._record(dict(event='query_evaluation_display_capture', submitted=submitted,
            owner_copy_wall_s=time.monotonic()-began, request_id=request.get('request_id'),
            source_time_s=request['reference_time_s'], query_position_id=0 if records else None))

    def _capture_kf_view(self, snapshot, frame, evidence, rgb, alpha, completed_monotonic_s):
        if not getattr(self, '_observer_debug_recording', False) or self.stop or self._display_cancelled:
            return None
        from raum.kf_renderability import KfViewWriter
        with self._display_lock:
            if self.stop or self._display_cancelled:
                return None
            if self._kf_view_writer is None:
                self._kf_view_writer = KfViewWriter(self.config['output_dir'],
                    episode_id=self.config['episode_id'], epoch_monotonic_s=self.context['epoch_monotonic_s'],
                    record=self._record, retain_all=getattr(self, '_observer_debug_recording', False))
            writer = self._kf_view_writer
        # No hashing, file writes/fsync or journal writes on the cache owner.
        return writer.capture(snapshot, frame, evidence, rgb, alpha, completed_monotonic_s)

    def _latest_local_snapshot(self):
        with self.condition:
            for revision in sorted(self.publications, reverse=True):
                publication = self.publications[revision]
                if publication['ready_for_planning']:
                    pin = self.snapshot_handoff.lookup(publication)
                    if pin is not None:
                        return pin.geometry_snapshot
        raise ValueError('no authenticated current local-depth snapshot')

    def _fresh_local_observation(self, evidence):
        import hashlib
        import time
        from raum.planning.evidence import snapshot_local_observation, composite_local_observation
        from raum.planning.gaussian_map import gauge_identity
        started = time.monotonic()
        if self.config.get('native_pose_publication_policy', 'none') != 'frontend_pose_commit_v1':
            snapshot = self._latest_local_snapshot()
            if gauge_identity(snapshot) != gauge_identity(self.maps.committed_snapshot):
                raise ValueError('local-depth/map coordinate generation mismatch')
            grid = evidence.occupancy_grid
            return snapshot_local_observation(snapshot, evidence.gravity_transform,
                grid['bounds'][0], grid['effective_size_m'], grid['dimensions'])
        committed = self.maps.committed_snapshot
        gauge = gauge_identity(committed)
        from raum.perception.current_pose import is_validated_composite
        active = self._committed_pose_pin()
        if not is_validated_composite(active):
            raise ValueError('local-depth requires authenticated active request pin')
        if gauge_identity(active.geometry_snapshot) != gauge:
            raise ValueError('active local-depth/map coordinate generation mismatch')
        # Registry-ready pins and the guarded active request are candidates. References
        # survive eviction after this brief lock; no disk work is done here.
        with self.condition:
            pins = tuple(pin for publication in self.publications.values()
                if publication['ready_for_planning']
                and (pin := self.snapshot_handoff.lookup(publication)) is not None)
        if all(pin is not active for pin in pins):
            pins = (*pins, active)
        selected = self._select_local_observation(pins, gauge)
        return self._materialize_local_observation(evidence, committed, selected,
            preparation_started_monotonic_s=started)

    def _select_local_observation(self, pins, gauge):
        """Metadata-only selection from explicit authenticated immutable pins."""
        from raum.perception.current_pose import is_validated_composite
        from raum.planning.gaussian_map import gauge_identity
        candidates = []
        for pin in pins:
            if not is_validated_composite(pin):
                raise ValueError('local-depth selection requires authenticated composite pins')
            native = pin.geometry_snapshot
            if gauge_identity(native) != gauge:
                continue
            if native.keyframes:
                row = max(native.keyframes, key=lambda r: (r['time_s'],r['source_id']))
                candidates.append(((row['time_s'], native.metadata['input_watermark_s'], native.revision,
                    1, row['source_id']), 'native', pin, row))
            local = pin.local_observation
            if local is not None:
                candidates.append(((local['time_s'], local['input_watermark_s'], local['target_joint_revision'],
                    0, local['source_id']), 'frontend_local', pin, local))
        if not candidates:
            raise ValueError('no authenticated same-gauge local-depth operand')
        _, kind, pin, source = max(candidates, key=lambda item:item[0])
        return kind, pin, source

    def _materialize_local_observation(self, evidence, committed, selected, *,
                                       preparation_started_monotonic_s=None):
        """Owned CPU preparation; independent slow jobs never borrow RPC state."""
        from raum.planning.evidence import snapshot_local_observation, composite_local_observation
        from raum.perception.current_pose import is_validated_composite
        from raum.planning.gaussian_map import gauge_identity
        started = (time.monotonic() if preparation_started_monotonic_s is None
            else preparation_started_monotonic_s)
        kind, pin, source = selected
        gauge = gauge_identity(committed)
        if not is_validated_composite(pin) or gauge_identity(pin.geometry_snapshot) != gauge:
            raise ValueError('explicit local-depth/map coordinate generation mismatch')
        native = pin.geometry_snapshot
        grid = evidence.occupancy_grid
        args = (evidence.gravity_transform, grid['bounds'][0], grid['effective_size_m'], grid['dimensions'])
        if kind == 'frontend_local':
            raw = composite_local_observation(pin, *args)
            arrays = source['arrays']; descriptor = source['descriptor']
            pose_sha = descriptor['arrays']['pose_c2w_cv']['sha256']
            depth_sha = descriptor['arrays']['depth']['sha256']
            target, commit = source['target_joint_revision'], source['commit_revision']
            watermark = source['input_watermark_s']
        else:
            raw = snapshot_local_observation(native, *args)
            pose_sha = hashlib.sha256(native.component(source['source_id'], 'pose_c2w_cv').tobytes(order='C')).hexdigest()
            depth_sha = hashlib.sha256(native.component(source['source_id'], 'depth').tobytes(order='C')).hexdigest()
            target, commit = native.revision, None
            watermark = native.metadata['input_watermark_s']
        raw['provider'] = dict(kind=kind, source_id=raw['source_id'], source_time_s=raw['time_s'],
            measurement_pose_sha256=pose_sha, depth_sha256=depth_sha, host_revision=pin.host_revision,
            native_revision=native.revision, commit_revision=commit, target_joint_revision=target,
            estimator_input_watermark_s=watermark, gauge=list(gauge),
            preparation_started_monotonic_s=started, preparation_completed_monotonic_s=time.monotonic())
        if kind == 'frontend_local' and 'frontend_boundary' in source:
            from raum.planning.metrics import serial
            raw['provider'].update(frontend_boundary=source['frontend_boundary'],
                frontend_phase_receipt=serial(source['frontend_phase_receipt']))
        return raw

    def _map_action_qualified(self):
        if not self.config.get('gaussian_surface', False):
            return True
        from raum.planning.gaussian_map import gauge_identity
        try:
            return (self._latest_native_identity[1]
                    == gauge_identity(self.maps.committed_snapshot)
                    == gauge_identity(self._active_pose_pin.geometry_snapshot))
        except (ValueError, AttributeError, TypeError):
            return False

    def _update_planning_map(self, snapshot, deadline_monotonic_s):
        if self.config.get('gaussian_surface', False):
            self.maps._deadline = self.context['deadline_monotonic_s']
            self.maps._record = self._record
        result = super()._update_planning_map(snapshot, deadline_monotonic_s)
        if self.config.get('gaussian_surface', False):
            # Gaussian/KF viewing consumes already-published native snapshots.
            # It does not need a second export of derived navigation geometry.
            return result
        # Display work belongs to this same planner owner and original decision
        # budget. The inherited caller still performs its final age/TTL checks.
        if not self._observer_map_export or self.stop or self._display_cancelled:
            return result
        started = time.monotonic()
        if started-self._display_last_capture_s < 1. or deadline_monotonic_s-started < .05:
            return result
        self._display_last_capture_s = started
        try:
            from raum.map_display import MapDisplayWriter, capture_committed_map
            with self._display_lock:
                if self.stop or self._display_cancelled:
                    return result
                if self._display_writer is None:
                    self._display_writer = MapDisplayWriter(self.config['output_dir'],
                        episode_id=self.config['episode_id'],
                        epoch_monotonic_s=self.context['epoch_monotonic_s'],
                        deadline_monotonic_s=self.context['deadline_monotonic_s'], record=self._record)
            self._display_capture_sequence += 1
            capture = capture_committed_map(self.maps, episode_id=self.config['episode_id'],
                capture_sequence=self._display_capture_sequence,
                epoch_monotonic_s=self.context['epoch_monotonic_s'],
                deadline_monotonic_s=deadline_monotonic_s,
                episode_deadline_monotonic_s=self.context['deadline_monotonic_s'])
            # Copy elapsed time is charged here before control may proceed.
            if self.stop or self._display_cancelled or time.monotonic() >= deadline_monotonic_s:
                raise TimeoutError('optional display lost original decision authority')
            submitted = self._display_writer.submit(capture)
            self._record(dict(event='map_display_capture', capture_sequence=self._display_capture_sequence,
                native_revision=snapshot.revision, owner_copy_wall_s=time.monotonic()-started,
                submitted=submitted, deadline_monotonic_s=deadline_monotonic_s,
                original_source_time_s=capture['manifest']['source_time_s']))
        except Exception as error:
            # A committed map never rolls back because an optional observer fails.
            try:
                self._record(dict(event='map_display_capture_error', error_type=type(error).__name__,
                    error=str(error), owner_copy_wall_s=time.monotonic()-started,
                    committed_map_preserved=True))
            except Exception:
                pass
        return result

    def cancel_streaming(self, reason='runtime close', *, deadline_monotonic_s=None):
        # Cancellation admission is thread-safe and signals only; the planner
        # owner retains join/cleanup ownership after its current call unwinds.
        with self._display_lock:
            self._display_cancelled = True
            if self._display_writer is not None:
                self._display_writer.stop_admission()
            if getattr(self, '_query_display_writer', None) is not None:
                self._query_display_writer.stop_admission()
            if getattr(self, '_kf_view_writer', None) is not None:
                self._kf_view_writer.stop_admission()
        if self.config.get('gaussian_surface', False) and self.maps is not None:
            self.maps.stop_admission()
        return super().cancel_streaming(reason, deadline_monotonic_s=deadline_monotonic_s)

    def close_planning(self):
        if self.planner_owner is not None and self.planner_owner != threading.get_ident():
            raise RuntimeError('unified display cleanup requires planner owner')
        receipt = None
        deadline = self._owner_cleanup_deadline('unified_display')
        # Cache work may still unwind and invoke its sink. Close admission before
        # joining any writer, and never hold this lifecycle lock during a join.
        with self._display_lock:
            self._display_cancelled = True
            if getattr(self, '_kf_view_writer', None) is not None:
                self._kf_view_writer.stop_admission()
        try:
            try:
                try:
                    if getattr(self, '_kf_view_writer', None) is not None:
                        kf_receipt = self._kf_view_writer.close(deadline_monotonic_s=deadline)
                        self._record(dict(event='kf_view_writer_closed', **kf_receipt))
                        if not kf_receipt['clean_exit']:
                            raise RuntimeError('KF view writer did not stop within owned cleanup deadline')
                        if getattr(self, '_observer_debug_recording', False) and not kf_receipt.get('retention_complete', False):
                            raise RuntimeError('KF debug recording incomplete; inspect writer receipt')
                finally:
                    if getattr(self, '_query_display_writer', None) is not None:
                        query_receipt = self._query_display_writer.close(deadline_monotonic_s=deadline)
                        self._record(dict(event='query_display_writer_closed', **query_receipt))
                        if not query_receipt['clean_exit']:
                            raise RuntimeError('query display writer did not stop within owned cleanup deadline')
                        if getattr(self, '_observer_debug_recording', False) and not query_receipt.get('retention_complete', False):
                            raise RuntimeError('Query debug recording incomplete; inspect writer receipt')
            finally:
                if self._display_writer is not None:
                    receipt = self._display_writer.close(deadline_monotonic_s=deadline)
        finally:
            try:
                if self.config.get('gaussian_surface', False) and self.maps is not None:
                    cache_receipt = self.maps.close(deadline)
                    self._record(dict(event='Gaussian_cache_owner_closed', **cache_receipt))
            finally:
                super().close_planning()
        if receipt is not None and not receipt['clean_exit']:
            raise RuntimeError('map display writer did not stop within owned cleanup deadline')

    def info(self):
        info = super().info()
        priors = list(info.required_priors)
        if getattr(self, '_current_start_prior', False):
            priors.append('current_estimated_camera_single_cell_start')
        volume_suffix = self._planning_volume_info_suffix()
        return replace(info, name=NAME + '-' + self.config['bootstrap_policy'] + volume_suffix,
                       conda_env='active-recon', required_priors=priors)

    def reset(self, seed, task=None):
        # _StreamingWorker invokes reset before it starts the planner owner.
        # Defer the inherited native thread launch to the planner setup barrier.
        if self._unified_reset_request is not None or self.started:
            raise RuntimeError('unified adapter cannot reset/restart')
        if seed != self.config['seed'] or task is not None:
            raise ValueError('reset seed/task differs from unified configuration')
        self._unified_reset_request = dict(seed=seed, task=task)

    def prepare_planning(self):
        """Complete process globals and planner setup before native init/seeding."""
        if self._unified_reset_request is None or self._unified_prepared:
            raise RuntimeError('unified preparation requires one deferred reset')
        super().prepare_planning()
        native_root = Path(self.config['native_worker_path']).resolve().parent
        before = os.getcwd()
        # Native init and lazy Estimator construction rely on ROOT-relative resources.
        # Establish one dedicated method cwd at setup, before sensing starts;
        # never switch process cwd around concurrent native/planner calls.
        os.chdir(native_root)
        map_options = self._planning_map_options()
        if self.config.get('gaussian_surface', False):
            map_options['prepared_graph_key_table'] = self.prepared_graph_key_table
        self.maps = self.maps_class(repo_root=self.config['repo_root'], volume=normalize_planning_volume(getattr(self, 'planning_volume_m', None)),
            device=self.config['device'], variant=self.config['variant'], **map_options)
        self.planner = self.planner_class(variant=self.config['variant'], repo_root=self.config['repo_root'],
            device=self.config['device'], seed=self.config['seed'], speed=.5,
            preset='activebench_frontend_only_v1', output_dir=None)
        # The original lazy block performs this reset. Move it before native
        # seeding so the subsequent lazy estimator constructor keeps its RNG.
        np.random.seed(self.config['seed'])
        self._unified_prepared = True
        self._record(dict(event='unified_planner_setup_completed', setup_monotonic_s=time.monotonic(),
            method_pid=os.getpid(), planner_owner_thread=threading.get_ident(),
            cwd_before=before, method_cwd=os.getcwd(), cwd_policy='fixed_native_root_before_sensing',
            native_initialization_started=False, planner_rng_reset_before_native_seed=True,
            planner_algorithm='deterministic_room_reserve_proposals_and_cal_utility',
            planning_map_options={key: ('completed_native_kf_cpu_bundle' if key == 'kf_view_sink' else value)
                for key, value in self._planning_map_options().items()},
            current_start_prior=getattr(self, '_current_start_prior', False),
            observer_map_export=self._observer_map_export,
            observer_debug_recording=self._observer_debug_recording,
            publication_transport=('buffered_immutable_files_checkpoint_after_reap'
                if self.config.get('persistence_policy', 'per_publication') == 'end_of_run'
                else 'durable_immutable_components_unchanged')))
        super().reset(**self._unified_reset_request)

    def start_streaming(self, **callbacks):
        if not self._unified_prepared:
            raise RuntimeError('unified method requires planner setup barrier before native owner start')
        return super().start_streaming(**callbacks)

    def _configure_consumer(self, consumer):
        super()._configure_consumer(consumer)
        if not self._unified_prepared or self.planner is None or self.maps is None:
            raise RuntimeError('unified native setup preceded planner preparation')
        # Construction only authenticates the immutable root; map/planner work
        # still belongs exclusively to the existing planner owner. Supplying the
        # store also skips the original lazy planner RNG reset in base.plan.
        self.planner_store = JointStateStore(consumer.client.joint_state_root, self.config['episode_id'],
            depth_validity_policy=self.config['depth_validity_policy'],
            gaussian_surface=self.config.get('gaussian_surface', False),
            content_audit_policy=self.config.get('content_audit_policy', 'full'))
        if self.config.get('native_pose_publication_policy', 'none') != 'none':
            if self.config.get('frontend_phase_policy', 'final_only_v1') == 'final_only_v1':
                consumer.enable_frontend_pose(self.config['native_pose_publication_policy'])
            else:
                consumer.enable_frontend_pose(self.config['native_pose_publication_policy'], self.config['frontend_phase_policy'])
        publication_timing = getattr(self, '_publication_timing', None)
        if publication_timing is not None:
            consumer.composite_store.timing = publication_timing.bind(
                episode_id=self.config['episode_id'], native_pid=consumer.client.native_pid,
                owner='unified_native')
        self._record(dict(event='unified_method_owners', method_pid=os.getpid(),
            native_owner_pid=consumer.client.native_pid, native_child_created=False,
            perception_owner_thread=threading.get_ident(), planner_owner_thread=self.planner_owner,
            separate_owner_threads=threading.get_ident() != self.planner_owner,
            transport=consumer.client.transport, native_rng_reset_after_setup=False))


def build(options):
    options = dict(options)
    planning_policy = options.pop('planning_policy', None)
    if planning_policy is not None:
        if planning_policy != 'native_r3con_plan_v1':
            raise ValueError('unsupported explicit planning_policy')
        if options.pop('input_mode', 'minimal') != 'minimal':
            raise ValueError('native R3CON control requires minimal causal inputs')
        for key in HARNESS_UNUSED:
            options.pop(key, None)
        from raum.policy.native_r3con_control import NativeR3ConControlAgent
        return NativeR3ConControlAgent(**options)
    goal_policy = options.pop('goal_action_policy', 'none')
    if goal_policy not in ('none', 'goal_action_split_v1'):
        raise ValueError('unsupported goal/action planning policy')
    goal_map_policy = options.pop('goal_map_policy', 'exact_map_v1')
    if goal_map_policy not in ('exact_map_v1', 'historical_score_v1'):
        raise ValueError('unsupported goal map policy')
    if goal_map_policy != 'exact_map_v1' and goal_policy != 'goal_action_split_v1':
        raise ValueError('historical goal map policy requires goal_action_split_v1')
    explicit_production = 'goal_production_policy' in options
    production_policy = options.pop('goal_production_policy', 'rpc_v1')
    if production_policy not in ('rpc_v1', 'ready_state_v1'):
        raise ValueError('unsupported goal production policy')
    if explicit_production and goal_policy != 'goal_action_split_v1':
        raise ValueError('goal production policy requires goal_action_split_v1')
    explicit_pose_age = 'pose_source_age_policy' in options
    pose_age_policy = options.pop('pose_source_age_policy', 'bounded_v1')
    if pose_age_policy not in ('bounded_v1', 'no_upper_bound_v1'):
        raise ValueError('unsupported pose source age policy')
    if explicit_pose_age and goal_policy != 'goal_action_split_v1':
        raise ValueError('pose source age policy requires goal_action_split_v1')
    phase_policy = options.get('frontend_phase_policy', 'final_only_v1')
    if phase_policy not in ('final_only_v1','first_vi_phase_probe_v1','first_vi_phase_v1'):
        raise ValueError('unsupported frontend phase policy')
    if phase_policy != 'final_only_v1' and (goal_policy != 'goal_action_split_v1'
            or production_policy != 'rpc_v1' or pose_age_policy != 'no_upper_bound_v1'):
        raise ValueError('first VI phase experiment requires goal split rpc_v1 and no_upper_bound_v1')
    if options.pop('input_mode', 'minimal') != 'minimal':
        raise ValueError('unified method requires minimal causal sensor inputs')
    for key in HARNESS_UNUSED:
        options.pop(key, None)
    if goal_policy == 'goal_action_split_v1':
        from raum.policy.goal_actions import RaumGoalActionAgent
        return RaumGoalActionAgent(goal_map_policy=goal_map_policy,
            goal_production_policy=production_policy, pose_source_age_policy=pose_age_policy, **options)
    return RaumUnifiedAgent(**options)


build.activebench_factory_inputs = {'schema': 'activebench_factory_inputs_v1', 'requires': []}
