#!/usr/bin/env python3
"""Opt-in architectural attribution around the unchanged native worker.

This diagnostic entrypoint does not support off-grid RGB or change native BA.
Minimal observations add no CUDA fences. Synchronized diagnostic stage clocks
are separate evidence and must never be pooled with minimal throughput runs.
"""
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from native_worker import NativeWorker, StageProfiler, serve

VERSION = 'backlog_controls_v1'
NUMERIC_STAGES = {'visual_ba_outer', 'regular_inertial_ba_outer',
    'InitializeGravityDirectionDynamic', 'InitializeVeloBiasGdir',
    'InitializeFullInertialBA', 'BA_prepare', 'native_visual_solve',
    'native_inertial_solve', 'reintegrate_all', 'rm_and_reintegrate',
    'rescale', 'DepthVideo__preintegrate', 'frontend_graph_update',
    'initial_graph_network_update', 'regular_graph_update'}
ARGUMENT_STAGES = {'native_visual_solve', 'native_inertial_solve',
    'InitializeGravityDirectionDynamic', 'InitializeVeloBiasGdir',
    'InitializeFullInertialBA', 'BA_prepare'}


def validate_control(control):
    expected = {'version', 'publication', 'observer', 'equivalence'}
    if not isinstance(control, dict) or set(control) != expected:
        raise ValueError('backlog_control requires exact version/publication/observer/equivalence fields')
    if (control['version'] != VERSION or control['publication'] not in ('none', 'full')
            or control['observer'] not in ('reference', 'minimal', 'diagnostic')
            or control['equivalence'] not in ('final', 'per_track')):
        raise ValueError('unsupported backlog_control settings')
    if control['observer'] == 'reference' and (control['publication'] != 'full' or control['equivalence'] != 'final'):
        raise ValueError('reference requires full publication and final-only export')
    return copy.deepcopy(control)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class BacklogControlWorker(NativeWorker):
    def __init__(self):
        super().__init__()
        self.control = None
        self.backlog_root = None
        self.clock = time.monotonic
        self.hooks = []
        self.solver_calls, self.solver_iterations, self.operation_calls = {}, {}, {}
        self.transfer_bytes = {}
        self.phase = 'setup'
        self.retained_indices, self.admitted_delta, self.culled_delta = [], [], []
        self.request_index = -1
        self.track_boundaries = {}
        self.diagnostic = None
        self.integration = {'branch': 'not_constructed'}
        self.solver_argument_observations = []
        self.solver_argument_index = 0
        self.current_source_index = self.current_source_time_s = None
        self.unknown_scopes = ['receive_parse', 'response_serialization',
            'component_hash_vs_reuse_verification_vs_serialization', 'individual_file_fsync_vs_manifest_commit']

    def init(self, request):
        # Validate before any directory/native import/estimator startup.
        self.control = validate_control(request.get('backlog_control'))
        if (request.get('publication_mode') != 'joint_components_v1'
                or request.get('preset') != 'activebench_frontend_only_v1'
                or request.get('profile_stages', False) is not False
                or request.get('fill_current_pose', False) is not False
                or request.get('rgb_support_policy', 'none') != 'none'):
            raise ValueError('backlog control requires unchanged joint frontend-only, no legacy profiler/filter/filler')
        result = super().init(request)
        self.backlog_root = self.output / 'backlog'
        self.backlog_root.mkdir(exist_ok=False)
        (self.backlog_root / 'control.json').write_text(json.dumps(self.control, indent=2))
        if self.control['observer'] == 'diagnostic':
            import cv2
            import reconstruct
            self._wrap(self.history, 'stage', 'input_history_validation')
            self._wrap(cv2, 'imdecode', 'RGB_decode')
            self._wrap(reconstruct, 'prepare_image', 'RGB_prepare')
        # Parent protocol initialization/ingest/close responses remain unchanged.
        return result

    def _write(self, name, event):
        with (self.backlog_root / name).open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')

    def _wrap(self, owner, attribute, stage, *, iterations=None, before=None, after=None):
        original = getattr(owner, attribute)
        @functools.wraps(original)
        def observed(*args, **kwargs):
            self.operation_calls[stage] = self.operation_calls.get(stage, 0) + 1
            count = iterations(args, kwargs) if iterations else 1
            if stage in NUMERIC_STAGES:
                self.solver_calls[stage] = self.solver_calls.get(stage, 0) + 1
                self.solver_iterations[stage] = self.solver_iterations.get(stage, 0) + int(count)
            if before:
                before(args, kwargs)
            observation = self._solver_arguments(stage, args, kwargs) if self.diagnostic and stage in ARGUMENT_STAGES else None
            def function():
                if observation is not None:
                    observation['native_call_begin_monotonic_s'] = self.clock()
                try:
                    return original(*args, **kwargs)
                finally:
                    if observation is not None:
                        observation['native_call_end_monotonic_s'] = self.clock()
            try:
                result = self.diagnostic.run(stage, function) if self.diagnostic else function()
            except BaseException as exc:
                if observation is not None:
                    observation.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
                raise
            finally:
                if observation is not None:
                    observation.setdefault('status', 'completed')
                    observation['wrapper_end_after_diagnostic_fence_monotonic_s'] = self.clock()
                    self.solver_argument_observations.append(observation)
            if after:
                after(args, kwargs, result)
            return result
        setattr(owner, attribute, observed)
        self.hooks.append((owner, attribute, original))

    def _solver_arguments(self, stage, args, kwargs):
        """Diagnostic metadata only: never materialize any tensor values."""
        def argument(name, position, default=None):
            return kwargs.get(name, args[position] if len(args)>position else default)
        def scalar(value):
            return int(value) if isinstance(value, np.integer) else float(value) if isinstance(value, np.floating) else value if type(value) in (int, float) else None
        def cardinality(value):
            return int(value.numel()) if hasattr(value, 'numel') else int(value.size) if isinstance(value, np.ndarray) else None
        def shape(value):
            return list(value.shape) if hasattr(value, 'shape') else None
        self.solver_argument_index += 1
        observation = dict(schema=VERSION, solver_call_index=self.solver_argument_index,
            request_index=self.request_index, source_index=self.current_source_index,
            source_time_s=self.current_source_time_s, source_id=None, stage=stage,
            wrapper_begin_before_diagnostic_fence_monotonic_s=self.clock(),
            t0=None, t1=None, visual_ii_count=None, visual_jj_count=None,
            requested_iterations=1, inertial_factor_tensor_shape=None,
            initial_adjacent_preintegration_edge_count=None,
            metadata_semantics='Python scalars and tensor cardinality/shape only; unknown values stay null; no value transfer')
        if stage=='native_visual_solve':
            t0,t1=argument('t0',8),argument('t1',9)
            ii,jj=argument('ii',6),argument('jj',7)
            observation['requested_iterations']=scalar(argument('itrs',10))
        elif stage=='native_inertial_solve':
            t0,t1=argument('t0',13),argument('t1',14)
            ii,jj=argument('ii',11),argument('jj',12)
            observation['requested_iterations']=scalar(argument('itrs',15))
            observation['inertial_factor_tensor_shape']=shape(argument('Hint',6))
        elif stage=='BA_prepare':
            t0,t1=kwargs.get('t0'),kwargs.get('t1')
            ii,jj=argument('ii',6),argument('jj',7)
        else:
            t0,t1=argument('t0',0),argument('t1',1)
            ii=argument('ii',8) if stage=='InitializeFullInertialBA' else None
            jj=None
            begin,end=scalar(t0),scalar(t1)
            if begin is not None and end is not None:
                observation['initial_adjacent_preintegration_edge_count']=max(0,int(end-begin)-1)
        observation.update(t0=scalar(t0),t1=scalar(t1),visual_ii_count=cardinality(ii),visual_jj_count=cardinality(jj))
        return observation

    def _diagnostic_event(self, status):
        observations = copy.deepcopy(self.solver_argument_observations)
        for observation in observations:
            index = observation['source_index']
            if index is not None and self.history is not None and 0 <= index < len(self.history.frames):
                observation['source_id'] = self.history.frames[index]['source_id']
        return dict(schema=VERSION, request_index=self.request_index, status=status,
            profile=self.diagnostic.report(), solver_argument_observations=observations)

    def _restore(self):
        for owner, attribute, original in reversed(self.hooks):
            setattr(owner, attribute, original)
        self.hooks.clear()

    def measured(self, name, function, *args, **kwargs):
        if self.diagnostic:
            return self.diagnostic.run(name, function, *args, **kwargs)
        return function(*args, **kwargs)

    def _ingest(self, request, joint=False):
        if self.control is None or not joint:
            raise ValueError('experimental control requires initialized joint ingest')
        if self.control['observer'] == 'reference':
            return super()._ingest(request, joint=True)
        self.request_index += 1
        started = self.clock()
        if self.control['observer'] == 'diagnostic':
            import torch
            self.diagnostic = StageProfiler(torch.cuda.synchronize, self.clock)
            self.solver_argument_observations = []
        try:
            result = super()._ingest(request, joint=True)
            if self.control['publication'] == 'none':
                result = dict(result, publications=[])
        except Exception as exc:
            self._write('compact_requests.jsonl', dict(schema=VERSION, request_index=self.request_index,
                snapshot_time_s=request.get('snapshot_time_s'), native_dispatch_monotonic_s=started,
                native_handler_end_before_observer_io_monotonic_s=self.clock(),
                status='failed', error=type(exc).__name__ + ': ' + str(exc)))
            if self.diagnostic:
                self._write('diagnostics.jsonl', self._diagnostic_event('failed'))
                self.diagnostic = None
            raise
        ended = self.clock()
        self._write('compact_requests.jsonl', dict(schema=VERSION, request_index=self.request_index,
            snapshot_time_s=request['snapshot_time_s'], native_dispatch_monotonic_s=started,
            native_handler_end_before_observer_io_monotonic_s=ended,
            inclusive_handler_before_observer_io_wall_s=ended-started,
            publication_count=len(result['publications']), processed_rgb_count=result['processed_rgb_count'],
            missing_scopes=self.unknown_scopes, status='completed'))
        if self.diagnostic:
            self._write('diagnostics.jsonl', self._diagnostic_event('completed'))
        self.diagnostic = None
        return result

    def attach_stage_observers(self):
        """Install forwarding hooks after the native constructor, before track."""
        if self.control['observer'] == 'reference':
            return super().attach_stage_observers()
        slam, video = self.slam, self.slam.video
        frontend = slam.frontend
        graph = frontend.graph
        frontend_module = sys.modules[type(frontend).__module__]
        video_module = sys.modules[type(video).__module__]
        self.integration = dict(branch='cpp' if video.use_imu_cpp else 'python',
            native_module_path=None, native_module_sha256=None)
        if video.use_imu_cpp:
            native_module = video_module._imu_integrator_cpp_mod
            path = Path(native_module.__file__).resolve()
            self.integration.update(native_module_path=str(path), native_module_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        self._wrap(slam, 'track', 'native_track', before=self._track_begin, after=self._track_end)
        self._wrap(video, 'append', 'keyframe_admission', after=self._admit)
        self._wrap(type(graph), 'rm_keyframe', 'keyframe_cull', after=self._cull)
        for attribute, stage in [('cuda_ba', 'visual_ba_outer'), ('inertial_ba', 'regular_inertial_ba_outer')]:
            self._wrap(video, attribute, stage, iterations=lambda args, kwargs: kwargs.get('itrs', args[7] if len(args)>7 else 2))
        for attribute in ('reintegrate_all', 'rm_and_reintegrate', 'rescale', '_DepthVideo__preintegrate'):
            self._wrap(video, attribute, attribute.lstrip('_'))
        for attribute in ('InitializeGravityDirectionDynamic', 'InitializeVeloBiasGdir', 'InitializeFullInertialBA', 'BA_prepare'):
            # Frontend imported these directly; patch its actual bound module.
            self._wrap(frontend_module, attribute, attribute)
        self._wrap(frontend, '_TrackFrontend__graph_update', 'frontend_graph_update',
            iterations=lambda args, kwargs: kwargs.get('iters', args[0] if args else 0))
        self._wrap(type(graph), 'get_network_update_full_graph', 'initial_graph_network_update')
        self._wrap(graph, 'update', 'regular_graph_update')
        self._wrap(slam.filterx, 'track', 'motion_filter')
        self._wrap(slam.filterx, 'prior_extractor', 'monocular_priors')
        if video.dynamics is not None:
            self._wrap(video.dynamics, '_encode', 'FiT3D_encode')
            self._wrap(video.dynamics, 'update', 'uncertainty_update')
        # Actual backend solve counts; wrapper outer iteration requests remain
        # separate to avoid calling their counts actual successful solve counts.
        backend = video_module.raum_backends
        self._wrap(backend, 'ba', 'native_visual_solve', iterations=lambda args, kwargs: args[10])
        self._wrap(backend, 'inertial_ba', 'native_inertial_solve', iterations=lambda args, kwargs: args[15])
        publisher = self.joint_publisher
        self._wrap(publisher, 'publish', 'component_atomic_publication',
            before=self._publication_begin,
            after=lambda args, kwargs, result: self.track_boundaries.update(atomic_publication_end_monotonic_s=self.clock()))
        if self.control['observer'] == 'diagnostic':
            self._wrap(publisher, '_component', 'component_discovery_verify_serialize_persist')
            # Narrow Tensor.cpu observation records transfers without replacing
            # tensors/values. Shared process has one foreground native owner.
            import torch
            self._wrap(torch.Tensor, 'cpu', 'tensor_cpu_transfer', before=self._transfer_begin)

    def _publication_begin(self, args, kwargs):
        self.track_boundaries['extraction_end_monotonic_s'] = self.clock()
        self.phase = 'component_publication'

    def _transfer_begin(self, args, kwargs):
        tensor = args[0]
        key = self.phase + ('_device_to_host_bytes' if tensor.device.type != 'cpu' else '_already_cpu_bytes')
        self.transfer_bytes[key] = self.transfer_bytes.get(key, 0) + tensor.numel() * tensor.element_size()

    def _track_begin(self, args, kwargs):
        self.phase = 'native_tracking'
        self.current_source_index = int(args[0])
        self.current_source_time_s = float(args[1])
        self.admitted_delta, self.culled_delta = [], []
        self.track_boundaries = dict(track_begin_monotonic_s=self.clock(),
            preparation_and_construction_end_monotonic_s=self.clock())

    def _track_end(self, args, kwargs, result):
        self.track_boundaries['track_return_monotonic_s'] = self.clock()

    def _admit(self, args, kwargs, result):
        index = int(args[0])
        self.retained_indices.append(index)
        self.admitted_delta.append(index)

    def _cull(self, args, kwargs, result):
        # Class hook receives (graph, ix). Python roster avoids pre-fence GPU
        # reads and preserves source identity before native buffer shifting.
        index = int(args[1] if len(args)>1 else kwargs['ix'])
        self.culled_delta.append(self.retained_indices.pop(index))

    def publish_joint_completed(self, all_frames, completed_frame, imus):
        if self.control['observer'] == 'reference':
            return super().publish_joint_completed(all_frames, completed_frame, imus)
        self.track_boundaries['completed_track_fence_end_monotonic_s'] = self.clock()
        self.phase = 'retained_extraction'
        result = None
        if self.control['publication'] == 'full':
            result = super().publish_joint_completed(all_frames, completed_frame, imus)
        else:
            self.track_boundaries.update(extraction_end_monotonic_s=None, atomic_publication_end_monotonic_s=None)
        video = self.slam.video
        n = int(video.counter.value)
        if n != len(self.retained_indices):
            raise RuntimeError('observer admission/culling roster diverged from native count')
        dynamics = video.dynamics
        materialize_observed = self.control['observer'] == 'diagnostic' or self.control['equivalence'] == 'per_track'
        observed = dynamics.observed[:n].detach().cpu().numpy().astype(bool).tolist() if dynamics is not None and materialize_observed else None
        event = dict(schema=VERSION, request_index=self.request_index,
            source_index=completed_frame['source_index'], source_id=completed_frame['source_id'], source_time_s=completed_frame['time'],
            admitted_source_ids=[all_frames[index]['source_id'] for index in self.admitted_delta],
            culled_source_ids=[all_frames[index]['source_id'] for index in self.culled_delta],
            retained_source_ids=[all_frames[index]['source_id'] for index in self.retained_indices],
            native_imu_count=len(imus), native_imu_end_time_s=float(imus[-1,0]), native_imu_sha256=array_hash(imus),
            imu_derived_count=0, dropped_rgb_count=0, metric_initialized=bool(video.IMU_initialized),
            visual_ba_steps=int(video.solver_stats['visual_ba_steps']), inertial_ba_steps=int(video.solver_stats['inertial_ba_steps']),
            solver_calls=copy.deepcopy(self.solver_calls), solver_iterations=copy.deepcopy(self.solver_iterations),
            uncertainty_updates=int(dynamics.updates) if dynamics is not None else None,
            uncertainty_observed=observed, host_boundaries=copy.deepcopy(self.track_boundaries),
            observed_state='materialized_after_completed_fence' if observed is not None else 'not_materialized_minimal_or_unavailable',
            integration_branch=copy.deepcopy(self.integration),
            diagnostic_transfer_bytes=copy.deepcopy(self.transfer_bytes) if self.control['observer'] == 'diagnostic' else None,
            observer_semantics='cumulative attempted native calls/iteration arguments; solver_stats separately counts completed outer steps')
        self._write('compact_tracks.jsonl', event)
        if self.control['equivalence'] == 'per_track':
            self._audit(all_frames, self.backlog_root / 'per_track' / ('%08d' % completed_frame['source_index']))
        return result

    def _audit(self, all_frames, stem):
        """Detach estimates only, no optimizer/filler; correctness/export scope."""
        import torch
        from lietorch import SE3
        started = self.clock()
        torch.cuda.synchronize()
        stem.parent.mkdir(parents=True, exist_ok=True)
        video = self.slam.video
        n = int(video.counter.value)
        def cpu(array):
            return array.detach().cpu().numpy().copy()
        actual_indices = cpu(video.tstamp[:n]).astype(np.int64).tolist()
        reference = self.control['observer'] == 'reference'
        if not reference and actual_indices != self.retained_indices:
            raise RuntimeError('final/per-track native source identity differs from observer roster')
        if reference:
            module = sys.modules[type(video).__module__]
            path = Path(module._imu_integrator_cpp_mod.__file__).resolve() if video.use_imu_cpp else None
            self.integration = dict(branch='cpp' if video.use_imu_cpp else 'python',
                native_module_path=str(path) if path else None,
                native_module_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path else None)
        rotation = np.asarray(video.Rwg).copy() if video.Rwg is not None else np.empty((0, 0))
        gravity = rotation @ np.asarray(video.init_g) if rotation.size else np.empty(0)
        disparity = cpu(video.disps[:n])
        weights = video.dynamics.weights(torch.arange(n, device=video.poses.device), mapping=True) if video.dynamics is not None else torch.ones_like(video.disps[:n])
        arrays = dict(pose7=cpu(video.poses[:n]), pose_c2w_cv=cpu(SE3(video.poses[:n]).inv().matrix()),
            velocities=cpu(video.velos_w[:n]), biases=cpu(video.biass_w[:n]),
            gravity_rotation=rotation, gravity_vector=gravity, disparity=disparity, depth=1.0/disparity,
            prepared_rgb=cpu(video.images[:n,:,::8,::8].permute(0,2,3,1)), intrinsics_px=cpu(video.intrinsics[:n]),
            static_weight=cpu(weights), uncertainty_observed=cpu(video.dynamics.observed[:n]) if video.dynamics is not None else np.zeros(n,dtype=bool))
        if not all(np.isfinite(array).all() for array in arrays.values()) or np.any(disparity <= 0):
            raise FloatingPointError('nonfinite/invalid experimental detached audit')
        np.savez(str(stem) + '.npz', **arrays)
        metadata = dict(schema=VERSION, arrays={name:dict(key=name,dtype=str(array.dtype),shape=list(array.shape),sha256=array_hash(array)) for name,array in arrays.items()},
            source_indices=actual_indices, source_ids=[all_frames[index]['source_id'] for index in actual_indices],
            source_times_s=[all_frames[index]['time'] for index in actual_indices],
            metric_initialized=bool(video.IMU_initialized), solver_stats=copy.deepcopy(video.solver_stats),
            solver_calls=None if reference else copy.deepcopy(self.solver_calls),
            solver_iterations=None if reference else copy.deepcopy(self.solver_iterations),
            actual_solver_observation='unavailable in uninstrumented reference' if reference else 'cumulative attempted calls and requested iterations',
            uncertainty_updates=int(video.dynamics.updates) if video.dynamics is not None else None,
            integration_branch=copy.deepcopy(self.integration), finite_state_status=True,
            units=dict(velocity='m/s after metric initialization; native gauge before initialization',
                gyro_bias='rad/s', accelerometer_bias='m/s^2', gravity='m/s^2'),
            final_optimization=False, trajectory_filler=False,
            export_wall_s=self.clock()-started,
            timing_eligibility='outside measured throughput for final; separate correctness mode for per_track')
        with Path(str(stem) + '.json').open('x') as stream:
            json.dump(metadata, stream, allow_nan=False, indent=2)
        return metadata

    def close(self, request):
        try:
            if self.slam is not None and self.backlog_root is not None:
                self._audit(self.history.frames, self.backlog_root / 'final')
        finally:
            self._restore()
            result = super().close(request)
        return result


if __name__ == '__main__':
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    worker = BacklogControlWorker()
    try:
        serve(worker, sys.stdin, protocol)
    finally:
        worker.close({})
