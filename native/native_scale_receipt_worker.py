#!/usr/bin/env python3
"""Deadline-safe completed-initialization proofs; unmodified held ScaleWorker."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SCALE_PATH = ROOT / 'native_scale_worker.py'
SCALE_SHA = '2c74058375f4e17c302cd4d165b04ca5220113d28c61a583de845d0358f9dc41'
SCHEMA = 'raum_initialization_boundary_receipt_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


require(sha(SCALE_PATH) == SCALE_SHA, 'unknown held production scale entry')
spec = importlib.util.spec_from_file_location('_held_production_scale_receipts', SCALE_PATH)
scale = importlib.util.module_from_spec(spec); sys.modules[spec.name] = scale
spec.loader.exec_module(scale)


def atomic_immutable(path, data):
    """Publish one complete JSON with no replace; interrupted files stay partial."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, 'conflicting immutable initialization proof')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
        temporary = Path(stream.name)
    try:
        os.link(temporary, path)
    except FileExistsError:
        require(path.read_bytes() == data, 'conflicting immutable initialization proof')
    else:
        temporary.unlink()


class BoundaryRecorder:
    """Only Python metadata/cache getters; no tensor, estimator or final counters."""
    def __init__(self, output, publisher_root, episode_id, math_state, cached, setup):
        self.output, self.publisher_root = Path(output), Path(publisher_root).resolve()
        self.episode_id, self.pid = episode_id, os.getpid()
        self.math_state, self.cached, self.setup = math_state, cached, copy.deepcopy(setup)
        self.seen_roles = set(); self.last_revision = 0
        self.wrapper_identity = dict(path=str(Path(__file__).resolve()), sha256=sha(__file__),
            scale_worker_path=str(SCALE_PATH), scale_worker_sha256=SCALE_SHA)
        self.recipe = {key: copy.deepcopy(setup[key]) for key in (
            'variant', 'worker_mode', 'module_path', 'module_sha256', 'source_manifest_sha256',
            'imu_module_path', 'imu_module_sha256', 'imu_source_manifest_sha256', 'limits',
            'old_worker_path', 'old_worker_sha256', 'variant_worker_path', 'variant_worker_sha256')}
        require(cached.WORKER_MODE == 'native' and setup['worker_mode'] == 'native', 'unsupported cache worker mode')
        require(setup['module_sha256'] == cached.MODULE_SHA256 and setup['variant_worker_sha256'] == scale.CACHED_SHA,
                'setup cache identity mismatch')
        require(setup['source_manifest_sha256'] == cached.MANIFEST_SHA256,
                'setup cache preparation identity mismatch')
        require(cached.EXPOSURE_IMU is not None and setup['imu_module_sha256'] is not None,
                'corrected IMU setup identity unavailable')
        require(setup['imu_module_sha256'] == cached.imu_manifest['module_sha256'],
                'setup corrected IMU identity mismatch')

    def live_bindings(self, video_module, use_imu_cpp):
        cached = self.cached
        scale.verify_live_binding(self.math_state, video_module)
        require(use_imu_cpp is True, 'actual native corrected IMU backend mode changed')
        require(video_module.raum_backends is cached.BACKEND and sys.modules.get('raum_backends') is cached.BACKEND,
                'live cache backend object changed')
        require(video_module._imu_integrator_cpp_mod is cached.EXPOSURE_IMU
                and sys.modules.get('imu_integrator_cpp') is cached.EXPOSURE_IMU, 'live corrected IMU object changed')
        require(str(Path(cached.BACKEND.__file__).resolve()) == self.recipe['module_path']
                and str(Path(cached.EXPOSURE_IMU.__file__).resolve()) == self.recipe['imu_module_path'],
                'live cache/IMU module path changed')
        variant = cached.BACKEND.get_cache_variant()
        limits = cached.BACKEND.get_cache_stats()['limits']
        require(variant == cached.VARIANT == self.recipe['variant']
                and limits == cached.LIMITS == self.recipe['limits'], 'live cache selector/limits changed')
        return dict(actual_initializer_globals=True, actual_regular_cpp_video_alias=True,
            actual_cache_backend_object=True, actual_corrected_imu_object=True, actual_use_imu_cpp=True,
            actual_cache_variant=variant, actual_cache_limits=copy.deepcopy(limits),
            binary_identities='reused initialized immutable provenance; live objects/paths verified; no boundary binary rehash',
            extra_CUDA_copies=False, extra_CUDA_synchronization=False, native_estimator_calls_added=False)

    def completed(self, receipt, frame, initialized, ba_steps, video_module, use_imu_cpp):
        require(set(receipt) == {'manifest_path', 'revision', 'manifest_sha256'}, 'original publication receipt changed')
        revision = receipt['revision']
        require(type(revision) is int and revision == self.last_revision + 1, 'completed publication sequence changed')
        path = Path(receipt['manifest_path']).resolve()
        require(path == self.publisher_root / 'manifests' / ('%08d.json' % revision), 'publication escaped owned sequence')
        require(type(initialized) is bool and type(ba_steps) is int and ba_steps >= 0, 'non-Python native flag/counter convention')
        roles = []
        if initialized and 'first_initialized' not in self.seen_roles:
            roles.append('first_initialized')
        if initialized and ba_steps > 0 and 'first_regular_ba' not in self.seen_roles:
            roles.append('first_regular_ba')
        if not roles:
            self.last_revision = revision
            return
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == receipt['manifest_sha256'], 'completed publication SHA mismatch')
        metadata = json.loads(raw)
        require(metadata['revision'] == revision and metadata['episode_id'] == self.episode_id
                and metadata['metric_initialized'] is initialized and metadata['inertial_ba_steps'] == ba_steps
                and metadata['finite_state_status'] is True, 'completed publication/native state identity mismatch')
        require(metadata['input_watermark_s'] == metadata['tracking_watermark_s'] == frame['time'],
                'completed source exposure mismatch')
        source = {key: frame[key] for key in ('source_id', 'source_index', 'rgb_path', 'rgb_sha256')}
        source['time_s'] = frame['time']
        require(type(source['source_index']) is int and source['source_index'] >= 0
                and type(source['source_id']) is str and bool(source['source_id'])
                and type(source['rgb_path']) is str and bool(source['rgb_path'])
                and type(source['rgb_sha256']) is str and len(source['rgb_sha256']) == 64
                and all(c in '0123456789abcdef' for c in source['rgb_sha256']),
                'completed RGB identity unavailable')
        bindings = self.live_bindings(video_module, use_imu_cpp)
        math_proof = copy.deepcopy(self.math_state['proof'])
        if math_proof['policy'] == 'native':
            require(math_proof['original_callable_preserved'] is True and math_proof['initializer_calls'] is None,
                    'native-off proof changed callable/counter')
        else:
            require(type(math_proof['initializer_calls']) is int and math_proof['initializer_calls'] > 0,
                    'initialized boundary has no actual corrected initializer invocation')
        emitted = time.monotonic()
        require(metadata['completed_monotonic_s'] <= emitted, 'receipt precedes completed native publication')
        proof = dict(schema=SCHEMA, roles=roles, episode_id=self.episode_id, native_pid=self.pid,
            publication=dict(receipt), completed_source=source,
            completed_monotonic_s=metadata['completed_monotonic_s'], receipt_emit_monotonic_s=emitted,
            metric_initialized=initialized, regular_inertial_ba_steps=ba_steps,
            math_policy=math_proof, live_bindings=bindings, initialized_binary_recipe=self.recipe,
            entry_wrapper=self.wrapper_identity, committed_completed_publication=True,
            invocation_count_scope='through this completed publication boundary only',
            not_final_episode_counters=True, cache_counters_are_not_final=True,
            host_availability_or_deadline_admission_proven=False, no_extra_capture_or_render=True,
            receipt_IO_charged_in_native_ingest=True)
        destination = self.output / 'initialization-boundaries' / ('revision-%08d.json' % revision)
        data = json.dumps(proof, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        atomic_immutable(destination, data)
        # Do not commit role/sequence state before its complete atomic file exists.
        self.seen_roles.update(roles); self.last_revision = revision


def worker_class(cached):
    class ReceiptWorker(scale.worker_class(cached)):
        def init(self, request):
            result = super().init(request)
            setup = json.loads((Path(self.output) / 'cache_online/provenance.json').read_text())
            self._boundaries = BoundaryRecorder(self.output, self.joint_publisher.root,
                self.joint_publisher.episode_id, self._linearization, cached, setup)
            return result
        def publish_joint_completed(self, all_frames, completed_frame, imus):
            receipt = super().publish_joint_completed(all_frames, completed_frame, imus)
            video = self.slam.video
            video_module = sys.modules[type(video).__module__]
            self._boundaries.completed(receipt, completed_frame, video.IMU_initialized,
                video.solver_stats['inertial_ba_steps'], video_module, video.use_imu_cpp)
            return receipt
    return ReceiptWorker


def main():
    cached = scale.load_cached()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno()); sys.stdout = sys.stderr
    worker = worker_class(cached)()
    try:
        cached._native.serve(worker, sys.stdin, protocol)
    finally:
        worker.close({})


if __name__ == '__main__':
    main()
