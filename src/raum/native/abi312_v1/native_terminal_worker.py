#!/usr/bin/env python3
"""Guarded ABI factory relocation; held estimator mathematics stay intact."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
NATIVE = REPO_ROOT / 'native'
sys.path.insert(0, str(NATIVE))
import native_inertial_worker as held_inertial
from native_terminal_lifecycle import run_terminal, worker_class

INERTIAL_PATH = NATIVE / 'native_inertial_worker.py'
INERTIAL_SHA256 = 'b0abeafe5c37c2c92950c6f1fcb2a4c7ee9267759a8eae59de64fb0b36889d2e'
LIFECYCLE_POLICY = 'successful_terminal_close_v1'
MANIFEST_PATH = HERE / 'manifest.json'
# Frozen after source review; unchanged binary build identities are retained.
MANIFEST_SHA256 = '416fc4efaa48f6f184339f90d32cb11dba090197a731eb927aaff3b48e3b439e'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_manifest():
    require(sys.version_info[:2] == (3, 12), 'ABI factory requires CPython 3.12')
    require(sha(MANIFEST_PATH) == MANIFEST_SHA256, 'unknown ABI312 provenance manifest')
    manifest = json.loads(MANIFEST_PATH.read_text())
    require(manifest['schema'] == 'raum_native_abi312_monorepo_v1', 'unknown ABI312 schema')
    for section in ('held_sources', 'local_sources', 'modules'):
        for path, digest in manifest[section].items():
            actual = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
            require(sha(actual) == digest, 'ABI312 identity mismatch: ' + path)
    return manifest


# The client imports a fresh entry for each worker. Keep the identity checked
# at construction for receipts. Explicit verification always rereads the files.
_worker_identity = None


def verify_inertial():
    global _worker_identity
    _worker_identity = None
    require(Path(held_inertial.__file__).resolve() == INERTIAL_PATH and
            sha(INERTIAL_PATH) == INERTIAL_SHA256, 'unknown held inertial entry source')
    _worker_identity = verify_manifest()


def worker_identity():
    if _worker_identity is None:
        verify_inertial()
    return _worker_identity


def load_cached():
    manifest = worker_identity()
    path = HERE / 'cached_worker.py'
    require(sha(path) == manifest['local_sources'][str(path.relative_to(REPO_ROOT))],
            'cached adapter changed during worker setup')
    spec = importlib.util.spec_from_file_location('_abi312_cached_worker', path)
    cached = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cached
    spec.loader.exec_module(cached)
    require(cached.WORKER_MODE == 'native', 'ABI312 factory requires native cached mode')
    return cached


class InertialProxy:
    """Explicit receipt adapter; no mutation of held factory module globals."""
    def load_factories(self):
        worker_identity()
        seed, held = held_inertial.load_factories()
        return seed, HeldProxy(held)

    def worker_class(self, seed, held, cached):
        composed = held_inertial.worker_class(seed, held, cached)

        class AbiCompositionWorker(composed):
            def attach_stage_observers(self):
                super().attach_stage_observers()
                video = self.slam.video
                if getattr(video, '_flow_observer', None) is not None:
                    video._flow_identity_provider = self._flow_identity

            def _flow_identity(self, pairs):
                video = self.slam.video
                dynamics = video.dynamics
                registry = getattr(dynamics, 'source_lookup', {})
                context = getattr(dynamics, 'context', {})
                if not registry or not context or not self.joint_publisher:
                    return None
                current_index = context.get('input_source_index')
                current = registry.get(current_index)
                if (current is None or current.get('source_id') != context.get('input_source_id')
                        or current.get('time_s') != context.get('input_time_s')):
                    return None
                slots = sorted({slot for pair in pairs for slot in pair})
                sources = {}
                for slot in slots:
                    index = video.kf_source_indices[slot]
                    source = registry.get(index)
                    stamp = float(video.kf_stamps[slot])
                    if (source is None or not source.get('source_id') or source.get('time_s') != stamp
                            or stamp > current['time_s'] or index > current_index):
                        return None
                    sources[slot] = dict(slot=slot, source_id=source['source_id'], source_index=index, time_s=stamp)
                edge_sources = [sources[i] for i,j in pairs]
                if not edge_sources:
                    return None
                newest = max(edge_sources, key=lambda row:(row['time_s'],row['source_index']))
                episode = self.joint_publisher.episode_id
                return dict(episode_id=episode, estimator_instance_id=episode+':native:'+str(os.getpid()),
                    estimator_gauge_generation=video.dynamics_geometry_generation,
                    estimator_world_gauge='native_estimated_world_no_GT_orientation',
                    metric_initialized=bool(video.IMU_initialized), inertial_ba_steps=video.solver_stats['inertial_ba_steps'],
                    newest_source_id=newest['source_id'], sources=list(sources.values()),
                    current_input=dict(source_id=current['source_id'], source_index=current_index, time_s=current['time_s']),
                    edges=[dict(source=sources[i], target=sources[j]) for i,j in pairs],
                    feature_grid=[video.ht//8,video.wd//8], prepared_image_size=[video.ht,video.wd],
                    coordinate_units='original stride-8 pixel coordinates; not full-resolution flow',
                    resolver='actual dynamics source registry and video source slots; no evaluator input')

            def init(self, request):
                result = super().init(request)
                manifest = worker_identity()
                seed_receipt = Path(self.output) / 'actual-init-seed.json'
                proof = dict(schema='activebench_native_abi312_composition_v1',
                    actual_init_seed_path=str(seed_receipt), actual_init_seed_sha256=sha(seed_receipt),
                    held_entry_semantics='Frozen reference factory source; ABI adapter is separately identified here',
                    abi_entry_path=str(Path(__file__).resolve()), abi_entry_sha256=sha(__file__),
                    abi_manifest_path=str(MANIFEST_PATH), abi_manifest_sha256=MANIFEST_SHA256,
                    python_source_variant=manifest.get('python_source_variant', 'base'),
                    cached_worker_path=str(HERE / 'cached_worker.py'), cached_worker_sha256=sha(HERE / 'cached_worker.py'),
                    class_mro=[cls.__module__ + '.' + cls.__qualname__ for cls in type(self).__mro__],
                    boundary_recorder_class=type(self._boundaries).__module__ + '.' + type(self._boundaries).__qualname__,
                    original_scale_install_identity=held.scale.install is held._held.scale.install,
                    frozen_reference_factories_preserved=True)
                held.atomic_immutable(Path(self.output) / 'abi312-composition.json',
                    json.dumps(proof, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
                return result

            def close(self, request):
                flow = getattr(getattr(getattr(self, 'slam', None), 'video', None), '_flow_observer', None)
                gs = getattr(getattr(self, 'slam', None), 'gs', None)
                original_close = super().close
                def close_original(value):
                    if getattr(gs, 'mapper_recorder', None) is None:
                        return original_close(value)
                    from raum.diagnostics.mapper_recording import close_mapper_recording
                    return close_mapper_recording(self, original_close, value)
                if flow is None:
                    return close_original(request)
                from raum.diagnostics.flow_observations import close_flow_observations
                return close_flow_observations(self, flow, close_original, request)
        return AbiCompositionWorker


class ScaleProxy:
    def __init__(self, scale):
        self._scale = scale

    def __getattr__(self, name):
        return getattr(self._scale, name)

    def load_cached(self):
        return load_cached()


class HeldProxy:
    def __init__(self, held):
        self._held = held
        self.scale = ScaleProxy(held.scale)

    def __getattr__(self, name):
        return getattr(self._held, name)

    def worker_class(self, cached):
        held = self._held
        original_scale = held.scale

        class AbiScaleWorker(original_scale.worker_class(cached)):
            def _math_receipt(self, phase):
                if getattr(self, '_linearization', None) is not None:
                    manifest = worker_identity()
                    self._linearization['proof'].update(
                        cached_worker_path=str(HERE / 'cached_worker.py'),
                        cached_worker_sha256=sha(HERE / 'cached_worker.py'),
                        held_cached_worker_path=str(original_scale.CACHED_PATH),
                        held_cached_worker_sha256=original_scale.CACHED_SHA,
                        abi_variant=manifest['schema'], abi_manifest_sha256=MANIFEST_SHA256,
                        original_cache_binding_checks_preserved=True)
                return super()._math_receipt(phase)

        class AbiBoundaryRecorder(held.BoundaryRecorder):
            def __init__(self, output, publisher_root, episode_id, math_state, actual_cached, setup):
                worker_identity()
                self.output, self.publisher_root = Path(output), Path(publisher_root).resolve()
                self.episode_id, self.pid = episode_id, os.getpid()
                self.math_state, self.cached, self.setup = math_state, actual_cached, copy.deepcopy(setup)
                self.seen_roles = set()
                self.last_revision = 0
                self.wrapper_identity = dict(path=str(Path(__file__).resolve()), sha256=sha(__file__),
                    abi_variant='raum_native_abi312_monorepo_v1', abi_manifest_sha256=MANIFEST_SHA256,
                    held_receipt_path=str(held.__file__), held_receipt_sha256=sha(held.__file__),
                    scale_worker_path=str(held.SCALE_PATH), scale_worker_sha256=held.SCALE_SHA)
                self.recipe = {key: copy.deepcopy(setup[key]) for key in (
                    'variant', 'worker_mode', 'module_path', 'module_sha256', 'source_manifest_sha256',
                    'imu_module_path', 'imu_module_sha256', 'imu_source_manifest_sha256', 'limits',
                    'old_worker_path', 'old_worker_sha256', 'variant_worker_path', 'variant_worker_sha256')}
                require(actual_cached.WORKER_MODE == 'native' and setup['worker_mode'] == 'native', 'unsupported cache worker mode')
                require(setup['module_sha256'] == actual_cached.MODULE_SHA256 and
                    setup['variant_worker_path'] == str(HERE / 'cached_worker.py') and
                    setup['variant_worker_sha256'] == sha(HERE / 'cached_worker.py'), 'ABI312 setup cache identity mismatch')
                require(setup['source_manifest_sha256'] == actual_cached.MANIFEST_SHA256, 'ABI312 setup preparation identity mismatch')
                require(actual_cached.EXPOSURE_IMU is not None and setup['imu_module_sha256'] is not None,
                    'corrected IMU setup identity unavailable')
                require(setup['imu_module_sha256'] == actual_cached.imu_manifest['module_sha256'], 'setup corrected IMU identity mismatch')

        class ReceiptWorker(AbiScaleWorker):
            def init(self, request):
                result = super().init(request)
                setup = json.loads((Path(self.output) / 'cache_online/provenance.json').read_text())
                self._boundaries = AbiBoundaryRecorder(self.output, self.joint_publisher.root,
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


inertial = InertialProxy()


def factory_origins():
    """Actual adapter and held reference identities; no synthetic module file."""
    manifest = worker_identity()
    return dict(variant=manifest['schema'],
        python_source_variant=manifest.get('python_source_variant', 'base'),
        adapter=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        inertial_reference=dict(path=str(INERTIAL_PATH), sha256=INERTIAL_SHA256),
        manifest=dict(path=str(MANIFEST_PATH), sha256=MANIFEST_SHA256),
        cached_adapter=dict(path=str(HERE / 'cached_worker.py'), sha256=sha(HERE / 'cached_worker.py')),
        held_sources={str((REPO_ROOT / path).resolve()) if not Path(path).is_absolute() else path: digest
                      for path, digest in manifest['held_sources'].items()},
        rebuilt_modules=copy.deepcopy(manifest['modules']))


def main():
    verify_inertial()
    seed, held = inertial.load_factories()
    cached = held.scale.load_cached()
    composed = inertial.worker_class(seed, held, cached)
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    worker = worker_class(composed)()
    return run_terminal(worker, cached._native.serve, sys.stdin, protocol, seed.InputProofStream)


if __name__ == '__main__':
    sys.exit(main())
