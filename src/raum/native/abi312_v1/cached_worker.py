#!/usr/bin/env python3
"""CPython 3.12 ABI rebuild of the frozen C/A backend; original worker sources held."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

MODULE = 'raum_backends_native_profile'
MODULE_SHA256 = 'none: written by scripts/freeze_raum_abi.py for the build it qualifies'
MANIFEST_SHA256 = 'none: written by scripts/freeze_raum_abi.py for the build it qualifies'
NATIVE = Path(__file__).resolve().parents[4] / 'native'
LIMITS = dict(max_entries=8, max_bytes=67108864, force_hash_collision=False)
VARIANT = os.environ['RAUM_NATIVE_CACHE_VARIANT']
WORKER_MODE = os.environ['RAUM_NATIVE_CACHE_WORKER_MODE']
if VARIANT not in ('control', 'assembly'):
    raise ValueError('online cache variant must be control or assembly')
if WORKER_MODE not in ('backlog', 'native'):
    raise ValueError('RAUM_NATIVE_CACHE_WORKER_MODE must be backlog or native')
if os.environ.get('RAUM_NATIVE_CACHE_MODE', 'plain') != 'plain':
    raise ValueError('online cache worker forbids capture mode')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


MODULE_PATH = Path(os.environ['RAUM_NATIVE_CACHE_MODULE']).resolve(strict=True)
if not MODULE_PATH.name.startswith(MODULE + '.') or MODULE_PATH.suffix != '.so':
    raise ValueError('wrong common pybind basename')
MANIFEST_PATH = MODULE_PATH.parent.parent / 'manifest.json'
MANIFEST = json.loads(MANIFEST_PATH.read_text())
if (MANIFEST.get('schema') != 'raum_assembly_schur_cache_preparation_v1'
        or MANIFEST.get('module') != MODULE
        or MANIFEST.get('reserve_source_restoration') is not True):
    raise ValueError('reviewed cache preparation required')
if sha(MODULE_PATH) != MODULE_SHA256 or sha(MANIFEST_PATH) != MANIFEST_SHA256:
    raise ValueError('immutable ABI312 preparation identity mismatch')
sys.path.insert(0, str(NATIVE))
import torch  # Load extension dependencies before dlopen; no device work.


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


stock = importlib.util.find_spec('raum_backends')
if stock is None or stock.origin is None:
    raise ImportError('installed backend provenance unavailable')
STOCK_PATH = Path(stock.origin).resolve(strict=True)
BACKEND = load(MODULE, MODULE_PATH)
BACKEND.set_cache_variant(VARIANT)  # Fresh structures and default limits, all modes.
if BACKEND.get_cache_variant() != VARIANT or BACKEND.get_cache_stats()['limits'] != LIMITS:
    raise RuntimeError('actual cache selector/default bounds mismatch')
sys.modules['raum_backends'] = BACKEND
# This optional common L correction is absent in the fixed-catalog P owners.
EXPOSURE_POLICY = 'actual_exposure_bracketed_v1'
EXPOSURE_IMU = None
IMU_MANIFEST_PATH = None
IMU_PATH = None
if os.environ.get('RAUM_NATIVE_EXPOSURE_IMU_MODULE'):
    if 'imu_integrator_cpp' in sys.modules:
        raise RuntimeError('corrected IMU requires a fresh process without a preloaded imu_integrator_cpp')
    IMU_PATH = Path(os.environ['RAUM_NATIVE_EXPOSURE_IMU_MODULE']).resolve(strict=True)
    if not IMU_PATH.name.startswith('imu_integrator_cpp.') or IMU_PATH.suffix != '.so':
        raise ValueError('wrong corrected IMU pybind basename')
    IMU_MANIFEST_PATH = IMU_PATH.parent.parent / 'manifest.json'
    imu_manifest = json.loads(IMU_MANIFEST_PATH.read_text())
    if (imu_manifest.get('schema') != 'raum_actual_exposure_imu_preparation_v1'
            or imu_manifest.get('rgb_timing_policy') != EXPOSURE_POLICY
            or imu_manifest.get('module_name') != 'imu_integrator_cpp'
            or imu_manifest.get('correction') != 'single_pair_clipped_endpoint_v1'
            or Path(imu_manifest.get('module_path', '')).resolve() != IMU_PATH
            or imu_manifest.get('module_sha256') != sha(IMU_PATH)):
        raise ValueError('corrected IMU manifest/module identity mismatch')
    EXPOSURE_IMU = load('imu_integrator_cpp', IMU_PATH)
import native_worker as _native
import native_backlog_diagnostics as _backlog


class _CacheSidecars:
    """No per-request wrapping, timing, synchronization or observation APIs."""
    def attach_stage_observers(self):
        video_module = sys.modules[type(self.slam.video).__module__]
        if video_module.raum_backends is not BACKEND:
            raise RuntimeError('actual depth-video native binding mismatch')
        if EXPOSURE_IMU is not None:
            actual = getattr(video_module, '_imu_integrator_cpp_mod', None)
            if (not self.slam.video.use_imu_cpp or actual is not EXPOSURE_IMU
                    or Path(actual.__file__).resolve() != IMU_PATH):
                raise RuntimeError('actual depth-video corrected IMU binding mismatch')
        self._cache_video_binding_verified = True
        return super().attach_stage_observers()

    def _cache_receipts(self, phase):
        if self.output is None:
            return
        stats = BACKEND.get_cache_stats()
        if BACKEND.get_cache_variant() != VARIANT or stats['limits'] != LIMITS:
            raise RuntimeError('cache selector/default bounds changed')
        root = Path(self.output) / 'cache_online'
        root.mkdir(exist_ok=True)
        old_path = NATIVE / ('native_backlog_diagnostics.py' if WORKER_MODE == 'backlog' else 'native_worker.py')
        provenance = dict(schema='raum_cache_online_v1', stage=phase,
            variant=VARIANT, worker_mode=WORKER_MODE,
            module_path=str(MODULE_PATH), module_sha256=sha(MODULE_PATH),
            source_manifest_path=str(MANIFEST_PATH), source_manifest_sha256=sha(MANIFEST_PATH),
            stock_module_path=str(STOCK_PATH), stock_module_sha256=sha(STOCK_PATH),
            old_worker_path=str(old_path), old_worker_sha256=sha(old_path),
            variant_worker_path=str(Path(__file__).resolve()), variant_worker_sha256=sha(__file__),
            limits=stats['limits'], profile_api_called=False, capture_enabled=False,
            capture_file_count=0, capture_context_wrapping_installed=False,
            memory_bound_semantics='logical retained structural payload; not RSS or allocator reserved memory')
        actual_imu = sys.modules.get('imu_integrator_cpp')
        actual_imu_path = Path(actual_imu.__file__).resolve() if actual_imu is not None else None
        provenance.update(rgb_timing_policy=getattr(self, '_cache_rgb_timing_policy', 'uniform_10hz_v1'),
            imu_selection='corrected' if EXPOSURE_IMU is not None else 'stock',
            imu_module_path=str(actual_imu_path) if actual_imu_path is not None else None,
            imu_module_sha256=sha(actual_imu_path) if actual_imu_path is not None else None,
            imu_module_loaded=actual_imu_path is not None,
            video_backend_binding_verified=getattr(self, '_cache_video_binding_verified', False),
            corrected_video_imu_binding_verified=(EXPOSURE_IMU is not None and
                getattr(self, '_cache_video_binding_verified', False)),
            imu_source_manifest_path=str(IMU_MANIFEST_PATH) if IMU_MANIFEST_PATH is not None else None,
            imu_source_manifest_sha256=sha(IMU_MANIFEST_PATH) if IMU_MANIFEST_PATH is not None else None)
        (root / 'provenance.json').write_text(json.dumps(provenance, allow_nan=False, indent=2))
        (root / 'stats.json').write_text(json.dumps(dict(schema='raum_cache_online_v1',
            stage=phase, variant=VARIANT, worker_mode=WORKER_MODE, stats=stats), allow_nan=False, indent=2))

    def init(self, request):
        if request.get('profile_stages', False):
            raise ValueError('online cache worker forbids stage profiling')
        policy = request.get('rgb_timing_policy', 'uniform_10hz_v1')
        if (policy == EXPOSURE_POLICY) != (EXPOSURE_IMU is not None):
            raise ValueError('actual exposure policy requires corrected IMU; override forbidden for default policy')
        self._cache_rgb_timing_policy = policy
        result = super().init(request)
        self._cache_receipts('initialized')
        return result

    def close(self, request):
        try:
            result = super().close(request)
        except BaseException:
            try:
                self._cache_receipts('failed_close')
            except BaseException as error:
                print('Cache receipts failed: ' + str(error), file=sys.stderr)
            raise
        self._cache_receipts('final')
        return result


class BacklogControlWorker(_CacheSidecars, _backlog.BacklogControlWorker):
    def init(self, request):
        control = request.get('backlog_control', {})
        if (control.get('version') != 'backlog_controls_v1'
                or control.get('publication') != 'full'
                or control.get('observer') != 'minimal'
                or control.get('equivalence') != 'final'):
            raise ValueError('online backlog worker requires full/minimal/final D control')
        return super().init(request)


class NativeWorker(_CacheSidecars, _native.NativeWorker):
    pass


if __name__ == '__main__':
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    worker = BacklogControlWorker() if WORKER_MODE == 'backlog' else NativeWorker()
    try:
        _native.serve(worker, sys.stdin, protocol)
    finally:
        worker.close({})
