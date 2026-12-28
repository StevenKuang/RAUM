"""Versioned native factory bundles; native libraries load only on demand."""
from pathlib import Path
import sys

MONOREPO_VARIANT = 'raum_native_abi312_monorepo_v1'
# Variants whose estimator sources must come from this repository's vendored forks (the multi-arch container
# variant runs the same sources against rebuilt binaries).
MONOREPO_VARIANTS = (MONOREPO_VARIANT, 'raum_native_abi312_multiarch_v1')


def worker_entry():
    """Prefer the installed record. The source template never authorizes a binary."""
    root = Path(__file__).resolve().parent
    installed = root / 'abi312_multiarch_v1' / 'native_terminal_worker.py'
    return installed if installed.is_file() else root / 'abi312_v1' / 'native_terminal_worker.py'


def loaded_source_origins(*, variant):
    """Inspect already loaded source modules only; never import estimator code.

    The current monorepo variant rejects a preloaded sibling implementation.
    Native extensions and normal installed dependencies have separate ABI guards.
    The singular Estimator ``util`` and plural R3CON ``utils`` namespaces are distinct.
    """
    root = Path(__file__).resolve().parents[3]
    roots = {'estimator': root / 'native', 'r3con': root / 'third_party/r3con',
             'abi_adapter': Path(__file__).resolve().parent}
    raum_names = {'motion_filter', 'track_frontend', 'track_backend', 'depth_video',
                  'factor_graph', 'mono_priors', 'pgo_buffer', 'pose_trajectory_filler',
                  'source_provenance', 'dynamics'}
    # the fork's integration modules (native_module_names_v15; historical activebench_* names stay
    # recognised below so a preloaded sibling implementation is still classified and rejected)
    fork_modules = {'native_backlog_diagnostics', 'native_cached_worker', 'native_frame_selection', 'native_inertial_base', 'native_inertial_worker', 'native_joint_state', 'native_post_metric', 'native_scale_receipt_worker', 'native_scale_worker', 'native_seed_receipt_worker', 'native_surface_blocks', 'native_terminal_lifecycle', 'native_terminal_worker', 'native_worker'}
    rows = {}
    for name, module in tuple(sys.modules.items()):
        top = name.split('.', 1)[0]
        family = None
        if top in {'mapping', 'planning', 'utils'}:
            family = 'r3con'
        elif (top in {'estimator', 'geom', 'modules', 'util', 'gaussian', 'streaming', 'moge'}
              or top in raum_names or top in fork_modules or name.startswith('activebench_')
              or name.startswith(('_inertial_held_', '_held_production_'))):
            family = 'estimator'
        elif name.startswith(('_abi312_cached_worker', '_activebench_direct_terminal',
                              '_raum_native_contract_')):
            family = 'abi_adapter'
        origin = getattr(module, '__file__', None)
        if family is None or origin is None:
            continue
        actual = Path(origin).resolve()
        # A native module such as raum_backends has its own binary manifest.
        if actual.suffix not in {'.py', '.pyc'}:
            continue
        inside = actual.is_relative_to(roots[family].resolve())
        if variant in MONOREPO_VARIANTS and not inside:
            raise ValueError(f'non-monorepo {family} source loaded: {name}: {actual}')
        rows[name] = {'family': family, 'path': str(actual), 'within_vendor_root': inside}
    return {'schema': 'raum_loaded_source_origins_v1', 'variant': variant,
            'scope': 'already loaded Python source only; no imports or device calls',
            'expected_roots': {key: str(path.resolve()) for key, path in roots.items()},
            'modules': dict(sorted(rows.items()))}
