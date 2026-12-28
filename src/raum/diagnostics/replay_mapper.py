"""Ordered fixed-transaction mapper replay; no estimator or acquisition claim."""
import argparse
import copy
from collections import Counter
import importlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from .mapper_transactions import Reader, restore_rng_state

SCHEMA = 'raum_mapper_recording_event_v1'
STATE_KEYS = ('map_generation', 'surface_revision', 'iteration_count',
              'seeded_source_indices', 'pose_source_indices', 'gaussian_count', 'initialized')


def validate_state(state):
    if not isinstance(state, dict) or any(k not in state for k in STATE_KEYS):
        raise ValueError('Missing native mapper state inventory')
    for key in STATE_KEYS[:3] + ('gaussian_count',):
        if type(state[key]) is not int or state[key] < 0:
            raise ValueError('Invalid mapper state counter: '+key)
    if type(state['initialized']) is not bool:
        raise ValueError('Invalid initialized flag')
    for key in ('seeded_source_indices', 'pose_source_indices'):
        values = state[key]
        if (type(values) is not list or any(type(v) is not int for v in values)
                or values != sorted(set(values))):
            raise ValueError('Invalid native source inventory: '+key)


def validate_archive(archive):
    """First pass rejects incomplete order before any backend is constructed."""
    if (Path(archive)/'failed.json').exists():
        raise ValueError('Recording carries a failure receipt')
    initial, pending, token, cutoff, previous = None, None, 0, False, -math.inf
    for record in Reader(archive):
        event = record['packet']
        stamp = event.get('monotonic_s')
        if (event.get('schema') != SCHEMA or type(stamp) not in (int, float)
                or not math.isfinite(stamp) or stamp < previous or cutoff):
            raise ValueError('Invalid event schema/clock or event after cutoff')
        previous = stamp
        kind = event.get('event')
        if kind == 'initial':
            if initial is not None or token or pending is not None:
                raise ValueError('Duplicate/misordered initial event')
            initial = event
            validate_state(event.get('initial_state'))
            state = event['initial_state']
            if (state['gaussian_count'] or state['seeded_source_indices'] or state['pose_source_indices']
                    or state['initialized']):
                raise ValueError('Replay requires an empty initial mapper, not an unrestored checkpoint')
            if type(event.get('config')) is not dict or set(event.get('constructor', {})) != {
                    'image_size', 'skip_render_eval', 'use_gui', 'online_surface_only', 'gsmapping'
                    } or event['constructor']['use_gui'] is not False:
                raise ValueError('Invalid recorded mapper constructor/config')
            if any(type(event['constructor'][key]) is not bool for key in
                   ('skip_render_eval', 'use_gui', 'online_surface_only', 'gsmapping')):
                raise ValueError('Recorded mapper owner flags must be strict Booleans')
        elif initial is None:
            raise ValueError('Archive must start with initial')
        elif kind == 'begin':
            if (pending is not None or type(event.get('token')) is not int or event['token'] != token
                    or event.get('kind') not in ('packet', 'rescale', 'reset')
                    or type(event.get('payload')) is not dict):
                raise ValueError('Unpaired/misordered mapper begin')
            validate_state(event.get('state'))
            pending = (token, event['kind'])
        elif kind == 'end':
            if (pending is None or type(event.get('token')) is not int
                    or (event.get('token'), event.get('kind')) != pending):
                raise ValueError('Mapper end has no matching begin')
            validate_state(event.get('state'))
            pending, token = None, token+1
        elif kind == 'cutoff':
            if pending is not None:
                raise ValueError('Cutoff with unfinished operation')
            validate_state(event.get('final_state'))
            cutoff = True
        else:
            raise ValueError('Unknown mapper event')
    if initial is None or not cutoff or pending is not None:
        raise ValueError('Missing initial/cutoff or incomplete operation')
    return initial, token


def _compare(backend, expected, boundary, differences):
    actual = backend.mapper_recording_state()
    validate_state(actual)
    for key in STATE_KEYS:
        if key == 'gaussian_count':
            if actual[key] != expected[key]:
                differences.append(dict(boundary=boundary, recorded=expected[key], replayed=actual[key]))
        elif actual[key] != expected[key]:
            raise ValueError('Native inventory mismatch at '+boundary+': '+key)


def replay(archive, policy, backend_factory, *, rng_restore=restore_rng_state):
    if policy not in ('none', 'contested_seen_through_v1'):
        raise ValueError('Unsupported replay policy')
    initial, count = validate_archive(archive)
    config = copy.deepcopy(initial['config'])
    config.setdefault('Dynamics', {})['carve_policy'] = policy
    config.setdefault('Diagnostics', {})['record_mapper_transactions'] = False
    backend = backend_factory(config, copy.deepcopy(initial['constructor']))
    differences, operations = [], Counter()
    _compare(backend, initial['initial_state'], 'initial', differences)
    started = time.monotonic()
    # Reader is reopened: no list of tensor packets is retained in memory.
    for record in Reader(archive):
        event = record['packet']
        if event['event'] == 'begin':
            _compare(backend, event['state'], 'begin:'+str(event['token']), differences)
            rng_restore(record['rng_state'])  # never restore end/cutoff RNGs
            payload, kind = event['payload'], event['kind']
            if kind == 'packet': backend.process_track_data(payload)
            elif kind == 'rescale': backend.rescale(payload['scale'])
            else: backend.remove_all_gaussians()
            operations[kind] += 1
        elif event['event'] == 'end':
            _compare(backend, event['state'], 'end:'+str(event['token']), differences)
        elif event['event'] == 'cutoff':
            _compare(backend, event['final_state'], 'cutoff', differences)
    return backend, dict(schema='raum_fixed_mapper_replay_v1', complete=True, policy=policy,
        operations=dict(operations), operation_count=count, replay_wall_s=time.monotonic()-started,
        gaussian_count_differences=differences, final_state=backend.mapper_recording_state(),
        scope='Fixed consumed mapper inputs; not bitwise online restoration, estimator replay or acquisition evidence.')


def guarded_factory(output):
    """Use the real ABI source/binary guard; do not install a solver shim."""
    root = Path(__file__).resolve().parents[3]
    from raum.native import worker_entry
    entry = importlib.import_module(f'raum.native.{worker_entry().parent.name}.native_terminal_worker')
    manifest = entry.verify_manifest()
    estimator = root/'native/estimator'
    sys.path.insert(0, str(estimator))
    module = importlib.import_module('gs_backend')
    if Path(module.__file__).resolve() != estimator/'gs_backend.py':
        raise ValueError('Unexpected maintained mapper source path')
    qualified = {str(Path(path).resolve()) for path in manifest['modules']}
    selected = {}
    for name, loaded in list(sys.modules.items()):
        path = getattr(loaded, '__file__', None)
        if path and Path(path).suffix == '.so' and name.split('.')[0] in {
                'diff_gauss', 'diff_gaussian_rasterization', 'diff_gaussian_rasterization_2d',
                'lietorch_backends', 'simple_knn'}:
            actual = str(Path(path).resolve())
            if actual not in qualified:
                raise ValueError('Loaded native mapper extension is outside qualified manifest: '+name)
            selected[name] = actual
    if not selected:
        raise ValueError('No qualified native mapper extensions observed')
    def factory(config, constructor):
        return module.GSBackEnd(config, str(output), SimpleNamespace(
            image_size=constructor['image_size'], skip_render_eval=constructor['skip_render_eval'],
            online_surface_only=constructor['online_surface_only'], gsmapping=constructor['gsmapping']), use_gui=False)
    return factory, dict(abi_manifest=str(entry.MANIFEST_PATH), loaded_extensions=selected,
                         binary_build_claim='Existing qualified binaries; no rebuild performed')


def export_arrays(model):
    """Match NativeWorker.export's renderer-neutral schema, including raw SH."""
    import numpy as np
    def cpu(value):
        return value.detach().float().cpu().numpy().copy()
    sh0 = cpu(model._features_dc)
    arrays = dict(centers=cpu(model.get_xyz), scales=cpu(model.get_scaling),
        quats_wxyz=cpu(model.get_rotation), opacities=cpu(model.get_opacity).reshape(-1),
        colors=np.clip(sh0[:, 0]*0.28209479177387814+0.5, 0, 1), sh0=sh0,
        sh_rest=cpu(model._features_rest), sh_degree=np.array(model.active_sh_degree))
    if not len(arrays['centers']) or not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError('Replay Gaussian map empty or nonfinite')
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--policy', choices=('none', 'contested_seen_through_v1'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        provenance = {}
        def factory(config, constructor):
            # Core prevalidates the complete stream before this imports native code.
            actual, proof = guarded_factory(args.output)
            provenance.update(proof)
            return actual(config, constructor)
        backend, report = replay(args.archive, args.policy, factory)
        snapshot = backend.surface_snapshot()
        import numpy as np
        arrays = export_arrays(backend.gaussians)
        with (args.output/'gaussians.npz').open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        report.update(provenance=provenance, surface_metadata=snapshot['metadata'],
                      export_frame='original_estimated_mapper_world_no_GT_alignment')
        (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    except BaseException as error:
        (args.output/'failed.json').write_text(json.dumps(dict(complete=False,
            error=type(error).__name__+': '+str(error)), indent=2)+'\n')
        raise


if __name__ == '__main__':
    main()
