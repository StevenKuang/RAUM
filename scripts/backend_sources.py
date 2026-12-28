"""CPU provenance check for the maintained backend source and guarded worker.

Run from the qualified CPython3.12 environment. This validates actual imports
and constructs the native worker object, without initializing the estimator,
creating ROS nodes, loading a scene or launching CUDA work.
"""
import argparse
import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new receipt path')
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    started = time.monotonic()
    # Python-level file checks supplement actual imported-module origin guards;
    # this is not an OS sandbox and does not intercept arbitrary native I/O.
    # /opt/raum-native contains the image's verified binaries. Other sibling
    # checkouts must never supply sources to the packaged worker.
    forbidden = tuple(str(path) + os.sep for name in ('raum-native', 'R3CON')
                      if (path := ROOT.parent / name) != Path('/opt/raum-native'))
    def audit(event, values):
        if event == 'open' and isinstance(values[0], (str, bytes)):
            path = os.path.realpath(os.fsdecode(values[0]))
            if any(path.startswith(prefix) for prefix in forbidden):
                raise RuntimeError('current backend attempted original sibling access: ' + path)
    sys.addaudithook(audit)
    result = dict(scope='CPU source/config/factory provenance, not native estimator or GPU qualification',
                  python=sys.executable, sibling_file_access_forbidden=list(forbidden))
    try:
        from raum.ports.runtime import external_repo
        expected = {'raum-native': ROOT/'native', 'R3CON': ROOT/'third_party/r3con'}
        for name, path in expected.items():
            if Path(external_repo(name)).resolve() != path:
                raise ValueError('CPU check requires current monorepo default: ' + name)
        import yaml
        from raum.launch import DEFAULT_CONFIG, environment
        recipe = yaml.safe_load(DEFAULT_CONFIG.read_text())
        os.environ.update(environment(recipe))
        sys.path[:0] = [str(ROOT / 'native/estimator'), str(ROOT / 'native')]
        from reconstruct import load_config
        settings = load_config(ROOT / recipe['method_options']['config_path'])
        result['native_config_loaded_from_monorepo'] = True
        result['resolved_config_sha256'] = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
        result['r3con_specs'] = {}
        for name in ('mapping', 'planning', 'utils', 'simulator'):
            spec = importlib.machinery.PathFinder.find_spec(name, [str(expected['R3CON'])])
            if spec is None:
                raise ImportError(name)
            paths = list(spec.submodule_search_locations or ()) or [spec.origin]
            if not all(Path(path).is_relative_to(expected['R3CON']) for path in paths):
                raise RuntimeError('wrong R3CON origin: ' + name)
            result['r3con_specs'][name] = paths
        from raum.native import worker_entry
        from raum.perception.direct_client import guarded_worker
        worker, proof, origins = guarded_worker(worker_entry())
        import torch
        if torch.cuda.is_initialized():
            raise RuntimeError('CPU provenance check unexpectedly initialized CUDA')
        result.update(success=True, native_worker_constructed=True, cuda_initialized=False,
            factory_origins=origins,
            class_mro=[cls.__module__+'.'+cls.__qualname__ for cls in type(worker).__mro__])
    except Exception as error:
        result.update(success=False, error=type(error).__name__+': '+str(error))
        raise
    finally:
        result['elapsed_s'] = time.monotonic()-started
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('success','native_worker_constructed','cuda_initialized','elapsed_s')},indent=2))


if __name__ == '__main__':
    main()
