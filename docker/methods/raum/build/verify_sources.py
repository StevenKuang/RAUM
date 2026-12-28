"""Verify the exact native build trees against the two maintained source indexes.

The estimator index covers the CUDA cache and the actual-exposure IMU sources.
The R3CON index covers both rasterizers. Any changed, extra or prebuilt input fails.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

RAUM_NATIVE_PREFIX = 'native/'
R3CON_PREFIX = 'third_party/r3con/'
# Native build inputs of the abi312_v1 binaries (native/native_variants/README.md).
RAUM_NATIVE_FILES = ['setup.py', 'setup_gaussians.py', 'build_support.py']
RAUM_NATIVE_TREES = ['src', 'native_variants/assembly_cache/setup.py', 'native_variants/assembly_cache/source',
              'native_variants/actual_exposure_imu', 'thirdparty/eigen', 'thirdparty/eigen_cache',
              'thirdparty/eigen3_imu', 'thirdparty/Sophus', 'thirdparty/lietorch_5090',
              'thirdparty/simple-knn', 'thirdparty/diff-gaussian-rasterization']
R3CON_TREES = ['native/cp312/360-dn-diff-gaussian-rasterization', 'native/cp312/diff-gaussian-rasterization_2d']
BINARY_SUFFIXES = ('.so', '.o', '.a', '.whl', '.pyc', '.ninja_deps', '.ninja_log')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tree_files(root, rels):
    out = set()
    for rel in rels:
        p = root / rel
        if p.is_file():
            out.add(rel)
        elif p.is_dir():
            out.update(str(f.relative_to(root)) for f in p.rglob('*') if f.is_file() or f.is_symlink())
        else:
            raise FileNotFoundError(p)
    return out


def in_scope(rel, rels):
    return any(rel == r or rel.startswith(r + '/') for r in rels)


def check_tree(root, pins, rels, label, problems):
    pinned = {rel: digest for rel, digest in pins.items() if in_scope(rel, rels)}
    present = tree_files(root, rels)
    for rel, digest in sorted(pinned.items()):
        p = root / rel
        if not p.is_file():
            problems.append('%s: pinned file missing: %s' % (label, rel))
        elif p.is_symlink():
            problems.append('%s: pinned file is a symlink: %s' % (label, rel))
        elif sha(p) != digest:
            problems.append('%s: sha256 differs from the pin: %s' % (label, rel))
    for rel in sorted(present - set(pinned)):
        problems.append('%s: unpinned file in a native build tree: %s' % (label, rel))
    return len(pinned), len(present)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--estimator', type=Path, required=True, help='copy of native')
    parser.add_argument('--r3con', type=Path, required=True, help='copy of third_party/r3con (at least native/cp312)')
    parser.add_argument('--pins', type=Path, required=True,
                        help='directory with abi312_v1-manifest.json and r3con-SOURCE_MAP.json')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args(argv)
    problems = []
    manifest = json.loads((args.pins / 'abi312_v1-manifest.json').read_text())
    raum_pins = {k[len(RAUM_NATIVE_PREFIX):]: v for k, v in manifest['build_inputs'].items() if k.startswith(RAUM_NATIVE_PREFIX)}
    n_raum, n_raum_present = check_tree(args.estimator, raum_pins, RAUM_NATIVE_FILES + RAUM_NATIVE_TREES, 'native', problems)
    source_map = json.loads((args.pins / 'r3con-SOURCE_MAP.json').read_text())
    r3con_pins = {e['destination'][len(R3CON_PREFIX):]: e['sha256'] for e in source_map['source_map']
                  if e['destination'].startswith(R3CON_PREFIX)}
    n_r3con, n_r3con_present = check_tree(args.r3con, r3con_pins, R3CON_TREES, 'r3con', problems)
    # Bind this build to the active compile inputs only. Python-only changes
    # to the worker or a release note do not require recompiling CUDA.
    inputs = json.dumps(manifest["build_inputs"], sort_keys=True, separators=(",", ":")).encode()
    leftovers = []
    for root in (args.estimator, args.r3con):
        for f in root.rglob('*'):
            parts = f.relative_to(root).parts
            if f.name.endswith(BINARY_SUFFIXES) or f.name.endswith('.egg-info') or 'build' in parts[:1] \
                    or '__pycache__' in parts:
                leftovers.append(str(f))
    if leftovers:
        problems.append('prebuilt binaries/build outputs in the source copies: %s' % leftovers[:20])
    receipt = dict(schema='raum_native_source_gate_v1', ok=not problems, problems=problems,
                   native=dict(pinned_files=n_raum, files_present=n_raum_present, scope=RAUM_NATIVE_FILES + RAUM_NATIVE_TREES,
                               pin_source='src/raum/native/abi312_v1/manifest.json build_inputs',
                               build_inputs_sha256=hashlib.sha256(inputs).hexdigest(),
                               pin_source_sha256=sha(args.pins / 'abi312_v1-manifest.json')),
                   r3con=dict(pinned_files=n_r3con, files_present=n_r3con_present, scope=R3CON_TREES,
                              pin_source='third_party/r3con/SOURCE_MAP.json',
                              pin_source_sha256=sha(args.pins / 'r3con-SOURCE_MAP.json')))
    text = json.dumps(receipt, indent=1, sort_keys=True) + '\n'
    if args.receipt:
        args.receipt.write_text(text)
    print(json.dumps({k: receipt[k] for k in ('ok', 'problems', 'native', 'r3con')}, indent=1, sort_keys=True))
    return 0 if receipt['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
