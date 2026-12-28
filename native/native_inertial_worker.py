#!/usr/bin/env python3
"""Compose the held seed/receipt/scale/cache factories with opt-in base export."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

from native_inertial_base import worker_class as inertial_worker_class

ROOT = Path(__file__).resolve().parent
SEED_PATH = ROOT / 'native_seed_receipt_worker.py'
SEED_SHA = 'f4db7205731b8996c7c59b36a7e830c21a32853ce3bd8beacf944d1baec7be26'
RECEIPT_PATH = ROOT / 'native_scale_receipt_worker.py'
RECEIPT_SHA = 'ee7291808483d1da72f77d323d0077a4cd22879d8b353a13cbfc04404dd9ede8'
NATIVE_SOURCES = {
    ROOT / 'native_worker.py': 'e9308c257c541765c540353cec8ea896f956c24a8443e6e7b2cdeffaf30be061',
    ROOT / 'native_joint_state.py': 'ec82d4205300223565138809f1f68cf883a8d870bda68670f9e55bd9d3ab4b90',
}


def load_guarded(name, path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('unknown held factory source: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_factories():
    for path, digest in NATIVE_SOURCES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('unknown inertial producer source: ' + str(path))
    seed = load_guarded('_inertial_held_seed', SEED_PATH, SEED_SHA)
    if seed.HELD != RECEIPT_PATH or seed.HELD_SHA != RECEIPT_SHA:
        raise ValueError('held seed/receipt composition changed')
    held = load_guarded('_inertial_held_receipt', RECEIPT_PATH, RECEIPT_SHA)
    return seed, held


class CachedProxy:
    """The only override is NativeWorker; every other attribute stays delegated."""
    def __init__(self, cached):
        self._cached = cached
        self.NativeWorker = inertial_worker_class(cached.NativeWorker)

    def __getattr__(self, name):
        return getattr(self._cached, name)


def worker_class(seed, held, cached):
    return seed.worker_class(held, CachedProxy(cached))


def main():
    seed, held = load_factories()
    cached = held.scale.load_cached()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    worker = worker_class(seed, held, cached)()
    try:
        cached._native.serve(worker, seed.InputProofStream(sys.stdin, worker), protocol)
    finally:
        worker.close({})


if __name__ == '__main__':
    main()
