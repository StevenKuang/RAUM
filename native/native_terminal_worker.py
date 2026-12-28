#!/usr/bin/env python3
"""Opt-in terminal lifecycle around the unchanged guarded inertial composition."""
import hashlib
import os
from pathlib import Path
import sys

import native_inertial_worker as inertial
from native_terminal_lifecycle import run_terminal, worker_class

INERTIAL_PATH = Path(__file__).resolve().parent / 'native_inertial_worker.py'
INERTIAL_SHA256 = 'b0abeafe5c37c2c92950c6f1fcb2a4c7ee9267759a8eae59de64fb0b36889d2e'
LIFECYCLE_POLICY = 'successful_terminal_close_v1'


def verify_inertial():
    path = Path(inertial.__file__).resolve()
    if path != INERTIAL_PATH or hashlib.sha256(path.read_bytes()).hexdigest() != INERTIAL_SHA256:
        raise ValueError('unknown held inertial entry source')


def main():
    verify_inertial()
    seed, held = inertial.load_factories()
    cached = held.scale.load_cached()
    composed = inertial.worker_class(seed, held, cached)
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        worker = worker_class(composed)()
    except BaseException:
        protocol.close()
        raise
    return run_terminal(worker, cached._native.serve, sys.stdin, protocol,
                        seed.InputProofStream)


if __name__ == '__main__':
    sys.exit(main())
