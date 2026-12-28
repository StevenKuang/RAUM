#!/usr/bin/env python3
"""Setup-only actual seed receipt; all native operations inherited unchanged."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HELD = Path(__file__).resolve().parent / 'native_scale_receipt_worker.py'
HELD_SHA = 'ee7291808483d1da72f77d323d0077a4cd22879d8b353a13cbfc04404dd9ede8'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class InputProofStream:
    """Observe the same init line passed to the unchanged native server."""
    def __init__(self, stream, worker):
        self.stream, self.worker = stream, worker

    def __iter__(self):
        for line in self.stream:
            try:
                request = json.loads(line)
            except (ValueError, TypeError):
                request = None
            if isinstance(request, dict) and request.get('op') == 'init':
                self.worker._raw_init_line = line
                self.worker._raw_init_received_monotonic_s = time.monotonic()
            yield line
            # The protocol starts with init. Subsequent lines are passed through
            # without observer parsing, copying, timing or estimator calls.
            yield from self.stream
            return


def worker_class(held, cached):
    class SeedReceiptWorker(held.worker_class(cached)):
        def init(self, request):
            raw = self._raw_init_line
            before = json.loads(raw)
            held.require(before == request, 'actual raw init request differs from dispatched request')
            began = time.monotonic()
            result = super().init(request)
            ended = time.monotonic()
            held.require(before == request, 'held native init mutated its request')
            proof = dict(schema='raum_actual_init_seed_receipt_v1',
                native_pid=os.getpid(), episode_id=request['episode_id'],
                request_id=request['id'], raw_request_line=raw,
                raw_request_line_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                request_char_count=len(raw[:-1] if raw.endswith('\n') else raw),
                request=before, actual_native_seed=self.seed,
                native_calibration_sha256=sha(Path(self.output) / 'calibration.json'),
                native_init_completed=True, native_init_result=result,
                received_monotonic_s=self._raw_init_received_monotonic_s,
                native_init_began_monotonic_s=began, native_init_ended_monotonic_s=ended,
                entry_path=str(Path(__file__).resolve()), entry_sha256=sha(__file__),
                held_entry_path=str(HELD), held_entry_sha256=HELD_SHA,
                request_unchanged=True, setup_only=True,
                native_estimator_calls_added=False, extra_CUDA_calls=False,
                acquisition_receipt_IO_added=False)
            data = json.dumps(proof, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            held.atomic_immutable(Path(self.output) / 'actual-init-seed.json', data)
            return result
    return SeedReceiptWorker


def main():
    if sha(HELD) != HELD_SHA:
        raise ValueError('held receipt entry source changed')
    sys.path.insert(0, str(HELD.parent))
    spec = importlib.util.spec_from_file_location('_held_seed_receipt_entry', HELD)
    held = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(held)
    cached = held.scale.load_cached()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    worker = worker_class(held, cached)()
    try:
        cached._native.serve(worker, InputProofStream(sys.stdin, worker), protocol)
    finally:
        worker.close({})


if __name__ == '__main__':
    main()
