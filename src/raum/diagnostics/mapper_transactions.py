"""Data-only CPU archives of caller-supplied mapper transactions and RNG boundaries.

No consumption hook, mapper, replay scheduler or online-restoration claim. The
caller must supply actual consumed packets/control events in their true order.
"""
import json
from pathlib import Path
import random

import numpy as np
import torch

SCHEMA = 'raum_mapper_transactions_data_v1'


def _copy_data(value):
    """Detach tensors synchronously and preserve nested plain data only."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value) is torch.Tensor:
        return value.detach().to(device='cpu', copy=True)
    if type(value) in (list, tuple):
        return type(value)(_copy_data(item) for item in value)
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: _copy_data(item) for key, item in value.items()}
    raise TypeError('Unsupported archive object: '+type(value).__name__)


def capture_rng_state(*, cuda_states=None):
    """Capture CPU RNGs; CUDA states are included only when explicitly supplied.

    This function never initializes CUDA or queries CUDA devices. Caller-supplied
    CUDA states must already have been obtained outside this data-only interface.
    """
    state = np.random.get_state()
    return _copy_data(dict(python=random.getstate(),
        numpy=dict(algorithm=state[0], keys=state[1].tolist(), position=state[2],
                   has_gauss=state[3], cached_gaussian=state[4]),
        torch_cpu=torch.get_rng_state(), cuda=cuda_states))


def restore_rng_state(state):
    """Restore recorded RNGs; explicit CUDA restoration requires existing CUDA."""
    state = _copy_data(state)
    if type(state) is not dict or set(state) != {'python', 'numpy', 'torch_cpu', 'cuda'}:
        raise ValueError('Unsupported RNG boundary')
    n = state['numpy']
    numpy_state = (n['algorithm'], np.asarray(n['keys'], dtype=np.uint32),
                   n['position'], n['has_gauss'], n['cached_gaussian'])
    # Validate all CPU states before mutating the process-global RNGs.
    random.Random().setstate(state['python'])
    np.random.RandomState().set_state(numpy_state)
    torch.Generator(device='cpu').set_state(state['torch_cpu'])
    cuda = state['cuda']
    if cuda is not None:
        if (type(cuda) is not list or any(type(item) is not torch.Tensor
                or item.dtype != torch.uint8 or item.ndim != 1 for item in cuda)):
            raise ValueError('CUDA RNG state must be a list of byte tensors')
        if not torch.cuda.is_initialized():
            raise ValueError('Refusing to initialize CUDA while restoring an archive')
    random.setstate(state['python'])
    np.random.set_state(numpy_state)
    torch.set_rng_state(state['torch_cpu'])
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def _write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


class Writer:
    """Exclusive new directory; append completes a CPU copy/save before returning.

    append accepts opaque packet/control-event dictionaries, not live mapper
    objects. finish is required for Reader acceptance. No append/finish retries
    or overwrite of partial evidence are performed.
    """
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        _write_json(self.directory/'archive.json', dict(schema=SCHEMA,
            boundary='caller_supplied_order_and_rng; not_integrated_consumption_hook'))
        self.count = 0
        self.finished = False
        self.failed = False

    def append(self, packet, rng_state):
        if self.finished or self.failed:
            raise RuntimeError('Archive is finished or failed')
        try:
            if type(packet) is not dict or type(rng_state) is not dict:
                raise TypeError('Packet and RNG state must be plain dictionaries')
            record = dict(schema=SCHEMA, sequence=self.count,
                          packet=_copy_data(packet), rng_state=_copy_data(rng_state))
            with (self.directory/f'transaction-{self.count:08d}.pt').open('xb') as stream:
                torch.save(record, stream)
        except Exception:
            self.failed = True
            raise
        self.count += 1
        return record['sequence']

    def finish(self):
        if self.finished or self.failed:
            raise RuntimeError('Archive is finished or failed')
        try:
            pending = self.directory/'completion.pending.json'
            _write_json(pending, dict(schema=SCHEMA, count=self.count))
            # Publish only after successful close; a complete JSON left by a
            # failed write is still incomplete evidence. Linking never replaces.
            (self.directory/'complete.json').hardlink_to(pending)
            pending.unlink()  # Qualified archives must retain single-link files.
        except Exception as error:
            self.failed = True
            try:
                _write_json(self.directory/'failed.json', dict(schema=SCHEMA,
                    error=type(error).__name__+': '+str(error)))
            except Exception:
                pass  # Preserve the original error and any earlier failure evidence.
            raise
        self.finished = True


class Reader:
    """Require a completed ordered archive; decode plain data with weights_only.

    Payloads are validated lazily during iteration. Missing files/completion are
    rejected at construction; corrupt/truncated payloads fail when read.
    """
    def __init__(self, directory):
        self.directory = Path(directory)
        if ((self.directory/'failed.json').exists()
                or (self.directory/'completion.pending.json').exists()):
            raise ValueError('Incomplete or failed mapper archive')
        try:
            header = json.loads((self.directory/'archive.json').read_text())
            complete = json.loads((self.directory/'complete.json').read_text())
        except (OSError, ValueError) as error:
            raise ValueError('Incomplete or invalid mapper archive') from error
        if type(header) is not dict or type(complete) is not dict:
            raise ValueError('Unsupported mapper archive metadata')
        count = complete.get('count')
        if (header.get('schema') != SCHEMA or complete.get('schema') != SCHEMA
                or type(count) is not int or count < 0):
            raise ValueError('Unsupported mapper archive schema/count')
        self.count = count
        expected = {f'transaction-{index:08d}.pt' for index in range(count)}
        if {path.name for path in self.directory.glob('transaction-*.pt')} != expected:
            raise ValueError('Missing or unexpected transaction sequence')

    def __len__(self):
        return self.count

    def __iter__(self):
        for index in range(self.count):
            try:
                record = torch.load(self.directory/f'transaction-{index:08d}.pt',
                                    map_location='cpu', weights_only=True)
                record = _copy_data(record)
                if (type(record) is not dict or set(record) != {'schema', 'sequence', 'packet', 'rng_state'}
                        or record['schema'] != SCHEMA or type(record['sequence']) is not int
                        or record['sequence'] != index or type(record['packet']) is not dict
                        or type(record['rng_state']) is not dict):
                    raise ValueError('Invalid transaction envelope/order')
            except Exception as error:
                raise ValueError('Invalid or truncated mapper transaction: '+str(index)) from error
            yield record
