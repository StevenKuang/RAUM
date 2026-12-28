"""Data-only CPU boundaries, no native mapper/simulator or CUDA initialization."""
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from raum.diagnostics.mapper_transactions import Writer, Reader, capture_rng_state, restore_rng_state


def test_packet_roundtrip_is_detached_and_preserves_shapes_dtypes_false_flags(tmp_path):
    tensor = torch.arange(12, dtype=torch.float64).reshape(3, 4).T
    packet = dict(poses=tensor, images=torch.tensor([0, 255], dtype=torch.uint8),
        weights=torch.tensor([.25, 1.], dtype=torch.bfloat16), uncertainty_observed=[False, True],
        native_context=dict(mode='data', count=2, okay=False, optional=None, ratio=.5),
        metadata=('source-a', [1, 2]), pose_updates=None)
    writer = Writer(tmp_path/'archive')
    writer.append(packet, capture_rng_state())
    tensor.fill_(99)
    packet['uncertainty_observed'][0] = True
    writer.append(dict(control='cutoff', map_generation=0), capture_rng_state())
    writer.finish()
    records = list(Reader(tmp_path/'archive'))
    saved = records[0]['packet']
    assert len(records) == 2 and [r['sequence'] for r in records] == [0, 1]
    assert saved['poses'].dtype == torch.float64 and saved['poses'].shape == (4, 3)
    assert torch.equal(saved['poses'], torch.arange(12, dtype=torch.float64).reshape(3, 4).T)
    assert saved['images'].dtype == torch.uint8 and saved['images'].tolist() == [0, 255]
    assert saved['weights'].dtype == torch.bfloat16 and saved['weights'].tolist() == [.25, 1.]
    assert saved['uncertainty_observed'] == [False, True]
    assert saved['native_context'] == dict(mode='data', count=2, okay=False, optional=None, ratio=.5)
    assert saved['metadata'] == ('source-a', [1, 2]) and saved['pose_updates'] is None


def test_rng_roundtrip_restores_python_numpy_and_torch_without_cuda(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU capture must not query or initialize CUDA')
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', forbidden)
    monkeypatch.setattr(torch.cuda, 'init', forbidden)
    original = capture_rng_state()
    try:
        writer = Writer(tmp_path/'archive')
        writer.append({}, original)
        writer.finish()
        wanted = (random.random(), np.random.rand(3), torch.rand(3))
        state = next(iter(Reader(tmp_path/'archive')))['rng_state']
        restore_rng_state(state)
        actual = (random.random(), np.random.rand(3), torch.rand(3))
        assert wanted[0] == actual[0]
        assert np.array_equal(wanted[1], actual[1]) and torch.equal(wanted[2], actual[2])
    finally:
        restore_rng_state(original)


def test_existing_archive_and_finished_writer_are_not_overwritten(tmp_path):
    writer = Writer(tmp_path/'archive')
    writer.append({}, capture_rng_state())
    writer.finish()
    before = {p.name: p.read_bytes() for p in (tmp_path/'archive').iterdir()}
    with pytest.raises(FileExistsError):
        Writer(tmp_path/'archive')
    with pytest.raises(RuntimeError):
        writer.append({}, capture_rng_state())
    with pytest.raises(RuntimeError):
        writer.finish()
    assert before == {p.name: p.read_bytes() for p in (tmp_path/'archive').iterdir()}


def test_live_object_is_refused_before_payload_write(tmp_path):
    writer = Writer(tmp_path/'archive')
    with pytest.raises(TypeError):
        writer.append(dict(mapper=object()), capture_rng_state())
    assert not list((tmp_path/'archive').glob('transaction-*.pt'))
    with pytest.raises(RuntimeError):
        writer.finish()
    assert not (tmp_path/'archive/complete.json').exists()


def test_incomplete_missing_and_truncated_archives_are_refused(tmp_path):
    writer = Writer(tmp_path/'archive')
    writer.append({}, capture_rng_state())
    with pytest.raises(ValueError, match='Incomplete'):
        Reader(tmp_path/'archive')
    writer.finish()
    path = tmp_path/'archive/transaction-00000000.pt'
    payload = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match='Missing'):
        Reader(tmp_path/'archive')
    path.write_bytes(payload[:20])
    with pytest.raises(ValueError, match='truncated'):
        list(Reader(tmp_path/'archive'))


def test_reader_refuses_unsupported_payload_and_schema(tmp_path):
    writer = Writer(tmp_path/'archive')
    writer.append({}, capture_rng_state())
    writer.finish()
    torch.save(dict(schema='raum_mapper_transactions_data_v1', sequence=0,
                    packet=dict(live=object()), rng_state={}),
               tmp_path/'archive/transaction-00000000.pt')
    with pytest.raises(ValueError, match='Invalid'):
        list(Reader(tmp_path/'archive'))
    torch.save(dict(schema='bad', sequence=0, packet={}, rng_state={}),
               tmp_path/'archive/transaction-00000000.pt')
    with pytest.raises(ValueError):
        list(Reader(tmp_path/'archive'))
    (tmp_path/'archive/complete.json').write_text(json.dumps(dict(schema='unknown', count=1)))
    with pytest.raises(ValueError, match='Unsupported'):
        Reader(tmp_path/'archive')


@pytest.mark.parametrize('failure_stage', ['append', 'finish'])
def test_partial_io_failure_permanently_blocks_completion(tmp_path, monkeypatch, failure_stage):
    from raum.diagnostics import mapper_transactions as archive
    directory = tmp_path/'archive'
    writer = Writer(directory)
    if failure_stage == 'append':
        def broken_save(record, stream):
            stream.write(b'partial-payload')
            raise OSError('simulated payload write failure')
        monkeypatch.setattr(torch, 'save', broken_save)
        with pytest.raises(OSError):
            writer.append({}, capture_rng_state())
        assert (directory/'transaction-00000000.pt').read_bytes() == b'partial-payload'
    else:
        writer.append({}, capture_rng_state())
        def broken_marker(path, value):
            with path.open('x') as stream:
                json.dump(value, stream)
                raise OSError('simulated completion marker write failure')
        monkeypatch.setattr(archive, '_write_json', broken_marker)
        with pytest.raises(OSError):
            writer.finish()
        assert json.loads((directory/'completion.pending.json').read_text())['count'] == 1
        assert not (directory/'complete.json').exists()
    assert writer.failed is True
    with pytest.raises(RuntimeError):
        writer.finish()
    with pytest.raises(RuntimeError):
        writer.append({}, capture_rng_state())
    with pytest.raises(ValueError, match='Incomplete'):
        Reader(directory)



def test_successful_completion_leaves_only_single_link_files(tmp_path):
    writer = Writer(tmp_path/'archive')
    writer.append({}, capture_rng_state())
    writer.finish()
    assert not (tmp_path/'archive/completion.pending.json').exists()
    assert all(path.stat().st_nlink == 1 for path in (tmp_path/'archive').iterdir())
    assert len(list(Reader(tmp_path/'archive'))) == 1


def test_completion_unlink_failure_is_rejected_even_with_complete_marker(tmp_path, monkeypatch):
    writer = Writer(tmp_path/'archive')
    writer.append({}, capture_rng_state())
    original = Path.unlink
    def broken_unlink(path, *args, **kwargs):
        if path.name == 'completion.pending.json':
            raise OSError('simulated pending unlink failure')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'unlink', broken_unlink)
    with pytest.raises(OSError, match='simulated pending unlink failure'):
        writer.finish()
    assert writer.failed and not writer.finished
    assert json.loads((tmp_path/'archive/complete.json').read_text())['count'] == 1
    failure = (tmp_path/'archive/failed.json').read_bytes()
    assert 'pending unlink failure' in json.loads(failure)['error']
    with pytest.raises(RuntimeError): writer.finish()
    assert (tmp_path/'archive/failed.json').read_bytes() == failure
    with pytest.raises(ValueError, match='failed'):
        Reader(tmp_path/'archive')
