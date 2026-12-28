"""CPU session pairing/failure contracts, without a mapper or CUDA initialization."""
import json

import pytest
import torch

from raum.diagnostics.mapper_recording import MapperRecording, SCHEMA
from raum.diagnostics.mapper_transactions import Reader


def session(path):
    return MapperRecording(path, config=dict(Mapping=dict(carve_policy='none')),
        constructor=dict(image_size=(4, 3), skip_render_eval=True, use_gui=False,
                         online_surface_only=True, gsmapping=True),
        initial_state=dict(map_generation=0, surface_revision=0))


def test_opaque_data_and_ordered_packet_rescale_reset_pairs(tmp_path):
    writer = session(tmp_path/'archive')
    tensor = torch.arange(12, dtype=torch.float64).reshape(3, 4).T
    token = writer.begin('packet', dict(images=torch.tensor([0, 255], dtype=torch.uint8),
        weights=torch.tensor([.5], dtype=torch.bfloat16), poses=tensor,
        uncertainty_observed=[False, True], metadata=('source', None)), dict(map_generation=0))
    tensor.fill_(99)
    writer.end(token, dict(surface_revision=1))
    token = writer.begin('rescale', dict(scale=.5), dict(map_generation=0))
    writer.end(token, dict(map_generation=1))
    token = writer.begin('reset', None, dict(map_generation=1))
    writer.end(token, dict(map_generation=2))
    writer.finish(dict(map_generation=2, finite=True))
    records = list(Reader(tmp_path/'archive'))
    events = [record['packet'] for record in records]
    assert [event['event'] for event in events] == ['initial', 'begin', 'end', 'begin', 'end', 'begin', 'end', 'cutoff']
    assert all(event['schema'] == SCHEMA for event in events)
    assert [event['monotonic_s'] for event in events] == sorted(event['monotonic_s'] for event in events)
    assert [(event['token'], event['kind']) for event in events[1:-1]] == [(0,'packet'), (0,'packet'), (1,'rescale'), (1,'rescale'), (2,'reset'), (2,'reset')]
    packet = events[1]['payload']
    assert packet['uncertainty_observed'] == [False, True]
    assert packet['poses'].dtype == torch.float64
    assert torch.equal(packet['poses'], torch.arange(12, dtype=torch.float64).reshape(3, 4).T)
    assert packet['images'].dtype == torch.uint8 and packet['images'].tolist() == [0, 255]
    assert packet['weights'].dtype == torch.bfloat16
    assert packet['metadata'] == ('source', None)
    assert events[-1]['final_state'] == dict(map_generation=2, finite=True)


@pytest.mark.parametrize('failure', ['unpaired', 'second_begin', 'wrong_end', 'mapper_abort'])
def test_pairing_or_mapper_failure_never_finishes(tmp_path, failure):
    recorder = session(tmp_path/'archive')
    token = recorder.begin('packet', {}, {})
    if failure == 'mapper_abort':
        recorder.abort('actual mapper exception')
    else:
        with pytest.raises(ValueError):
            if failure == 'unpaired': recorder.finish()
            elif failure == 'second_begin': recorder.begin('reset', None, {})
            else: recorder.end(token + 1, {})
    with pytest.raises(RuntimeError): recorder.finish()
    assert not (tmp_path/'archive/complete.json').exists()
    assert json.loads((tmp_path/'archive/failed.json').read_text())['failed'] is True
    with pytest.raises(ValueError, match='Incomplete'): Reader(tmp_path/'archive')


@pytest.mark.parametrize('failure_stage', ['begin', 'end', 'finish'])
def test_io_failure_remains_incomplete_and_preserves_original_exception(tmp_path, monkeypatch, failure_stage):
    recorder = session(tmp_path/'archive')
    token = recorder.begin('packet', {}, {}) if failure_stage != 'begin' else None
    if failure_stage == 'finish': recorder.end(token, {})
    def broken_append(*args, **kwargs):
        raise OSError('original archive write failure')
    monkeypatch.setattr(recorder.writer, 'append', broken_append)
    with pytest.raises(OSError, match='original archive write failure'):
        if failure_stage == 'begin': recorder.begin('packet', {}, {})
        elif failure_stage == 'end': recorder.end(token, {})
        else: recorder.finish()
    with pytest.raises(RuntimeError): recorder.finish()
    assert not (tmp_path/'archive/complete.json').exists()


def test_cpu_rng_capture_never_initializes_or_queries_cuda_devices(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    def forbidden(*args, **kwargs): raise AssertionError('CUDA queried or initialized')
    for name in ('init', 'device_count', 'get_rng_state_all'):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    recorder = session(tmp_path/'archive')
    token = recorder.begin('packet', {}, {})
    recorder.end(token, {})
    recorder.finish()
    assert all(record['rng_state']['cuda'] is None for record in Reader(tmp_path/'archive'))


def test_constructor_rejects_unrelated_live_or_future_fields(tmp_path):
    with pytest.raises(ValueError):
        MapperRecording(tmp_path/'archive', config={}, constructor=dict(image_size=(4,3),
            skip_render_eval=True, use_gui=False, online_surface_only=True, gsmapping=True, future_poses=[]), initial_state={})
    assert not (tmp_path/'archive/complete.json').exists()


def test_close_without_recorder_preserves_original_result_identity():
    from types import SimpleNamespace
    from raum.diagnostics.mapper_recording import close_mapper_recording
    result = object()
    request = object()
    assert close_mapper_recording(SimpleNamespace(slam=None), lambda value: result if value is request else None,
                                  request) is result


def test_close_captures_mapper_before_original_clears_slam(tmp_path):
    from types import SimpleNamespace
    from raum.diagnostics.mapper_recording import close_mapper_recording
    recorder = session(tmp_path/'archive')
    final_state = dict(map_generation=0, surface_revision=2)
    gs = SimpleNamespace(mapper_recorder=recorder, mapper_recording_state=lambda: final_state)
    slam = SimpleNamespace(gs=gs, _gs_error=None, _surface_thread=None)
    worker = SimpleNamespace(slam=slam, failed=False)
    original = dict(closed=True, final_optimization=False, other='unchanged')
    def close(request):
        assert request == {'close': True}
        worker.slam = None
        return original
    result = close_mapper_recording(worker, close, {'close': True})
    assert result is not original and original == dict(closed=True, final_optimization=False, other='unchanged')
    assert result['mapper_transactions'] == dict(archive=str(tmp_path/'archive'), complete=True, operation_count=0)
    assert list(Reader(tmp_path/'archive'))[-1]['packet']['final_state'] == final_state


@pytest.mark.parametrize('failure', ['close_exception', 'invalid_result', 'not_closed', 'optimized',
    'worker_failed', 'background_error', 'thread_not_stopped', 'finish_exception'])
def test_close_failure_never_publishes_archive_completion(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace
    from raum.diagnostics.mapper_recording import close_mapper_recording
    recorder = session(tmp_path/'archive')
    gs = SimpleNamespace(mapper_recorder=recorder, mapper_recording_state=lambda: dict(finite=True))
    slam = SimpleNamespace(gs=gs, _gs_error=RuntimeError('background') if failure == 'background_error' else None,
        _surface_thread=object() if failure == 'thread_not_stopped' else None)
    worker = SimpleNamespace(slam=slam, failed=failure == 'worker_failed')
    if failure == 'finish_exception':
        def broken_finish(**kwargs): raise OSError('original finish failure')
        monkeypatch.setattr(recorder, 'finish', broken_finish)
    def close(request):
        worker.slam = None
        if failure == 'close_exception': raise ValueError('original close failure')
        if failure == 'invalid_result': return None
        return dict(closed=failure != 'not_closed', final_optimization=failure == 'optimized')
    with pytest.raises((RuntimeError, ValueError, OSError)) as error:
        close_mapper_recording(worker, close, {})
    if failure == 'close_exception': assert str(error.value) == 'original close failure'
    if failure == 'finish_exception': assert str(error.value) == 'original finish failure'
    assert recorder.failed is True
    assert not (tmp_path/'archive/complete.json').exists()


@pytest.mark.parametrize('field,value', [('online_surface_only', 1), ('gsmapping', None)])
def test_constructor_requires_real_mapping_boundary_booleans(tmp_path, field, value):
    constructor = dict(image_size=(4, 3), skip_render_eval=True, use_gui=False,
                       online_surface_only=True, gsmapping=True)
    constructor[field] = value
    with pytest.raises(ValueError):
        MapperRecording(tmp_path/'archive', config={}, constructor=constructor, initial_state={})
    assert not (tmp_path/'archive/complete.json').exists()
