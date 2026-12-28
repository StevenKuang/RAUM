"""Actual backend Python transaction hooks with CPU model boundaries only."""
import threading
from types import SimpleNamespace

import pytest
import torch

from test_gaussian_mapping import methods
from raum.diagnostics.mapper_recording import MapperRecording
from raum.diagnostics.mapper_transactions import Reader


class Model:
    def __init__(self, *args, **kwargs):
        self.get_xyz = torch.empty((0, 3))

    def init_lr(self, value): pass
    def training_setup(self, value): pass
    def rescale(self, scale): self.get_xyz *= scale


native = methods('gs_backend.py', 'GSBackEnd', {
    'process_track_data', 'rescale', 'remove_all_gaussians', '_remove_all_gaussians_impl',
    '_record_mapper_operation', 'mapper_recording_state'},
    dict(torch=torch, GaussianModel=Model))


def owner():
    result = SimpleNamespace(_gaussian_lock=threading.Lock(), shared_surface=True,
        _map_generation=0, _surface_revision=0, iteration_count=0, _surface_seeded=set(),
        _surface_poses={}, _surface_scales={}, _surface_metadata=None, initialized=False,
        gaussians=Model(), viewpoints={}, camera_cache={}, config={}, opt_params={},
        save_dir='unused', mapper_recorder=None)
    for key, method in vars(native).items():
        setattr(result, key, method.__get__(result))
    return result


def record(result, directory):
    result.mapper_recorder = MapperRecording(directory, config={}, constructor=dict(
        image_size=[4, 3], skip_render_eval=True, use_gui=False,
        online_surface_only=True, gsmapping=True), initial_state=result.mapper_recording_state())
    return result.mapper_recorder


def test_actual_packet_boundary_holds_lock_and_rejects_generation_without_record(tmp_path, monkeypatch):
    result = owner()
    recorder = record(result, tmp_path/'archive')
    for name in ('begin', 'end'):
        original = getattr(recorder, name)
        def checked(*args, _original=original, **kwargs):
            assert result._gaussian_lock.locked()
            return _original(*args, **kwargs)
        monkeypatch.setattr(recorder, name, checked)
    def consume(packet):
        assert result._gaussian_lock.locked()
        result._surface_revision += 1
        return 'original-return'
    result._process_shared_surface = consume
    assert result.process_track_data({'map_generation': 1}) is None
    assert recorder.next_token == 0
    assert result.process_track_data({'map_generation': 0, 'uncertainty_observed': [False]}) == 'original-return'
    recorder.finish(result.mapper_recording_state())
    events = [row['packet'] for row in Reader(tmp_path/'archive')]
    assert [e['event'] for e in events] == ['initial', 'begin', 'end', 'cutoff']
    assert events[1]['payload']['uncertainty_observed'] == [False]


def test_actual_mapper_failure_permanently_prevents_archive_completion(tmp_path):
    result = owner(); recorder = record(result, tmp_path/'archive')
    def fail(packet): raise RuntimeError('mapper failed')
    result._process_shared_surface = fail
    with pytest.raises(RuntimeError, match='mapper failed'):
        result.process_track_data({'map_generation': 0})
    with pytest.raises(RuntimeError): recorder.finish(result.mapper_recording_state())
    assert (tmp_path/'archive/failed.json').is_file()
    assert not (tmp_path/'archive/complete.json').exists()


def test_actual_rescale_reset_events_preserve_native_order_and_state(tmp_path, monkeypatch):
    result = owner(); recorder = record(result, tmp_path/'archive')
    result.gaussians.get_xyz = torch.tensor([[1., 2., 3.]])
    result.viewpoints[7] = SimpleNamespace(T=torch.ones(3), source_translation=torch.ones(3),
        depth=torch.ones(2, 2), depth_gpu=None)
    result._surface_poses[7] = torch.ones(7)
    result._surface_seeded.add(7)
    sync = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: sync.append(result._map_generation))
    result.rescale(.5)
    assert torch.equal(result.gaussians.get_xyz, torch.tensor([[.5, 1., 1.5]]))
    result.remove_all_gaussians()
    assert result.mapper_recording_state() == dict(map_generation=2, surface_revision=2,
        iteration_count=0, seeded_source_indices=[], pose_source_indices=[], gaussian_count=0, initialized=False)
    assert sync == [1, 2]
    recorder.finish(result.mapper_recording_state())
    events = [row['packet'] for row in Reader(tmp_path/'archive')]
    assert [e['kind'] for e in events if e['event'] == 'begin'] == ['rescale', 'reset']
    assert [e['state']['map_generation'] for e in events if e['event'] == 'end'] == [1, 2]


def test_default_none_preserves_return_without_rng_or_archive_io(monkeypatch, tmp_path):
    import raum.diagnostics.mapper_recording as module
    result = owner(); result._process_shared_surface = lambda packet: ('unchanged', packet)
    monkeypatch.setattr(module, 'capture_rng_state', lambda **kwargs: pytest.fail('default must not capture RNG'))
    monkeypatch.setattr(module, 'Writer', lambda *a, **k: pytest.fail('default must not create archive'))
    packet = {'map_generation': 0}
    assert result.process_track_data(packet) == ('unchanged', packet)
    assert not list(tmp_path.iterdir())
