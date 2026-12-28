"""Buffered publication changes durability waits, preserving immutable semantics."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TESTS = Path(__file__).resolve().parent
FORK = TESTS.parents[1]/'native'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publisher = load('_buffered_publication_publisher', FORK/'native_joint_state.py')
export_fixture = load('_buffered_publication_cpu_export', TESTS/'test_gaussian_export.py')
owned = export_fixture.owned


def state():
    frame = dict(source_id='rgb-0', source_index=0, time_s=1., image_size=[2, 1],
        prepared_image_size=[16, 8], uncertainty_observed=True, depth_metric=True,
        depth_kind='native_video_inverse_disparity_camera_z',
        rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
        arrays=dict(pose_c2w_cv=np.eye(4, dtype=np.float32), prepared_rgb=np.zeros((1, 2, 3), np.uint8),
            depth=np.ones((1, 2), np.float32), static_weight=np.ones((1, 2), np.float32),
            intrinsics_px=np.array([2., 2., 0., 0.], np.float32)))
    metadata = dict(completed_monotonic_s=4., input_watermark_s=1., tracking_watermark_s=1.,
        imu_watermark_s=1.01, metric_initialized=True, inertial_ba_steps=1, finite_state_status=True,
        estimated_gravity_direction=[0., 1., 0.], worker_preset='activebench_frontend_only_v1',
        online_gaussian_mapping=False, publication_boundary=publisher.BOUNDARY,
        current_pose_c2w_cv=frame['arrays']['pose_c2w_cv'].tolist(), current_pose_time_s=1.,
        current_pose_source_id='rgb-0', current_pose_kind='retained_current')
    return metadata, [frame]


def manifest(receipt):
    return json.loads(Path(receipt['manifest_path']).read_text())


@pytest.mark.parametrize('policy, expected', [('per_publication', 6), ('end_of_run', 0)])
def test_exact_immutable_payloads_with_explicit_durability_wait_policy(tmp_path, monkeypatch, policy, expected):
    writer = publisher.ComponentPublisher(tmp_path, 'episode', persistence_policy=policy)
    metadata, frames = state()
    calls = []
    original = publisher.os.fsync
    def sync(fd):
        calls.append(fd); return original(fd)
    monkeypatch.setattr(publisher.os, 'fsync', sync)
    receipt = writer.publish(metadata, frames)
    assert set(receipt) == {'revision', 'manifest_path', 'manifest_sha256'}
    assert len(calls) == expected
    first = manifest(receipt)
    assert first.get('persistence_policy', 'per_publication') == policy
    assert ('persistence_policy' in first) is (policy == 'end_of_run')
    for name, descriptor in first['keyframes'][0]['components'].items():
        assert np.array_equal(np.load(descriptor['path'], allow_pickle=False), frames[0]['arrays'][name])
        assert Path(descriptor['path']).name == descriptor['sha256']+'.npy'
    calls.clear()
    second = manifest(writer.publish(metadata, frames))
    assert len(calls) == (1 if policy == 'per_publication' else 0)
    assert first['keyframes'] == second['keyframes'] and second['changed_source_ids'] == []


def test_default_has_no_new_manifest_fields_and_preserves_per_publication_sync(tmp_path, monkeypatch):
    default = publisher.ComponentPublisher(tmp_path/'default', 'episode')
    explicit = publisher.ComponentPublisher(tmp_path/'explicit', 'episode', persistence_policy='per_publication')
    metadata, frames = state()
    calls = []
    monkeypatch.setattr(publisher.os, 'fsync', lambda fd: calls.append(fd))
    before, after = manifest(default.publish(metadata, frames)), manifest(explicit.publish(metadata, frames))
    assert default.persistence_policy == 'per_publication' and len(calls) == 12
    for value in (before, after):
        for frame in value['keyframes']:
            for descriptor in frame['components'].values(): descriptor.pop('path')
    assert before == after and 'persistence_policy' not in before


@pytest.mark.parametrize('policy', ['per_publication', 'end_of_run'])
def test_corruption_still_rejected_and_failed_commit_does_not_advance(tmp_path, monkeypatch, policy):
    writer = publisher.ComponentPublisher(tmp_path, 'episode', persistence_policy=policy, content_audit_policy='content_once')
    metadata, frames = state()
    first = manifest(writer.publish(metadata, frames))
    previous, cache = writer.previous, writer._cache
    frames[0]['arrays']['static_weight'][0, 0] = .25
    link = publisher.os.link
    def fail(source, target):
        if target.parent.name == 'manifests': raise OSError('failed manifest commit')
        return link(source, target)
    monkeypatch.setattr(publisher.os, 'link', fail)
    with pytest.raises(OSError, match='failed manifest commit'): writer.publish(metadata, frames)
    assert writer.revision == 1 and writer.previous is previous and writer._cache is cache
    monkeypatch.setattr(publisher.os, 'link', link)
    failed = next(path for path in tmp_path.glob('components/*/static_weight/*.npy')
                  if str(path) != first['keyframes'][0]['components']['static_weight']['path'])
    failed.write_bytes(b'corrupt uncommitted CAS')
    with pytest.raises(ValueError, match='existing content-addressed component bytes changed'):
        writer.publish(metadata, frames)
    assert writer.revision == 1 and writer.previous is previous and writer._cache is cache


@pytest.mark.parametrize('policy', ['per_publication', 'end_of_run'])
def test_full_content_audit_does_not_depend_on_persistence_waits(tmp_path, policy):
    writer = publisher.ComponentPublisher(tmp_path, 'episode', persistence_policy=policy)
    metadata, frames = state()
    first = manifest(writer.publish(metadata, frames))
    path = Path(first['keyframes'][0]['components']['depth']['path']); path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='committed component bytes changed'): writer.publish(metadata, frames)
    assert writer.revision == 1


@pytest.mark.parametrize('bad', [None, True, 1, '', 'background', []])
def test_policy_rejection_and_metadata_mismatch_before_commit(tmp_path, bad):
    with pytest.raises(ValueError, match='persistence policy'):
        publisher.ComponentPublisher(tmp_path/'bad', 'episode', persistence_policy=bad)
    writer = publisher.ComponentPublisher(tmp_path/'good', 'episode', persistence_policy='end_of_run')
    metadata, frames = state(); metadata['persistence_policy'] = 'per_publication'
    with pytest.raises(ValueError, match='persistence policy mismatch'): writer.publish(metadata, frames)
    assert writer.revision == 0 and not list((tmp_path/'good').rglob('*.npy'))


@pytest.mark.parametrize('policy, expected', [('per_publication', 7), ('end_of_run', 0)])
def test_actual_worker_gaussian_publication_and_export_scope(owned, monkeypatch, policy, expected):
    owner, publish, _ = owned
    owner.persistence_policy = owner.joint_publisher.persistence_policy = policy
    calls = []
    original = publisher.os.fsync
    def sync(fd): calls.append(fd); return original(fd)
    monkeypatch.setattr(publisher.os, 'fsync', sync)
    first = manifest(publish(49.))
    assert len(calls) == expected
    assert first.get('persistence_policy', 'per_publication') == policy
    report = owner.export({})
    assert report['finite_gaussians'] and report['available_within_acquisition_budget']
    assert report.get('persistence_policy', 'per_publication') == policy
    if policy == 'end_of_run':
        assert report['availability_scope'] == 'native flushed publication; external end-of-run checkpoint required for durability'
    else:
        assert 'persistence_policy' not in report
        assert report['availability_scope'] == 'native durable publication; host receipt/consumption remain separate'


def test_worker_surface_write_failure_never_advances_publication(owned, monkeypatch):
    owner, publish, _ = owned
    owner.persistence_policy = owner.joint_publisher.persistence_policy = 'end_of_run'
    def fail(*args, **kwargs): raise OSError('injected GS serialization failure')
    monkeypatch.setattr(export_fixture.worker.np, 'savez', fail)
    with pytest.raises(OSError, match='GS serialization failure'): publish(49.)
    assert owner.joint_publisher.revision == owner.revision == 0
    assert owner.last_surface_export is None and owner._committed_surface_cache is None


@pytest.mark.parametrize('policy', ['background', True, None, 'end_of_run'])
def test_worker_rejects_invalid_or_nonjoint_persistence_before_construction(tmp_path, monkeypatch, policy):
    module = export_fixture.worker
    owner = module.NativeWorker()
    monkeypatch.setattr(module, 'validate_calibration', lambda *args: {})
    with pytest.raises(ValueError, match='persistence policy/publication mode'):
        owner.init(dict(calibration={}, output_dir=str(tmp_path/'native'), persistence_policy=policy))
    assert not (tmp_path/'native').exists() and owner.slam is None


@pytest.mark.parametrize('policy', ['per_publication', 'end_of_run'])
@pytest.mark.parametrize('inventory', [1, 1200, 1201, 3000])
def test_actual_worker_init_reports_requested_policy_in_settings_and_publisher(tmp_path, monkeypatch, policy, inventory):
    """Run actual init control flow with model construction/CUDA setup substituted."""
    import sys
    from types import SimpleNamespace
    module = export_fixture.worker
    config = {'Tracking': {'motion_filter': {'admission_support_policy': 'none'}},
              'Mapping': {'shared_surface': False}}
    monkeypatch.setattr(module, 'validate_calibration', lambda *args: {})
    monkeypatch.setattr(module, 'synchronous_config', lambda config, calibration: copy.deepcopy(config))
    monkeypatch.setattr(module, 'SensorHistory', lambda *args: object())
    monkeypatch.setitem(sys.modules, 'reconstruct', SimpleNamespace(load_config=lambda path: config))
    monkeypatch.setitem(sys.modules, 'native_frame_selection', SimpleNamespace(LatestRgbSelection=lambda: object()))
    monkeypatch.setitem(sys.modules, 'native_post_metric', SimpleNamespace(validate_config=lambda config: None))
    monkeypatch.setitem(sys.modules, 'native_joint_state', publisher)
    monkeypatch.setattr(export_fixture.torch.multiprocessing, 'set_start_method', lambda *args, **kwargs: None)
    monkeypatch.setattr(export_fixture.torch.cuda, 'synchronize', lambda: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    owner = module.NativeWorker()
    result = owner.init(dict(calibration={}, output_dir=str(tmp_path/'native'),
        max_rgb_inventory=inventory, rgb_queue_policy='latest_after_metric_init_v1',
        persistence_policy=policy, publication_mode='joint_components_v1', episode_id='episode',
        preset='activebench_frontend_only_v1', fill_current_pose=False, prewarm=False, buffer=32))
    settings = json.loads((tmp_path/'native/worker_settings.json').read_text())
    assert owner.persistence_policy == owner.joint_publisher.persistence_policy == policy
    assert settings.get('persistence_policy', 'per_publication') == policy
    assert result.get('persistence_policy', 'per_publication') == policy
    assert ('persistence_policy' in settings) is (policy == 'end_of_run')
    assert ('persistence_policy' in result) is (policy == 'end_of_run')
    assert owner.max_rgb_inventory == max(1200, inventory)
    for declaration in (settings, result):
        assert declaration.get('max_rgb_inventory', 1200) == max(1200, inventory)
        assert ('max_rgb_inventory' in declaration) is (inventory > 1200)


@pytest.mark.parametrize('inventory', [0, 3001, True, None, '3000', 3000.])
def test_worker_rejects_invalid_capacity_before_output_or_model(tmp_path, monkeypatch, inventory):
    module = export_fixture.worker
    owner = module.NativeWorker()
    monkeypatch.setattr(module, 'validate_calibration', lambda *args: {})
    with pytest.raises(ValueError, match='max_rgb_inventory'):
        owner.init(dict(calibration={}, output_dir=str(tmp_path/'native'), max_rgb_inventory=inventory))
    assert not (tmp_path/'native').exists() and owner.history is None and owner.slam is None


@pytest.mark.parametrize('mode', ['legacy', 'joint_fifo'])
def test_expansion_cannot_change_legacy_or_fifo_native_mode(tmp_path, monkeypatch, mode):
    module = export_fixture.worker
    owner = module.NativeWorker()
    monkeypatch.setattr(module, 'validate_calibration', lambda *args: {})
    request = dict(calibration={}, output_dir=str(tmp_path/'native'), max_rgb_inventory=3000)
    if mode == 'joint_fifo':
        request['publication_mode'] = 'joint_components_v1'
    with pytest.raises(ValueError, match='expanded RGB inventory'):
        owner.init(request)
    assert not (tmp_path/'native').exists() and owner.history is None and owner.slam is None
