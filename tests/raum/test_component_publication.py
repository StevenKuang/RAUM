"""CPU publication contracts; no estimator, renderer or native GPU execution."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]/'native'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publisher = load('_component_publication_publisher', ROOT/'native_joint_state.py')
worker = load('_component_publication_worker', ROOT/'native_worker.py')
dynamics = load('_component_publication_dynamics', ROOT/'estimator/dynamics.py')


def frame(index=0):
    return dict(source_id=f'rgb-{index}', source_index=index, time_s=float(index+1),
        image_size=[2, 1], prepared_image_size=[16, 8], uncertainty_observed=True,
        depth_metric=True, depth_kind='native_video_inverse_disparity_camera_z',
        rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
        arrays=dict(pose_c2w_cv=np.eye(4, dtype=np.float32),
            prepared_rgb=np.full((1, 2, 3), 128, np.uint8), depth=np.ones((1, 2), np.float32),
            static_weight=np.ones((1, 2), np.float32), intrinsics_px=np.array([2., 2., 0., 0.], np.float32),
            depth_valid=np.ones((1, 2), bool)))


def metadata(frames):
    current = max(frames, key=lambda value: value['time_s']) if frames else None
    return dict(completed_monotonic_s=20., input_watermark_s=10., tracking_watermark_s=10.,
        imu_watermark_s=10., metric_initialized=True, inertial_ba_steps=2, finite_state_status=True,
        estimated_gravity_direction=[0., 1., 0.], worker_preset='activebench_frontend_only_v1',
        online_gaussian_mapping=False, publication_boundary=publisher.BOUNDARY,
        current_pose_c2w_cv=current['arrays']['pose_c2w_cv'].tolist() if current else None,
        current_pose_source_id=current['source_id'] if current else None,
        current_pose_time_s=current['time_s'] if current else None,
        current_pose_kind='retained_stale' if current else 'unavailable')


def writer(path, policy='content_once'):
    return publisher.ComponentPublisher(path, 'episode', content_audit_policy=policy,
        depth_validity_policy=publisher.SOLVER_BOUNDS_POLICY)


def publish(owner, frames):
    receipt = owner.publish(metadata(frames), frames)
    return json.loads(Path(receipt['manifest_path']).read_text())


def components(manifest, index=0):
    return manifest['keyframes'][index]['components']


@pytest.mark.parametrize('policy', ['full', 'content_once'])
def test_full_inventory_add_remove_reinsert_and_stable_identity(tmp_path, policy):
    owner = writer(tmp_path, policy)
    original, added = frame(), frame(1)
    first = publish(owner, [original]); second = publish(owner, [original, added])
    third = publish(owner, [added]); fourth = publish(owner, [original, added])
    assert [entry['source_id'] for entry in fourth['keyframes']] == ['rgb-0', 'rgb-1']
    assert second['added_source_ids'] == ['rgb-1'] and third['removed_source_ids'] == ['rgb-0']
    assert fourth['added_source_ids'] == ['rgb-0'] and fourth['full_inventory']
    assert components(first)['depth']['sha256'] == components(fourth)['depth']['sha256']
    mutated = copy.deepcopy(original); mutated['source_index'] = 9
    with pytest.raises(ValueError, match='identity changed'):
        publish(owner, [mutated])
    assert owner.revision == 4


def test_unchanged_uses_owned_frozen_content_and_skips_copy_validation_hash_read(tmp_path, monkeypatch):
    owner = writer(tmp_path); original = frame(); first = publish(owner, [original])
    prior = dict(owner._cache)
    for array, descriptor in prior.values():
        assert not array.flags.writeable
        with pytest.raises(ValueError): array.flags.writeable = True
    # The caller never aliases the publisher's immutable backing.
    original['arrays']['prepared_rgb'][0, 0, 0] = 0
    assert prior[('rgb-0', 'prepared_rgb')][0][0, 0, 0] == 128
    original['arrays']['prepared_rgb'][0, 0, 0] = 128
    def forbidden(*args, **kwargs): pytest.fail('unchanged component was copied, checked, read or hashed again')
    monkeypatch.setattr(publisher, '_array_key', forbidden)
    monkeypatch.setattr(publisher.np, 'frombuffer', forbidden)
    monkeypatch.setattr(publisher, 'validate_depth_validity', forbidden)
    original_read = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: forbidden() if path.suffix == '.npy' else original_read(path))
    second = publish(owner, [original])
    assert components(second) == components(first) and second['changed_source_ids'] == []
    assert all(owner._cache[key][0] is value[0] for key, value in prior.items())
    # Current timestamp / pose claims still undergo validation on a full hit.
    bad = metadata([original]); bad['current_pose_time_s'] = 0.
    with pytest.raises(ValueError, match='current pose disagrees'):
        owner.publish(bad, [original])


@pytest.mark.parametrize('policy', ['full', 'content_once'])
def test_changed_components_exact_bytes_and_failure_atomicity(tmp_path, policy):
    owner = writer(tmp_path, policy); original = frame(); first = publish(owner, [original])
    original['arrays']['pose_c2w_cv'][0, 3] = .25
    original['arrays']['static_weight'][0, 0] = .2
    original['arrays']['depth'][0, 1] = 0.
    original['arrays']['depth_valid'][0, 1] = False
    second = publish(owner, [original])
    for name in ('pose_c2w_cv', 'static_weight', 'depth', 'depth_valid'):
        assert components(first)[name]['sha256'] != components(second)[name]['sha256']
    for name in ('prepared_rgb', 'intrinsics_px'):
        assert components(first)[name] == components(second)[name]
    assert second['unknown_depth_pixel_count'] == 1
    assert second['changed_source_ids'] == ['rgb-0']
    before = owner.previous
    original['arrays']['static_weight'][0, 0] = 1.1
    with pytest.raises(ValueError, match='grid'): publish(owner, [original])
    assert owner.revision == 2 and owner.previous is before
    original['arrays']['static_weight'][0, 0] = .2
    third = publish(owner, [original])
    assert components(third) == components(second)


@pytest.mark.parametrize('target, value', [('pose_c2w_cv', np.nan), ('depth', -1.), ('static_weight', -.1), ('intrinsics_px', 0.)])
def test_current_arrays_not_caller_dirty_claim_control_validation(tmp_path, target, value):
    owner = writer(tmp_path); original = frame(); publish(owner, [original])
    bad = copy.deepcopy(original); bad['unchanged'] = True
    bad['arrays'][target].flat[0] = value
    with pytest.raises(ValueError): publish(owner, [bad])
    assert owner.revision == 1


def test_exact_signed_zero_change_and_unknown_mask_are_not_hidden(tmp_path):
    owner = writer(tmp_path); original = frame(); first = publish(owner, [original])
    original['arrays']['intrinsics_px'][2] = -0.
    second = publish(owner, [original])
    assert components(first)['intrinsics_px']['sha256'] != components(second)['intrinsics_px']['sha256']
    original['arrays']['depth_valid'][0, 0] = False
    with pytest.raises(ValueError, match='validity mask'): publish(owner, [original])


def test_failure_does_not_authorize_new_components(tmp_path, monkeypatch):
    owner = writer(tmp_path); original = frame(); publish(owner, [original]); prior_cache = owner._cache
    original['arrays']['static_weight'][0, 0] = .25
    link = publisher.os.link
    def fail_manifest(source, target):
        if target.parent.name == 'manifests': raise OSError('manifest failure')
        return link(source, target)
    monkeypatch.setattr(publisher.os, 'link', fail_manifest)
    with pytest.raises(OSError, match='manifest failure'): publish(owner, [original])
    assert owner._cache is prior_cache and owner.revision == 1
    # The failed transaction's CAS file is unknown until checked in a later success.
    failed = next(path for path in tmp_path.glob('components/*/static_weight/*.npy')
                  if str(path) != owner.previous['rgb-0']['components']['static_weight']['path'])
    failed.write_bytes(b'corrupt')
    monkeypatch.setattr(publisher.os, 'link', link)
    with pytest.raises(ValueError, match='existing content-addressed'): publish(owner, [original])
    assert owner._cache is prior_cache and owner.revision == 1


@pytest.mark.parametrize('policy', ['full', 'content_once'])
def test_repeated_disk_audit_is_explicit_and_eviction_reauthenticates(tmp_path, policy, monkeypatch):
    owner = writer(tmp_path, policy); original = frame(); first = publish(owner, [original])
    path = Path(components(first)['depth']['path']); path.write_bytes(b'corrupt')
    if policy == 'full':
        with pytest.raises(ValueError, match='bytes changed'): publish(owner, [original])
    else:
        assert publish(owner, [original])['revision'] == 2
        publish(owner, [])
        assert owner._cache == {}
        with pytest.raises(ValueError, match='bytes changed'): publish(owner, [original])


def test_over_budget_falls_back_to_complete_audited_path_and_clears_resident_cache(tmp_path, monkeypatch):
    owner = writer(tmp_path); original = frame(); first = publish(owner, [original])
    monkeypatch.setattr(publisher, 'COMPONENT_CACHE_BYTES', 1)
    second = publish(owner, [original])
    assert owner._cache == {}
    assert components(first) == components(second)
    path = Path(components(first)['depth']['path']); path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='bytes changed'): publish(owner, [original])


def test_raw_tensor_write_without_version_increment_is_observed(tmp_path):
    owner = writer(tmp_path); original = frame()
    tensor = torch.ones(1, 2)
    original['arrays']['static_weight'] = tensor.numpy()
    first = publish(owner, [original]); version = tensor._version
    tensor.numpy()[0, 0] = .4  # Models an external native writer bypassing PyTorch bookkeeping.
    assert tensor._version == version
    second = publish(owner, [original])
    assert components(first)['static_weight']['sha256'] != components(second)['static_weight']['sha256']


class CpuSE3:
    """Synthetic translated poses, preserving batch and scalar input dimensions."""
    def __init__(self, value): self.value = value
    def inv(self): return CpuSE3(-self.value)
    def matrix(self):
        result = torch.eye(4).expand(*self.value.shape[:-1], 4, 4).clone()
        result[..., :3, 3] = self.value[..., :3]
        return result


def test_batch_materialization_matches_individual_current_arrays_and_real_weights():
    count, height, width = 3, 2, 4
    dynamic = dynamics.DynamicUncertainty({}, count, (height*8, width*8), device='cpu')
    dynamic.observed[:] = torch.tensor([True, False, True])
    dynamic.uncertainties[:] = torch.linspace(.5, 2., count*height*width).reshape(count, height, width)
    calls = []
    weights = dynamic.weights
    def measured(indices, **kwargs):
        calls.append(indices.clone()); return weights(indices, **kwargs)
    dynamic.weights = measured
    video = SimpleNamespace(poses=torch.arange(count*7, dtype=torch.float32).reshape(count, 7),
        disps=torch.linspace(.01, 2., count*height*width).reshape(count, height, width),
        images=torch.arange(count*3*height*8*width*8).reshape(count, 3, height*8, width*8).to(torch.uint8),
        intrinsics=torch.arange(count*4).reshape(count, 4).float(),
        dynamics=dynamic, tstamp=torch.tensor([1., 4., 7.]))
    batch = worker._batched_joint_arrays(video, count, CpuSE3)
    assert len(calls) == 1 and torch.equal(calls[0], torch.arange(count))
    for index in range(count):
        expected = dict(poses=CpuSE3(video.poses[index]).inv().matrix(), disparities=video.disps[index],
            rgb=video.images[index, :, ::8, ::8].permute(1, 2, 0), intrinsics=video.intrinsics[index],
            weights=weights(torch.tensor([index]), mapping=True)[0],
            observed=dynamic.observed[index], timestamps=video.tstamp[index])
        for name, value in expected.items(): assert np.array_equal(batch[name][index], value.numpy())
    assert np.array_equal(batch['weights'][1], np.ones((height, width)))


def test_complete_and_optimized_emit_equal_components_for_strided_and_fortran_arrays(tmp_path):
    rows = [frame()]
    rows[0]['arrays']['prepared_rgb'] = np.arange(6, dtype=np.uint8).reshape(3, 1, 2).transpose(1, 2, 0)
    rows[0]['arrays']['pose_c2w_cv'] = np.asfortranarray(rows[0]['arrays']['pose_c2w_cv'])
    rows[0]['arrays']['intrinsics_px'] = np.array([2., 0., 2., 0., 0., 0., 0., 0.], np.float32)[::2]
    owners = [writer(tmp_path/name, policy) for name, policy in [('full', 'full'), ('once', 'content_once')]]
    for revision in range(3):
        manifests = [publish(owner, rows) for owner in owners]
        for name in rows[0]['arrays']:
            full, once = (components(manifest)[name] for manifest in manifests)
            assert {key: value for key, value in full.items() if key != 'path'} == {key: value for key, value in once.items() if key != 'path'}
        rows[0]['arrays']['static_weight'][0, 0] = .25 + revision*.1
