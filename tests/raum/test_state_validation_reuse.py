"""Real CPU publisher/store contracts for resident numeric-validation reuse."""
from collections import UserDict
from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from raum.perception import joint_state as state
from test_gaussian_publication import PublicationFixture, PUBLISHER


def fixture(root, policy=state.STRICT_POLICY, audit='content_once', **limits):
    value = PublicationFixture(root, enabled=False)
    value.publisher = PUBLISHER.ComponentPublisher(root, 'episode',
        depth_validity_policy=policy, content_audit_policy='content_once')
    store = state.JointStateStore(root, 'episode', depth_validity_policy=policy,
        content_audit_policy=audit, **limits)
    def emit(**options):
        if policy in state.UNKNOWN_POLICIES:
            options['frames_mutate'] = lambda frames: [
                frame['arrays'].update(depth_valid=np.ones((2, 2), dtype=bool)) for frame in frames]
        receipt, _, _ = value.emit(empty=True, **options)
        return receipt
    return value, store, emit


def load(store, receipt):
    return store.load(receipt['manifest_path'], receipt['manifest_sha256'])


def rewrite(receipt, change):
    path = Path(receipt['manifest_path'])
    metadata = json.loads(path.read_bytes())
    change(metadata)
    payload = json.dumps(metadata, sort_keys=True, allow_nan=False).encode()
    path.write_bytes(payload)
    return dict(receipt, manifest_sha256=hashlib.sha256(payload).hexdigest())


def count_validation(monkeypatch):
    calls = dict(se3=0, intrinsics=0, mask=0, array=0)
    for attribute, label in [('validate_se3', 'se3'), ('_k_matrix', 'intrinsics'),
                             ('validate_depth_mask', 'mask')]:
        original = getattr(state, attribute)
        def wrapped(*args, _original=original, _label=label, **kwargs):
            calls[_label] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(state, attribute, wrapped)
    original_array = state.JointStateStore._array
    def array(*args, **kwargs):
        calls['array'] += 1
        return original_array(*args, **kwargs)
    monkeypatch.setattr(state.JointStateStore, '_array', array)
    return calls


@pytest.mark.parametrize('policy', [state.STRICT_POLICY, *state.UNKNOWN_POLICIES])
def test_exact_prior_resident_operands_skip_only_completed_numeric_checks(tmp_path, monkeypatch, policy):
    _, store, emit = fixture(tmp_path, policy)
    first, second = emit(), emit()
    old = load(store, first)
    original_files = {Path(r['manifest_path']): Path(r['manifest_path']).read_bytes() for r in (first, second)}
    calls = count_validation(monkeypatch)
    current = load(store, second)
    assert calls == dict(se3=1, intrinsics=0, mask=0, array=len(store.components)*2)
    assert current.diagnostics['reused_frame_validations'] == 2
    assert current.diagnostics['hashed_component_bytes'] == 0
    assert current.diagnostics['cached_bytes'] == old.diagnostics['cached_bytes']
    for identity, operands in current.arrays.items():
        assert all(array is old.arrays[identity][name] for name, array in operands.items())
    assert {p: p.read_bytes() for p in original_files} == original_files
    # Independently authenticated full-audit output has the same metadata,
    # geometry signature, hashes and exact immutable array values.
    baseline = state.JointStateStore(tmp_path, 'episode', depth_validity_policy=policy)
    load(baseline, first)
    reference = load(baseline, second)
    assert state._canonical(current.metadata) == state._canonical(reference.metadata)
    assert current.geometry_signature == reference.geometry_signature
    assert current.manifest_sha256 == reference.manifest_sha256
    for identity, operands in current.arrays.items():
        for name, array in operands.items():
            assert array.dtype == reference.arrays[identity][name].dtype
            assert array.tobytes() == reference.arrays[identity][name].tobytes()


def test_full_audit_retains_all_numeric_checks_and_disk_hashes(tmp_path, monkeypatch):
    _, store, emit = fixture(tmp_path, audit='full')
    load(store, emit())
    calls = count_validation(monkeypatch)
    current = load(store, emit())
    assert calls == dict(se3=3, intrinsics=2, mask=0, array=10)
    assert current.diagnostics['reused_frame_validations'] == 0
    assert current.diagnostics['hashed_component_bytes'] > 0


@pytest.mark.parametrize('cause', ['evicted', 'over_budget', 'forged', 'foreign_store'])
def test_unknown_or_nonresident_previous_operands_take_full_numeric_path(tmp_path, monkeypatch, cause):
    _, store, emit = fixture(tmp_path, **({'max_cache_bytes': 1} if cause == 'over_budget' else {}))
    first, second = emit(), emit()
    old = load(store, first)
    if cause == 'evicted':
        store._cache.clear()
        store._cache_bytes = 0
    elif cause == 'forged':
        store.latest_snapshot = replace(old)
        assert not state.is_validated_snapshot(store.latest_snapshot)
    elif cause == 'foreign_store':
        store = state.JointStateStore(tmp_path, 'episode', content_audit_policy='content_once')
        store.latest_snapshot = old
    calls = count_validation(monkeypatch)
    current = load(store, second)
    assert calls == dict(se3=3, intrinsics=2, mask=0, array=10)
    assert current.diagnostics['reused_frame_validations'] == 0
    assert store._cache_bytes <= store.max_cache_bytes


def test_equal_python_numbers_with_different_canonical_types_do_not_reuse(tmp_path, monkeypatch):
    _, store, emit = fixture(tmp_path)
    load(store, emit())
    def cross_type(meta):
        assert meta['keyframes'][0]['time_s'] == 1.
        meta['keyframes'][0]['time_s'] = 1
        meta['changed_source_ids'] = ['a']
    second = rewrite(emit(), cross_type)
    calls = count_validation(monkeypatch)
    current = load(store, second)
    assert current.diagnostics['reused_frame_validations'] == 1
    assert calls == dict(se3=2, intrinsics=1, mask=0, array=10)


@pytest.mark.parametrize('replacement', ['writable_invalid', 'readonly_owning', 'new_bytes_backing'])
def test_array_identity_and_immutable_backing_are_required(tmp_path, monkeypatch, replacement):
    _, store, emit = fixture(tmp_path)
    old = load(store, emit())
    second = emit()
    descriptor = old.keyframes[0]['components']['pose_c2w_cv']
    key = (descriptor['path'], descriptor['revision'], descriptor['sha256'],
           descriptor['dtype'], tuple(descriptor['shape']))
    array = old.component('a', 'pose_c2w_cv').copy()
    if replacement == 'writable_invalid':
        array[0, 0] = 0
    elif replacement == 'readonly_owning':
        array.setflags(write=False)
    else:
        array = np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
    store._cache[key] = array
    calls = count_validation(monkeypatch)
    if replacement == 'writable_invalid':
        with pytest.raises(ValueError):
            load(store, second)
        assert calls['se3'] == 2
    else:
        current = load(store, second)
        assert current.diagnostics['reused_frame_validations'] == 1
        assert calls == dict(se3=2, intrinsics=1, mask=0, array=10)


@pytest.mark.parametrize('mutation, message', [
    ('manifest_hash', 'manifest SHA256'),
    ('descriptor_new_path', 'component SHA256'),
    ('descriptor_revision', 'unchanged component descriptor changed'),
    ('frame_shape', 'grid mismatch'),
    ('inline_pose', 'inline geometry'),
    ('current_pose', 'current retained pose'),
    ('pixel_count', 'depth validity count'),
    ('global_count', 'inventory depth validity count'),
    ('clock', 'keyframe is later'),
    ('delta', 'source deltas'),
    ('source_type', 'source index'),
])
def test_reuse_never_suppresses_original_authentication_or_manifest_guards(tmp_path, mutation, message):
    # Compare the actual original full-audit path with the optimized path.
    errors = []
    for audit in ('full', 'content_once'):
        _, store, emit = fixture(tmp_path/audit, state.UNKNOWN_POLICY, audit=audit)
        load(store, emit())
        second = emit()
        def change(meta):
            frame = meta['keyframes'][0]
            if mutation == 'descriptor_new_path':
                path = tmp_path/audit/'changed.npy'
                path.write_bytes(b'not the authenticated component bytes')
                frame['components']['depth']['path'] = str(path)
            elif mutation == 'descriptor_revision':
                frame['components']['depth']['revision'] = 2
                meta['changed_source_ids'] = ['a']
            elif mutation == 'frame_shape':
                frame['image_size'] = [3, 2]
                frame['prepared_image_size'] = [24, 16]
            elif mutation == 'inline_pose':
                pose = np.eye(4); pose[0, 3] = 99
                frame['pose_c2w_cv'] = pose.tolist()
            elif mutation == 'current_pose': meta['current_pose_c2w_cv'][0][3] = 99
            elif mutation == 'pixel_count': frame['valid_depth_pixel_count'] = 3
            elif mutation == 'global_count': meta['valid_depth_pixel_count'] = 7
            elif mutation == 'clock':
                meta.update(input_watermark_s=.5, tracking_watermark_s=.5,
                            current_pose_c2w_cv=None, current_pose_time_s=None,
                            current_pose_source_id=None, current_pose_kind='unavailable')
            elif mutation == 'delta': meta['changed_source_ids'] = ['a']
            elif mutation == 'source_type': frame['source_index'] = 4.
        if mutation == 'manifest_hash':
            second = dict(second, manifest_sha256='0'*64)
        else:
            second = rewrite(second, change)
        with pytest.raises(ValueError, match=message) as caught:
            load(store, second)
        errors.append(str(caught.value))
    assert errors[0] == errors[1]


def original_thaw(value):
    if isinstance(value, Mapping):
        return {key: original_thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [original_thaw(item) for item in value]
    return value


def original_canonical(value):
    return json.dumps(original_thaw(value), sort_keys=True, separators=(',', ':'), allow_nan=False)


@pytest.mark.parametrize('value', [
    {'value': float('nan')}, {'value': float('inf')}, {'bad': complex(1, 2)},
    {'bad': np.float32(1.)}, {'mixed_keys': {1: 2, 'a': 3}},
    {'unchanged_list_semantics': [MappingProxyType({'key': 1})]},
])
def test_invalid_canonical_values_keep_original_error_type_and_message(value):
    with pytest.raises(Exception) as before:
        original_canonical(value)
    with pytest.raises(type(before.value)) as after:
        state._canonical(value)
    assert str(after.value) == str(before.value)


def test_plain_json_dict_does_not_visit_recursive_converter(monkeypatch):
    monkeypatch.setattr(state, '_thaw', lambda value: pytest.fail('plain JSON took recursive conversion'))
    assert state._canonical({'b': [3, {'a': 1}], 'a': True}) == '{"a":true,"b":[3,{"a":1}]}'


def test_circular_dict_keeps_original_recursive_error():
    value = {}; value['self'] = value
    with pytest.raises(RecursionError):
        original_canonical(value)
    with pytest.raises(RecursionError):
        state._canonical(value)
