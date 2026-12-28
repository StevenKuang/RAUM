"""Real CPU publisher/store/operand-handoff contracts for shared GS snapshots."""
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from activebench.realtime_protocol import PlanningAnchor, StatePublication, StateRef
from raum.perception.handoff import SnapshotHandoff, _bytes, _frozen
from raum.perception.joint_state import JointStateStore


SPEC = importlib.util.spec_from_file_location('gaussian_cpu_component_publisher',
    Path(__file__).resolve().parents[2] / 'native/native_joint_state.py')
PUBLISHER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PUBLISHER)


def activated_arrays():
    return dict(centers=np.array([[0., 0., 2.], [1., 0., 2.]], np.float32),
        scales=np.array([[.1, .2, .3], [.2, .1, .3]], np.float32),
        rotations=np.array([[1., 0., 0., 0.]]*2, np.float32),
        opacities=np.full((2, 1), .8, np.float32), colors=np.full((2, 3), .5, np.float32),
        birth_source_indices=np.array([4, 8], np.int64),
        source_poses_w2c=np.array([[0., 0., 0., 0., 0., 0., 1.],
                                  [-1., 0., 0., 0., 0., 0., 1.]], np.float32))


class PublicationFixture:
    def __init__(self, root, *, enabled=True):
        self.publisher = PUBLISHER.ComponentPublisher(root, 'episode', gaussian_surface=enabled)
        self.enabled = enabled

    def emit(self, *, arrays_mutate=None, refs_mutate=None, metadata_mutate=None, frames_mutate=None, empty=False, compressed=False):
        revision = self.publisher.revision + 1
        arrays = activated_arrays()
        if arrays_mutate: arrays_mutate(arrays)
        path = self.publisher.root / ('surface-%d.npz' % revision)
        (np.savez_compressed if compressed else np.savez)(path, **arrays)
        refs = dict(source_indices=[4, 8], source_ids=['a', 'b'], source_times_s=[1., 2.],
            native_context=dict(native_revision=revision), map_generation=0, surface_revision=revision,
            gaussian_count=2, source_mapping_complete=True, snapshot_completed_monotonic_s=10.+revision)
        if refs_mutate: refs_mutate(refs)
        meta = dict(completed_monotonic_s=11.+revision, input_watermark_s=2.,
            tracking_watermark_s=2., imu_watermark_s=2.01, snapshot_time_s=2.01,
            metric_initialized=True, inertial_ba_steps=3, finite_state_status=True,
            estimated_gravity_direction=[0., 0., -9.81],
            estimator_world_gauge='native_estimated_world_no_GT_orientation',
            estimator_instance_id='episode:native:123', estimator_gauge_generation=0,
            current_pose_c2w_cv=np.eye(4).tolist(), current_pose_time_s=2.,
            current_pose_source_id='b', current_pose_kind='retained_current',
            worker_preset='activebench_sync_v1' if self.enabled else 'activebench_frontend_only_v1',
            online_gaussian_mapping=self.enabled,
            publication_boundary=PUBLISHER.GAUSSIAN_BOUNDARY if self.enabled else PUBLISHER.BOUNDARY,
            gaussian_surface=None if empty else dict(path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), metadata=refs))
        frames = []
        for index, sid, stamp, translation in [(4, 'a', 1., 0.), (8, 'b', 2., 1.)]:
            pose = np.eye(4, dtype=np.float32); pose[0, 3] = translation
            frames.append(dict(source_id=sid, source_index=index, time_s=stamp,
                image_size=[2, 2], prepared_image_size=[16, 16],
                depth_kind='native_video_inverse_disparity_camera_z', depth_metric=True,
                rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8', uncertainty_observed=True,
                arrays=dict(pose_c2w_cv=pose, intrinsics_px=np.array([2., 2., .5, .5], np.float32),
                    prepared_rgb=np.full((2, 2, 3), 128, np.uint8), depth=np.full((2, 2), 2., np.float32),
                    static_weight=np.full((2, 2), .8, np.float32))))
        if frames_mutate: frames_mutate(frames)
        meta['current_pose_c2w_cv'] = frames[-1]['arrays']['pose_c2w_cv'].tolist()
        if metadata_mutate: metadata_mutate(meta)
        receipt = self.publisher.publish(meta, frames)
        return receipt, arrays, meta

    def store(self, **kwargs):
        return JointStateStore(self.publisher.root, 'episode', gaussian_surface=self.enabled, **kwargs)


def load(fixture, **kwargs):
    receipt, arrays, metadata = fixture.emit(**kwargs)
    return fixture.store().load(receipt['manifest_path'], receipt['manifest_sha256']), receipt, arrays, metadata


def publication(pin):
    meta = pin.metadata
    return StatePublication(StateRef(pin.revision, meta['input_watermark_s'],
        meta['completed_monotonic_s'], meta['completed_monotonic_s']+.01, pin.manifest_path),
        PlanningAnchor('depth-source', meta['current_pose_time_s'], 0), 9,
        meta['schema'], pin.manifest_sha256, True).to_dict()


def test_actual_publisher_to_store_surface_roundtrip_and_legacy_bridge(tmp_path):
    pin, receipt, arrays, _ = load(PublicationFixture(tmp_path))
    assert pin.gaussian_surface is not None
    assert pin.metadata['online_gaussian_mapping'] is True
    assert pin.metadata['gaussian_surface']['metadata']['native_context']['native_revision'] == pin.revision
    for name, expected in arrays.items():
        assert np.array_equal(pin.gaussian_surface[name], expected)
        assert not pin.gaussian_surface[name].flags.writeable
        with pytest.raises(ValueError): pin.gaussian_surface[name].setflags(write=True)
    with pytest.raises(TypeError): pin.gaussian_surface['centers'] = arrays['centers']
    arrays['centers'][0, 0] = 99
    assert pin.gaussian_surface['centers'][0, 0] == 0
    view = pin.to_legacy_snapshot()
    assert view['gaussian_surface']['opacities'].shape == (2, 1)
    assert view['gaussian_surface_ref']['sha256'] == pin.metadata['gaussian_surface']['sha256']
    assert receipt['revision'] == pin.revision


def test_artifact_digest_tamper_rejected_even_when_manifest_is_unchanged(tmp_path):
    fixture = PublicationFixture(tmp_path)
    receipt, arrays, meta = fixture.emit()
    arrays['centers'][0, 0] = .1
    np.savez(meta['gaussian_surface']['path'], **arrays)
    with pytest.raises(ValueError, match='SHA256'):
        fixture.store().load(receipt['manifest_path'], receipt['manifest_sha256'])


@pytest.mark.parametrize('mutation', ['source_pose', 'birth_ref', 'source_id', 'source_time',
    'native_revision', 'source_inventory', 'map_generation', 'surface_revision', 'count',
    'incomplete_source_mapping', 'unknown_array', 'instance', 'gauge', 'gt_gauge'])
def test_surface_publication_rejects_false_geometry_and_references(tmp_path, mutation):
    fixture = PublicationFixture(tmp_path)
    def arrays_mutate(arrays):
        if mutation == 'source_pose': arrays['source_poses_w2c'][1, 0] += .25
        if mutation == 'birth_ref': arrays['birth_source_indices'][0] = 99
        if mutation == 'unknown_array': arrays['gt_depth'] = np.ones((2, 2), np.float32)
    def refs_mutate(refs):
        if mutation == 'source_id': refs['source_ids'][0] = 'foreign'
        if mutation == 'source_time': refs['source_times_s'][0] = .5
        if mutation == 'native_revision': refs['native_context']['native_revision'] += 1
        if mutation == 'source_inventory': refs['source_indices'][0] = 99
        if mutation == 'map_generation': refs['map_generation'] = -1
        if mutation == 'surface_revision': refs['surface_revision'] = -1
        if mutation == 'count': refs['gaussian_count'] = 3
        if mutation == 'incomplete_source_mapping': refs['source_mapping_complete'] = False
    def metadata_mutate(meta):
        if mutation == 'instance': meta['estimator_instance_id'] = 'other:native:123'
        if mutation == 'gauge': meta['estimator_gauge_generation'] = -1
        if mutation == 'gt_gauge': meta['estimator_world_gauge'] = 'scene_gt_zup'
    receipt, _, _ = fixture.emit(arrays_mutate=arrays_mutate, refs_mutate=refs_mutate, metadata_mutate=metadata_mutate)
    with pytest.raises(ValueError):
        fixture.store().load(receipt['manifest_path'], receipt['manifest_sha256'])


def test_previous_surface_pin_remains_immutable_after_new_native_revision(tmp_path):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store()
    first, _, _ = fixture.emit()
    old = store.load(first['manifest_path'], first['manifest_sha256'])
    before = old.gaussian_surface['centers'].copy()
    second, _, _ = fixture.emit(arrays_mutate=lambda arrays: arrays['centers'].__setitem__((0, 0), .2))
    new = store.load(second['manifest_path'], second['manifest_sha256'])
    assert new.geometry_signature != old.geometry_signature and new.revision == old.revision+1
    assert np.array_equal(old.gaussian_surface['centers'], before)


@pytest.mark.parametrize('field', ['map_generation', 'surface_revision'])
def test_surface_generation_does_not_regress_across_same_estimator_instance(tmp_path, field):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store()
    first, _, _ = fixture.emit(refs_mutate=lambda refs: refs.update({field: 3}))
    store.load(first['manifest_path'], first['manifest_sha256'])
    second, _, _ = fixture.emit(refs_mutate=lambda refs: refs.update({field: 2}))
    with pytest.raises(ValueError):
        store.load(second['manifest_path'], second['manifest_sha256'])


def test_old_known_surface_revision_can_be_reloaded_without_regressing_latest_pin(tmp_path):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store()
    first, _, _ = fixture.emit(refs_mutate=lambda refs: refs.update(map_generation=1))
    old = store.load(first['manifest_path'], first['manifest_sha256'])
    second, _, _ = fixture.emit(refs_mutate=lambda refs: refs.update(map_generation=2))
    latest = store.load(second['manifest_path'], second['manifest_sha256'])
    again = store.load(first['manifest_path'], first['manifest_sha256'])
    assert again.geometry_signature == old.geometry_signature
    assert store.latest_snapshot is latest and again.revision < latest.revision


def test_compressed_surface_decoded_size_bound_is_checked_before_array_load(tmp_path):
    fixture = PublicationFixture(tmp_path)
    def grow(arrays):
        for name in set(arrays)-{'source_poses_w2c'}:
            arrays[name] = np.concatenate([arrays[name]]*256, axis=0)
    receipt, _, meta = fixture.emit(arrays_mutate=grow,
        refs_mutate=lambda refs: refs.update(gaussian_count=512), compressed=True)
    assert Path(meta['gaussian_surface']['path']).stat().st_size < 8192
    with pytest.raises(ValueError, match='decoded bound'):
        fixture.store(max_snapshot_bytes=8192).load(receipt['manifest_path'], receipt['manifest_sha256'])


def test_handoff_charges_surface_backings_and_enforces_byte_budget(tmp_path):
    pin, _, _, _ = load(PublicationFixture(tmp_path))
    metadata_bytes = len(json.dumps(_frozen(pin.metadata), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode())
    backing = {}
    for arrays in pin.arrays.values():
        for array in arrays.values():
            base = array
            while isinstance(base, np.ndarray): base = base.base
            backing[id(base)] = len(base)
    component_bytes = sum(backing.values())
    surface_bytes = sum(array.nbytes for array in pin.gaussian_surface.values())
    assert surface_bytes > 0 and _bytes(pin) == metadata_bytes+component_bytes+surface_bytes
    pub = publication(pin)
    rejected = SnapshotHandoff('episode', max_bytes=_bytes(pin)-1)
    assert rejected.bind(pub, pin) is False
    accepted = SnapshotHandoff('episode', max_bytes=_bytes(pin))
    assert accepted.bind(pub, pin) is True and accepted.lookup(pub) is pin
    assert accepted.stats()['retained_bytes'] == _bytes(pin)


def test_handoff_rejects_mutable_surface_mapping_or_numpy_backing(tmp_path):
    pin, _, _, _ = load(PublicationFixture(tmp_path))
    with pytest.raises(ValueError, match='mutable alias'):
        _bytes(replace(pin, gaussian_surface=dict(pin.gaussian_surface)))
    copied = {name: array.copy() for name, array in pin.gaussian_surface.items()}
    for array in copied.values(): array.setflags(write=False)
    with pytest.raises(ValueError, match='immutable bytes backing'):
        _bytes(replace(pin, gaussian_surface=MappingProxyType(copied)))


def test_old_default_store_rejects_online_gs_boundary(tmp_path):
    fixture = PublicationFixture(tmp_path)
    receipt, _, _ = fixture.emit()
    with pytest.raises(ValueError, match='completed joint estimator boundary'):
        JointStateStore(tmp_path, 'episode').load(receipt['manifest_path'], receipt['manifest_sha256'])


def test_old_default_publisher_does_not_accept_online_gs_preset(tmp_path):
    fixture = PublicationFixture(tmp_path, enabled=False)
    with pytest.raises(ValueError, match='publication requires'):
        fixture.emit(metadata_mutate=lambda meta: meta.update(worker_preset='activebench_sync_v1',
            online_gaussian_mapping=True, publication_boundary=PUBLISHER.GAUSSIAN_BOUNDARY))


def test_original_frontend_only_default_keeps_no_gaussian_surface(tmp_path):
    fixture = PublicationFixture(tmp_path, enabled=False)
    pin, _, _, _ = load(fixture, empty=True)
    assert pin.gaussian_surface is None and pin.metadata['online_gaussian_mapping'] is False
    assert 'gaussian_surface_ref' not in pin.to_legacy_snapshot()


def test_causal_estimator_component_inventory_has_no_evaluator_inputs(tmp_path):
    pin, _, _, _ = load(PublicationFixture(tmp_path))
    assert all(set(row['components']) == set(PUBLISHER.COMPONENTS) for row in pin.keyframes)
    assert not any('gt' in key.lower() or 'mask' in key.lower() for key in pin.gaussian_surface)
    assert pin.metadata['estimator_world_gauge'] == 'native_estimated_world_no_GT_orientation'


def repeated_surface(fixture, first_meta, *, refs_mutate=None, metadata_mutate=None):
    """Republish authenticated content with fresh context and unchanged geometry."""
    def mutate(meta):
        descriptor = meta['gaussian_surface']
        descriptor['path'] = first_meta['gaussian_surface']['path']
        descriptor['sha256'] = first_meta['gaussian_surface']['sha256']
        descriptor['metadata']['surface_revision'] = 1
        if refs_mutate:
            refs_mutate(descriptor['metadata'])
        if metadata_mutate:
            metadata_mutate(meta)
    return fixture.emit(metadata_mutate=mutate)


def test_surface_decode_reuse_is_immutable_and_geometry_ignores_publication_metadata(tmp_path):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store()
    first, _, meta = fixture.emit()
    old = store.load(first['manifest_path'], first['manifest_sha256'])
    second, _, _ = repeated_surface(fixture, meta)
    new = store.load(second['manifest_path'], second['manifest_sha256'])
    assert new.diagnostics['surface_decode_hit'] is True
    assert new.gaussian_surface is old.gaussian_surface
    assert new.geometry_signature == old.geometry_signature
    assert new.metadata['gaussian_surface']['metadata']['native_context']['native_revision'] == 2
    for name in old.gaussian_surface:
        assert new.gaussian_surface[name] is old.gaussian_surface[name]
        with pytest.raises(ValueError):
            old.gaussian_surface[name].setflags(write=True)
    Path(meta['gaussian_surface']['path']).write_bytes(b'corrupt after decode hit')
    with pytest.raises(ValueError, match='SHA256'):
        store.load(second['manifest_path'], second['manifest_sha256'])


@pytest.mark.parametrize('audit_policy', ['full', 'content_once'])
@pytest.mark.parametrize('mutation', ['native_revision', 'source_id', 'source_time',
    'source_inventory', 'count', 'instance', 'gauge', 'pose', 'path', 'digest'])
def test_surface_decode_hit_still_authenticates_each_manifest(tmp_path, mutation, audit_policy):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store(content_audit_policy=audit_policy)
    first, _, meta = fixture.emit()
    store.load(first['manifest_path'], first['manifest_sha256'])
    def refs_mutate(refs):
        if mutation == 'native_revision': refs['native_context']['native_revision'] = 1
        if mutation == 'source_id': refs['source_ids'][0] = 'foreign'
        if mutation == 'source_time': refs['source_times_s'][0] = .5
        if mutation == 'source_inventory': refs['source_indices'][0] = 99
        if mutation == 'count': refs['gaussian_count'] = 3
    def metadata_mutate(value):
        if mutation == 'instance': value['estimator_instance_id'] = 'episode:native:other'
        if mutation == 'gauge': value['estimator_gauge_generation'] = -1
        if mutation == 'path': value['gaussian_surface']['path'] = str(tmp_path.parent / 'outside.npz')
        if mutation == 'digest': value['gaussian_surface']['sha256'] = '0'*64
    if mutation == 'path':
        (tmp_path.parent / 'outside.npz').write_bytes(Path(meta['gaussian_surface']['path']).read_bytes())
    if mutation == 'pose':
        # A changed source table is checked against the current component poses.
        def refs_mutate(refs):
            refs['source_indices'] = [8, 4]
            refs['source_ids'] = ['b', 'a']
            refs['source_times_s'] = [2., 1.]
    second, _, _ = repeated_surface(fixture, meta, refs_mutate=refs_mutate,
        metadata_mutate=None if mutation == 'pose' else metadata_mutate)
    committed=store.latest_snapshot
    with pytest.raises(ValueError):
        store.load(second['manifest_path'], second['manifest_sha256'])
    assert store.latest_snapshot is committed
    assert store._revision_hashes=={1:first['manifest_sha256']}


def test_surface_decode_reuse_respects_shared_cache_budget(tmp_path):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store(max_cache_bytes=1)
    first, _, meta = fixture.emit()
    old = store.load(first['manifest_path'], first['manifest_sha256'])
    second, _, _ = repeated_surface(fixture, meta)
    new = store.load(second['manifest_path'], second['manifest_sha256'])
    assert new.diagnostics['surface_decode_hit'] is False
    assert new.gaussian_surface['centers'] is not old.gaussian_surface['centers']
    assert np.array_equal(new.gaussian_surface['centers'], old.gaussian_surface['centers'])
    assert new.geometry_signature == old.geometry_signature


@pytest.mark.parametrize('field', ['map_generation', 'surface_revision', 'gauge'])
def test_surface_real_generation_changes_geometry_signature_on_decode_hit(tmp_path, field):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store()
    first, _, meta = fixture.emit()
    old = store.load(first['manifest_path'], first['manifest_sha256'])
    second, _, _ = repeated_surface(fixture, meta,
        refs_mutate=(lambda refs: refs.update({field: 2})) if field != 'gauge' else None,
        metadata_mutate=(lambda value: value.update(estimator_gauge_generation=1)) if field == 'gauge' else None)
    new = store.load(second['manifest_path'], second['manifest_sha256'])
    assert new.diagnostics['surface_decode_hit'] is True
    assert new.geometry_signature != old.geometry_signature


@pytest.mark.parametrize('component', ['depth', 'pose_c2w_cv', 'intrinsics_px', 'static_weight'])
def test_current_component_geometry_still_binds_reused_surface(tmp_path, component):
    fixture = PublicationFixture(tmp_path)
    store = fixture.store()
    first, _, meta = fixture.emit()
    old = store.load(first['manifest_path'], first['manifest_sha256'])
    def metadata_mutate(value):
        value['gaussian_surface']['path'] = meta['gaussian_surface']['path']
        value['gaussian_surface']['sha256'] = meta['gaussian_surface']['sha256']
        value['gaussian_surface']['metadata']['surface_revision'] = 1
    def frames_mutate(frames):
        array = frames[0]['arrays'][component]
        if component == 'pose_c2w_cv':
            array[0, 3] += .1
        else:
            array.flat[0] += .1
    second, _, _ = fixture.emit(metadata_mutate=metadata_mutate, frames_mutate=frames_mutate)
    if component == 'pose_c2w_cv':
        with pytest.raises(ValueError, match='source pose differs'):
            store.load(second['manifest_path'], second['manifest_sha256'])
    else:
        new = store.load(second['manifest_path'], second['manifest_sha256'])
        assert new.diagnostics['surface_decode_hit'] is True
        assert new.geometry_signature != old.geometry_signature


@pytest.mark.parametrize('policy',[None,False,'unknown',[]])
def test_content_audit_policy_is_explicit_enum(tmp_path,policy):
    with pytest.raises(ValueError,match='content audit policy'):
        JointStateStore(tmp_path,'episode',content_audit_policy=policy)


def test_content_once_skips_only_resident_component_and_surface_payloads(tmp_path,monkeypatch):
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit()
    second,_,_=repeated_surface(fixture,meta)
    full=fixture.store(); fast=fixture.store(content_audit_policy='content_once')
    old=fast.load(first['manifest_path'],first['manifest_sha256'])
    full.load(first['manifest_path'],first['manifest_sha256'])
    expected=full.load(second['manifest_path'],second['manifest_sha256'])
    calls=[]; original=fast._read
    def read(path,limit):
        calls.append((path,True))
        return original(path,limit)
    monkeypatch.setattr(fast,'_read',read)
    actual=fast.load(second['manifest_path'],second['manifest_sha256'])
    assert [path for path,payload in calls if payload]==[second['manifest_path']]
    assert actual.diagnostics['content_audit_policy']=='content_once'
    assert expected.diagnostics['content_audit_policy']=='full'
    assert actual.diagnostics['content_once_component_hits']==sum(len(row['components']) for row in actual.keyframes)
    assert actual.diagnostics['hashed_component_bytes']==0
    assert actual.diagnostics['surface_hashed_bytes']==0
    assert actual.diagnostics['surface_content_once_hit'] is True
    assert actual.diagnostics['payload_read_bytes']==Path(second['manifest_path']).stat().st_size
    assert expected.diagnostics['hashed_component_bytes']>0
    assert expected.diagnostics['surface_hashed_bytes']>0
    assert expected.geometry_signature==actual.geometry_signature==old.geometry_signature
    for sid in ('a','b'):
        for name in old.keyframes[0]['components']:
            assert np.array_equal(actual.component(sid,name),expected.component(sid,name))
            assert actual.component(sid,name) is old.component(sid,name)
            with pytest.raises(ValueError): old.component(sid,name).setflags(write=True)
    assert actual.gaussian_surface is old.gaussian_surface


@pytest.mark.parametrize('target',['component','surface'])
@pytest.mark.parametrize('policy',['full','content_once'])
def test_audit_policy_declares_warm_corruption_boundary(tmp_path,target,policy):
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit()
    second,_,_=repeated_surface(fixture,meta)
    store=fixture.store(content_audit_policy=policy)
    old=store.load(first['manifest_path'],first['manifest_sha256'])
    manifest=json.loads(Path(first['manifest_path']).read_bytes())
    path=Path(meta['gaussian_surface']['path'] if target=='surface' else manifest['keyframes'][0]['components']['depth']['path'])
    path.write_bytes(b'corrupt after authentication')
    if policy=='full':
        with pytest.raises(ValueError,match='SHA256'):
            store.load(second['manifest_path'],second['manifest_sha256'])
        assert store.latest_snapshot is old
    else:
        new=store.load(second['manifest_path'],second['manifest_sha256'])
        assert new.geometry_signature==old.geometry_signature
        assert new.gaussian_surface is old.gaussian_surface
        assert new.component('a','depth') is old.component('a','depth')


@pytest.mark.parametrize('target',['component','surface'])
def test_content_once_rejects_corruption_before_first_authentication(tmp_path,target):
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit()
    manifest=json.loads(Path(first['manifest_path']).read_bytes())
    path=Path(meta['gaussian_surface']['path'] if target=='surface' else manifest['keyframes'][0]['components']['depth']['path'])
    path.write_bytes(b'not authenticated')
    store=fixture.store(content_audit_policy='content_once')
    with pytest.raises(ValueError,match='SHA256'):
        store.load(first['manifest_path'],first['manifest_sha256'])
    assert store.latest_snapshot is None and not store._revision_hashes
    assert not store._source_identities


def array_counts():
    return dict(decoded_components=0,reused_components=0,hashed_component_bytes=0,content_once_component_hits=0)


def component_fixture(tmp_path,**options):
    fixture=PublicationFixture(tmp_path)
    first,_,_=fixture.emit()
    descriptor=json.loads(Path(first['manifest_path']).read_bytes())['keyframes'][0]['components']['depth']
    store=fixture.store(content_audit_policy='content_once',**options)
    return store,descriptor


def test_component_content_once_new_path_requires_authentication_and_is_bounded(tmp_path):
    store,descriptor=component_fixture(tmp_path)
    first=store._array(descriptor,1,array_counts())
    replacement=dict(descriptor,path=str(tmp_path/'new.npy'))
    Path(replacement['path']).write_bytes(b'corrupt new path with known SHA')
    with pytest.raises(ValueError,match='SHA256'):
        store._array(replacement,1,array_counts())
    Path(replacement['path']).write_bytes(Path(descriptor['path']).read_bytes())
    stats=array_counts(); second=store._array(replacement,1,stats)
    assert stats['hashed_component_bytes']>0 and stats['content_once_component_hits']==0
    assert np.array_equal(first,second) and first is not second
    assert store._cache_bytes==first.nbytes+second.nbytes
    stats=array_counts(); assert store._array(replacement,1,stats) is second
    assert stats['content_once_component_hits']==1 and stats['hashed_component_bytes']==0
    with pytest.raises(ValueError,match='exceeds manifest revision'):
        store._array(dict(descriptor,revision=2),1,array_counts())


def test_component_content_once_eviction_requires_disk_authentication(tmp_path):
    store,descriptor=component_fixture(tmp_path)
    old=store._array(descriptor,1,array_counts())
    store.max_cache_bytes=old.nbytes
    other=dict(descriptor,path=str(tmp_path/'other.npy'))
    Path(other['path']).write_bytes(Path(descriptor['path']).read_bytes())
    store._array(other,1,array_counts())
    assert len(store._cache)==1 and store._cache_bytes==old.nbytes
    Path(descriptor['path']).write_bytes(b'corrupt after eviction')
    with pytest.raises(ValueError,match='SHA256'):
        store._array(descriptor,1,array_counts())
    assert np.isfinite(old).all() and not old.flags.writeable


@pytest.mark.parametrize('replacement',['escape','fifo','directory','unlinked'])
def test_component_content_once_exact_hit_trusts_original_bytes_without_filesystem(tmp_path,replacement,monkeypatch):
    import os
    store,descriptor=component_fixture(tmp_path)
    old=store._array(descriptor,1,array_counts())
    path=Path(descriptor['path']); original=path.read_bytes(); path.unlink()
    if replacement=='escape':
        outside=tmp_path.parent/(tmp_path.name+'-outside.npy'); outside.write_bytes(original)
        path.symlink_to(outside)
    elif replacement=='fifo': os.mkfifo(path)
    elif replacement=='directory': path.mkdir()
    original_read=store._read
    def forbidden(*args,**kwargs):
        raise AssertionError('resident component hit accessed filesystem')
    monkeypatch.setattr(store,'_read',forbidden)
    assert store._array(descriptor,1,array_counts()) is old
    monkeypatch.setattr(store,'_read',original_read)
    store._cache.clear(); store._cache_bytes=0
    with pytest.raises((ValueError,OSError)):
        store._array(descriptor,1,array_counts())


@pytest.mark.parametrize('target',['component','surface'])
def test_content_once_no_reuse_when_content_exceeds_cache_budget(tmp_path,target):
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit(); second,_,_=repeated_surface(fixture,meta)
    store=fixture.store(content_audit_policy='content_once',max_cache_bytes=1)
    old=store.load(first['manifest_path'],first['manifest_sha256'])
    manifest=json.loads(Path(first['manifest_path']).read_bytes())
    path=Path(meta['gaussian_surface']['path'] if target=='surface' else manifest['keyframes'][0]['components']['depth']['path'])
    path.write_bytes(b'no resident authenticated content')
    with pytest.raises(ValueError,match='SHA256'):
        store.load(second['manifest_path'],second['manifest_sha256'])
    assert store.latest_snapshot is old


def test_content_once_skips_revisions_and_keeps_old_pins(tmp_path):
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit(); repeated_surface(fixture,meta)
    third,_,_=repeated_surface(fixture,meta)
    store=fixture.store(content_audit_policy='content_once')
    old=store.load(first['manifest_path'],first['manifest_sha256'])
    new=store.load(third['manifest_path'],third['manifest_sha256'])
    assert new.revision==3 and new.diagnostics['full_inventory_resync'] is True
    assert old.revision==1 and old.metadata['gaussian_surface']['metadata']['native_context']['native_revision']==1
    assert new.metadata['gaussian_surface']['metadata']['native_context']['native_revision']==3
    assert new.gaussian_surface is old.gaussian_surface
    assert store.load(first['manifest_path'],first['manifest_sha256']).revision==1
    assert store.latest_snapshot is new


def test_surface_content_once_new_path_is_not_trusted_by_digest_alone(tmp_path):
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit()
    store=fixture.store(content_audit_policy='content_once')
    old=store.load(first['manifest_path'],first['manifest_sha256'])
    replacement=tmp_path/'new-surface.npz'
    replacement.write_bytes(b'known digest claimed for unseen bad path')
    second,_,_=repeated_surface(fixture,meta,metadata_mutate=lambda value:
        value['gaussian_surface'].update(path=str(replacement)))
    with pytest.raises(ValueError,match='SHA256'):
        store.load(second['manifest_path'],second['manifest_sha256'])
    assert store.latest_snapshot is old and store._revision_hashes=={1:first['manifest_sha256']}
    replacement.write_bytes(Path(meta['gaussian_surface']['path']).read_bytes())
    new=store.load(second['manifest_path'],second['manifest_sha256'])
    assert new.diagnostics['surface_decode_hit'] is True
    assert new.diagnostics['surface_content_once_hit'] is False
    assert new.diagnostics['surface_hashed_bytes']==replacement.stat().st_size
    # The newly authenticated path becomes eligible only on a committed load.
    again=store.load(second['manifest_path'],second['manifest_sha256'])
    assert again.diagnostics['surface_content_once_hit'] is True


@pytest.mark.parametrize('replacement',['escape','fifo','directory','unlinked'])
def test_surface_content_once_resident_hit_trusts_original_bytes_without_filesystem(tmp_path,replacement,monkeypatch):
    import os
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit(); second,_,_=repeated_surface(fixture,meta)
    store=fixture.store(content_audit_policy='content_once')
    old=store.load(first['manifest_path'],first['manifest_sha256'])
    path=Path(meta['gaussian_surface']['path']); original=path.read_bytes(); path.unlink()
    if replacement=='escape':
        outside=tmp_path.parent/(tmp_path.name+'-outside.npz'); outside.write_bytes(original)
        path.symlink_to(outside)
    elif replacement=='fifo': os.mkfifo(path)
    elif replacement=='directory': path.mkdir()
    original_read=store._read
    def read(candidate,*args,**kwargs):
        assert candidate!=str(path),'resident surface hit accessed filesystem'
        return original_read(candidate,*args,**kwargs)
    monkeypatch.setattr(store,'_read',read)
    new=store.load(second['manifest_path'],second['manifest_sha256'])
    assert new.gaussian_surface is old.gaussian_surface
    monkeypatch.setattr(store,'_read',original_read)
    store.max_cache_bytes=1  # Surface no longer eligible within the shared bound.
    with pytest.raises((ValueError,OSError)):
        store.load(second['manifest_path'],second['manifest_sha256'])
    assert store.latest_snapshot is new


@pytest.mark.parametrize('change',[{'shape':[1,2]},{'dtype':'float64'},{'sha256':'0'*64}])
def test_component_content_once_descriptor_change_cannot_hit_resident_array(tmp_path,change):
    store,descriptor=component_fixture(tmp_path)
    first=store._array(descriptor,1,array_counts())
    with pytest.raises(ValueError,match='header|SHA256'):
        store._array(dict(descriptor,**change),1,array_counts())
    assert np.isfinite(first).all() and not first.flags.writeable


def test_component_content_once_new_authenticated_hash_still_checks_finite(tmp_path):
    store,descriptor=component_fixture(tmp_path)
    store._array(descriptor,1,array_counts())
    path=tmp_path/'nonfinite.npy'
    np.save(path,np.full(descriptor['shape'],np.nan,dtype=descriptor['dtype']))
    altered=dict(descriptor,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match='nonfinite'):
        store._array(altered,1,array_counts())


@pytest.mark.parametrize('field',['revision','raw_path','raw_dtype'])
def test_component_content_once_full_descriptor_change_reauthenticates_disk(tmp_path,field):
    store,descriptor=component_fixture(tmp_path)
    old=store._array(descriptor,1,array_counts())
    path=Path(descriptor['path'])
    path.write_bytes(b'changed after original descriptor authentication')
    replacement=dict(descriptor)
    if field=='revision': replacement['revision']=2
    elif field=='raw_path': replacement['path']=str(path.parent)+'/./'+path.name
    else: replacement['dtype']=np.dtype(descriptor['dtype']).str
    assert replacement!=descriptor
    with pytest.raises(ValueError,match='SHA256'):
        store._array(replacement,2,array_counts())
    assert store._array(descriptor,2,array_counts()) is old


def test_content_once_changed_descriptor_cannot_launder_known_base_revision(tmp_path):
    fixture=PublicationFixture(tmp_path)
    first,_,meta=fixture.emit(); second,_,_=repeated_surface(fixture,meta)
    store=fixture.store(content_audit_policy='content_once')
    old=store.load(first['manifest_path'],first['manifest_sha256'])
    path=Path(second['manifest_path']); manifest=json.loads(path.read_bytes())
    manifest['keyframes'][0]['components']['depth']['revision']=2
    manifest['changed_source_ids']=sorted(set(manifest['changed_source_ids'])|{manifest['keyframes'][0]['source_id']})
    raw=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode();path.write_bytes(raw)
    with pytest.raises(ValueError,match='unchanged component descriptor changed'):
        store.load(str(path),hashlib.sha256(raw).hexdigest())
    assert store.latest_snapshot is old and store._revision_hashes=={1:first['manifest_sha256']}


def test_deferred_surface_matches_eager_and_authenticates_on_first_access(tmp_path):
    from raum.perception.handoff import _bytes
    from raum.perception.joint_state import LazyGaussianSurface, surface_gaussian_count
    fixture=PublicationFixture(tmp_path)
    receipt,_,meta=fixture.emit()
    eager=fixture.store().load(receipt['manifest_path'],receipt['manifest_sha256'])
    deferred=fixture.store(defer_surface=True).load(receipt['manifest_path'],receipt['manifest_sha256'])
    surface=deferred.gaussian_surface
    assert isinstance(surface,LazyGaussianSurface) and surface.materialized() is None
    assert deferred.diagnostics['surface_deferred'] is True
    assert deferred.geometry_signature==eager.geometry_signature
    assert surface_gaussian_count(deferred)==surface_gaussian_count(eager)>0
    assert _bytes(deferred)>=_bytes(eager)  # undecoded surfaces are charged their file size
    assert set(surface)==set(eager.gaussian_surface)
    for name in eager.gaussian_surface:
        assert np.array_equal(surface[name],eager.gaussian_surface[name])
    assert surface.materialized() is not None and _bytes(deferred)==_bytes(eager)
    # Tampered payload: load still succeeds (manifest checks), every access fails.
    path=Path(meta['gaussian_surface']['path']); data=bytearray(path.read_bytes()); data[-1]^=1; path.write_bytes(bytes(data))
    tampered=fixture.store(defer_surface=True).load(receipt['manifest_path'],receipt['manifest_sha256'])
    for _ in range(2):
        with pytest.raises(ValueError,match='Gaussian surface authentication failed'):
            tampered.gaussian_surface['centers']


@pytest.mark.parametrize('defer', (False, True))
def test_asynchronous_surface_for_earlier_revision_is_accepted_only_when_declared(tmp_path, defer):
    fixture = PublicationFixture(tmp_path)
    first, _, _ = fixture.emit()
    def earlier(refs, asynchronous=True):
        refs['native_context'] = dict(native_revision=1)
        if asynchronous: refs['asynchronous'] = True
    second, _, _ = fixture.emit(refs_mutate=earlier)
    store = fixture.store(defer_surface=defer)
    store.load(first['manifest_path'], first['manifest_sha256'])
    snapshot = store.load(second['manifest_path'], second['manifest_sha256'])
    assert snapshot.metadata['gaussian_surface']['metadata']['native_context']['native_revision'] == 1
    assert len(snapshot.gaussian_surface['centers']) == 2
    # Without the declaration the old exact-revision contract still applies.
    third, _, _ = fixture.emit(refs_mutate=lambda refs: earlier(refs, asynchronous=False))
    with pytest.raises(ValueError, match='revision mismatch'):
        fixture.store(defer_surface=defer).load(third['manifest_path'], third['manifest_sha256'])
    # A surface can never claim a later native revision.
    def later(refs):
        refs['native_context'] = dict(native_revision=99); refs['asynchronous'] = True
    fourth, _, _ = fixture.emit(refs_mutate=later)
    with pytest.raises(ValueError, match='revision mismatch'):
        fixture.store(defer_surface=defer).load(fourth['manifest_path'], fourth['manifest_sha256'])
