"""Native viewer contracts use the existing genuine CPU Gaussian publication fixture."""
import hashlib
import json

import numpy as np
import pytest

from activebench.ros_observer import checked_json
from raum.map_diagnostics import NativeMapReader
from raum.planning.evidence import gravity_alignment
from test_gaussian_publication import PublicationFixture


def emit(tmp_path, *, observed=True, training=(8,), gravity=(0., -9.81, 0.)):
    fixture = PublicationFixture(tmp_path/'native')
    receipt, _, _ = fixture.emit(
        refs_mutate=lambda refs: refs.update(training_source_indices=list(training), supervision_source_indices=[4, 8]),
        metadata_mutate=lambda meta: meta.update(estimated_gravity_direction=list(gravity)),
        frames_mutate=lambda frames: frames[-1].update(uncertainty_observed=observed))
    reader = NativeMapReader(tmp_path)
    store = fixture.store()
    native = store.load(receipt['manifest_path'], receipt['manifest_sha256'])
    body = dict(schema='activebench_current_pose_composite_v1', episode_id='episode', host_revision=1,
        received_context=dict(epoch_monotonic_s=100.), native_manifest_path=receipt['manifest_path'],
        native_manifest_sha256=receipt['manifest_sha256'],
        pose_context=dict(native_revision=native.revision, native_manifest_sha256=receipt['manifest_sha256'],
            kind='retained_native', native_current_pose_kind='retained_current',
            geometry_signature=native.geometry_signature, time_s=2., T_world_camera=native.component('b', 'pose_c2w_cv').tolist()))
    path = tmp_path/'composite.json'
    path.write_text(json.dumps(body))
    publication = dict(type='state_validated', eligible_online=True,
        state_ref=dict(revision=1, payload_ref=str(path), source_watermark_s=2., published_monotonic_s=112.),
        payload_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (tmp_path/'runtime-events.jsonl').write_text(json.dumps(dict(type='ready', epoch_monotonic_s=100.))+'\n'+json.dumps(publication)+'\n')
    return reader, fixture, receipt, publication, body, path


def test_native_map_without_planning_pointer_aligns_gaussians_kfs_and_real_unknown_weights(tmp_path):
    reader, fixture, receipt, publication, body, path = emit(tmp_path, observed=False)
    snapshot = reader.poll()
    assert not (tmp_path/'method/r3con_display/latest.json').exists()
    diagnostics = snapshot['diagnostics']
    transform = gravity_alignment([0., -9.81, 0.])
    assert snapshot['frame_id'] == 'map_est_gravity' and snapshot['native_revision'] == 1
    assert np.allclose(snapshot['current_pose'], transform @ np.asarray(body['pose_context']['T_world_camera']))
    assert np.allclose(diagnostics['centers'], np.array([[0., 0., 2.], [1., 0., 2.]]) @ transform[:3, :3].T)
    assert diagnostics['gaussian_count'] == diagnostics['sampling']['total'] == 2
    assert np.allclose(np.linalg.norm(diagnostics['rotations'], axis=1), 1.)
    assert [frame['source_index'] for frame in diagnostics['keyframes']] == [4, 8]
    assert [frame['training'] for frame in diagnostics['keyframes']] == [False, True]
    selected = diagnostics['selected_keyframe']
    assert selected['source_id'] == 'b' and selected['selection'] == 'latest_training'
    assert selected['rgb'].dtype == np.uint8 and selected['rgb'].shape == (2, 2, 3)
    assert selected['uncertainty_observed'] is False and np.all(selected['static_weight'] == np.float32(.8))
    assert diagnostics['source_manifest_sha256'] == receipt['manifest_sha256']
    assert diagnostics['estimator_instance_id'] == 'episode:native:123'
    assert not diagnostics['renderability']['available'] and not snapshot['navigation_available']
    assert all(snapshot['arrays'][name].shape == (0, 3) for name in ('occupied_xyz','free_xyz','ambiguous_xyz','current_cell_xyz'))
    assert reader.poll() is snapshot


def test_new_host_pose_reuses_native_geometry_and_no_training_fabricates_no_selection(tmp_path, monkeypatch):
    reader, fixture, receipt, publication, body, path = emit(tmp_path, training=())
    first = reader.poll()
    assert first['diagnostics']['selected_keyframe'] is None
    def forbidden(*args, **kwargs):
        raise AssertionError('same native revision must not reload full inventory')
    monkeypatch.setattr(reader._store, 'load', forbidden)
    body['host_revision'] = 2
    body['pose_context']['time_s'] = 2.1
    path2 = tmp_path/'composite2.json'
    path2.write_text(json.dumps(body))
    publication['state_ref'].update(revision=2, payload_ref=str(path2), source_watermark_s=2.1)
    publication['payload_sha256'] = hashlib.sha256(path2.read_bytes()).hexdigest()
    with (tmp_path/'runtime-events.jsonl').open('a') as stream:
        stream.write(json.dumps(publication)+'\n')
    second = reader.poll()
    assert second['host_pose_revision'] == 2 and second['host_pose_time_s'] == 2.1
    assert second['diagnostics'] is first['diagnostics']


def test_existing_publication_does_not_tail_logs_and_caches_same_host(tmp_path, monkeypatch):
    reader, fixture, receipt, publication, body, path = emit(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('existing publication must not poll another ledger or decode again')
    monkeypatch.setattr(reader.observer, 'poll', forbidden)
    first = reader.read_publication(publication, epoch_monotonic_s=100., episode_id='episode')
    assert first['host_pose_revision'] == 1
    monkeypatch.setattr(reader, '_decode', forbidden)
    assert reader.read_publication(publication, epoch_monotonic_s=100., episode_id='episode') is first
    assert reader.read_publication(None, epoch_monotonic_s=100., episode_id='episode') is None


@pytest.mark.parametrize('field,value', [('kind', 'unavailable'), ('native_current_pose_kind', 'unavailable')])
def test_unavailable_pose_kind_clears_previous_display(tmp_path, field, value):
    reader, fixture, receipt, publication, body, path = emit(tmp_path)
    assert reader.poll() is not None
    body['host_revision'] = 2
    body['pose_context'][field] = value
    path2 = tmp_path/'unavailable.json'
    path2.write_text(json.dumps(body))
    publication['state_ref'].update(revision=2, payload_ref=str(path2))
    publication['payload_sha256'] = hashlib.sha256(path2.read_bytes()).hexdigest()
    with (tmp_path/'runtime-events.jsonl').open('a') as stream:
        stream.write(json.dumps(publication)+'\n')
    assert reader.poll() is None
    assert 'unavailable' in reader.observer.estimated_status


@pytest.mark.parametrize('corruption', ['composite_hash', 'native_hash', 'training_id', 'source_identity'])
def test_authentication_and_membership_fail_closed(tmp_path, corruption):
    reader, fixture, receipt, publication, body, path = emit(tmp_path)
    if corruption == 'composite_hash':
        publication['payload_sha256'] = '0'*64
    elif corruption == 'native_hash':
        body['native_manifest_sha256'] = '0'*64
    else:
        meta = checked_json(receipt['manifest_path'], tmp_path)
        if corruption == 'training_id':
            meta['gaussian_surface']['metadata']['training_source_indices'] = [999]
        else:
            meta['gaussian_surface']['metadata']['source_ids'][0] = 'wrong'
        native_path = fixture.publisher.root/'changed.json'
        native_path.write_text(json.dumps(meta))
        body['native_manifest_path'] = str(native_path)
        body['native_manifest_sha256'] = hashlib.sha256(native_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(body))
    if corruption != 'composite_hash':
        publication['payload_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path/'runtime-events.jsonl').write_text(json.dumps(dict(type='ready', epoch_monotonic_s=100.))+'\n'+json.dumps(publication)+'\n')
    with pytest.raises(ValueError, match='rejected'):
        reader.poll()
    assert reader._snapshot is None


def test_frontend_pose_commit_keeps_gaussian_map_visible(tmp_path):
    # goal_production_policy ready_state_v1 publishes frontend_native commits;
    # rejecting them cleared the estimated-map cloud on every such revision.
    reader, fixture, receipt, publication, body, path = emit(tmp_path)
    first = reader.poll()
    body.update(host_revision=2)
    body['pose_context'].update(kind='frontend_native', time_s=2.1)
    path2 = tmp_path/'composite2.json'
    path2.write_text(json.dumps(body))
    publication['state_ref'].update(revision=2, payload_ref=str(path2), source_watermark_s=2.1)
    publication['payload_sha256'] = hashlib.sha256(path2.read_bytes()).hexdigest()
    with (tmp_path/'runtime-events.jsonl').open('a') as stream:
        stream.write(json.dumps(publication)+'\n')
    second = reader.poll()
    assert second is not None and second['host_pose_revision'] == 2
    assert second['diagnostics'] is first['diagnostics']
