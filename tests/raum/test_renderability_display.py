"""Historical measured scores remain view-dependent and gauge-authenticated."""
from types import SimpleNamespace
import numpy as np

from raum.visualization import GaussianDisplayReader


def fixture():
    query = dict(episode_id='episode', epoch_monotonic_s=100., capture_sequence=3,
        native_manifest_sha256='a'*64, native_revision=7, source_time_s=2., available=True,
        estimator_instance_id='native', estimator_gauge_generation=0,
        query_view_kind='evaluated_unselected', query_position_id=0, query_position=[1.,0.,0.],
        gravity_transform=np.eye(4).tolist(), arrays=dict(map_points=np.array([[2.,0.,0.]]),
            query=np.array([.8]), query_known=np.array([True])))
    snapshot = dict(episode_id='episode', epoch_monotonic_s=100., native_revision=9,
        diagnostics=dict(estimator_instance_id='native', estimator_gauge_generation=0, gravity_transform=np.eye(4)))
    reader = object.__new__(GaussianDisplayReader)
    reader.measurements = SimpleNamespace(poll=lambda: query)
    reader._renderability_cache = None
    return reader, query, snapshot


def test_historical_query_basis_conversion_cache_and_scores_preserved():
    reader, query, snapshot = fixture()
    transform = np.eye(4); transform[:3,:3] = [[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
    snapshot['diagnostics']['gravity_transform'] = transform
    reader._attach_renderability(snapshot, None)
    display = snapshot['renderability_display']
    assert snapshot['renderability_status']['historical'] is True
    assert np.allclose(display['query_position'], [0.,1.,0.])
    assert np.allclose(display['arrays']['map_points'], [[0.,2.,0.]])
    assert np.array_equal(display['arrays']['query'], [.8])
    assert display['source_query_position'] == [1.,0.,0.]
    reader._attach_renderability(snapshot, None)
    assert snapshot['renderability_display'] is display


def test_other_gauge_and_failed_query_read_never_relabel_scores_current():
    reader, query, snapshot = fixture()
    query['estimator_gauge_generation'] = 1
    reader._attach_renderability(snapshot, None)
    assert snapshot['renderability_display'] is None
    assert snapshot['renderability_status']['available'] is False
    def broken():
        raise ValueError('bad measurement hash')
    reader.measurements.poll = broken
    reader._attach_renderability(snapshot, None)
    assert 'bad measurement hash' in snapshot['renderability_status']['reason']


def kf_fixture():
    reader, _, snapshot = fixture()
    source_gravity, current_gravity, native_pose = np.eye(4), np.eye(4), np.eye(4)
    a, b, roll = .35, -.45, .6
    source_gravity[:3, :3] = [[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]]
    current_gravity[:3, :3] = [[np.cos(b), 0., np.sin(b)], [0., 1., 0.], [-np.sin(b), 0., np.cos(b)]]
    native_pose[:3, :3] = [[1., 0., 0.], [0., np.cos(roll), -np.sin(roll)], [0., np.sin(roll), np.cos(roll)]]
    native_pose[:3, 3] = [1., 2., 3.]
    rgb = np.full((2, 2, 3), 127, dtype=np.uint8)
    weight = np.full((2, 2), .8, dtype=np.float32)
    selected = dict(source_id='historical-kf', source_index=8, time_s=2., native_revision=7,
        selection='latest_completed_renderability_kf', pose_c2w_cv=(source_gravity @ native_pose).tolist(),
        native_pose_c2w_cv=native_pose.tolist(), intrinsics_px=[[2.,0.,.5],[0.,2.,.5],[0.,0.,1.]],
        image_size=[2, 2], rgb=rgb, static_weight=weight, uncertainty_observed=False,
        component_provenance=dict(prepared_rgb=dict(sha256='c'*64), static_weight=dict(sha256='d'*64)))
    bundle = dict(episode_id='episode', epoch_monotonic_s=100., native_revision=7,
        native_manifest_sha256='a'*64, estimator_instance_id='native', estimator_gauge_generation=0,
        gravity_transform=source_gravity.tolist(), completed_monotonic_s=112.,
        history_stage='all_snapshot_keyframes_after_metric_replay', selected_keyframe=selected,
        metric_rgb=np.full((2, 2, 3), [0, 0, 255], dtype=np.uint8),
        valid_mask=np.array([[True, False], [True, True]]))
    snapshot['diagnostics'].update(gravity_transform=current_gravity,
        selected_keyframe=dict(source_id='latest-native-kf', source_index=11), untouched_geometry=object())
    reader.kf_views = SimpleNamespace(poll=lambda: bundle)
    return reader, bundle, snapshot, current_gravity @ native_pose


def test_historical_same_gauge_kf_binds_three_panels_and_converts_full_pose():
    reader, bundle, snapshot, expected_pose = kf_fixture()
    diagnostic = snapshot['diagnostics']
    source_selected = bundle['selected_keyframe']
    source_pose = np.asarray(source_selected['pose_c2w_cv']).copy()
    reader._attach_kf_view(snapshot)
    selected = snapshot['diagnostics']['selected_keyframe']
    assert snapshot['kf_renderability'] is bundle
    assert selected['source_id'] == 'historical-kf' and selected['source_index'] == 8
    assert selected['rgb'] is source_selected['rgb']
    assert selected['static_weight'] is source_selected['static_weight']
    assert snapshot['kf_renderability']['metric_rgb'] is bundle['metric_rgb']
    assert selected['uncertainty_observed'] is False
    assert np.allclose(selected['pose'], expected_pose)
    assert np.allclose(selected['pose'], np.asarray(diagnostic['gravity_transform'])
        @ np.linalg.inv(bundle['gravity_transform']) @ source_pose)
    assert np.array_equal(selected['pose_c2w_cv'], source_pose)  # source basis remains explicit.
    assert np.array_equal(bundle['selected_keyframe']['pose_c2w_cv'], source_pose)
    assert selected['component_provenance'] == source_selected['component_provenance']
    assert selected['intrinsics'] == source_selected['intrinsics_px']
    assert selected['native_revision'] == 7 and selected['time_s'] == 2.
    assert snapshot['native_revision'] == 9  # latest geometry retains its own identity.
    assert snapshot['diagnostics']['untouched_geometry'] is diagnostic['untouched_geometry']
    assert snapshot['kf_view_status']['available'] and snapshot['kf_view_status']['historical']
    assert snapshot['kf_view_status']['source_id'] == selected['source_id']
    assert snapshot['kf_view_key'] == ('a'*64, 'historical-kf', 112.)


def test_cross_gauge_and_malformed_kf_view_preserve_existing_selected_diagnostic():
    reader, bundle, snapshot, _ = kf_fixture()
    diagnostic = snapshot['diagnostics']
    existing = diagnostic['selected_keyframe']
    bundle['estimator_gauge_generation'] = 1
    reader._attach_kf_view(snapshot)
    assert snapshot['diagnostics'] is diagnostic and diagnostic['selected_keyframe'] is existing
    assert snapshot['kf_renderability'] is None and not snapshot['kf_view_status']['available']
    assert 'another episode or estimator gauge' in snapshot['kf_view_status']['reason']
    bundle['estimator_gauge_generation'] = 0
    del bundle['selected_keyframe']['intrinsics_px']
    reader._attach_kf_view(snapshot)
    assert snapshot['diagnostics'] is diagnostic and diagnostic['selected_keyframe'] is existing
    assert snapshot['kf_renderability'] is None and not snapshot['kf_view_status']['available']
    assert 'intrinsics_px' in snapshot['kf_view_status']['reason']
    def rejected_bundle():
        raise ValueError('malformed KF bundle payload hash')
    reader.kf_views.poll = rejected_bundle
    reader._attach_kf_view(snapshot)
    assert snapshot['diagnostics'] is diagnostic and diagnostic['selected_keyframe'] is existing
    assert snapshot['kf_renderability'] is None and not snapshot['kf_view_status']['available']
    assert 'malformed KF bundle payload hash' in snapshot['kf_view_status']['reason']
