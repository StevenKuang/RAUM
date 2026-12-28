"""CPU contracts for observed query association, ownership and failure isolation."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from raum.map_display import _json, _parse, _sha
from raum.planning.evidence import gravity_alignment
from raum.query_display import (
    MAX_POINTS, QueryDisplayReader, QueryDisplayWriter, _capture,
)


def test_goal_admission_candidates_do_not_fabricate_a_point_query(tmp_path):
    snapshot, evidence, catalog, _, request = fixture_query(tmp_path)
    native = snapshot.geometry_snapshot
    native.metadata.update(estimator_instance_id='native-test', estimator_gauge_generation=3)
    Path(native.manifest_path).write_bytes(_json(native.metadata))
    native.manifest_sha256 = _sha(Path(native.manifest_path).read_bytes())
    catalog.update(schema='goal_action_split_admission_v1', native_query_count=0,
        qualification={'admitted': True})
    catalog['rows'] = [dict(position_id=2, target_pose_c2w_cv=catalog['rows'][1]['target_pose_c2w_cv'],
        feasible=True, rejection=None, priority_class='static', gain=.5)]
    catalog['room_choice']['selected_row'] = 0
    capture = _capture(snapshot, evidence, catalog, {}, request,
        episode_id='episode-a', epoch=10., sequence=1)
    assert capture['manifest']['available'] is False
    assert capture['manifest']['candidates_available'] is True
    assert capture['manifest']['selected_row'] == 0
    writer = publish(tmp_path, capture)
    try:
        decoded = QueryDisplayReader(tmp_path).poll()
        assert decoded['query_view_kind'] == 'goal_admission_only'
        assert decoded['reason'] == 'goal_admission_without_new_point_query'
        assert decoded['available'] is False
        assert decoded['sampled_points'] == 0
    finally:
        assert writer.close()['clean_exit']


def fixture_query(tmp_path, count=6, selected=True):
    method = tmp_path / 'method'
    method.mkdir(exist_ok=True)
    gravity_direction = [0., -.6, -.8]
    source = dict(schema='raum_joint_components_v1', episode_id='episode-a', revision=7,
        current_pose_time_s=2., finite_state_status=True, metric_initialized=True,
        estimator_world_gauge='native_estimated_world_no_GT_orientation',
        estimated_gravity_direction=gravity_direction,
        gaussian_surface=dict(sha256='c'*64, metadata=dict(surface_revision=7)))
    path = method / 'native.json'
    path.write_bytes(_json(source))
    native = SimpleNamespace(episode_id='episode-a', revision=7, metadata=source,
        manifest_path=str(path), manifest_sha256=_sha(path.read_bytes()), geometry_signature='a'*64)
    # The display must use the native identity of a composite, not its host pin.
    snapshot = SimpleNamespace(geometry_snapshot=native, episode_id='episode-a', revision=19,
        metadata=dict(current_pose_time_s=3.), manifest_sha256='b'*64)
    evidence = SimpleNamespace(gravity_transform=gravity_alignment(gravity_direction))
    target = np.eye(4)
    angle = .4
    target[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    target[:3, 3] = [2., 3., 4.]
    catalog = dict(room_choice=dict(selected_row=1 if selected else None),
        rows=[dict(position_id=0), dict(position_id=2, target_pose_c2w_cv=target.tolist())])
    arrays = dict(map_points=np.arange(count*3, dtype=np.float32).reshape(count, 3),
        q=np.linspace(.1, .9, count), q_known=np.arange(count) % 2 == 0,
        position_02_point_index=np.array([4, 1, 3], dtype=np.int64),
        position_02_recomposed_query=np.array([.4, .1, .3]),
        position_02_query_valid=np.array([True, True, False]),
        position_02_geometric_deficit=np.array([.6, np.nan, .7]),
        position_02_geometry_known=np.array([True, True, False]))
    request = dict(reference_time_s=3., request_id='request-1')
    return snapshot, evidence, catalog, arrays, request


def capture_fixture(tmp_path, **kwargs):
    args = fixture_query(tmp_path, **kwargs)
    capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
    return args, capture


def publish(tmp_path, capture):
    writer = QueryDisplayWriter(tmp_path / 'method', episode_id='episode-a', epoch_monotonic_s=10.)
    writer._write(capture)  # idle background worker; synchronous CPU-only fixture.
    return writer


def update_manifest(writer, edit):
    pointer_path = writer.root / 'latest.json'
    pointer = _parse(pointer_path.read_bytes())
    manifest_path = Path(pointer['manifest_path'])
    manifest = _parse(manifest_path.read_bytes())
    edit(manifest)
    manifest_path.write_bytes(_json(manifest))
    pointer['manifest_sha256'] = _sha(manifest_path.read_bytes())
    pointer_path.write_bytes(_json(pointer))


def test_real_selected_position_global_join_unknown_and_owned_full_pose(tmp_path):
    args, capture = capture_fixture(tmp_path)
    manifest, values = capture['manifest'], capture['arrays']
    assert manifest['selected_row'] == 1 and manifest['selected_position_id'] == 2
    assert manifest['native_revision'] == 7 and manifest['source_time_s'] == 3.
    assert manifest['native_source_time_s'] == 2.
    assert manifest['query_position'] == [2., 3., 4.]
    assert abs(manifest['selected_target_pose'][1][2]) > .3
    assert abs(manifest['gravity_transform'][1][2]) > .5
    assert values['query'][4] == pytest.approx(.4)
    assert values['query'][1] == pytest.approx(.1)
    assert not values['query_known'][3] and np.isnan(values['query'][3])
    assert not values['geometry_known'][1] and np.isnan(values['geometric_deficit'][1])
    assert values['geometry_known'][4]
    assert np.isnan(values['q'][1]) and values['q_known'][4]
    before = values['map_points'].copy()
    args[3]['map_points'][:] = -999
    args[3]['position_02_recomposed_query'][:] = -999
    assert np.array_equal(values['map_points'], before)
    assert values['query'][4] == pytest.approx(.4)
    for value in values.values():
        with pytest.raises(ValueError):
            value.setflags(write=True)


def test_global_sampling_preserves_query_identity_and_cap(tmp_path):
    args = fixture_query(tmp_path, count=100003)
    arrays = args[3]
    arrays.update(position_02_point_index=np.array([100002, 3, 1], dtype=np.int64),
        position_02_recomposed_query=np.array([.9, .2, .8]),
        position_02_query_valid=np.ones(3, dtype=bool),
        position_02_geometric_deficit=np.array([.1, .8, .2]),
        position_02_geometry_known=np.ones(3, dtype=bool))
    capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
    values = capture['arrays']
    assert len(values['map_points']) <= MAX_POINTS
    assert np.array_equal(values['point_index'], np.arange(0, 100003, 3))
    assert values['query'][1] == pytest.approx(.2)  # global 3, not local query row 1.
    assert values['query'][-1] == pytest.approx(.9)
    assert values['query_known'].sum() == 2  # global 1 is outside the common sample.
    assert np.array_equal(values['map_points'], arrays['map_points'][values['point_index']])


def test_no_selected_query_retains_reliability_and_no_query_is_fabricated(tmp_path):
    _, capture = capture_fixture(tmp_path, selected=False)
    writer = publish(tmp_path, capture)
    try:
        decoded = QueryDisplayReader(tmp_path).poll()
        assert not decoded['available'] and decoded['query_position'] is None
        assert decoded['reliability_available']
        assert decoded['arrays']['q_known'].sum() == 3
        assert not decoded['arrays']['query_known'].any()
        assert np.isnan(decoded['arrays']['query']).all()
    finally:
        assert writer.close()['clean_exit']


def test_missing_reliability_is_explicit_not_reliable_zero(tmp_path):
    args = fixture_query(tmp_path, selected=False)
    del args[3]['q'], args[3]['q_known']
    capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
    assert not capture['manifest']['reliability_available']
    assert not capture['arrays']['q_known'].any()
    assert np.isnan(capture['arrays']['q']).all()


@pytest.mark.parametrize('edit,match', [
    (lambda arrays: arrays['position_02_point_index'].__setitem__(0, 6), 'outside global'),
    (lambda arrays: arrays['position_02_point_index'].__setitem__(0, 1), 'duplicate sampled'),
    (lambda arrays: arrays['position_02_recomposed_query'].__setitem__(0, np.nan), 'nonfinite valid'),
    (lambda arrays: arrays.update(q_known=np.ones(5, dtype=bool)), 'shape/mask'),
])
def test_bad_real_association_rejected(tmp_path, edit, match):
    args = fixture_query(tmp_path)
    edit(args[3])
    with pytest.raises(ValueError, match=match):
        _capture(*args, episode_id='episode-a', epoch=10., sequence=1)


def test_reader_hash_native_identity_and_bounded_generations(tmp_path):
    args, capture = capture_fixture(tmp_path)
    writer = publish(tmp_path, capture)
    try:
        reader = QueryDisplayReader(tmp_path)
        decoded = reader.poll()
        assert decoded['native_manifest_sha256'] == args[0].geometry_snapshot.manifest_sha256
        assert reader.poll() is decoded
        for sequence in (2, 3, 4):
            capture['manifest']['capture_sequence'] = sequence
            writer._write(capture)
            assert reader.poll()['capture_sequence'] == sequence
        assert len(list(writer.root.iterdir())) == 6  # two generations plus both pointers
        pointer = _parse((writer.root / 'latest.json').read_bytes())
        Path(pointer['manifest_path']).write_bytes(b'{}')
        # A fresh reader must authenticate persisted bytes, not an existing cache.
        with pytest.raises(ValueError, match='SHA256'):
            QueryDisplayReader(tmp_path).poll()
    finally:
        assert writer.close()['clean_exit']


@pytest.mark.parametrize('edit,match', [
    (lambda manifest: manifest.update(gravity_transform=np.eye(4).tolist()), 'gravity transform'),
    (lambda manifest: manifest.update(native_manifest_sha256='d'*64), 'native manifest SHA256'),
    (lambda manifest: manifest.update(surface_identity='d'*64), 'native source identity'),
    (lambda manifest: manifest.update(selected_target_pose=np.zeros((4, 4)).tolist()), 'SE\\(3\\)'),
    (lambda manifest: manifest.update(epoch_monotonic_s=float('nan')), 'allow_nan'),
])
def test_reader_rejects_gauge_identity_and_target_tampering(tmp_path, edit, match):
    _, capture = capture_fixture(tmp_path)
    writer = publish(tmp_path, capture)
    try:
        if match == 'allow_nan':
            with pytest.raises(ValueError):
                update_manifest(writer, edit)
        else:
            update_manifest(writer, edit)
            with pytest.raises(ValueError, match=match):
                QueryDisplayReader(tmp_path).poll()
    finally:
        writer.close()


def test_reader_rejects_payload_hash_symlink_and_header_bomb(tmp_path):
    _, capture = capture_fixture(tmp_path)
    writer = publish(tmp_path, capture)
    try:
        pointer = _parse((writer.root / 'latest.json').read_bytes())
        manifest = _parse(Path(pointer['manifest_path']).read_bytes())
        payload_path = Path(manifest['payload']['path'])
        original = payload_path.read_bytes()
        payload_path.write_bytes(b'bad')
        with pytest.raises(ValueError, match='SHA256/size'):
            QueryDisplayReader(tmp_path).poll()
        payload_path.write_bytes(original)
        alias = writer.root / 'alias.npz'
        alias.symlink_to(payload_path)
        update_manifest(writer, lambda m: m['payload'].update(path=str(alias)))
        with pytest.raises(ValueError, match='symlink'):
            QueryDisplayReader(tmp_path).poll()
        # A tiny NPY can claim a huge allocation. Header checks precede np.load.
        import zipfile
        bad = BytesIO()
        with zipfile.ZipFile(bad, 'w') as archive:
            for name, array in capture['arrays'].items():
                item = BytesIO()
                if name == 'map_points':
                    np.lib.format.write_array_header_1_0(item,
                        dict(descr='<f4', fortran_order=False, shape=(10**12, 3)))
                else:
                    np.save(item, array, allow_pickle=False)
                archive.writestr(name + '.npy', item.getvalue())
        payload_path.write_bytes(bad.getvalue())
        update_manifest(writer, lambda m: m['payload'].update(path=str(payload_path),
            bytes=len(bad.getvalue()), sha256=_sha(bad.getvalue())))
        with pytest.raises(ValueError, match='shape/dtype'):
            QueryDisplayReader(tmp_path).poll()
    finally:
        writer.close()


def test_new_bad_pointer_clears_cache_and_missing_pointer_clears_display(tmp_path):
    _, capture = capture_fixture(tmp_path)
    writer = publish(tmp_path, capture)
    try:
        reader = QueryDisplayReader(tmp_path)
        assert reader.poll()
        (writer.root / 'latest.json').write_bytes(b'{"schema":"bad"}')
        with pytest.raises(ValueError):
            reader.poll()
        assert reader._cached is None and reader.status['state'] == 'error'
        (writer.root / 'latest.json').unlink()
        assert reader.poll() is None and reader.status['state'] == 'missing'
    finally:
        writer.close()


def test_latest_only_pending_and_stop_do_not_block_on_writer(tmp_path, monkeypatch):
    args = fixture_query(tmp_path)
    writer = QueryDisplayWriter(tmp_path / 'method', episode_id='episode-a', epoch_monotonic_s=10.)
    entered, release = threading.Event(), threading.Event()
    original_write = writer._write
    def held(capture):
        entered.set()
        assert release.wait(3.)
        original_write(capture)
    monkeypatch.setattr(writer, '_write', held)
    try:
        assert writer.capture(*args)
        assert entered.wait(2.)
        assert writer.capture(*args)
        assert writer.capture(*args)
        assert writer.pending['manifest']['capture_sequence'] == 3
        assert writer.dropped == 1
        result = writer.close(time.monotonic())
        assert result['writer_alive'] and result['dropped'] == 2
        assert not writer.capture(*args)
        release.set()
        result = writer.close(time.monotonic() + 2.)
        assert result['clean_exit'] and not (writer.root / 'latest.json').exists()
        assert not list(writer.root.iterdir())
    finally:
        release.set()
        writer.close()


@pytest.mark.parametrize('object_sink', [False, True])
def test_optional_sink_exception_leaves_completed_planner_action(tmp_path, object_sink):
    from raum.policy.room import RoomPlanner
    args = fixture_query(tmp_path, selected=False)
    snapshot, evidence, catalog, arrays, request = args
    catalog.update(position_count=0, route_count=0, native_query_count=0, qualification={'admitted': True})
    planner = object.__new__(RoomPlanner)
    planner.context_provider = lambda: (snapshot, evidence, [], 3., [], request)
    planner._evidence = evidence
    planner._accept_planning_revision = lambda *args: None
    planner.catalog = lambda: (catalog, arrays, {})
    trace = []
    planner.trace_sink = trace.append
    def broken(*args):
        raise ValueError('observer only failure')
    planner.display_sink = SimpleNamespace(capture=broken) if object_sink else broken
    action = planner._plan(3.)
    from activebench.api import AgentAction
    assert action.to_dict() == AgentAction.hover(.2).to_dict()
    assert [event['event'] for event in trace] == [
        'room_catalog_begin', 'room_catalog_end', 'room_query_display_error']
    assert trace[1]['success'] is True


def test_display_sink_is_explicit_and_not_forwarded_to_base(monkeypatch):
    from raum.policy.room import RoomPlanner, RoomOnlinePolicy
    seen = {}
    monkeypatch.setattr(RoomOnlinePolicy, '__init__', lambda self, *args, **kwargs: seen.update(kwargs))
    sink = lambda *args: None
    planner = RoomPlanner(context_provider=lambda: None, display_sink=sink, sentinel='value')
    assert planner.display_sink is sink and seen == {'sentinel': 'value'}


def complete_candidate_fixture(tmp_path, *, admitted=True, selected=True):
    args = fixture_query(tmp_path, selected=selected)
    native = args[0].geometry_snapshot
    native.metadata.update(estimator_instance_id='episode-a:native:123', estimator_gauge_generation=4)
    path = Path(native.manifest_path)
    path.write_bytes(_json(native.metadata))
    native.manifest_sha256 = _sha(path.read_bytes())
    from activebench.api import AgentAction
    rejected = dict(position_id=0, heading_id=11, target_pose_c2w_cv=np.eye(4).tolist(),
        feasible=False, rejection='native graph unreachable', priority_class='frontier',
        gain=.2, E=.2, G=.1, QG=.05, action=None)
    chosen = dict(args[2]['rows'][1], heading_id=17, feasible=True, rejection=None,
        priority_class='static', gain=.7, E=.1, G=.8, QG=.7,
        action=AgentAction.move_rel([.2, 0., 0.]).to_dict())
    args[2].update(rows=[rejected, chosen], catalog_transaction_committed=admitted,
                   qualification=dict(admitted=admitted))
    args[4].update(deadline_monotonic_s=200., submitted_monotonic_s=11.)
    return args


@pytest.mark.parametrize('admitted,selected', [(True, True), (False, False)])
def test_actual_candidate_rows_full_pose_action_qualification_and_authority(tmp_path, admitted, selected):
    args = complete_candidate_fixture(tmp_path, admitted=admitted, selected=selected)
    capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
    manifest = capture['manifest']
    assert manifest['candidates_available']
    assert manifest['catalog_committed'] is admitted and manifest['qualification_admitted'] is admitted
    assert manifest['candidates_reason'] == ('completed_actual_catalog' if admitted else 'completed_catalog_not_admitted')
    assert manifest['estimator_instance_id'] == 'episode-a:native:123'
    assert manifest['estimator_gauge_generation'] == 4
    rows = manifest['candidate_rows']
    assert rows[0]['row_id'] == 0 and rows[0]['rejection'] == 'native graph unreachable'
    assert rows[1]['row_id'] == 1 and rows[1]['position_id'] == 2 and rows[1]['heading_id'] == 17
    assert rows[1]['action'] == args[2]['rows'][1]['action']
    assert abs(rows[1]['target_pose_c2w_cv'][1][2]) > .3
    assert rows[1]['QG'] == .7 and manifest['authority_deadline_monotonic_s'] == 13.
    # Metadata is owned; caller mutation cannot change a queued export.
    args[2]['rows'][1]['action']['frame'] = 'world'
    args[2]['rows'][1]['target_pose_c2w_cv'][0][3] = 999.
    assert rows[1]['action']['frame'] == 'camera' and rows[1]['target_pose_c2w_cv'][0][3] == 2.
    writer = publish(tmp_path, capture)
    try:
        decoded = QueryDisplayReader(tmp_path).poll()
        assert decoded['candidate_rows'] == rows and decoded['candidates_available']
        assert decoded['selected_row'] == (1 if selected else None)
        assert decoded['catalog_committed'] is admitted
    finally:
        writer.close()


def test_candidate_bound_missing_fields_and_original_deadline_inputs(tmp_path):
    args = complete_candidate_fixture(tmp_path)
    for deadline, submitted, expected in [(12., 11., 12.), (200., 11., 13.),
                                          (200., 20., 15.), (None, 11., None)]:
        args[4].update(deadline_monotonic_s=deadline, submitted_monotonic_s=submitted)
        capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
        assert capture['manifest']['authority_deadline_monotonic_s'] == expected
    args[2]['rows'] = args[2]['rows'] * 25
    capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
    assert not capture['manifest']['candidates_available'] and capture['manifest']['candidate_rows'] == []
    assert capture['manifest']['candidates_reason'] == 'catalog_rows_missing_or_exceed_48'
    args[2]['rows'] = args[2]['rows'][:2]
    del args[2]['rows'][0]['gain']
    capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
    assert not capture['manifest']['candidates_available']
    assert capture['manifest']['candidates_reason'] == 'catalog_rows_incomplete'
    assert capture['manifest']['available']  # query colors are a separate contract.


@pytest.mark.parametrize('edit,match', [
    (lambda manifest: manifest.update(estimator_gauge_generation=5), 'estimator identity'),
    (lambda manifest: manifest['candidate_rows'][1].update(position_id=99), 'selected candidate'),
    (lambda manifest: manifest.update(authority_deadline_monotonic_s=200.), 'authority deadline'),
])
def test_reader_validates_candidate_gauge_selected_join_and_original_authority(tmp_path, edit, match):
    args = complete_candidate_fixture(tmp_path)
    writer = publish(tmp_path, _capture(*args, episode_id='episode-a', epoch=10., sequence=1))
    try:
        update_manifest(writer, edit)
        with pytest.raises(ValueError, match=match):
            QueryDisplayReader(tmp_path).poll()
    finally:
        writer.close()


def test_legacy_manifest_retains_query_without_manufacturing_candidates_or_authority(tmp_path):
    _, capture = capture_fixture(tmp_path)
    assert not capture['manifest']['candidates_available']
    assert capture['manifest']['authority_deadline_monotonic_s'] is None
    writer = publish(tmp_path, capture)
    try:
        fields = ('candidate_rows', 'candidates_available', 'candidates_reason', 'catalog_committed',
            'qualification_admitted', 'estimator_instance_id', 'estimator_gauge_generation',
            'authority_deadline_monotonic_s', 'request_deadline_monotonic_s', 'request_submitted_monotonic_s')
        def legacy(manifest):
            for field in fields:
                manifest.pop(field)
        update_manifest(writer, legacy)
        result = QueryDisplayReader(tmp_path).poll()
        assert result['available'] and result['arrays']['query_known'].sum() == 2
        assert not result['candidates_available'] and result['candidate_rows'] == []
        assert result['candidates_reason'] == 'legacy_manifest_without_candidates'
        assert result['authority_deadline_monotonic_s'] is None
    finally:
        writer.close()


def evaluated_fixture(tmp_path):
    args = complete_candidate_fixture(tmp_path, selected=False)
    native = args[0].geometry_snapshot
    native.metadata['gaussian_surface']['metadata']['gaussian_count'] = 12
    Path(native.manifest_path).write_bytes(_json(native.metadata))
    native.manifest_sha256 = _sha(Path(native.manifest_path).read_bytes())
    poses = np.eye(4, dtype=np.float32)[None]
    poses[0, :3, 3] = [2., 3., 4.]
    record = dict(point_index=np.array([7, 2, 10]),
        ray_history_direction=np.eye(3, dtype=np.float32), distance=np.array([2., 4., 1.]),
        query_valid=np.array([True, False, True]), recomposed_query=np.array([.8, .3, .2]),
        geometric_deficit=np.array([.4, np.nan, .2]), geometry_known=np.array([True, True, False]))
    return args, poses, [record]


def test_unselected_evaluation_source_identity_actual_global_ids_and_retention(tmp_path):
    from raum.query_display import _capture_evaluation
    args, poses, records = evaluated_fixture(tmp_path)
    snapshot, evidence, _, _, request = args
    capture = _capture_evaluation(snapshot, evidence, poses, records, request,
        episode_id='episode-a', epoch=10., sequence=1)
    assert 'arrays' not in capture  # point reconstruction is deferred to worker.
    original = records[0]['ray_history_direction'].copy()
    records[0]['ray_history_direction'][:] = 999.
    assert np.array_equal(capture['evaluation']['ray_history_direction'], original)
    writer = publish(tmp_path, capture)
    try:
        assert QueryDisplayReader(tmp_path).poll() is None  # early query has no candidate catalog.
        reader = QueryDisplayReader(tmp_path, pointer_name='latest_renderability.json')
        result = reader.poll()
        assert result['available'] and result['query_view_kind'] == 'evaluated_unselected'
        assert result['query_position_id'] == 0 and result['query_position'] == [2., 3., 4.]
        assert result['selected_target_pose'] is None and result['selected_row'] is None
        assert not result['candidates_available'] and not result['reliability_available']
        arrays = result['arrays']
        assert arrays['point_index'].tolist() == [2, 7, 10]
        assert np.array_equal(arrays['map_points'], [[2., -1., 4.], [0., 3., 4.], [2., 3., 3.]])
        assert arrays['query_known'].tolist() == [False, True, True]
        assert arrays['query'][1] == pytest.approx(.8)
        assert np.isnan(arrays['q']).all() and not arrays['q_known'].any()
        for sequence in (2, 3, 4, 5):
            empty = _capture(*args, episode_id='episode-a', epoch=10., sequence=sequence)
            writer._write(empty)
        assert QueryDisplayReader(tmp_path).poll()['capture_sequence'] == 5
        retained = QueryDisplayReader(tmp_path, pointer_name='latest_renderability.json').poll()
        assert retained['capture_sequence'] == 1 and retained['available']
        assert len(list(writer.root.glob('*.npz'))) == 3
        assert len(list(writer.root.iterdir())) == 8  # 3 generations + 2 distinct pointers.
        Path(snapshot.geometry_snapshot.manifest_path).write_bytes(b'{}')
        with pytest.raises(ValueError, match='native manifest SHA256'):
            QueryDisplayReader(tmp_path, pointer_name='latest_renderability.json').poll()
    finally:
        writer.close()


def test_pending_early_evaluation_survives_immediate_later_empty_catalog(tmp_path):
    args, poses, records = evaluated_fixture(tmp_path)
    writer = QueryDisplayWriter(tmp_path / 'method', episode_id='episode-a', epoch_monotonic_s=10.)
    try:
        # Hold the condition so the worker cannot consume before the later
        # catalog replaces the one pending packet. No queue implementation swap.
        with writer.condition:
            assert writer.capture_evaluation(args[0], args[1], poses, records, args[4])
            assert writer.capture(*args)
            assert writer.pending['manifest']['capture_sequence'] == 2
            assert writer.pending['renderability_capture']['manifest']['capture_sequence'] == 1
        end = time.monotonic() + 3.
        while time.monotonic() < end and (writer.published < 2 or len(writer._files) < 2):
            time.sleep(.005)
        assert writer.last_error is None and writer.published == 2
        assert QueryDisplayReader(tmp_path).poll()['available'] is False
        preview = QueryDisplayReader(tmp_path, pointer_name='latest_renderability.json').poll()
        assert preview['available'] and preview['capture_sequence'] == 1
    finally:
        assert writer.close()['clean_exit']


def test_query_evaluation_samples_before_owned_copy(tmp_path):
    from raum.query_display import _capture_evaluation
    args, poses, records = evaluated_fixture(tmp_path)
    count = 100003
    record = records[0]
    for name, value in list(record.items()):
        record[name] = np.resize(value, (count, 3) if name == 'ray_history_direction' else (count,))
    record['point_index'] = np.arange(count, dtype=np.int64)[::-1]
    args[0].geometry_snapshot.metadata['gaussian_surface']['metadata']['gaussian_count'] = count
    capture = _capture_evaluation(args[0], args[1], poses, records, args[4],
        episode_id='episode-a', epoch=10., sequence=1)
    expected = record['point_index'][::3]
    assert len(capture['evaluation']['point_index']) <= MAX_POINTS
    assert np.array_equal(capture['evaluation']['point_index'], expected)
    assert all(len(value) == len(expected) for value in capture['evaluation'].values())


@pytest.mark.parametrize('cpu_poses', [True, False])
def test_query_preview_hook_calls_original_once_and_preserves_out_on_failure(tmp_path, monkeypatch, cpu_poses):
    from raum.policy.room import RoomPlanner, RoomOnlinePolicy
    args, numpy_poses, records = evaluated_fixture(tmp_path)
    original_result = (records, object())
    calls = []
    monkeypatch.setattr(RoomOnlinePolicy, 'query_positions',
        lambda self, poses: (calls.append(poses), original_result)[1])
    class Poses:
        device = SimpleNamespace(type='cpu' if cpu_poses else 'cuda')
        def detach(self):
            assert cpu_poses
            return self
        def numpy(self):
            return numpy_poses
        def cpu(self):
            raise AssertionError('preview must not introduce a device copy')
    planner = object.__new__(RoomPlanner)
    planner._evidence = args[1]
    planner.context_provider = lambda: (args[0], args[1], [], 3., [], args[4])
    previews, trace = [], []
    def broken(snapshot, evidence, poses, captured_records, request):
        assert poses is numpy_poses and captured_records is records
        previews.append(request)
        raise ValueError('optional preview failure')
    planner.query_preview_sink, planner.trace_sink = broken, trace.append
    poses = Poses()
    assert planner.query_positions(poses) is original_result
    assert calls == [poses] and len(previews) == int(cpu_poses)
    assert trace[0]['event'] == 'room_query_preview_error'
    failure = RuntimeError('native query failure')
    def original_failure(self, poses):
        raise failure
    monkeypatch.setattr(RoomOnlinePolicy, 'query_positions', original_failure)
    with pytest.raises(RuntimeError) as error:
        planner.query_positions(poses)
    assert error.value is failure and len(trace) == 1
