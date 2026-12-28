"""Viewer lifecycle checks; no method execution, ROS runtime or GPU."""
import copy
import json
import numpy as np

from raum.candidate_display import CandidateOverlay


def fixture(tmp_path):
    (tmp_path/'method').mkdir()
    pose = np.eye(4); pose[:3, 3] = [1, 2, 3]
    rows = [dict(row_id=i, position_id=0, target_pose_c2w_cv=pose.tolist(),
        feasible=True, rejection=None, priority_class='static', gain=.2+i*.1) for i in range(2)]
    query = dict(episode_id='episode', epoch_monotonic_s=100., request_id='r1',
        native_revision=7, capture_sequence=1, capture_started_monotonic_s=102., source_time_s=1.,
        candidates_available=True, candidate_rows=rows, selected_row=1,
        catalog_committed=True, qualification_admitted=True, estimator_instance_id='native',
        estimator_gauge_generation=0, gravity_transform=np.eye(4).tolist(), authority_deadline_monotonic_s=103.)
    snapshot = dict(episode_id='episode', native_revision=9, diagnostics=dict(
        estimator_instance_id='native', estimator_gauge_generation=0, gravity_transform=np.eye(4)))
    runtime = dict(episode_id='episode', epoch_monotonic_s=100., clock_state='running',
        execution_state=None, planning_state=None, last_runtime_terminal=None)
    return CandidateOverlay(tmp_path), query, snapshot, runtime


def event(tmp_path, row):
    with (tmp_path/'method/joint-events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(monotonic_s=102., **row))+'\n')


def test_same_gauge_newer_gaussian_basis_conversion_and_preview_expiry(tmp_path):
    reader, query, snapshot, runtime = fixture(tmp_path)
    # Different Gaussian revision is valid; transform the full pose basis only.
    transform = np.eye(4); transform[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    snapshot['diagnostics']['gravity_transform'] = transform
    value = reader.poll(query, snapshot, runtime, 104.)
    assert value['state'] == 'evaluated_preview' and len(value['candidate_rows']) == 2
    assert 'authority expired' in value['reason']
    assert np.allclose(value['candidate_rows'][1]['target_pose_c2w_cv'], transform @ np.asarray(query['candidate_rows'][1]['target_pose_c2w_cv']))
    runtime['execution_state'] = dict(request_id='r1', command_id='c1', state='executing')
    value = reader.poll(query, snapshot, runtime, 106.)
    assert value['state'] == 'executing_target'
    assert [row['row_id'] for row in value['candidate_rows']] == [1]
    runtime['last_runtime_terminal'] = dict(type='command_completed', command_id='c1')
    assert reader.poll(query, snapshot, runtime, 107.)['candidate_rows'] == []
    assert reader.poll(query, snapshot, runtime, 108.)['candidate_rows'] == []


def test_new_round_and_closed_feedback_prevent_late_publication_revival(tmp_path):
    reader, query, snapshot, runtime = fixture(tmp_path)
    event(tmp_path, dict(event='room_catalog_begin', request_id='r1'))
    assert len(reader.poll(query, snapshot, runtime, 102.2)['candidate_rows']) == 2
    event(tmp_path, dict(event='room_catalog_begin', request_id='r2'))
    assert reader.poll(query, snapshot, runtime, 102.5)['candidate_rows'] == []
    event(tmp_path, dict(event='action_feedback', feedback=dict(event='command_rejected', request_id='r2')))
    query.update(request_id='r2', capture_sequence=2)
    assert reader.poll(query, snapshot, runtime, 103.)['candidate_rows'] == []


def test_no_map_initially_keeps_terminal_history_and_gauge_rejection(tmp_path):
    reader, query, snapshot, runtime = fixture(tmp_path)
    event(tmp_path, dict(event='room_catalog_begin', request_id='r1'))
    event(tmp_path, dict(event='action_feedback', feedback=dict(event='command_completed', request_id='r1')))
    reader.poll(query, None, runtime, 102.)
    assert reader.poll(query, snapshot, runtime, 103.)['candidate_rows'] == []
    query['request_id'] = 'r2'
    query['estimator_instance_id'] = 'other'
    reader.request = 'r2'
    assert reader.poll(query, snapshot, runtime, 103.)['state'] == 'unavailable'
    runtime['clock_state'] = 'deadline_reached'
    assert reader.poll(query, snapshot, runtime, 104.)['state'] == 'episode_ended'


def test_not_admitted_catalog_is_labelled_history_and_clears_without_execution(tmp_path):
    reader, query, snapshot, runtime = fixture(tmp_path)
    query.update(catalog_committed=False, qualification_admitted=False)
    result = reader.poll(query, snapshot, runtime, 102.)
    assert 'not admitted' in result['reason'] and len(result['candidate_rows']) == 2
    assert reader.poll(query, snapshot, runtime, 104.)['candidate_rows'] == []


def test_temporary_missing_map_does_not_renew_preview(tmp_path):
    reader, query, snapshot, runtime = fixture(tmp_path)
    assert reader.poll(query, snapshot, runtime, 102.)['candidate_rows']
    assert reader.poll(query, None, runtime, 103.)['candidate_rows'] == []
    assert reader.poll(query, snapshot, runtime, 104.)['candidate_rows'] == []


def test_query_read_failure_still_consumes_terminal_events(tmp_path):
    from types import SimpleNamespace
    from raum.visualization import GaussianDisplayReader
    overlay, query, snapshot, runtime = fixture(tmp_path)
    reader = object.__new__(GaussianDisplayReader)
    reader.candidates, reader.native = overlay, SimpleNamespace(_snapshot=snapshot)
    def broken():
        raise ValueError('broken pointer')
    reader.query = SimpleNamespace(poll=broken)
    event(tmp_path, dict(event='room_catalog_begin', request_id='r1'))
    event(tmp_path, dict(event='action_feedback', feedback=dict(event='command_completed', request_id='r1')))
    assert reader.poll_candidates(runtime, 102.)['state'] == 'unavailable'
    reader.query.poll = lambda: query
    assert reader.poll_candidates(runtime, 103.)['candidate_rows'] == []
