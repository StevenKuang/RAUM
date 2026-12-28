"""Offline Gaussian replay contracts; all fixtures are genuine CPU publications."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raum.map_display import _json, _parse, _sha
from raum.replay_reader import ReplayGaussianReader, TimedBundleProvider
from test_kf_renderability import fixture_view, write
from test_map_diagnostics import emit
from test_query_display import capture_fixture, publish


def clock(now=130., epoch=100.):
    return SimpleNamespace(now_monotonic_s=now, epoch=epoch, generation=0,
                           cursor_s=now-epoch)


def test_native_pin_does_not_poll_and_future_host_is_hidden(tmp_path, monkeypatch):
    _, _, _, publication, _, _ = emit(tmp_path)
    timer = clock(111.)
    reader = ReplayGaussianReader(tmp_path, timer)
    def forbidden(*args, **kwargs):
        raise AssertionError('offline reader must not poll native ledger')
    monkeypatch.setattr(reader.native, 'poll', forbidden)
    monkeypatch.setattr(reader.native.observer, 'poll', forbidden)
    assert reader.poll_publication(publication) is None
    timer.now_monotonic_s = 112.
    result = reader.poll_publication(publication, episode_id='episode')
    assert result['native_revision'] == 1
    assert len(result['diagnostics']['centers']) <= 50000
    assert result['kf_renderability'] is None
    assert 'history unavailable' in result['kf_view_status']['reason']
    with pytest.raises(ValueError, match='cursor-pinned'):
        reader.poll()
    assert reader.poll_candidates({}, 999999.)['candidate_rows'] == []


def test_backward_seek_rebuilds_native_guard_and_every_bundle_reader(tmp_path):
    _, fixture, _, first, body, _ = emit(tmp_path)
    second_receipt, _, _ = fixture.emit()
    second_body = deepcopy(body)
    native = fixture.store().load(second_receipt['manifest_path'], second_receipt['manifest_sha256'])
    second_body.update(host_revision=2, native_manifest_path=second_receipt['manifest_path'],
                       native_manifest_sha256=second_receipt['manifest_sha256'])
    second_body['pose_context'].update(native_revision=2,
        native_manifest_sha256=second_receipt['manifest_sha256'], geometry_signature=native.geometry_signature)
    path = tmp_path / 'second.json'
    path.write_bytes(_json(second_body))
    second = deepcopy(first)
    second['state_ref'].update(revision=2, payload_ref=str(path), published_monotonic_s=125.)
    second['payload_sha256'] = _sha(path.read_bytes())
    timer = clock()
    reader = ReplayGaussianReader(tmp_path, timer)
    assert reader.poll_publication(second)['native_revision'] == 2
    old = (reader.native, reader.query.reader, reader.kf_views.reader, reader.measurements.reader)
    timer.generation += 1
    timer.now_monotonic_s = 112.
    assert reader.poll_publication(first)['native_revision'] == 1
    new = (reader.native, reader.query.reader, reader.kf_views.reader, reader.measurements.reader)
    assert all(a is not b for a, b in zip(old, new))
    assert reader._renderability_cache is None


def test_query_ready_time_not_final_pointer_or_capture_time(tmp_path):
    _, capture = capture_fixture(tmp_path, selected=False)
    writer = publish(tmp_path, capture)
    try:
        root = writer.root
        path = next(root.glob('query-*.json'))
        first = _parse(path.read_bytes())
        ready = first['payload_ready_monotonic_s']
        capture['manifest']['capture_sequence'] = 2
        writer._write(capture)
        paths = sorted(root.glob('query-*.json'))
        second_path = next(p for p in paths if p != path)
        second = _parse(second_path.read_bytes())
        second['payload_ready_monotonic_s'] = ready + 10.
        second_path.write_bytes(_json(second))
        # A poisoned final pointer is irrelevant to historical replay.
        (root / 'latest.json').write_bytes(b'invalid final pointer')
        timer = clock(ready-.01, epoch=10.)
        provider = TimedBundleProvider(tmp_path, timer, kind='query')
        assert provider.poll() is None
        timer.now_monotonic_s = ready
        assert provider.poll()['capture_sequence'] == 1
        timer.now_monotonic_s = ready+9.
        assert provider.poll()['capture_sequence'] == 1
        timer.now_monotonic_s = ready+10.
        assert provider.poll()['capture_sequence'] == 2
    finally:
        writer.close()


@pytest.mark.parametrize('corruption', ['manifest', 'payload', 'native'])
def test_query_original_hash_guards_reject_tamper(tmp_path, corruption):
    _, capture = capture_fixture(tmp_path, selected=False)
    writer = publish(tmp_path, capture)
    try:
        path = next(writer.root.glob('query-*.json'))
        manifest = _parse(path.read_bytes())
        provider = TimedBundleProvider(tmp_path,
            clock(manifest['payload_ready_monotonic_s']+1., epoch=10.), kind='query')
        victim = path if corruption == 'manifest' else Path(
            manifest['payload']['path'] if corruption == 'payload' else manifest['native_manifest_path'])
        victim.write_bytes(victim.read_bytes()+b' ')
        with pytest.raises(ValueError, match='SHA256|size mismatch'):
            provider.poll()
        assert provider._cached is None and provider.status['state'] == 'error'
    finally:
        writer.close()


def test_kf_needs_real_publication_receipt_and_never_borrows_future(tmp_path):
    receipt = write(tmp_path, fixture_view(tmp_path))
    timer = clock(130.)  # completed=120, actually published=140
    assert TimedBundleProvider(tmp_path, timer, kind='kf').poll() is None
    events = tmp_path / 'method/joint-events.jsonl'
    events.write_bytes(_json(dict(event='kf_renderability_display_published',
        manifest_path=receipt['manifest_path'], manifest_sha256=receipt['manifest_sha256'],
        monotonic_s=140.))+b'\n')
    (tmp_path / 'method/kf_renderability/latest.json').write_bytes(b'irrelevant final pointer')
    provider = TimedBundleProvider(tmp_path, timer, kind='kf')
    assert provider.poll() is None
    timer.now_monotonic_s = 140.
    result = provider.poll()
    assert result['available'] and result['selected_keyframe']['source_id'] == 'b'
    assert abs(np.asarray(result['selected_keyframe']['pose_c2w_cv'])[1, 2]) > .3
    # Deleting a retained bundle leaves history missing, never synthesized.
    Path(receipt['manifest_path']).unlink()
    assert TimedBundleProvider(tmp_path, timer, kind='kf').poll() is None


def test_kf_published_manifest_sha_is_independent_of_current_bytes(tmp_path):
    receipt = write(tmp_path, fixture_view(tmp_path))
    (tmp_path / 'method/joint-events.jsonl').write_bytes(_json(dict(
        event='kf_renderability_display_published', manifest_path=receipt['manifest_path'],
        manifest_sha256=receipt['manifest_sha256'], monotonic_s=140.))+b'\n')
    path = Path(receipt['manifest_path'])
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError, match='SHA256'):
        TimedBundleProvider(tmp_path, clock(150.), kind='kf').poll()


def candidate_recording(tmp_path, events=None):
    """Real authenticated catalog payload, plus a CPU display snapshot gauge."""
    from test_query_display import complete_candidate_fixture
    from raum.query_display import _capture
    args = complete_candidate_fixture(tmp_path)
    capture = _capture(*args, episode_id='episode-a', epoch=10., sequence=1)
    writer = publish(tmp_path, capture)
    path = next(writer.root.glob('query-*.json'))
    manifest = _parse(path.read_bytes())
    ready = manifest['payload_ready_monotonic_s']
    rows = [] if events is None else events(ready)
    (tmp_path / 'method/joint-events.jsonl').write_bytes(b''.join(_json(row)+b'\n' for row in rows))
    timer = clock(ready, epoch=10.)
    timer.duration_s = ready + 100. - timer.epoch
    reader = ReplayGaussianReader(tmp_path, timer)
    gravity = np.eye(4)
    gravity[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    snapshot = dict(episode_id='episode-a', native_revision=9, diagnostics=dict(
        estimator_instance_id=manifest['estimator_instance_id'],
        estimator_gauge_generation=manifest['estimator_gauge_generation'], gravity_transform=gravity))
    reader.native._snapshot = snapshot
    runtime = dict(episode_id='episode-a', epoch_monotonic_s=10.,
        clock_state='OFFLINE REPLAY paused', episode_duration_s=timer.duration_s,
        planning_state=None, execution_state=None, last_runtime_terminal=None)
    return reader, timer, snapshot, runtime, manifest, writer


def move_cursor(timer, now):
    timer.now_monotonic_s = now
    timer.cursor_s = now-timer.epoch


def test_recorded_candidates_future_event_exclusion_and_seek_reset(tmp_path):
    def events(ready):
        return [dict(event='room_catalog_begin', request_id='request-1', monotonic_s=ready-.1),
                dict(event='room_catalog_end', request_id='request-1', success=True, monotonic_s=ready-.05),
                dict(event='action_feedback', monotonic_s=ready+.5,
                     feedback=dict(event='command_completed', request_id='request-1')),
                dict(event='room_catalog_begin', request_id='future-round', monotonic_s=ready+1.)]
    reader, timer, snapshot, runtime, manifest, writer = candidate_recording(tmp_path, events)
    try:
        ready = manifest['payload_ready_monotonic_s']
        move_cursor(timer, ready+.2)
        value = reader.poll_candidates(runtime, 1e20)
        assert value['state'] == 'evaluated_preview' and len(value['candidate_rows']) == 2
        assert reader.candidates.request == 'request-1'
        move_cursor(timer, ready+.6)
        assert reader.poll_candidates(runtime, -1)['candidate_rows'] == []
        assert reader.candidates.request == 'request-1'  # future round not yet consumed
        move_cursor(timer, ready+1.1)
        assert reader.poll_candidates(runtime, -1)['candidate_rows'] == []
        assert reader.candidates.request == 'future-round'
        previous = reader.candidates
        timer.generation += 1
        move_cursor(timer, ready+.2)
        reader._sync_generation()
        reader.native._snapshot = snapshot
        assert reader.candidates is not previous
        assert reader.poll_candidates(runtime, -1)['candidate_rows']
        assert 'request-1' not in reader.candidates.closed
    finally:
        writer.close()


def test_recorded_preview_origin_does_not_restart_after_late_first_poll_or_seek(tmp_path):
    reader, timer, snapshot, runtime, manifest, writer = candidate_recording(tmp_path)
    try:
        ready = manifest['payload_ready_monotonic_s']
        move_cursor(timer, ready+5.)
        assert reader.poll_candidates(runtime, 0)['candidate_rows'] == []
        assert reader.candidates.preview_at == ready
        timer.generation += 1
        move_cursor(timer, ready+3.)
        reader._sync_generation()
        reader.native._snapshot = snapshot
        assert reader.poll_candidates(runtime, 0)['candidate_rows'] == []
        timer.generation += 1
        move_cursor(timer, ready+.2)
        reader._sync_generation()
        reader.native._snapshot = snapshot
        value = reader.poll_candidates(runtime, 0)
        assert value['candidate_rows'] and value['state'] == 'evaluated_preview'
        move_cursor(timer, ready+1.6)
        assert reader.poll_candidates(runtime, 0)['candidate_rows'] == []
        runtime['execution_state'] = dict(request_id='request-1', state='executing')
        value = reader.poll_candidates(runtime, 0)
        assert value['state'] == 'executing_target'
        assert [row['row_id'] for row in value['candidate_rows']] == [1]
    finally:
        writer.close()


def test_recorded_candidate_full_se3_gauge_conversion_pause_and_episode_end(tmp_path):
    reader, timer, snapshot, runtime, manifest, writer = candidate_recording(tmp_path)
    try:
        ready = manifest['payload_ready_monotonic_s']
        move_cursor(timer, ready+.1)
        value = reader.poll_candidates(runtime, 1e20)
        pose = np.asarray(manifest['candidate_rows'][1]['target_pose_c2w_cv'])
        assert abs(pose[1, 2]) > .3  # real retained roll
        expected = snapshot['diagnostics']['gravity_transform'] @ np.linalg.inv(manifest['gravity_transform']) @ pose
        np.testing.assert_allclose(value['candidate_rows'][1]['target_pose_c2w_cv'], expected)
        assert value['candidate_rows'] and runtime['clock_state'].endswith('paused')
        snapshot['diagnostics']['estimator_gauge_generation'] += 1
        assert reader.poll_candidates(runtime, 0)['state'] == 'unavailable'
        move_cursor(timer, timer.epoch+timer.duration_s)
        assert reader.poll_candidates(runtime, 0)['state'] == 'episode_ended'
    finally:
        writer.close()


def test_recorded_candidate_missing_early_query_and_hash_failure_still_consume_events(tmp_path):
    reader, timer, snapshot, runtime, manifest, writer = candidate_recording(tmp_path,
        lambda ready: [dict(event='room_catalog_begin', request_id='request-1', monotonic_s=ready-.2),
                       dict(event='action_feedback', monotonic_s=ready+.2,
                            feedback=dict(event='command_rejected', request_id='request-1'))])
    try:
        ready = manifest['payload_ready_monotonic_s']
        move_cursor(timer, ready-.1)
        assert reader.poll_candidates(runtime, 0)['state'] == 'unavailable'
        assert reader.candidates.request == 'request-1'
        path = next(writer.root.glob('query-*.json'))
        path.write_bytes(path.read_bytes()+b' ')
        move_cursor(timer, ready+.3)
        value = reader.poll_candidates(runtime, 0)
        assert value['state'] == 'unavailable' and not value['candidate_rows']
        assert 'request-1' in reader.candidates.closed
        assert 'SHA256' in value['reason']
    finally:
        writer.close()


def test_candidate_lifecycle_input_is_bounded_and_drops_missing_timestamps(tmp_path, monkeypatch):
    from raum import replay_reader
    root = tmp_path / 'method'
    root.mkdir()
    path = root / 'joint-events.jsonl'
    path.write_bytes(b''.join(_json(row)+b'\n' for row in [
        dict(event='room_catalog_begin', request_id='old', monotonic_s=9.),
        dict(event='room_catalog_begin', request_id='valid', monotonic_s=11.),
        dict(event='room_catalog_begin', request_id='missing'),
        dict(event='room_catalog_end', monotonic_s=12., error=['invalid']),
        dict(event='action_feedback', monotonic_s=12., feedback='bad'),
        dict(event='unknown', monotonic_s=12.),
    ]))
    records, stats = replay_reader._candidate_history(tmp_path, clock(12., epoch=10.))
    assert [row['request_id'] for _, row in records] == ['valid']
    assert stats['missing_timestamp'] == 1 and stats['malformed'] == 2
    monkeypatch.setattr(replay_reader, 'MAX_CANDIDATE_EVENT_BYTES', 10)
    with pytest.raises(ValueError, match='size bound'):
        replay_reader._candidate_history(tmp_path, clock())
    monkeypatch.setattr(replay_reader, 'MAX_CANDIDATE_EVENT_BYTES', 1024)
    monkeypatch.setattr(replay_reader, 'MAX_CANDIDATE_EVENT_ROWS', 1)
    with pytest.raises(ValueError, match='row bound'):
        replay_reader._candidate_history(tmp_path, clock())
