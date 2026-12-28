"""CPU-only contracts for same-KF perspective bundles, not image quality."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from raum.kf_renderability import KfViewReader, KfViewWriter, write_kf_view
from raum.map_display import _json, _parse, _sha
from raum.planning.evidence import EvidenceFrame, gravity_alignment
from test_gaussian_publication import PublicationFixture


def fixture_view(tmp_path, *, observed=True):
    fixture = PublicationFixture(tmp_path / 'native')
    def frames(rows):
        rows[-1]['uncertainty_observed'] = observed
        angle = .4
        rows[-1]['arrays']['pose_c2w_cv'][:3, :3] = [
            [1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    def surface(arrays):
        arrays['source_poses_w2c'][1] = [-1., 0., 0., -np.sin(.2), 0., 0., np.cos(.2)]
    receipt, _, _ = fixture.emit(frames_mutate=frames, arrays_mutate=surface,
        metadata_mutate=lambda m: m.update(estimated_gravity_direction=[0., -9.81, 0.]))
    snapshot = fixture.store().load(receipt['manifest_path'], receipt['manifest_sha256'])
    gravity = gravity_alignment(snapshot.metadata['estimated_gravity_direction'])
    frame = EvidenceFrame('b', 2., gravity @ snapshot.component('b', 'pose_c2w_cv'),
        snapshot.component('b', 'prepared_rgb'), snapshot.component('b', 'depth'),
        snapshot.component('b', 'static_weight'), observed, 1)
    evidence = SimpleNamespace(gravity_transform=gravity, intrinsics_px=snapshot.component('b', 'intrinsics_px'))
    rgb = np.full((2, 2, 3), [.1, .4, .9], dtype=np.float32)
    alpha = np.array([[0., .1], [1e-7, 1.]], dtype=np.float32)
    return snapshot, frame, evidence, rgb, alpha


def write(tmp_path, args):
    return write_kf_view(tmp_path / 'method', *args, epoch_monotonic_s=100., completed_monotonic_s=120.)


def update_manifest(tmp_path, edit):
    pointer_path = tmp_path / 'method/kf_renderability/latest.json'
    pointer = _parse(pointer_path.read_bytes())
    path = Path(pointer['manifest_path'])
    manifest = _parse(path.read_bytes())
    edit(manifest)
    path.write_bytes(_json(manifest))
    pointer['manifest_sha256'] = _sha(path.read_bytes())
    pointer_path.write_bytes(_json(pointer))


def test_real_same_kf_roundtrip_unknown_weights_full_pose_and_small_source_reads(tmp_path):
    args = fixture_view(tmp_path, observed=False)
    snapshot, frame, evidence, rgb, alpha = args
    receipt = write(tmp_path, args)
    # Reader needs no other KF pixel, depth or geometry data. Native JSON remains
    # the authenticated full inventory, but only the selected pose/K are loaded.
    for descriptor in snapshot.keyframes[0]['components'].values():
        Path(descriptor['path']).unlink()
    reader = KfViewReader(tmp_path)
    result = reader.poll()
    selected = result['selected_keyframe']
    assert selected['source_id'] == 'b' and selected['source_index'] == 8
    assert selected['selection'] == 'latest_completed_renderability_kf'
    assert selected['time_s'] == 2. and selected['native_revision'] == snapshot.revision
    assert selected['image_size'] == [2, 2]
    assert np.allclose(selected['pose_c2w_cv'], frame.pose_c2w_cv)
    assert abs(selected['native_pose_c2w_cv'][1][2]) > .3
    assert not selected['uncertainty_observed']  # present weights do not invent observation.
    assert np.array_equal(selected['rgb'], frame.rgb)
    assert np.array_equal(selected['static_weight'], frame.static_weight)
    assert result['valid_mask'].tolist() == [[False, True], [False, True]]
    assert result['metric_rgb'].dtype == np.uint8
    assert np.array_equal(result['metric_rgb'], np.rint(rgb * 255.).astype(np.uint8))
    assert result['history_stage'] == 'all_snapshot_keyframes_after_metric_replay'
    assert result['native_manifest_sha256'] == snapshot.manifest_sha256
    assert receipt['manifest_sha256'] and reader.poll() is result
    with pytest.raises(ValueError):
        result['metric_rgb'].setflags(write=True)


def test_two_immutable_generations_and_failure_does_not_replace_latest(tmp_path):
    args = fixture_view(tmp_path)
    first = write(tmp_path, args)
    for sequence in (2, 3, 4):
        receipt = write(tmp_path, args)
        assert receipt['capture_sequence'] == sequence
    root = tmp_path / 'method/kf_renderability'
    assert len(list(root.iterdir())) == 5
    assert not Path(first['manifest_path']).exists()
    pointer = (root / 'latest.json').read_bytes()
    with pytest.raises(ValueError, match='authenticated native'):
        write(tmp_path, (replace(args[0]), *args[1:]))
    bad_pose = args[1].pose_c2w_cv.copy()
    bad_pose[0, 3] += 1.
    with pytest.raises(ValueError, match='pose/time/calibration'):
        write(tmp_path, (args[0], replace(args[1], pose_c2w_cv=bad_pose), *args[2:]))
    with pytest.raises(ValueError, match='RGB/weight'):
        write(tmp_path, (args[0], replace(args[1], rgb=np.zeros_like(args[1].rgb)), *args[2:]))
    assert (root / 'latest.json').read_bytes() == pointer


@pytest.mark.parametrize('edit,match', [
    (lambda m: m['selected_keyframe'].update(source_id='a'), 'source index/time/components'),
    (lambda m: m['selected_keyframe']['pose_c2w_cv'][0].__setitem__(3, 123.), 'full pose/calibration'),
    (lambda m: m.update(estimator_gauge_generation=99), 'native identity'),
    (lambda m: m['selected_keyframe']['component_provenance']['prepared_rgb'].update(sha256='0'*64), 'source index/time/components'),
])
def test_reader_rejects_other_kf_pose_gauge_or_provenance(tmp_path, edit, match):
    write(tmp_path, fixture_view(tmp_path))
    update_manifest(tmp_path, edit)
    with pytest.raises(ValueError, match=match):
        KfViewReader(tmp_path).poll()


def test_bundle_pixels_are_bound_to_native_component_without_reloading_native_pixels(tmp_path):
    write(tmp_path, fixture_view(tmp_path))
    def alter_pixels(manifest):
        path = Path(manifest['payload']['path'])
        with np.load(BytesIO(path.read_bytes()), allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        arrays['rgb'][0, 0] = 0
        blob = BytesIO()
        np.savez(blob, **arrays)
        path.write_bytes(blob.getvalue())
        manifest['payload'].update(sha256=_sha(blob.getvalue()), bytes=len(blob.getvalue()))
    update_manifest(tmp_path, alter_pixels)
    with pytest.raises(ValueError, match='pixel content differs from native'):
        KfViewReader(tmp_path).poll()


def test_new_invalid_or_missing_pointer_clears_cached_view(tmp_path):
    receipt = write(tmp_path, fixture_view(tmp_path))
    reader = KfViewReader(tmp_path)
    assert reader.poll()
    latest = tmp_path / 'method/kf_renderability/latest.json'
    latest.write_bytes(b'{"schema":"invalid"}')
    with pytest.raises(ValueError):
        reader.poll()
    assert reader._cached is None and reader.status['state'] == 'error'
    latest.unlink()
    assert reader.poll() is None and reader.status['state'] == 'missing'


@pytest.mark.parametrize('observer,gaussian', [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize('debug', [False, True])
def test_unified_only_wires_genuine_kf_sink_for_gaussian_observer(observer, gaussian, debug, monkeypatch):
    from raum.policy.unified import RaumUnifiedAgent
    agent = object.__new__(RaumUnifiedAgent)
    agent._occupancy_resolution_m = None
    agent._observer_map_export = observer
    agent._observer_debug_recording = debug
    agent.config = dict(gaussian_surface=gaussian)
    agent.context = dict(epoch_monotonic_s=100., deadline_monotonic_s=400.)
    agent.stop, agent._display_cancelled = True, False
    options = agent._planning_map_options()
    assert ('kf_view_sink' in options) == (observer and gaussian and debug)
    assert agent._capture_kf_view(None, None, None, None, None, 120.) is None


def wait_for(predicate):
    deadline = time.monotonic()+3.
    while not predicate() and time.monotonic() < deadline:
        time.sleep(.005)
    assert predicate()


def test_latest_only_writer_owns_cpu_packet_and_never_writes_on_capture_thread(tmp_path, monkeypatch):
    import raum.kf_renderability as module
    args = fixture_view(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = module.write_kf_view
    call_count = 0
    def blocked(*values, **options):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            entered.set()
            assert release.wait(3.)
        return original(*values, **options)
    monkeypatch.setattr(module, 'write_kf_view', blocked)
    events = []
    writer = KfViewWriter(tmp_path/'method', episode_id='episode', epoch_monotonic_s=100., record=events.append)
    owner = threading.get_ident()
    try:
        assert not writer.thread.daemon
        assert writer.capture(*args, completed_monotonic_s=120.)
        assert entered.wait(2.)
        assert writer.capture(*args, completed_monotonic_s=121.)
        latest_rgb = np.full((2, 2, 3), .6, dtype=np.float32)
        assert writer.capture(*args[:3], latest_rgb, args[4], completed_monotonic_s=122.)
        latest_rgb[:] = 0.
        packet = writer.pending
        assert packet['snapshot'] is args[0]
        assert packet['evidence'] is not args[2]
        assert set(vars(packet['evidence'])) == {'gravity_transform', 'intrinsics_px'}
        assert set(vars(packet['frame'])) == {'source_id', 'time_s', 'pose_c2w_cv', 'rgb', 'static_weight', 'uncertainty_observed'}
        assert np.all(packet['rgb'] == np.float32(.6))
        with pytest.raises(ValueError):
            packet['frame'].rgb.setflags(write=True)
        assert writer.dropped == 1 and events == []
        assert not (tmp_path/'method/kf_renderability').exists()  # capture itself did no disk work.
        release.set()
        wait_for(lambda: writer.published == 2 and len(events) == 2)
        receipt = writer.close(time.monotonic()+2.)
        assert receipt['clean_exit'] and receipt['published'] == 2 and receipt['dropped'] == 1
        assert all(event['writer_thread'] != owner for event in events)
        assert all(event['writer_wall_s'] >= 0 and event['owner_copy_wall_s'] >= 0 for event in events)
        result = KfViewReader(tmp_path).poll()
        assert result['completed_monotonic_s'] == 122.
        assert np.all(result['metric_rgb'] == 153)
    finally:
        release.set()
        writer.close(time.monotonic()+2.)


def test_writer_error_is_recorded_and_next_packet_still_publishes(tmp_path, monkeypatch):
    import raum.kf_renderability as module
    args = fixture_view(tmp_path)
    original, calls = module.write_kf_view, []
    def fail_once(*values, **options):
        calls.append(True)
        if len(calls) == 1:
            raise OSError('bounded write fixture failure')
        return original(*values, **options)
    monkeypatch.setattr(module, 'write_kf_view', fail_once)
    events = []
    writer = KfViewWriter(tmp_path/'method', episode_id='episode', epoch_monotonic_s=100., record=events.append)
    try:
        assert writer.capture(*args, completed_monotonic_s=120.)
        wait_for(lambda: writer.errors == 1)
        assert writer.capture(*args, completed_monotonic_s=122.)
        wait_for(lambda: writer.published == 1)
        receipt = writer.close(time.monotonic()+2.)
        assert receipt['clean_exit'] and receipt['errors'] == 1 and receipt['published'] == 1
        assert 'bounded write fixture failure' in receipt['error']
        assert [event['event'] for event in events] == [
            'kf_renderability_display_write_error', 'kf_renderability_display_published']
    finally:
        writer.close(time.monotonic()+2.)


def test_writer_deadline_returns_bounded_and_stopped_active_packet_cannot_publish(tmp_path, monkeypatch):
    import raum.kf_renderability as module
    args = fixture_view(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = module.write_kf_view
    def blocked(*values, **options):
        entered.set()
        assert release.wait(3.)
        return original(*values, **options)
    monkeypatch.setattr(module, 'write_kf_view', blocked)
    writer = KfViewWriter(tmp_path/'method', episode_id='episode', epoch_monotonic_s=100.)
    try:
        assert writer.capture(*args, completed_monotonic_s=120.)
        assert entered.wait(2.)
        assert writer.capture(*args, completed_monotonic_s=121.)
        began = time.monotonic()
        receipt = writer.close(began)
        assert time.monotonic()-began < .5
        assert receipt['writer_alive'] and not receipt['clean_exit'] and receipt['dropped'] == 1
        assert writer.pending is None and not writer.capture(*args, completed_monotonic_s=122.)
        release.set()
        receipt = writer.close(time.monotonic()+2.)
        assert receipt['clean_exit'] and receipt['published'] == 0 and receipt['errors'] == 0
        assert not (tmp_path/'method/kf_renderability/latest.json').exists()
        assert not list((tmp_path/'method/kf_renderability').iterdir())
    finally:
        release.set()
        writer.close(time.monotonic()+2.)


@pytest.mark.parametrize('failure', [None, 'kf', 'cache'])
def test_unified_closes_admission_before_join_and_always_releases_other_owners(monkeypatch, failure):
    from raum.policy.unified import RaumUnifiedAgent, RaumCurrentPoseAgent
    agent = object.__new__(RaumUnifiedAgent)
    agent.planner_owner = None
    agent._display_lock = threading.Lock()
    agent._display_cancelled = False
    agent._cleanup_deadline_monotonic_s = time.monotonic()+3.
    agent.config = dict(gaussian_surface=True)
    order, events, deadlines = [], [], []
    agent._record = events.append
    class Owner:
        def __init__(self, name):
            self.name = name
        def stop_admission(self):
            assert agent._display_lock.locked()
            order.append('stop:'+self.name)
        def close(self, deadline_monotonic_s):
            assert agent._display_cancelled and not agent._display_lock.locked()
            order.append('close:'+self.name)
            deadlines.append(deadline_monotonic_s)
            if self.name == 'cache' and failure == 'cache':
                raise TimeoutError('cache fixture deadline')
            return dict(clean_exit=not (self.name == 'kf' and failure == 'kf'))
    agent._kf_view_writer = Owner('kf')
    agent._query_display_writer = Owner('query')
    agent._display_writer = Owner('map')
    agent.maps = Owner('cache')
    monkeypatch.setattr(RaumCurrentPoseAgent, 'close_planning', lambda self: order.append('base'))
    if failure is None:
        agent.close_planning()
    else:
        with pytest.raises(RuntimeError if failure == 'kf' else TimeoutError):
            agent.close_planning()
    assert order == ['stop:kf', 'close:kf', 'close:query', 'close:map', 'close:cache', 'base']
    assert deadlines == [agent._cleanup_deadline_monotonic_s]*4
    assert events[0]['event'] == 'kf_view_writer_closed'
    assert events[1]['event'] == 'query_display_writer_closed'
