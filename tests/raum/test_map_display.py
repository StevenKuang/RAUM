"""CPU stand-ins establish display interfaces, never native map quality/speed."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from raum.map_display import (MapDisplayReader, MapDisplayWriter,
    capture_committed_map, _frozen, _json, _sha)


def fixture_map(tmp_path, *, episode='episode-a', host=True):
    epoch = time.monotonic()-10.
    method = tmp_path / 'method'
    method.mkdir(exist_ok=True)
    source = dict(episode_id=episode, revision=7, current_pose_time_s=2.,
        schema='raum_joint_components_v1', finite_state_status=True, metric_initialized=True,
        estimator_world_gauge='native_estimated_world_no_GT_orientation')
    source_path = method / 'native-source.json'
    source_path.write_bytes(_json(source))
    snapshot = SimpleNamespace(episode_id=episode, revision=7, metadata=source,
        manifest_path=str(source_path), manifest_sha256=_sha(source_path.read_bytes()),
        geometry_signature='a'*64)
    pose = np.eye(4)
    angle = .6  # full roll retained; never reduce the pose to yaw.
    pose[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    pose[:3, 3] = [.1, .15, .2]
    deadline = time.monotonic()+20.
    source.update(current_pose_c2w_cv=pose.tolist(), estimated_gravity_direction=[0., 0., -1.])
    source_path.write_bytes(_json(source))
    snapshot.manifest_sha256 = _sha(source_path.read_bytes())
    voxel = SimpleNamespace(voxel_centers=np.array([[.1+i*.2, .15, .2] for i in range(6)]),
        size=np.array([.2, .3, .4]), bbox=np.array([[0., 0., 0.], [1.2, .3, .4]]),
        occ_mask=np.array([1, 0, 0, 0, 0, 0], dtype=bool),
        free_mask=np.array([0, 1, 0, 0, 0, 0], dtype=bool),
        unexplored_mask=np.array([0, 0, 0, 1, 1, 0], dtype=bool),
        valid_mask=np.array([1, 1, 1, 1, 1, 0], dtype=bool),
        # Allowance does not make the third voxel observed free.
        robot_space=np.ones(6, dtype=bool))
    evidence = SimpleNamespace(voxel_map=voxel,
        hash_map=SimpleNamespace(points=np.array([[.025+i*.05, .025, .025] for i in range(5)]), voxel_size=.05),
        current_pose=pose, current_pose_time_s=3., gravity_transform=np.eye(4))
    pin = None
    if host:
        body = dict(episode_id=episode, host_revision=11, native_manifest_sha256=snapshot.manifest_sha256,
            pose_context=dict(host_revision=11, native_revision=7, native_manifest_path=str(source_path),
                native_manifest_sha256=snapshot.manifest_sha256, geometry_signature='a'*64,
                T_world_camera=pose.tolist(), time_s=3.),
            received_context=dict(epoch_monotonic_s=epoch, deadline_monotonic_s=deadline))
        path = method / 'host.json'
        path.write_bytes(_json(body))
        pin = SimpleNamespace(host_revision=11, manifest_path=str(path), manifest_sha256=_sha(path.read_bytes()))
    maps = SimpleNamespace(committed_snapshot=snapshot, current_pose_pin=pin,
                         planning_context=lambda: (snapshot, evidence, {}))
    capture = capture_committed_map(maps, episode_id=episode, capture_sequence=1,
        epoch_monotonic_s=epoch, deadline_monotonic_s=deadline, max_points=2)
    return maps, capture, epoch


def publish(tmp_path, capture, epoch):
    writer = MapDisplayWriter(tmp_path / 'method', episode_id=capture['manifest']['episode_id'],
        epoch_monotonic_s=epoch, deadline_monotonic_s=capture['manifest']['episode_deadline_monotonic_s'])
    writer._write(capture)  # synchronous disk operation only; worker stays idle.
    return writer


def close(writer):
    return writer.close(deadline_monotonic_s=time.monotonic()+2.)


def mutate_manifest(root, edit):
    pointer_path = root / 'method/r3con_display/latest.json'
    pointer = json.loads(pointer_path.read_bytes())
    manifest_path = Path(pointer['manifest_path'])
    manifest = json.loads(manifest_path.read_bytes())
    edit(manifest)
    manifest_path.write_bytes(_json(manifest))
    pointer['manifest_sha256'] = _sha(manifest_path.read_bytes())
    pointer_path.write_bytes(_json(pointer))


def test_owned_capture_native_masks_actual_size_full_roll_and_host_pin(tmp_path):
    maps, capture, _ = fixture_map(tmp_path)
    m, arrays = capture['manifest'], capture['arrays']
    assert m['counts'] == dict(occupied=1, free=1, ambiguous=1, unobserved=2,
        invalid=1, raw_occupied=1, raw_free=1, total=6, surface=5)
    assert m['shown_counts']['surface'] == 2
    assert m['truncated_counts']['surface'] == 3
    assert m['voxel_size'] == [.2, .3, .4]
    assert m['native_revision'] == 7 and m['host_pose_revision'] == 11
    assert m['source_time_s'] == 3. and m['geometry_time_s'] == 2.
    assert m['current_cell_state'] == dict(classification='occupied', occupied=True)
    assert abs(m['current_pose'][1][2]) > .5
    before = arrays['occupied_xyz'].copy()
    maps.planning_context()[1].voxel_map.voxel_centers[:] = 999
    assert np.array_equal(arrays['occupied_xyz'], before)
    with pytest.raises(ValueError):
        arrays['occupied_xyz'].setflags(write=True)


def test_no_commit_or_wrong_episode_never_capture(tmp_path):
    maps, _, epoch = fixture_map(tmp_path)
    maps.committed_snapshot = None
    with pytest.raises(ValueError, match='committed'):
        capture_committed_map(maps, episode_id='episode-a', capture_sequence=2,
            epoch_monotonic_s=epoch, deadline_monotonic_s=time.monotonic()+1.)


def test_roundtrip_cached_map_and_bounded_files(tmp_path):
    _, capture, epoch = fixture_map(tmp_path)
    writer = publish(tmp_path, capture, epoch)
    try:
        reader = MapDisplayReader(tmp_path)
        decoded = reader.poll()
        assert decoded['native_revision'] == 7 and decoded['host_pose_revision'] == 11
        assert decoded['arrays']['occupied_xyz'].shape == (1, 3)
        assert reader.poll() is decoded
        assert reader.status['state'] == 'ready' and reader.status['age_s'] > 0
        for sequence in (2, 3, 4):
            capture['manifest']['capture_sequence'] = sequence
            writer._write(capture)
            assert reader.poll()['capture_sequence'] == sequence
        assert len(list(writer.root.iterdir())) == 5  # latest plus two pairs
    finally:
        assert close(writer)['clean_exit']


def test_tampered_new_pointer_clears_cached_geometry(tmp_path):
    _, capture, epoch = fixture_map(tmp_path)
    writer = publish(tmp_path, capture, epoch)
    try:
        reader = MapDisplayReader(tmp_path)
        assert reader.poll()
        writer.root.joinpath('latest.json').write_text('{"schema":"bad"}')
        with pytest.raises(ValueError):
            reader.poll()
        assert reader._cached is None and reader.status['state'] == 'error'
        writer.root.joinpath('latest.json').unlink()
        assert reader.poll() is None
    finally:
        close(writer)


@pytest.mark.parametrize('kind', ['hash', 'path', 'episode', 'native', 'host', 'rotation', 'bounds', 'origin'])
def test_reader_rejects_corrupt_or_cross_identity(tmp_path, kind):
    _, capture, epoch = fixture_map(tmp_path)
    writer = publish(tmp_path, capture, epoch)
    try:
        def edit(m):
            if kind == 'hash': m['payload']['sha256'] = '0'*64
            if kind == 'path': m['payload']['path'] = '/tmp/escaped.npz'
            if kind == 'episode': m['episode_id'] = 'other'
            if kind == 'native': m['native_revision'] = 8
            if kind == 'host': m['host_pose_revision'] = 12
            if kind == 'rotation': m['current_pose'][0][0] = 2.
            if kind == 'bounds': m['voxel_bounds'][1][0] = .15
            if kind == 'origin': m['origin'] = 'gt-substitute'
        mutate_manifest(tmp_path, edit)
        with pytest.raises(ValueError):
            MapDisplayReader(tmp_path).poll()
    finally:
        close(writer)


def test_source_tamper_and_cross_episode_regression(tmp_path):
    _, capture, epoch = fixture_map(tmp_path)
    writer = publish(tmp_path, capture, epoch)
    try:
        reader = MapDisplayReader(tmp_path)
        assert reader.poll()
        capture['manifest']['capture_sequence'] = 2
        Path(capture['manifest']['source_manifest_path']).write_text('{}')
        writer._write(capture)
        with pytest.raises(ValueError, match='source SHA256'):
            reader.poll()
        assert reader._cached is None
    finally:
        close(writer)


def test_latest_only_queue_stop_and_no_publish_after_close(tmp_path):
    _, capture, epoch = fixture_map(tmp_path)
    entered, release = threading.Event(), threading.Event()
    writer = MapDisplayWriter(tmp_path / 'method', episode_id='episode-a',
        epoch_monotonic_s=epoch, deadline_monotonic_s=capture['manifest']['episode_deadline_monotonic_s'])
    original = writer._write
    seen = []
    def blocked(item):
        seen.append(item['manifest']['capture_sequence'])
        entered.set()
        release.wait(2.)
        original(item)
    writer._write = blocked
    assert writer.submit(capture)
    assert entered.wait(1.)
    for sequence in (2, 3, 4):
        item = dict(capture, manifest=dict(capture['manifest'], capture_sequence=sequence))
        assert writer.submit(item)
    assert writer.pending['manifest']['capture_sequence'] == 4
    receipt = writer.close(deadline_monotonic_s=time.monotonic())
    assert receipt['writer_alive'] and not receipt['clean_exit']
    assert writer.pending is None and writer.dropped == 3
    release.set()
    writer.thread.join(2.)
    assert not writer.thread.is_alive()
    assert not writer.root.joinpath('latest.json').exists()
    assert not list(writer.root.iterdir())
    assert seen == [1]


def test_cutoff_during_disk_write_discards_and_records_error(tmp_path):
    _, capture, epoch = fixture_map(tmp_path)
    now = [time.monotonic()]
    writer = MapDisplayWriter(tmp_path / 'method', episode_id='episode-a',
        epoch_monotonic_s=epoch, deadline_monotonic_s=now[0]+1., clock=lambda: now[0])
    atomic = writer._atomic
    def expire(path, blob):
        atomic(path, blob)
        now[0] += 2.
    writer._atomic = expire
    try:
        writer._write(capture)
        assert not writer.root.joinpath('latest.json').exists()
        assert writer.dropped == 1
        assert not list(writer.root.iterdir())
    finally:
        close(writer)


def test_capture_deadline_discards_after_owned_copy(tmp_path):
    maps, _, epoch = fixture_map(tmp_path)
    times = iter([1., 3.])
    with pytest.raises(TimeoutError):
        capture_committed_map(maps, episode_id='episode-a', capture_sequence=2,
            epoch_monotonic_s=epoch, deadline_monotonic_s=2., clock=lambda: next(times))


def test_offline_origin_preserved_with_optional_empty_surface(tmp_path):
    _, capture, epoch = fixture_map(tmp_path, host=False)
    capture['manifest'].update(origin='offline_native_occupancy_replay', capture_mode='recorded-native-replay')
    capture['manifest']['display_deadline_monotonic_s'] = time.monotonic()+20.
    capture['manifest']['source_time_s'] = capture['manifest']['geometry_time_s']
    capture['arrays']['surface_xyz'] = _frozen(np.empty((0, 3)))
    for key in ('counts', 'shown_counts', 'truncated_counts'):
        capture['manifest'][key]['surface'] = 0
    writer = publish(tmp_path, capture, epoch)
    try:
        decoded = MapDisplayReader(tmp_path).poll()
        assert decoded['origin'] == 'offline_native_occupancy_replay'
        assert decoded['arrays']['surface_xyz'].shape == (0, 3)
    finally:
        close(writer)


@pytest.mark.parametrize('change', ['source_time_s', 'pose_translation', 'gravity_rotation', 'cell_state'])
def test_reader_rejects_valid_se3_but_false_source_semantics(tmp_path, change):
    _, capture, epoch = fixture_map(tmp_path)
    writer = publish(tmp_path, capture, epoch)
    try:
        def edit(m):
            if change == 'source_time_s': m['source_time_s'] = 2.5
            if change == 'pose_translation': m['current_pose'][0][3] += .2
            if change == 'gravity_rotation': m['gravity_transform'] = m['current_pose']
            if change == 'cell_state': m['current_cell_state'] = dict(classification='free', occupied=False)
        mutate_manifest(tmp_path, edit)
        with pytest.raises(ValueError):
            MapDisplayReader(tmp_path).poll()
    finally:
        close(writer)


def test_offline_replay_can_follow_original_cutoff_but_live_cannot(tmp_path):
    _, capture, epoch = fixture_map(tmp_path, host=False)
    capture['manifest'].update(origin='offline_native_occupancy_replay', capture_mode='recorded-native-replay',
        display_deadline_monotonic_s=time.monotonic()+20.,
        episode_deadline_monotonic_s=epoch+5., source_time_s=2.)
    writer = MapDisplayWriter(tmp_path / 'method', episode_id='episode-a', epoch_monotonic_s=epoch,
        deadline_monotonic_s=capture['manifest']['display_deadline_monotonic_s'])
    try:
        writer._write(capture)
        reader = MapDisplayReader(tmp_path)
        value = reader.poll()
        assert value['available_monotonic_s'] > value['episode_deadline_monotonic_s']
        assert value['availability_scope'] == 'observer_observed_after_pointer_read'
        assert reader.status['origin'] == 'offline_native_occupancy_replay'
        mutate_manifest(tmp_path, lambda m: m.update(origin='committed_runtime_map', capture_mode='live'))
        with pytest.raises(ValueError):
            MapDisplayReader(tmp_path).poll()
    finally:
        close(writer)


def test_submit_detaches_metadata_and_rejects_aliases_or_wrong_clock(tmp_path):
    _, capture, epoch = fixture_map(tmp_path)
    writer = MapDisplayWriter(tmp_path / 'method', episode_id='episode-a', epoch_monotonic_s=epoch,
        deadline_monotonic_s=capture['manifest']['episode_deadline_monotonic_s'])
    try:
        with writer.condition:
            assert writer.submit(capture)
            capture['manifest']['current_pose'][0][3] = 44.
            assert writer.pending['manifest']['current_pose'][0][3] != 44.
            writer.pending = None
        wrong = dict(capture, manifest=dict(capture['manifest'], epoch_monotonic_s=epoch+1.))
        with pytest.raises(ValueError, match='clock'):
            writer.submit(wrong)
        alias = np.zeros((2, 3), dtype=np.float32)
        alias.setflags(write=False)  # readonly alone is insufficient: owner still has backing buffer.
        capture['arrays']['surface_xyz'] = alias
        with pytest.raises(ValueError, match='CPU schema|bytes-backed'):
            writer.submit(capture)
    finally:
        close(writer)


def unified_agent(monkeypatch, tmp_path):
    from raum.policy import unified
    def init(self, **options):
        self.received_options = options
        self.config = dict(output_dir=str(tmp_path / 'method'), episode_id='episode-a')
        self.context = dict(epoch_monotonic_s=time.monotonic()-10., deadline_monotonic_s=time.monotonic()+20.)
        self.stop = False
        self.planner_owner = threading.get_ident()
        self.records = []
        self._record = self.records.append
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, '__init__', init)
    return unified.RaumUnifiedAgent(observer_map_export=True)


def test_unified_optional_failure_keeps_successful_map_and_original_deadline(monkeypatch, tmp_path):
    import raum.map_display as display
    from raum.policy import unified
    agent = unified_agent(monkeypatch, tmp_path)
    assert 'observer_map_export' not in agent.received_options
    result = dict(committed=True)
    seen = []
    def update(self, snapshot, deadline_monotonic_s):
        seen.append(deadline_monotonic_s)
        return result
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, '_update_planning_map', update)
    class Writer:
        def __init__(self, *args, **kwargs): pass
    monkeypatch.setattr(display, 'MapDisplayWriter', Writer)
    def fail(*args, **kwargs):
        raise ValueError('fixture optional copy error')
    monkeypatch.setattr(display, 'capture_committed_map', fail)
    deadline = time.monotonic()+1.
    assert agent._update_planning_map(SimpleNamespace(revision=7), deadline) is result
    assert seen == [deadline]
    assert agent.records[-1]['committed_map_preserved']
    # Throttle consumes no second optional copy and does not change map update.
    assert agent._update_planning_map(SimpleNamespace(revision=7), deadline) is result
    assert len(agent.records) == 1 and seen == [deadline, deadline]


def test_unified_stalled_cleanup_raises_after_native_planner_cleanup(monkeypatch, tmp_path):
    from raum.policy import unified
    agent = unified_agent(monkeypatch, tmp_path)
    closed = []
    agent._cleanup_deadline_monotonic_s = time.monotonic()
    agent._display_writer = SimpleNamespace(close=lambda **kwargs: dict(clean_exit=False))
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, 'close_planning', lambda self: closed.append(True))
    with pytest.raises(RuntimeError, match='cleanup deadline'):
        agent.close_planning()
    assert closed == [True]


def test_unified_cancel_signals_writer_and_never_starts_new_capture(monkeypatch, tmp_path):
    from raum.policy import unified
    agent = unified_agent(monkeypatch, tmp_path)
    events = []
    agent._display_writer = SimpleNamespace(stop_admission=lambda: events.append('display_stop'))
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, 'cancel_streaming',
        lambda self, reason, **kwargs: events.append('inherited_cancel'))
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, '_update_planning_map',
        lambda self, snapshot, deadline_monotonic_s: dict(committed=True))
    agent.cancel_streaming()
    assert events == ['display_stop', 'inherited_cancel']
    assert agent._update_planning_map(SimpleNamespace(revision=7), time.monotonic()+1.) == dict(committed=True)
    assert not agent.records


def test_failed_setup_with_no_planner_owner_can_close(monkeypatch, tmp_path):
    from raum.policy import unified
    agent = unified_agent(monkeypatch, tmp_path)
    agent.planner_owner = None
    closed = []
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, 'close_planning', lambda self: closed.append(True))
    agent.close_planning()
    assert closed == [True]
