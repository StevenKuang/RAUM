"""reactive-depth child process and host client.

- offer() never blocks and never raises; overflow of the bounded FIFO sets failed_backpressure (counted);
- latest-only RGB with drop counts; lossless IMU, commits and plans;
- the real child process end to end on CPU (test-only synthetic depth backend): setup receipt, causal frames
  that pass validate_reactive_frame through the host's own expectation, the decision pin, close.json,
  ring/verdict archive and /dev/shm unlink, archived frames re-validating;
- a privileged offer fails the stream (no frame published after it);
- GPU smoke (opt-in, RAUM_REACTIVE_GPU_SMOKE=1): MoGe-2 spawn with its guards, one frame end to end, close
  and archive.
"""
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from activebench.configuration import expand_text
from raum.reactive import contract as C
from raum.reactive import client as RC
from raum.reactive import stream_process as SP

REPO = Path(__file__).resolve().parents[2]
CAMERA = dict(width=640, height=480, fx=415.69219381653056, fy=415.69219381653056, cx=319.5, cy=239.5)
CALIBRATION = dict(synthesis='causal_delayed_centered_v2', imu_is_si_seconds=True, frequency_hz=100,
                   T_camera_body=np.eye(4).tolist(), gravity_world_m_s2=[0., -9.81, 0.],
                   config=dict(frequency=100., gyroscope_noise_density=2e-4, accelerometer_noise_density=2e-3),
                   intrinsics_px=[415.69219381653056, 415.69219381653056, 319.5, 239.5])
NATIVE_PID = 31337


def png_bytes(seed, shape=(480, 640)):
    import cv2
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, (shape[0] // 8, shape[1] // 8, 3), dtype=np.uint8)
    image = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    ok, blob = cv2.imencode('.png', image)
    assert ok
    return blob.tobytes()


def imu_rows(first_tick, last_tick):
    ticks = np.arange(first_tick, last_tick + 1)
    rows = np.zeros((len(ticks), 7))
    rows[:, 0] = ticks / 100
    rows[:, 1] = 0.05                      # slow yaw about the camera x axis
    rows[:, 5] = -9.81
    return rows


class Episode:
    """A synthetic causal sensor stream: 10 Hz packets with RGB PNGs and continuous 100 Hz IMU rows."""

    def __init__(self, root, episode_id, epoch, startup_without_imu=False, imu=None):
        self.root, self.episode_id, self.epoch = Path(root), episode_id, epoch
        (self.root / 'stream').mkdir(parents=True, exist_ok=True)
        self.last_tick = -1
        self.startup_without_imu = startup_without_imu   # recorded runs: packet 0 at ~3 ms carries no IMU row
        self.imu = imu_rows if imu is None else imu

    def packet(self, seq, *, rgb=True, **obs_overrides):
        t = 0.1 * seq + 0.005 if self.startup_without_imu else 0.1 * (seq + 1)
        last = int(math.floor(t * 100 + 1e-9)) - 1
        rows = self.imu(self.last_tick + 1, last)
        self.last_tick = last
        rgb_path = ''
        if rgb:
            path = self.root / 'stream' / ('frame_%05d.png' % seq)
            path.write_bytes(png_bytes(seq))
            rgb_path = str(path)
        imu = copy.deepcopy(CALIBRATION)
        imu.pop('intrinsics_px')
        observation = dict(pose=None, time=t, step=seq, rgb_path=rgb_path or None, depth_path=None,
                           intrinsics=copy.deepcopy(CAMERA), task=None, stream_frames=[], action_candidates=[],
                           imu_samples=rows.tolist(), imu_calibration=imu)
        observation.update(obs_overrides)
        return dict(schema='activebench_sensor_packet_v1', sequence=seq, measurement_time_s=t,
                    availability_monotonic_s=self.epoch + t + 0.03, calibration_id='cal0', rgb_ref=rgb_path,
                    imu_ref='imu:%d' % seq, controller_anchor_id='sensor-%d' % seq, motion_generation=0,
                    packet_id='%s:sensor:%d' % (self.episode_id, seq), observation=observation)


def write_commit(root, revision, *, episode_id, epoch, source_time, input_time, completed):
    """A frontend commit + 67 x 50 sidecar exactly as the native publishes (canonical JSON, owned root)."""
    root.mkdir(parents=True, exist_ok=True)
    pose = np.eye(4, dtype=np.float32).astype(np.float64)
    pose[:3, 3] = np.asarray((0.1, -0.2, 0.3), np.float32)
    commit = dict(schema=C.FRONTEND_COMMIT_SCHEMA, policy=C.FRONTEND_COMMIT_POLICY, boundary=C.FRONTEND_BOUNDARIES[0],
                  episode_id=episode_id, native_child_pid=NATIVE_PID,
                  estimator_instance_id='%s:native:%d' % (episode_id, NATIVE_PID), estimator_gauge_generation=0,
                  commit_revision=revision, target_joint_revision=revision + 3, input_source_id='stream:000004',
                  input_source_index=4, input_time_s=input_time, input_rgb_sha256='1' * 64, source_id='stream:000003',
                  source_index=3, source_time_s=source_time, source_rgb_sha256='2' * 64, keyframe_slot=7,
                  retained_keyframe_count=8, imu_count=int(input_time * 100), imu_end_s=round(input_time, 2),
                  imu_sha256='3' * 64, calibration_sha256='4' * 64, metric_initialized=True, inertial_ba_steps=12,
                  finite_state_status=True, finite_state_scope='all_retained_poses_velocities_biases',
                  T_world_camera=pose.tolist(), velocity_world_body_m_s=[0.25, 0., -0.125],
                  gyro_bias_body_rad_s=[0.001953125, 0., 0.], acc_bias_body_m_s2=[0.0625, 0., 0.],
                  gravity_world_m_s2=[0., -9.81, 0.], state_storage_dtype='float32', cpu_completed_monotonic_s=completed)
    w, h = 67, 50
    arrays = dict(pose_c2w_cv=pose.astype(np.float32), prepared_rgb=np.zeros((h, w, 3), np.uint8),
                  depth=np.full((h, w), 2., np.float32), depth_valid=np.ones((h, w), bool),
                  static_weight=np.ones((h, w), np.float32),
                  intrinsics_px=np.asarray([43.5, 43.3, 33.4, 24.9], np.float32))
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    data = stream.getvalue()
    sidecar = root / ('%08d.local.npz' % revision)
    sidecar.write_bytes(data)
    commit['local_observation'] = dict(
        schema='activebench_frontend_local_observation_v1', path=str(sidecar), sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data), image_size=[w, h], prepared_image_size=[w * 8, h * 8],
        depth_kind='native_video_inverse_disparity_camera_z', depth_validity_policy='strict_positive_v1',
        depth_metric=True, rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
        uncertainty_observed=False,
        arrays={k: dict(dtype=v.dtype.str, shape=list(v.shape), sha256=hashlib.sha256(v.tobytes()).hexdigest())
                for k, v in arrays.items()},
        cpu_capture_started_monotonic_s=completed - 0.01, cpu_capture_completed_monotonic_s=completed - 0.008,
        persistence_started_monotonic_s=completed - 0.006, persistence_completed_monotonic_s=completed - 0.004)
    blob = C.canonical_json(commit)
    path = root / ('%08d.json' % revision)
    path.write_bytes(blob)
    return dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest(), commit_revision=revision), commit


def wait_for(predicate, timeout=20., period=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(period)
    return False


# -------------------------------------------------------------------------------------------------
# In-process: mailbox and client FIFO
# -------------------------------------------------------------------------------------------------

def test_latest_mailbox_keeps_only_the_newest_rgb_and_counts_replacements():
    box = SP.LatestMailbox()
    assert box.put('a') is None
    assert box.put('b') == 'a'          # replaced: a counted drop
    assert box.put('c') == 'b'
    assert box.take(0.01) == 'c' and box.take(0.01) is None
    assert (box.puts, box.replaced, box.taken) == (3, 2, 1)
    box.put('d')
    box.close()
    assert box.take(0.01) == 'd'        # close drains what is there
    assert box.take(0.01) is None and box.closed
    assert box.put('e') == 'e'          # closed: never accepted


def _episode_client(tmp_path, **kw):
    client = RC.ReactiveClient(episode_id='ep-unit', receipt_dir=tmp_path / 'receipts', shm_root=tmp_path / 'shm', **kw)
    with client._cond:
        client._state, client._admitting = 'episode', True
    return client


def test_offer_never_blocks_or_raises_and_overflow_sets_failed_backpressure(tmp_path):
    """A child that never reads stdin: the pipe fills, the sender blocks, offers stay O(1) until the bounded
    FIFO overflows; then failed_backpressure is set (counted), later offers return False, nothing raises."""
    records = []
    client = _episode_client(tmp_path, max_pending=64, record=records.append)
    stalled = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL)
    try:
        client.process, client._stdin = stalled, stalled.stdin
        client._start_state_flusher()       # spawn() starts it; the sender itself blocks on the stalled pipe
        client._sender = threading.Thread(target=client._send_loop, daemon=True)
        client._sender.start()
        episode = Episode(tmp_path / 'ep', 'ep-unit', 1000.)
        big = episode.packet(0, rgb=False)
        big['observation']['imu_samples'] = imu_rows(0, 3000).tolist()     # ~300 KB per line: fills the pipe fast
        results, durations = [], []
        for i in range(400):
            started = time.perf_counter()
            results.append(client.offer(big))
            durations.append(time.perf_counter() - started)
        assert False in results and results[0] is True
        assert client.state == 'failed_backpressure'
        assert client.counts['refused_backpressure'] >= 1 and client.counts['enqueued'] <= 64 + 2
        assert max(durations) < 0.01, max(durations)       # never blocked on the stalled pipe
        # Malformed input never raises either.
        assert client.offer(None) is False and client.offer(object()) is False
        # Lossless kinds are refused (counted), never silently dropped, after the FIFO failed.
        assert client.plan_ended(plan_id='p1', end_s=0.5, cause='command_completed') is False
        assert client.counts['plan_errors'] == 1
        assert wait_for(lambda: any(r.get('state') == 'failed_backpressure' for r in records), 5.)
    finally:
        stalled.kill()
        stalled.wait()
        with client._cond:
            client._stdin = None
            client._state = 'closed'
            client._cond.notify_all()


def test_offer_numbering_follows_the_joint_rgb_count_and_imu_only_packets(tmp_path):
    client = _episode_client(tmp_path)
    episode = Episode(tmp_path / 'ep', 'ep-unit', 1000.)
    packets = [episode.packet(0), episode.packet(1, rgb=False), episode.packet(2), episode.packet(3)]
    for p in packets:
        assert client.offer(p, host_ack_monotonic_s=1000. + p['measurement_time_s'] + 0.05)
    items = list(client._queue)
    assert [item[0] for item in items] == ['record'] * 4     # built at offer time (S5)
    records = [item[1] for item in items]
    assert [r['source_id'] for r in records] == ['stream:000000', None, 'stream:000001', 'stream:000002']
    # Exactly what make_offer_record builds from the packet with the joint numbering (rgb_index = RGB count before).
    for p, r, index in zip(packets, records, (0, 1, 1, 2)):
        expected = C.make_offer_record(p, episode_id='ep-unit', rgb_index=index,
                                       host_ack_monotonic_s=1000. + p['measurement_time_s'] + 0.05)
        assert C.encode_message(r) == C.encode_message(expected)
    # IMU rows of every packet are carried (lossless), including the IMU-only packet.
    assert all(len(r['imu_samples']) > 0 for r in records)


def test_cancel_stops_admission_without_io(tmp_path):
    client = _episode_client(tmp_path)
    episode = Episode(tmp_path / 'ep', 'ep-unit', 1000.)
    client.cancel('runtime close')
    assert client.state == 'cancelled' and client.offer(episode.packet(0)) is False
    assert client.counts['refused_not_admitting'] == 1


# -------------------------------------------------------------------------------------------------
# The real child on CPU (synthetic test-only depth backend)
# -------------------------------------------------------------------------------------------------

def settings(**overrides):
    values = dict(depth_backend='synthetic_test_only_v1', allow_test_backend=True, pose_provider=SP.STANDIN_POSE,
                  scale_provider=SP.STANDIN_SCALE, warmup=1, health_period_s=0.2, n_slots=8, bank_frames=4)
    values.update(overrides)
    return values


def spawn_child(tmp_path, episode_id, *, epoch, records, rgb_timing_policy='uniform_10hz_v1', begin=True,
                **overrides):
    """``epoch`` may be a callable evaluated right before begin_episode (a stream that starts 'now', so verdict
    freshness, which counts the frame's exposure age (C4), is meaningful)."""
    client = RC.ReactiveClient(episode_id=episode_id, receipt_dir=tmp_path / 'method/reactive_stream',
                               shm_root=tmp_path / 'shm', record=records.append)
    setup = client.spawn(settings(**overrides), timeout_s=60.)
    commit_root = tmp_path / 'commits'
    commit_root.mkdir(parents=True, exist_ok=True)
    epoch = epoch() if callable(epoch) else epoch
    client.test_epoch = epoch
    if begin:
        begin_episode(client, epoch, commit_root, rgb_timing_policy)
    return client, setup, commit_root


def begin_episode(client, epoch, commit_root, rgb_timing_policy='uniform_10hz_v1'):
    return client.begin_episode(epoch_monotonic_s=epoch, deadline_monotonic_s=epoch + 300., calibration_ids={'cal0'},
                                camera_intrinsics=CAMERA, initial_calibration=CALIBRATION, max_duration_s=300.,
                                commit_root=commit_root, rgb_timing_policy=rgb_timing_policy)


def test_child_end_to_end_publishes_causal_frames_archives_and_unlinks(tmp_path):
    records = []
    epoch = time.monotonic() - 20.0          # the recorded-like stream lies in the past: causal and fast
    episode_id = 'ep-e2e'
    client, setup, commit_root = spawn_child(tmp_path, episode_id, epoch=epoch, records=records)
    try:
        assert setup['depth_backend'] == 'synthetic_test_only_v1'
        receipt_dir = tmp_path / 'method/reactive_stream'
        setup_json = json.loads((receipt_dir / 'setup.json').read_text())
        assert setup_json['setup_identity'] == setup['setup_identity']
        assert setup_json['guards']['manifest_sources'] == 'matched'
        assert setup_json['providers'] == dict(pose=SP.STANDIN_POSE, scale=SP.STANDIN_SCALE, verdict=None)
        assert Path(setup['ring_path']).parent == tmp_path / 'shm' / episode_id / 'reactive'
        episode = Episode(tmp_path / 'ep', episode_id, epoch)
        n = 20
        for seq in range(n):
            p = episode.packet(seq, rgb=seq != 7)          # one IMU-only packet: IMU stays lossless
            assert client.offer(p)
            if seq == 5:     # the first metric commit (no frame is published before it)
                ref, record = write_commit(commit_root, 1, episode_id=episode_id, epoch=epoch, source_time=0.4,
                                           input_time=0.5, completed=epoch + 0.8)
                assert client.commit(ref, record)
            time.sleep(0.01)
        assert wait_for(lambda: client.read_head() is not None and client.read_head().revision >= 5)
        expectation = client.expectation()
        pin = client.decision_pin()
        bank = C.pin_bank(client.ring, pin, expectation=expectation, commits=None)
        assert bank.available and bank.head_revision == pin['head_revision']
        newest = bank.newest
        assert newest.occupancy_only                       # the stand-in scale never certifies FREE
        assert newest.header['pose']['base_commit_revision'] == 1
        assert newest.header['scale']['commit_revision'] == 1
        assert client.read_verdict() is None                # no verdict provider: nothing written
        assert client.verdict_status(plan_id='p', max_age_s=0.25)[0] == 'missing'
        stats = client.stats_due()
        assert stats['event'] == 'reactive_offer_stats' and client.stats_due() is None
    finally:
        receipt = client.close(time.monotonic() + 20.)
    assert receipt['clean_exit'], receipt
    close = json.loads((receipt_dir / 'close.json').read_text())
    counts = close['counts']
    assert counts['offers_received'] == counts['offers_accepted'] == n        # lossless FIFO, every IMU row
    assert counts['rgb_offers'] == n - 1 and counts['commits_accepted'] == 1
    published = counts['frames_published']
    assert published >= 5 and published + sum(close['drops'].values()) == n - 1   # every RGB published or a counted drop
    assert close['drops'].get('scale_unavailable', 0) + close['drops'].get('pose_unavailable', 0) >= 1
    assert close['shm']['archived'] and close['shm']['head_matches'] and close['shm']['unlinked']
    assert not (tmp_path / 'shm' / episode_id / 'reactive').exists()
    assert receipt['shm']['shm_dir_absent']
    # frames.jsonl has one line per published frame; frames.bin re-validates frame by frame.
    lines = [json.loads(l) for l in (receipt_dir / 'frames.jsonl').read_text().splitlines()]
    assert [l['revision'] for l in lines] == list(range(1, published + 1))
    layout = C.slot_layout()
    blob = (receipt_dir / 'frames.bin').read_bytes()
    assert len(blob) == published * (layout.slot_size - 16) and close['archive']['frames_written'] == published
    assert hashlib.sha256(blob).hexdigest() == close['archive']['frames_sha256']
    previous = None
    for i, line in enumerate(lines):
        body = blob[i * (layout.slot_size - 16):(i + 1) * (layout.slot_size - 16)]
        length = int.from_bytes(body[:4], 'little')
        raw = C.RawFrame(revision=line['revision'], slot=-1, header=json.loads(body[8:8 + length]), body=body,
                         layout=layout)
        frame = C.validate_reactive_frame(raw, expectation=expectation,
                                          consumption_monotonic_s=line['header']['clocks']['published_monotonic_s'],
                                          previous_revision=previous)
        previous = frame.revision
        assert raw.header == line['header']
    ring = C.ReactiveRing.open_file(receipt_dir / 'ring.bin')
    try:
        assert ring.read_head().revision == published
    finally:
        ring.close()
    health = [json.loads(l) for l in (receipt_dir / 'health.jsonl').read_text().splitlines()]
    assert any(h.get('event') == 'health' for h in health)
    assert any(h.get('event') == 'mode_change' and h['mode'] in ('N', 'C', 'S1') for h in health)
    scale_lines = [json.loads(l) for l in (receipt_dir / 'scale.jsonl').read_text().splitlines()]
    assert len(scale_lines) >= published and all(s['status'] == 'accepted' for s in scale_lines)
    pre_commit = [json.loads(l) for l in (receipt_dir / 'drops.jsonl').read_text().splitlines()]
    assert any(d['reason'] == 'pose_unavailable' and d['detail'] == 'no_commit' for d in pre_commit)
    events = [r.get('event') for r in records]
    assert 'reactive_stream_setup' in events and 'reactive_stream_closed' in events


def test_child_with_the_odometry_chain_and_scale_tracker_adapters(tmp_path):
    """The production pose (reactive/odometry.py) and scale (reactive/scale.py) modules inside the real child:
    frames carry chain poses re-seeded at the commit, re-posed frames become validated pose overlays, and
    every frame passes the host-side validator."""
    records = []
    epoch = time.monotonic() - 20.0
    episode_id = 'ep-adapters'
    client, setup, commit_root = spawn_child(tmp_path, episode_id, epoch=epoch, records=records,
                                             pose_provider=SP.ODOMETRY_POSE, scale_provider=SP.TRACKER_SCALE,
                                             rgb_timing_policy='actual_exposure_bracketed_v1')
    receipt_dir = tmp_path / 'method/reactive_stream'
    try:
        episode = Episode(tmp_path / 'ep', episode_id, epoch, startup_without_imu=True)
        for seq in range(16):
            assert client.offer(episode.packet(seq))
            if seq in (5, 11):
                rev = 1 if seq == 5 else 2
                ref, record = write_commit(commit_root, rev, episode_id=episode_id, epoch=epoch,
                                           source_time=0.4 if rev == 1 else 1.0, input_time=0.5 if rev == 1 else 1.1,
                                           completed=epoch + (0.8 if rev == 1 else 1.4))
                assert client.commit(ref, record)
            time.sleep(0.02)
        assert wait_for(lambda: client.read_head() is not None and client.read_head().revision >= 6)
        time.sleep(0.3)
        bank = C.pin_bank(client.ring, client.decision_pin(), expectation=client.expectation())
        assert bank.newest.header['pose']['base_commit_revision'] == 2
        assert bank.newest.header['scale']['method'] in ('s3_ba_reprojection_v1', 'relative_chain_v1', 'occupancy_only')
    finally:
        receipt = client.close(time.monotonic() + 20.)
    assert receipt['clean_exit'], receipt
    setup_json = json.loads((receipt_dir / 'setup.json').read_text())
    assert setup_json['providers']['pose'] == SP.ODOMETRY_POSE and setup_json['providers']['scale'] == SP.TRACKER_SCALE
    assert 'src/raum/reactive/odometry.py' in setup_json['source_sha256_at_start']
    close = json.loads((receipt_dir / 'close.json').read_text())
    assert close['providers'] == dict(pose=SP.ODOMETRY_POSE, scale=SP.TRACKER_SCALE, verdict=None)
    poses = [json.loads(l) for l in (receipt_dir / 'poses.jsonl').read_text().splitlines()]
    assert [p['reseed']['status'] for p in poses] == ['first', 'seeded']
    assert close['counts']['overlays_written'] >= 1 and close['counts']['overlays_written'] == sum(
        len(p['overlays']) for p in poses)
    scale_lines = [json.loads(l) for l in (receipt_dir / 'scale.jsonl').read_text().splitlines()]
    assert all(s['status'] == 'accepted' and 'guard_status' in s for s in scale_lines)


def test_plans_reach_t4_and_the_verdict_slot_is_read_o1_by_the_host(tmp_path):
    """Lossless plan references reach T4, which pins the bank and writes the verdict slot; the host reads it
    as 'current' for the running plan and 'mismatched_plan' for another; an ended plan (other than a hover hold) is
    not judged any more (rerun 1b: F1 judged an expired plan for 88 s)."""
    records = []
    episode_id = 'ep-verdict'
    client, _, commit_root = spawn_child(tmp_path, episode_id, epoch=lambda: time.monotonic() - 1.5, records=records,
                                         verdict_provider=SP.TEST_VERDICT, verdict_options=dict(verdict='ok'))
    epoch = client.test_epoch
    receipt_dir = tmp_path / 'method/reactive_stream'
    try:
        episode = Episode(tmp_path / 'ep', episode_id, epoch)
        ref, record = write_commit(commit_root, 1, episode_id=episode_id, epoch=epoch, source_time=0.1,
                                   input_time=0.2, completed=epoch + 0.5)
        for seq in range(8):
            client.offer(episode.packet(seq))
            if seq == 2:
                client.commit(ref, record)
            time.sleep(0.03)        # RGB is latest-only in the child: paced offers are each published
        assert wait_for(lambda: client.read_head().revision >= 3)
        current = np.eye(4)
        step = np.eye(4)
        step[2, 3] = 0.4
        assert client.plan_started(plan_id='plan-1', anchor_id='sensor-6', reference_time_s=0.7, motion_generation=0,
                                   started_s=0.75, current_c2w_cv=current,
                                   timed_world=[dict(t=0., c2w=current.tolist()), dict(t=0.8, c2w=step.tolist())])
        assert wait_for(lambda: client.verdict_status(plan_id='plan-1', max_age_s=5.)[0] == 'current', 10.)
        status, verdict = client.verdict_status(plan_id='plan-1', max_age_s=5.)
        assert verdict['verdict'] == 'ok' and verdict['frames_used'] >= 1 and verdict['revision'] >= 3
        assert client.verdict_status(plan_id='plan-2', max_age_s=5.)[0] == 'mismatched_plan'
        assert client.plan_ended(plan_id='plan-1', end_s=0.8, cause='command_completed')
        assert not client.plan_started(plan_id='bad', anchor_id='sensor-6', reference_time_s=0.7, motion_generation=0,
                                       started_s=0.1, current_c2w_cv=current,     # starts before its anchor
                                       timed_world=[dict(t=0., c2w=current.tolist())])
        assert client.counts['plan_errors'] == 1
        time.sleep(0.4)
    finally:
        receipt = client.close(time.monotonic() + 20.)
    assert receipt['clean_exit'], receipt
    close = json.loads((receipt_dir / 'close.json').read_text())
    assert close['counts']['plans_accepted'] == 1 and close['counts']['plan_ends'] == 1
    verdicts = [json.loads(l) for l in (receipt_dir / 'verdicts.jsonl').read_text().splitlines()]
    assert len(verdicts) >= 1 and {v['plan_id'] for v in verdicts} == {'plan-1'}
    assert close['counts']['verdicts_written'] == len(verdicts)


def test_unknown_or_non_package_providers_are_refused_at_begin(tmp_path):
    for i, spec in enumerate(('no_such_provider', 'os:system')):
        client = RC.ReactiveClient(episode_id='ep-prov%d' % i, receipt_dir=tmp_path / ('r%d' % i),
                                   shm_root=tmp_path / 'shm')
        try:
            client.spawn(settings(verdict_provider=spec), timeout_s=60.)
            commit_root = tmp_path / ('c%d' % i)
            commit_root.mkdir()
            with pytest.raises(RC.ReactiveClientError, match='provider'):
                client.begin_episode(epoch_monotonic_s=time.monotonic() - 1.,
                                     deadline_monotonic_s=time.monotonic() + 299., calibration_ids={'cal0'},
                                     camera_intrinsics=CAMERA, initial_calibration=CALIBRATION, max_duration_s=300.,
                                     commit_root=commit_root)
        finally:
            client.close(time.monotonic() + 10., raise_on_dirty=False)


def test_a_privileged_offer_fails_the_stream_and_nothing_is_published_after_it(tmp_path):
    records = []
    epoch = time.monotonic() - 20.0
    episode_id = 'ep-priv'
    client, _, commit_root = spawn_child(tmp_path, episode_id, epoch=epoch, records=records)
    try:
        episode = Episode(tmp_path / 'ep', episode_id, epoch)
        ref, record = write_commit(commit_root, 1, episode_id=episode_id, epoch=epoch, source_time=0.1,
                                   input_time=0.2, completed=epoch + 0.5)
        for seq in range(6):
            client.offer(episode.packet(seq))
            if seq == 2:
                client.commit(ref, record)
        assert wait_for(lambda: client.read_head().revision >= 1)
        leaked = episode.packet(6, pose=np.eye(4).tolist())      # an evaluator pose in the observation
        client.offer(leaked)
        assert wait_for(lambda: client.state == 'failed', 10.)
        head = client.read_head().revision
        for seq in range(7, 10):
            client.offer(episode.packet(seq))      # refused at the client: the stream failed
        time.sleep(0.3)
        assert client.read_head().revision == head
        assert any(r.get('event') == 'reactive_stream_failure' and r['code'] == 'offer_privilege' for r in records)
    finally:
        receipt = client.close(time.monotonic() + 20., raise_on_dirty=False)
    assert not receipt['clean_exit'] and receipt['child_receipt']['failed']['code'] == 'offer_privilege'
    assert receipt['shm']['shm_dir_absent']


def test_setup_refuses_the_test_backend_without_explicit_permission_and_never_overwrites(tmp_path):
    client = RC.ReactiveClient(episode_id='ep-refuse', receipt_dir=tmp_path / 'r', shm_root=tmp_path / 'shm')
    with pytest.raises(RC.ReactiveClientError, match='allow_test_backend'):
        client.spawn(settings(allow_test_backend=False), timeout_s=60.)
    client.close(time.monotonic() + 10., raise_on_dirty=False)
    (tmp_path / 'r2').mkdir()
    (tmp_path / 'r2' / 'frames.jsonl').write_text('')
    other = RC.ReactiveClient(episode_id='ep-refuse2', receipt_dir=tmp_path / 'r2', shm_root=tmp_path / 'shm')
    with pytest.raises(RC.ReactiveClientError, match='never overwrite'):
        other.spawn(settings(), timeout_s=60.)
    other.close(time.monotonic() + 10., raise_on_dirty=False)


# -------------------------------------------------------------------------------------------------
# Rerun 1 (review S3, S4, S5, C1, C2, L10): client ordering and snapshots
# -------------------------------------------------------------------------------------------------

def test_a_refused_offer_never_advances_the_rgb_numbering(tmp_path):
    """S4: before spawn (idle) and after a terminal state an offer is refused and the joint numbering is not shifted."""
    client = RC.ReactiveClient(episode_id='ep-unit', receipt_dir=tmp_path / 'receipts', shm_root=tmp_path / 'shm')
    episode = Episode(tmp_path / 'ep', 'ep-unit', 1000.)
    assert client.offer(episode.packet(0)) is False and client._rgb_index == 0
    assert client.counts['refused_not_admitting'] == 1
    with client._cond:
        client._state, client._admitting = 'episode', True
    assert client.offer(episode.packet(0)) and client._rgb_index == 1
    assert client._queue[-1][1]['source_id'] == 'stream:000000'
    client.cancel('test')
    assert client.offer(episode.packet(1)) is False and client._rgb_index == 1


def test_offer_snapshots_the_record_at_offer_time_and_is_fast(tmp_path):
    """S5: the record is built and its mutable parts copied at offer time: mutating or reusing the packet (list or
    array IMU, intrinsics, IMU calibration, top-level fields) after offer() returns changes nothing that is sent."""
    client = _episode_client(tmp_path)
    episode = Episode(tmp_path / 'ep', 'ep-unit', 1000.)
    packet = episode.packet(0)
    packet['observation']['imu_samples'] = np.asarray(packet['observation']['imu_samples'])      # an array this time
    expected = C.encode_message(C.make_offer_record(copy.deepcopy(packet), episode_id='ep-unit', rgb_index=0,
                                                    host_ack_monotonic_s=1000.2))
    assert client.offer(packet, host_ack_monotonic_s=1000.2)
    packet['observation']['imu_samples'][0, 1] = 99.
    packet['observation']['intrinsics']['fx'] = 1.
    packet['observation']['imu_calibration']['config']['gyroscope_noise_density'] = 5.
    packet['measurement_time_s'], packet['rgb_ref'] = 77., '/elsewhere.png'
    second = episode.packet(1)
    expected_second = C.encode_message(C.make_offer_record(copy.deepcopy(second), episode_id='ep-unit', rgb_index=1,
                                                           host_ack_monotonic_s=1000.3))
    assert client.offer(second, host_ack_monotonic_s=1000.3)
    second['observation']['imu_samples'][0][1] = 42.                                             # a list this time
    second['observation']['imu_samples'].append([9.] * 7)
    records = [item[1] for item in client._queue]
    assert C.encode_message(records[0]) == expected and C.encode_message(records[1]) == expected_second
    # Caller-thread cost (10 IMU rows, the recorded packet size): measured, reported in the stats.
    for seq in range(2, 402):
        client.offer(episode.packet(seq))
        if len(client._queue) > 200:
            client._queue.clear()
    stats = client.stats()['offer_s']
    assert stats['n'] >= 400 and stats['p90'] < 1e-3, stats


def test_the_sender_is_woken_by_every_offer_with_the_state_flusher_running(tmp_path):
    """Regression (found in the CPU F0b dry run): the state flusher must not share the sender's condition, or an
    offer's notify() can wake the flusher and leave the offer queued until the next one (~one packet period)."""
    client = _episode_client(tmp_path)
    read_fd, write_fd = os.pipe()
    drained = []
    drain = threading.Thread(target=lambda: drained.extend(iter(lambda: os.read(read_fd, 1 << 16), b'')), daemon=True)
    drain.start()
    stdin = os.fdopen(write_fd, 'wb')
    try:
        client._stdin = stdin
        client._start_state_flusher()
        client._sender = threading.Thread(target=client._send_loop, daemon=True)
        client._sender.start()
        episode = Episode(tmp_path / 'ep', 'ep-unit', 1000.)
        with client._cond:
            client._set_state('cancelled', 'state record for the flusher')   # the flusher is awake and waiting
            client._state, client._admitting = 'episode', True
        for seq in range(24):
            assert client.offer(episode.packet(seq))
            time.sleep(0.02)
        assert wait_for(lambda: client.counts['sent'] == 24, 5.)
        lag = client.stats()['offer_to_sent_s']
        assert lag['n'] == 24 and lag['p90'] < 0.01, lag
    finally:
        with client._cond:
            client._state = 'closed'
            client._stdin = None
            client._cond.notify_all()
        client._state_wakeup.set()
        stdin.close()
        drain.join(5.)
        os.close(read_fd)


def test_offers_before_and_during_begin_episode_keep_order_and_start_at_sequence_zero(tmp_path):
    """S4: offers between spawn and begin_episode are buffered in order and released behind the begin message;
    offers racing with begin_episode (a host thread) are admitted behind it. The child accepts every offer from
    sequence 0 with continuous RGB numbering (the first pass failed the whole stream here)."""
    records = []
    client, _, commit_root = spawn_child(tmp_path, 'ep-buffer', epoch=time.monotonic() - 20., records=records,
                                         begin=False)
    episode = Episode(tmp_path / 'ep', 'ep-buffer', client.test_epoch)
    receipt_dir = tmp_path / 'method/reactive_stream'
    try:
        for seq in range(3):
            assert client.offer(episode.packet(seq))
        assert client.counts['buffered_pre_episode'] == 3 and not client._queue
        packets = [episode.packet(seq) for seq in range(3, 12)]
        racing = threading.Thread(target=lambda: [(client.offer(p), time.sleep(0.004)) for p in packets])
        racing.start()                                   # the host's sensor thread keeps offering meanwhile
        begin_episode(client, client.test_epoch, commit_root)
        racing.join()
        assert client.counts['released_pre_episode'] >= 3
        ref, record = write_commit(commit_root, 1, episode_id='ep-buffer', epoch=client.test_epoch, source_time=0.1,
                                   input_time=0.2, completed=client.test_epoch + 0.5)
        assert client.commit(ref, record)
        for seq in range(12, 16):
            assert client.offer(episode.packet(seq))
            time.sleep(0.02)
        assert wait_for(lambda: client.read_head() is not None and client.read_head().revision >= 1)
    finally:
        receipt = client.close(time.monotonic() + 20.)
    assert receipt['clean_exit'], receipt
    close = json.loads((receipt_dir / 'close.json').read_text())
    assert close['failed'] is None
    assert close['counts']['offers_received'] == close['counts']['offers_accepted'] == 16 == client.counts['enqueued']
    assert close['counts']['commits_accepted'] == 1
    sources = [json.loads(l)['header']['identity']['source_id'] for l in (receipt_dir / 'frames.jsonl').read_text()
               .splitlines()]
    sequences = [json.loads(l)['header']['identity']['sequence'] for l in (receipt_dir / 'frames.jsonl').read_text()
                 .splitlines()]
    assert sources == ['stream:%06d' % s for s in sequences]      # every packet carries RGB: index = sequence


def test_t4_reads_only_t3_snapshots():
    """S3 (architecture guard): the verdict thread's code never touches the providers, the chain, the T3
    forwarding log or plan state; it reads ``t4_snapshot`` (frozen) and pins exactly its head and table."""
    import inspect as _inspect
    source = _inspect.getsource(SP.StreamChild._verdict_loop)
    for forbidden in ('self.pose', 'self.scale', 'self.forwarded', 'self.plan_state', 'self.resident',
                      'make_decision_pin'):
        assert forbidden not in source, forbidden
    assert 'self.t4_snapshot' in source and 'commits=snapshot.forwarded' in source
    snapshot = SP.T4Snapshot(built_monotonic_s=1., head_revision=3, head_published_monotonic_s=2., table_revision=5,
                             forwarded=SP.MappingProxyType({1: 0.5}), plan=None, plan_ended=None,
                             plan_received_monotonic_s=None, newest_kind=SP.POSE_KIND_ODO)
    with pytest.raises(Exception):
        snapshot.head_revision = 4
    with pytest.raises(TypeError):
        snapshot.forwarded[2] = 1.
    pin = SP.snapshot_pin(snapshot, 'reactive-depth:1:2.000000000')
    assert set(pin) == C.PIN_FIELDS and C.validate_decision_pin(pin) is pin
    assert (pin['head_revision'], pin['table_revision']) == (3, 5)


def test_table_rows_roll_replace_and_stay_strictly_increasing():
    rows = SP.TableRows(size=4)
    def record(seq, revision=1):
        T = np.eye(4)
        T[0, 3] = seq
        return (('sensor-%d' % seq).encode(), seq, 0.1 * seq + 0.005, 0, T, revision, 1, 0.1, 0.005, 0.001,
                round(0.1 * seq, 2), 0.1 * seq + 0.005 - round(0.1 * seq, 2))
    for seq in range(6):
        rows.put(seq, record(seq))
    assert rows.view()['sequence'].tolist() == [2, 3, 4, 5]
    rows.put(3, record(3, revision=2))              # a re-posed packet inside the window: replaced in place
    rows.put(1, record(1, revision=2))              # outside the window: ignored
    assert rows.view()['pose_revision'].tolist() == [1, 2, 1, 1] and rows.view()['sequence'].tolist() == [2, 3, 4, 5]
    assert rows.view()['T_odo_camera'][1][0, 3] == 3.


def _odometry_child(tmp_path, episode_id, records, **overrides):
    return spawn_child(tmp_path, episode_id, epoch=lambda: time.monotonic() - 3.0, records=records,
                       pose_provider=SP.ODOMETRY_POSE, scale_provider=SP.TRACKER_SCALE,
                       rgb_timing_policy='actual_exposure_bracketed_v1', **overrides)


def _commit(commit_root, rev, episode_id, epoch):
    source, inp = (0.4, 0.5) if rev == 1 else (1.0, 1.1)
    return write_commit(commit_root, rev, episode_id=episode_id, epoch=epoch, source_time=source, input_time=inp,
                        completed=epoch + inp + 0.3)


def test_anchor_state_table_published_by_t3_is_pinned_with_the_head_and_the_forwarding_log(tmp_path):
    """C1 / C2 / S3 with the production odometry and scale adapters: before the first metric commit the table holds
    camera-relative rows and state (accelerometer gravity); after it odo rows (the newest pose revision, re-posed at
    each commit) and the odo state at the newest IMU row. The host pin carries the table revision read right after
    the head and its own forwarding log; pin_bank copies exactly that table; T4 pins the same through its snapshot
    and the verdict receipt names the anchor row the provider saw."""
    records = []
    episode_id = 'ep-table'
    client, _, commit_root = _odometry_child(tmp_path, episode_id, records, anchor_state_table=True,
                                             verdict_provider=SP.TEST_VERDICT, verdict_options=dict(verdict='ok'))
    epoch = client.test_epoch
    receipt_dir = tmp_path / 'method/reactive_stream'
    try:
        episode = Episode(tmp_path / 'ep', episode_id, epoch, startup_without_imu=True)
        for seq in range(5):
            assert client.offer(episode.packet(seq))
            time.sleep(0.02)
        assert wait_for(lambda: client.read_table() is not None and len(client.read_table()) == 4, 10.)
        table = client.read_table()
        assert table.state.pose_kind == 'camera_relative_v1' and table.state.velocity_odo_m_s is None
        # rows: ay = -9.81 with a 0.05 rad/s gyro about x (synthetic, not consistent): rotating the 0.5 s window into
        # the frame time tilts the mean by ~0.01 rad, as it should.
        assert np.allclose(table.state.gravity_camera_unit, (0., 1., 0.), atol=0.02)
        assert {table.row(i).pose_kind for i in range(len(table))} == {'camera_relative_v1'}
        with pytest.raises(C.ReactiveContractError, match='pre-metric'):
            table.anchor('sensor-3')
        for seq in range(5, 16):
            assert client.offer(episode.packet(seq))
            if seq in (5, 11):
                ref, record = _commit(commit_root, 1 if seq == 5 else 2, episode_id, epoch)
                assert client.commit(ref, record)
            time.sleep(0.02)
        assert wait_for(lambda: client.read_head().revision >= 6 and client.read_table().state.base_commit_revision == 2
                        and client.read_table().rows['sequence'][-1] == 15, 10.)
        table = client.read_table()
        assert table.state.metric and table.state.pose_kind == 'odo_v1'
        assert np.isfinite(table.state.velocity_odo_m_s).all()
        row = table.anchor('sensor-14')
        assert row.metric and row.base_commit_revision == 2 and row.sequence == 14
        assert table.rows['sequence'].tolist() == sorted(table.rows['sequence'].tolist())
        pin = client.decision_pin()
        assert set(pin) == C.PIN_FIELDS and pin['table_revision'] >= table.revision
        assert [rev for rev, _ in pin['forwarded_commits']] == [1, 2]
        bank = C.pin_bank(client.ring, pin, expectation=client.expectation())
        assert bank.table is not None and bank.table.revision == pin['table_revision']
        assert bank.forwarding_evidence == 'pin'
        current, step = np.eye(4), np.eye(4)
        step[2, 3] = 0.4
        assert client.plan_started(plan_id='plan-t', anchor_id='sensor-14', reference_time_s=1.4, motion_generation=0,
                                   started_s=1.45, current_c2w_cv=current,
                                   timed_world=[dict(t=0., c2w=current.tolist()), dict(t=0.8, c2w=step.tolist())])
        assert wait_for(lambda: client.verdict_status(plan_id='plan-t', max_age_s=30.)[0] == 'current', 10.)
        time.sleep(0.2)
    finally:
        receipt = client.close(time.monotonic() + 20.)
    assert receipt['clean_exit'], receipt
    close = json.loads((receipt_dir / 'close.json').read_text())
    assert close['counts']['tables_published'] >= 15 and close['rejected'] == {}
    assert close['latency_s']['table']['n'] >= 15 and close['latency_s']['snapshot']['n'] >= 15
    verdicts = [json.loads(l) for l in (receipt_dir / 'verdicts.jsonl').read_text().splitlines()]
    assert verdicts and all(v['plan_id'] == 'plan-t' and v['table_revision'] >= 1 for v in verdicts)
    assert verdicts[-1]['anchor']['available'] and verdicts[-1]['anchor']['base_commit_revision'] == 2


def test_premetric_frames_are_camera_relative_raw_conservative_and_never_overlaid(tmp_path):
    """L10 / takeoff without refusals: with ``premetric_frames`` the child publishes camera_relative_v1 /
    raw_conservative_v1 frames (raw MoGe x 0.85, accelerometer gravity) before the first metric commit and odo
    frames after it; a pre-metric frame never takes an odo pose overlay; the bank separates the two kinds."""
    records = []
    episode_id = 'ep-premetric'
    client, _, commit_root = _odometry_child(tmp_path, episode_id, records, anchor_state_table=True,
                                             premetric_frames=True)
    epoch = client.test_epoch
    receipt_dir = tmp_path / 'method/reactive_stream'
    try:
        episode = Episode(tmp_path / 'ep', episode_id, epoch, startup_without_imu=True)
        for seq in range(5):
            assert client.offer(episode.packet(seq))
            time.sleep(0.03)
        assert wait_for(lambda: client.read_head().revision >= 2, 10.)
        bank = C.pin_bank(client.ring, client.decision_pin(), expectation=client.expectation())
        assert not bank.available and bank.premetric_frames             # no translation from pre-metric frames
        frame = bank.newest_any
        assert frame.header['pose']['kind'] == 'camera_relative_v1' and frame.header['pose']['base_commit_revision'] is None
        assert frame.header['scale']['method'] == 'raw_conservative_v1' and frame.header['scale']['lower'] == 0.85
        assert np.allclose(frame.header['pose']['gravity_camera_unit'], (0., 1., 0.), atol=0.02)
        for seq in range(5, 16):
            assert client.offer(episode.packet(seq))
            if seq in (5, 11):
                ref, record = _commit(commit_root, 1 if seq == 5 else 2, episode_id, epoch)
                assert client.commit(ref, record)
            time.sleep(0.03)
        assert wait_for(lambda: C.pin_bank(client.ring, client.decision_pin(),
                                           expectation=client.expectation()).available, 10.)
    finally:
        receipt = client.close(time.monotonic() + 20.)
    assert receipt['clean_exit'], receipt
    lines = [json.loads(l) for l in (receipt_dir / 'frames.jsonl').read_text().splitlines()]
    kinds = [l['pose_kind'] for l in lines]
    assert kinds[0] == SP.POSE_KIND_CAMERA_RELATIVE and kinds[-1] == SP.POSE_KIND_ODO
    assert kinds == sorted(kinds, key=lambda k: k == SP.POSE_KIND_ODO)          # never back to pre-metric
    premetric = {l['revision'] for l in lines if l['pose_kind'] == SP.POSE_KIND_CAMERA_RELATIVE}
    assert all(l['premetric']['rows_used'] > 0 for l in lines if l['revision'] in premetric)
    overlays = [o['revision'] for p in (json.loads(l) for l in (receipt_dir / 'poses.jsonl').read_text().splitlines())
                for o in p['overlays']]
    assert not premetric & set(overlays)
    close = json.loads((receipt_dir / 'close.json').read_text())
    assert close['counts']['premetric_frames_published'] == len(premetric) >= 2
    health = [json.loads(l) for l in (receipt_dir / 'health.jsonl').read_text().splitlines()]
    modes = [h['mode'] for h in health if h.get('event') == 'mode_change']
    assert 'premetric' in modes and modes.index('premetric') < len(modes) - 1


@pytest.mark.parametrize('overrides, match', [
    (dict(premetric_frames=True), 'premetric_pose_for|premetric'),          # the stand-in pose has no gravity pose
    (dict(anchor_state_table=True), 'table_arrays'),                       # nor anchor-table rows
])
def test_rerun1_options_refuse_providers_that_cannot_serve_them(tmp_path, overrides, match):
    client = RC.ReactiveClient(episode_id='ep-opt', receipt_dir=tmp_path / 'r', shm_root=tmp_path / 'shm')
    try:
        client.spawn(settings(**overrides), timeout_s=60.)
        (tmp_path / 'c').mkdir()
        with pytest.raises(RC.ReactiveClientError, match=match):
            begin_episode(client, time.monotonic() - 1., tmp_path / 'c')
    finally:
        client.close(time.monotonic() + 10., raise_on_dirty=False)


# -------------------------------------------------------------------------------------------------
# The production T4 verdict provider frame_bank_monitor_v1 (DESIGN 6.6; reactive/layer.py monitor_verdict)
# -------------------------------------------------------------------------------------------------

MON_EPISODE, MON_EPOCH = 'ep-monitor', 5.
MON_INSTANCE = C.make_stream_instance_id(4242, 1.)
MON_MODEL = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64, num_tokens=1600,
                 precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)
MON_K = C.prepared_intrinsics(CALIBRATION['intrinsics_px'])
EMBODIMENT = dict(limits=dict(body_radius_m=0.15, contact_margin_m=0.005))     # campaign drone: 0.155 m


def _mon_context(**overrides):
    """The provider context begin_episode builds (calibration, epoch, embodiment, setup a1_s, anchor_state_table)."""
    context = dict(initial_calibration=CALIBRATION, epoch_monotonic_s=MON_EPOCH, embodiment=EMBODIMENT, a1_s=0.25,
                   anchor_state_table=True)
    context.update(overrides)
    return context


class MonitorRing:
    """A real contract ring with the anchor/state table, filled as T3 fills it: 10 Hz frames of a camera at the odo
    origin looking +z (identity pose) at a fronto-parallel wall ``wall_z`` m ahead (prepared camera-z depth,
    s3-scaled), one odo_v1 table row per packet ('sensor-<seq>') and the state at the newest IMU row. ``call``
    hands the provider exactly what T4 hands it (T4Snapshot -> snapshot_pin -> pin_bank with the snapshot's
    forwarding log) and builds the slot record from the result."""

    def __init__(self, wall_z, *, n=6, instance=MON_INSTANCE):
        self.instance, self.wall_z = instance, wall_z
        self.ring = C.ReactiveRing.create(bytearray(C.ReactiveRing.required_size(8)), episode_id=MON_EPISODE,
                                          stream_instance_id=instance, n_slots=8, bank_frames=4,
                                          created_monotonic_s=MON_EPOCH)
        self.expectation = C.ReactiveExpectation(episode_id=MON_EPISODE, stream_instance_id=instance,
                                                 epoch_monotonic_s=MON_EPOCH, model_identity=MON_MODEL,
                                                 prepared_intrinsics=MON_K)
        self.forwarded = SP.MappingProxyType({1: MON_EPOCH + 1.})
        self.rows, self.pinned, self.t = [], None, None
        for seq in range(n):
            self.publish(seq)

    @staticmethod
    def times(seq):
        t = 10. + .1 * seq + .0008
        end = round(math.floor(t * 100 + 1e-9) / 100 - .01, 2)
        return t, end, t - end

    def publish(self, seq, *, table_from=None):
        """One frame and the table version after it (rows of the packets >= ``table_from``)."""
        t, end, hold = self.times(seq)
        done = MON_EPOCH + t + .09
        identity = dict(episode_id=MON_EPISODE, stream_instance_id=self.instance, sequence=seq,
                        source_id=C.source_id_for(seq), measurement_time_s=t, controller_anchor_id='sensor-%d' % seq,
                        motion_generation=0, rgb_sha256=hashlib.sha256(b'%d' % seq).hexdigest())
        clocks = dict(availability_monotonic_s=MON_EPOCH + t + .03, host_ack_monotonic_s=MON_EPOCH + t + .04,
                      child_received_monotonic_s=MON_EPOCH + t + .045, mailbox_wait_s=0., read_decode_s=.003,
                      inference_started_monotonic_s=done - .03, inference_completed_monotonic_s=done,
                      gpu_inference_s=.03, dropped_since_previous=0)
        scale = dict(value=1., lower=1., sigma_stat=0., sigma_s=0., lower_bound_sigmas=2., shape_margin=0.,
                     method='s3_ba_reprojection_v1', commit_revision=1, commit_source_id='stream:000000',
                     commit_host_forwarded_monotonic_s=MON_EPOCH + 1., n_points=900, n_cells=60,
                     n_occluded_rejected=0, grid_convention='stride8_offset0_v1', guard_status='ok')
        pose = dict(T_odo_camera=np.eye(4).tolist(), sigma_v_m_s=.05, sigma_a_m_s2=.005, sigma_R_rad=0.,
                    pose_revision=1, base_commit_revision=1, imu_end_s=end, hold_s=hold)
        header = C.make_frame_header(identity=identity, clocks=clocks, model=MON_MODEL, scale=scale, pose=pose,
                                     prepared_intrinsics=MON_K)
        depth = np.full((C.PREPARED_SIZE[1], C.PREPARED_SIZE[0]), self.wall_z, np.float32)
        self.ring.publish(header, C.depth_pyramid(depth), published_monotonic_s=done + .001)
        self.rows.append(dict(anchor_id='sensor-%d' % seq, sequence=seq, measurement_time_s=t, kind='odo_v1',
                              T_odo_camera=np.eye(4), pose_revision=1, base_commit_revision=1, sigma_v_m_s=.05,
                              sigma_a_m_s2=.005, sigma_R_rad=0., imu_end_s=end, hold_s=hold))
        rows = [r for r in self.rows if table_from is None or r['sequence'] >= table_from][-C.TABLE_ROWS:]
        state = dict(time_s=t, kind='odo_v1', T_odo_camera=np.eye(4), velocity_odo_m_s=np.zeros(3),
                     gravity_camera_unit=np.array([0., 1., 0.]), pose_revision=1, base_commit_revision=1,
                     sigma_v_m_s=.05, sigma_a_m_s2=.005, sigma_R_rad=0., imu_end_s=end)
        self.ring.publish_table(rows, state, published_monotonic_s=done + .002)
        self.t = t

    def plan(self, plan_id='plan-m', *, length=1.2, speed=.5, anchor_seq=None, anchor_id=None):
        """A straight plan along the anchor camera's +z, started at the anchor's measurement time."""
        anchor_seq = len(self.rows) - 1 if anchor_seq is None else anchor_seq
        t_anchor = self.times(anchor_seq)[0]
        end = np.eye(4)
        end[2, 3] = length
        ref = C.make_plan_reference(episode_id=MON_EPISODE, plan_id=plan_id,
                                    anchor_id=anchor_id or 'sensor-%d' % anchor_seq, reference_time_s=t_anchor,
                                    motion_generation=0, started_s=t_anchor, current_c2w_cv=np.eye(4),
                                    timed_world=[dict(t=0., c2w=np.eye(4).tolist()),
                                                 dict(t=length / speed, c2w=end.tolist())])
        return C.validate_plan_reference(ref, episode_id=MON_EPISODE)

    def call(self, provider, plan, *, plan_end=None, age_s=.1):
        head, table = self.ring.read_head(), self.ring.read_table_head()
        now = MON_EPOCH + self.t + age_s
        snapshot = SP.T4Snapshot(built_monotonic_s=now, head_revision=head.revision,
                                 head_published_monotonic_s=head.published_monotonic_s, table_revision=table.revision,
                                 forwarded=self.forwarded, plan=plan,
                                 plan_ended=None if plan_end is None else SP.MappingProxyType(dict(plan_end)),
                                 plan_received_monotonic_s=now, newest_kind=SP.POSE_KIND_ODO)
        self.pinned = C.pin_bank(self.ring, SP.snapshot_pin(snapshot, self.instance), expectation=self.expectation,
                                 consumption_monotonic_s=now, commits=snapshot.forwarded, previous_bank=self.pinned)
        result = provider.verdict(bank=self.pinned, plan=plan, plan_end=snapshot.plan_ended, now_monotonic_s=now,
                                  snapshot=snapshot)
        receipt = result.pop('receipt')
        record = C.make_verdict(episode_id=MON_EPISODE, stream_instance_id=self.instance, plan_id=plan.plan_id,
                                revision=self.pinned.head_revision, computed_monotonic_s=now, **result)
        return record, receipt


FIRST_PASS = dict(placement='anchor_v0', new_frames_only=False)     # the geometry tests judge the anchored plan


def test_monitor_provider_judges_only_frames_newer_than_the_plan_decision():
    """Rerun 1b defaults (current_state_v1, new frames only): the executing plan was certified at its decision with
    every frame then; only newer frames can brake it. The wall seen by frames after an older anchor brakes; anchored
    at the newest frame there is no newer evidence (UNOBSERVED never brakes): ok with no frame used."""
    ring = MonitorRing(.7)
    provider = SP.FrameBankMonitorVerdict({}, _mon_context())
    assert provider.placement == 'current_state_v1' and provider.new_frames_only
    record, _ = ring.call(provider, ring.plan('plan-old', anchor_seq=1))
    assert record['verdict'] == 'brake' and record['reason'] == 'occ'
    record, receipt = ring.call(provider, ring.plan('plan-newest'))
    assert record['verdict'] == 'ok' and record['frames_used'] == 0
    assert set(receipt['certification']['counts']) <= {'UNOBSERVED', 'EXEMPT'}


def test_monitor_provider_brakes_toward_a_wall_inside_the_stop_envelope():
    """(a) 0.5 m/s toward a wall 0.7 m ahead: OCC from ~0.5 m lies inside s_now + v t_r + v^2 / (2a)
    (0.05 + 0.35 + 0.25 m): brake on a single pinned bank; the slot record is valid and the receipt names the anchor
    row, the body state and the declared t_r."""
    ring = MonitorRing(.7)
    provider = SP.FrameBankMonitorVerdict(FIRST_PASS, _mon_context())
    record, receipt = ring.call(provider, ring.plan())
    assert record['verdict'] == 'brake' and record['reason'] == 'occ'
    assert record['envelope_m'] == pytest.approx(.05 + .5 * .7 + .25, abs=1e-6)
    assert .4 < record['s_obs_m'] <= record['envelope_m']
    assert record['t_r_s'] == SP.T_R_BOOTSTRAP_S == .7 and record['frames_used'] >= 1
    assert record['newest_age_s'] == pytest.approx(.1, abs=1e-6)
    assert receipt['anchor']['source'] == 'table' and receipt['anchor']['anchor_id'] == 'sensor-5'
    assert receipt['state']['pose_kind'] == 'odo_v1' and receipt['detail'] == 'occ'
    assert receipt['timing_s']['monitor_s'] > 0 and receipt['memory_frames'] >= 1
    assert provider.params.body_radius_m == pytest.approx(.155)            # embodiment body + contact


def test_monitor_provider_open_space_is_ok_and_reuses_the_bank_lineage():
    """(b) the same plan with the wall 4 m away: ok (FREE samples, no OCC). The same pin again (a plan end re-triggers
    T4 on an unchanged head) reuses the layer bank; a new frame rebuilds it on the previous lineage."""
    ring = MonitorRing(4.)
    provider = SP.FrameBankMonitorVerdict(FIRST_PASS, _mon_context())
    plan = ring.plan(length=1.)
    record, receipt = ring.call(provider, plan)
    assert record['verdict'] == 'ok' and record['reason'] is None and record['s_obs_m'] is None
    assert receipt['certification']['counts'].get('FREE', 0) > 0 and 'OCC' not in receipt['certification']['counts']
    again, receipt2 = ring.call(provider, plan)
    assert again['verdict'] == 'ok' and receipt2['bank_reused']
    ring.publish(6)
    _, receipt3 = ring.call(provider, plan)
    assert not receipt3['bank_reused'] and provider.counts['bank_built'] == 2 and provider.counts['bank_reused'] == 1
    without = SP.FrameBankMonitorVerdict(dict(FIRST_PASS, memory=False), _mon_context())
    assert ring.call(without, plan)[1]['memory_frames'] is None


def test_monitor_provider_caches_the_anchor_row_and_refuses_an_unavailable_anchor():
    """(c) the anchor row is cached per plan while it is in the pinned table; after it left the table the cached row
    places the samples. A plan whose anchor is in neither (another plan of an old anchor, or an anchor never posed)
    gets no_judgement with the slot reason 'pose' and the detail 'anchor_unavailable'. A new stream instance resets
    the cache (and the lineage and memory)."""
    ring = MonitorRing(4.)
    provider = SP.FrameBankMonitorVerdict({}, _mon_context())
    old = ring.plan('plan-old', anchor_seq=1, length=1.)
    assert ring.call(provider, old)[1]['anchor']['source'] == 'table'
    ring.publish(6, table_from=3)
    ring.publish(7, table_from=3)                     # sensor-1 has left the table
    record, receipt = ring.call(provider, old)
    with pytest.raises(C.ReactiveContractError, match='anchor_unavailable'):
        ring.pinned.table.anchor('sensor-1')
    assert receipt['anchor']['source'] == 'cached' and receipt['anchor']['anchor_id'] == 'sensor-1'
    assert record['verdict'] == 'ok' and receipt['timing_s']['monitor_s'] is not None
    for plan in (ring.plan('plan-new', anchor_seq=1), ring.plan('plan-x', anchor_id='sensor-99')):
        record, receipt = ring.call(provider, plan)
        assert (record['verdict'], record['reason'], receipt['detail']) == ('no_judgement', 'pose',
                                                                            'anchor_unavailable')
        assert record['frames_used'] == 0 and record['s_now_m'] is None and receipt['anchor'] is None
        assert receipt['timing_s']['monitor_s'] is None
    other = MonitorRing(4., n=8, instance=C.make_stream_instance_id(4243, 2.))
    other.publish(8, table_from=3)
    record, receipt = other.call(provider, old)                 # same plan id, other instance: no cached row
    assert receipt['detail'] == 'anchor_unavailable' and provider.counts['instance_resets'] == 1
    assert provider.memory.instance == other.instance


def test_monitor_provider_respects_a_hover_hold_end():
    """(d) toward the 0.7 m wall: brake; held by a hover at tau 0.3 s (s = 0.15 m) the remaining samples end before
    the wall: ok. Only 'hover_hold' holds the plan at end_s (any other cause ends it; the samples stay)."""
    ring = MonitorRing(.7)
    provider = SP.FrameBankMonitorVerdict(FIRST_PASS, _mon_context())
    plan = ring.plan()
    assert ring.call(provider, plan)[0]['verdict'] == 'brake'
    held = C.make_plan_ended(episode_id=MON_EPISODE, plan_id=plan.plan_id, end_s=.3, cause='hover_hold')
    record, receipt = ring.call(provider, plan, plan_end=held)
    assert record['verdict'] == 'ok' and (receipt['end_s'], receipt['plan_end_cause']) == (.3, 'hover_hold')
    assert 'OCC' not in receipt['certification']['counts']
    superseded = C.make_plan_ended(episode_id=MON_EPISODE, plan_id=plan.plan_id, end_s=.3, cause='superseded')
    record, receipt = ring.call(provider, plan, plan_end=superseded)
    assert record['verdict'] == 'brake' and receipt['end_s'] is None


@pytest.mark.parametrize('options, context, match', [
    (dict(bogus=1), {}, 'unknown verdict_options'),
    (dict(memory='yes'), {}, 'memory'),
    (dict(t_r_s=0.), {}, 't_r_s'),
    (dict(accel_m_s2=float('nan')), {}, 'accel_m_s2'),
    (dict(n_free=5), {}, 'layer parameters'),
    ({}, dict(anchor_state_table=False), 'anchor_state_table'),
    ({}, dict(embodiment=dict(limits=dict(contact_margin_m=0.005))), 'layer parameters'),
])
def test_monitor_provider_refuses_unknown_or_invalid_options(options, context, match):
    """(e) unknown options, invalid values, a ring without the anchor/state table and an embodiment without a body
    radius are refused at begin_episode, never defaulted."""
    with pytest.raises(SP.StreamFailure, match=match):
        SP.FrameBankMonitorVerdict(options, _mon_context(**context))


def test_monitor_provider_layer_params_from_the_episode_setup_with_a_labelled_fallback():
    explicit = SP.FrameBankMonitorVerdict(dict(n_free=1, t_r_s=.9), _mon_context())
    assert explicit.params.n_free == 1 and explicit.t_r == .9
    assert explicit.setup_receipt['setup_source'] == dict(body_radius_m='embodiment', gyro_noise_density='calibration')
    assert explicit.setup_receipt['explicit_layer_overrides'] == ['n_free']
    assert explicit.setup_receipt['sources']['t_r_s'] == 'option'
    fallback = SP.FrameBankMonitorVerdict({}, _mon_context(embodiment=None))
    assert fallback.params.body_radius_m == pytest.approx(.155)
    assert fallback.setup_receipt['setup_source']['body_radius_m'] == 'synthetic_fallback_v1'
    assert fallback.setup_receipt['sources']['embodiment'].startswith('missing')
    assert SP.PROVIDERS[SP.MONITOR_VERDICT] is SP.FrameBankMonitorVerdict


def consistent_imu_rows(first_tick, last_tick):
    """IMU at rest in the synthetic commit's world (gravity [0, -9.81, 0], camera axes = world axes): specific force
    +9.81 m/s^2 along camera y, no rotation (the default ``imu_rows`` is not consistent with that gravity)."""
    ticks = np.arange(first_tick, last_tick + 1)
    rows = np.zeros((len(ticks), 7))
    rows[:, 0] = ticks / 100
    rows[:, 5] = 9.81
    return rows


def test_child_runs_the_monitor_provider_on_the_pinned_table_and_receipts_it(tmp_path):
    """The real child (production odometry chain and scale tracker, anchor/state table) with
    frame_bank_monitor_v1: a plan anchored in the table gets a layer verdict (the monitor ran on the pinned bank, the
    anchor came from the table); a plan with an anchor that was never posed gets no_judgement 'pose' (detail
    anchor_unavailable) in the slot the host reads; the per-call costs reach close.json and the setup sources
    (synthetic body-radius fallback: begin_episode carries no embodiment here) are recorded."""
    records = []
    episode_id = 'ep-monitor-child'
    client, _, commit_root = spawn_child(tmp_path, episode_id, epoch=lambda: time.monotonic() - 1.0, records=records,
                                         pose_provider=SP.ODOMETRY_POSE, scale_provider=SP.TRACKER_SCALE,
                                         rgb_timing_policy='actual_exposure_bracketed_v1', anchor_state_table=True,
                                         verdict_provider=SP.MONITOR_VERDICT)
    epoch = client.test_epoch
    receipt_dir = tmp_path / 'method/reactive_stream'

    def offer(seq):
        due = epoch + 0.1 * seq + 0.005 + 0.035                   # paced: frames are fresh when T4 judges
        time.sleep(max(0., due - time.monotonic()))
        assert client.offer(episode.packet(seq))

    try:
        episode = Episode(tmp_path / 'ep', episode_id, epoch, startup_without_imu=True, imu=consistent_imu_rows)
        for seq in range(18):
            offer(seq)
            if seq in (8, 14):           # commits after their cpu completion (0.8 s / 1.4 s)
                ref, record = _commit(commit_root, 1 if seq == 8 else 2, episode_id, epoch)
                assert client.commit(ref, record)
        assert wait_for(lambda: client.read_table() is not None and client.read_table().state.metric
                        and 'sensor-16' in client.read_table().index, 5.)
        current, step = np.eye(4), np.eye(4)
        step[2, 3] = 1.0
        timed = [dict(t=0., c2w=current.tolist()), dict(t=2.0, c2w=step.tolist())]
        assert client.plan_started(plan_id='plan-a', anchor_id='sensor-16', reference_time_s=1.605,
                                   motion_generation=0, started_s=1.65, current_c2w_cv=current, timed_world=timed)
        offer(18)
        assert wait_for(lambda: (client.read_verdict() or {}).get('plan_id') == 'plan-a', 5.)
        assert client.plan_started(plan_id='plan-b', anchor_id='sensor-999', reference_time_s=1.705,
                                   motion_generation=0, started_s=1.75, current_c2w_cv=current, timed_world=timed)
        offer(19)
        assert wait_for(lambda: (client.read_verdict() or {}).get('plan_id') == 'plan-b', 5.)
        verdict = client.read_verdict()
        assert (verdict['verdict'], verdict['reason']) == ('no_judgement', 'pose')
    finally:
        receipt = client.close(time.monotonic() + 20.)
    assert receipt['clean_exit'], receipt
    lines = [json.loads(l) for l in (receipt_dir / 'verdicts.jsonl').read_text().splitlines()]
    a = [l for l in lines if l['plan_id'] == 'plan-a']
    b = [l for l in lines if l['plan_id'] == 'plan-b']
    assert a and b and all(l['provider'] == SP.MONITOR_VERDICT for l in lines)
    assert len({(l['plan_id'], l['revision']) for l in lines}) == len(lines)     # each T4 key judged once (no
    assert all(l['verdict'] in C.VERDICTS for l in a)                             # repeat at close)
    assert all(l['provider_receipt']['anchor']['source'] == 'table' for l in a)
    assert all(l['provider_receipt']['timing_s']['monitor_s'] is not None for l in a)
    assert all(l['anchor']['available'] for l in a)                 # T4's own table receipt agrees
    assert all((l['verdict'], l['reason'], l['provider_receipt']['detail']) == ('no_judgement', 'pose',
                                                                                 'anchor_unavailable') for l in b)
    close = json.loads((receipt_dir / 'close.json').read_text())
    assert close['latency_s']['verdict']['n'] == len(lines) == close['counts']['verdicts_written']
    assert close['latency_s']['verdict_bank']['n'] == len(lines)
    assert close['latency_s']['verdict_monitor']['n'] == len(a)
    setup = close['verdict_provider_setup']
    assert setup['setup_source']['body_radius_m'] == 'synthetic_fallback_v1' and setup['a1_s'] == 0.25
    assert close['verdict_provider_counts']['calls'] == len(lines)
    health = [json.loads(l) for l in (receipt_dir / 'health.jsonl').read_text().splitlines()]
    begun = next(h for h in health if h.get('event') == 'episode_begun')
    assert begun['verdict_provider'] == SP.MONITOR_VERDICT and begun['verdict_provider_setup']['memory'] is True


def test_child_refuses_the_monitor_provider_with_unknown_options(tmp_path):
    client = RC.ReactiveClient(episode_id='ep-monopt', receipt_dir=tmp_path / 'r', shm_root=tmp_path / 'shm')
    try:
        client.spawn(settings(pose_provider=SP.ODOMETRY_POSE, scale_provider=SP.TRACKER_SCALE, anchor_state_table=True,
                              verdict_provider=SP.MONITOR_VERDICT, verdict_options=dict(bogus=1)), timeout_s=60.)
        (tmp_path / 'c').mkdir()
        with pytest.raises(RC.ReactiveClientError, match='unknown verdict_options'):
            begin_episode(client, time.monotonic() - 1., tmp_path / 'c', 'actual_exposure_bracketed_v1')
    finally:
        client.close(time.monotonic() + 10., raise_on_dirty=False)


# -------------------------------------------------------------------------------------------------
# GPU smoke (DESIGN 11 item 13): opt-in, one GPU job at a time
# -------------------------------------------------------------------------------------------------

def _gpu_smoke_enabled():
    if os.environ.get('RAUM_REACTIVE_GPU_SMOKE') != '1':
        return False
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


@pytest.mark.skipif(not _gpu_smoke_enabled(), reason='GPU smoke: set RAUM_REACTIVE_GPU_SMOKE=1 on an idle GPU')
def test_gpu_smoke_moge_child_guards_one_frame_close_and_archive(tmp_path):
    records = []
    epoch = time.monotonic() - 20.0
    episode_id = 'ep-gpu-smoke'
    client, setup, commit_root = spawn_child(tmp_path, episode_id, epoch=epoch, records=records,
                                             depth_backend='moge2_v1', allow_test_backend=False, warmup=3,
                                             archive_prepared_depth=True)
    try:
        receipt_dir = tmp_path / 'method/reactive_stream'
        setup_json = json.loads((receipt_dir / 'setup.json').read_text())
        guards = setup_json['guards']
        assert guards['verify_moge_source'].startswith('passed')
        assert guards['checkpoint_sha256_loaded'] == guards['checkpoint_sha256_pinned']
        assert guards['manifest_sources'] == 'matched'
        assert guards['mono_priors_path'].startswith(str(REPO / 'native'))
        assert setup['model_identity']['num_tokens'] == 1600 and setup['model_identity']['precision'] == 'bf16'
        assert len(setup_json['timings']['warmups']) == 3
        episode = Episode(tmp_path / 'ep', episode_id, epoch)
        ref, record = write_commit(commit_root, 1, episode_id=episode_id, epoch=epoch, source_time=0.1,
                                   input_time=0.2, completed=epoch + 0.5)
        for seq in range(4):
            client.offer(episode.packet(seq))
            if seq == 1:
                client.commit(ref, record)
            time.sleep(0.1)
        assert wait_for(lambda: client.read_head().revision >= 1, 30.)
        bank = C.pin_bank(client.ring, client.decision_pin(), expectation=client.expectation())
        frame = bank.newest
        assert frame.header['model'] == setup['model_identity']
        assert frame.header['clocks']['gpu_inference_s'] > 0
    finally:
        receipt = client.close(time.monotonic() + 30.)
    assert receipt['clean_exit']
    close = json.loads((receipt_dir / 'close.json').read_text())
    assert close['archive']['frames_written'] == close['counts']['frames_published'] >= 1
    assert close['archive']['depth_written'] == close['archive']['frames_written']
    assert close['shm']['unlinked']
