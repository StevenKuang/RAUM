"""raum_reactive_* contracts (section 3 of the reactive layer's design).

Seqlock torn reads, monotonic revisions, the causal validator (instance, episode, sha, clocks, scale commit,
IMU availability, SE(3), model identity, arrays with depth 0 = unknown), the child-side repetition of the
joint.py privilege assertions, commit re-validation through the production sidecar hook, plan references,
the per-decision bank pin with its layer_slot_recycled refusal, and the verdict slot.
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
import time

import numpy as np
import pytest

from activebench.configuration import expand_text
from raum.reactive import contract as C

REPO = Path(__file__).resolve().parents[2]
EPISODE = 'episode-reactive-test'
INSTANCE = C.make_stream_instance_id(4242, 1000.0)
EPOCH = 1000.0
K0 = C.prepared_intrinsics((415.69219381653056, 415.69219381653056, 319.5, 239.5))
MODEL = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64, num_tokens=1600,
             precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)


def expectation(**overrides):
    values = dict(episode_id=EPISODE, stream_instance_id=INSTANCE, epoch_monotonic_s=EPOCH, model_identity=MODEL,
                  prepared_intrinsics=K0)
    values.update(overrides)
    return C.ReactiveExpectation(**values)


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def se3(axis=(0.3, 1., 0.2), angle=0.4, t=(0.5, -0.2, 1.3)):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation(axis, angle), t
    return m


def imu_end_for(t):
    tick = int(math.floor(t * 100 + 1e-9)) - 1
    return tick / 100


def parts(seq, *, t=None, epoch=EPOCH, done=None, instance=INSTANCE, scale_value=0.95, sigma_s=0.01, depth=None,
          arrays=True):
    """A causal header (without revision / publication) and its pyramid arrays."""
    t = 0.5 + 0.1 * seq + 0.0034 if t is None else t
    done = epoch + t + 0.083 if done is None else done
    started = done - 0.03
    received = started - 0.006
    ack = received - 0.002
    available = ack - 0.005
    lower = scale_value * math.exp(-2 * sigma_s)
    identity = dict(episode_id=EPISODE, stream_instance_id=instance, sequence=seq, source_id=C.source_id_for(seq),
                    measurement_time_s=t, controller_anchor_id='%s:anchor:%d' % (EPISODE, seq), motion_generation=0,
                    rgb_sha256=hashlib.sha256(b'rgb%d' % seq).hexdigest())
    clocks = dict(availability_monotonic_s=available, host_ack_monotonic_s=ack, child_received_monotonic_s=received,
                  mailbox_wait_s=0.001, read_decode_s=0.004, inference_started_monotonic_s=started,
                  inference_completed_monotonic_s=done, gpu_inference_s=0.028, dropped_since_previous=0)
    scale = dict(value=scale_value, lower=lower, sigma_stat=sigma_s, sigma_s=sigma_s, lower_bound_sigmas=2.,
                 shape_margin=0.05, method='s3_ba_reprojection_v1', commit_revision=1, commit_source_id='stream:000000',
                 commit_host_forwarded_monotonic_s=epoch + 0.05, n_points=900, n_cells=45, n_occluded_rejected=3,
                 grid_convention='stride8_offset0_v1', guard_status='ok')
    end = imu_end_for(t)
    pose = dict(T_odo_camera=se3(angle=0.01 * seq, t=(0.05 * seq, 0., 0.)).tolist(), sigma_v_m_s=0.1,
                sigma_a_m_s2=0.2, sigma_R_rad=0.001, pose_revision=seq + 1, base_commit_revision=1, imu_end_s=end,
                hold_s=t - end)
    header = C.make_frame_header(identity=identity, clocks=clocks, model=MODEL, scale=scale, pose=pose,
                                 prepared_intrinsics=K0)
    if not arrays:
        return header, None
    if depth is None:
        rng = np.random.default_rng(seq)
        depth = rng.uniform(0.4, 6., (400, 536)).astype(np.float32)
        depth[rng.random(depth.shape) < 0.01] = 0
        depth[0:2, 0:2] = 0                                 # one certainly unknown L1 cell
    return header, C.depth_pyramid(depth, scale=lower)


def new_ring(n_slots=C.RING_SLOTS, bank_frames=C.BANK_FRAMES, n_tables=C.TABLE_VERSIONS):
    buffer = bytearray(C.ReactiveRing.required_size(n_slots, n_tables=n_tables))
    return buffer, C.ReactiveRing.create(buffer, episode_id=EPISODE, stream_instance_id=INSTANCE, n_slots=n_slots,
                                         bank_frames=bank_frames, created_monotonic_s=EPOCH, n_tables=n_tables)


def publish(ring, seq, mutate=None, **kw):
    header, arrays = parts(seq, **kw)
    if mutate is not None:
        mutate(header)
    return ring.publish(header, arrays, published_monotonic_s=header['clocks']['inference_completed_monotonic_s'] + 0.002)


FORWARDED = {1: EPOCH + 0.05}      # the host's forwarding log: the commit every synthetic frame names


def pin_of(ring, forwarded=FORWARDED):
    """The decision pin as the host makes it (with its forwarding log)."""
    return C.make_decision_pin(ring, forwarded=forwarded)


def premetric(header):
    """Turn a synthetic header into a pre-metric frame: camera_relative_v1 pose + raw_conservative_v1 scale."""
    t = header['identity']['measurement_time_s']
    end = imu_end_for(t)
    header['pose'] = C.camera_relative_pose(gravity_camera_unit=[0., .6, .8], sigma_R_rad=.02, pose_revision=1,
                                            imu_end_s=end, hold_s=t - end)
    header['scale'] = C.declared_factor_scale('raw_conservative_v1', raw_conservative_factor=.85, lower_bound_sigmas=2.,
                                              grid_convention='stride8_offset0_v1', guard_status='premetric')


def raw(seq=3, revision=None, mutate=None, arrays_mutate=None, **kw):
    header, arrays = parts(seq, **kw)
    header['clocks']['published_monotonic_s'] = header['clocks']['inference_completed_monotonic_s'] + 0.002
    if mutate is not None:
        mutate(header)
    if arrays_mutate is not None:
        arrays_mutate(arrays)
    return C.frame_from_parts(header, arrays, revision=seq + 1 if revision is None else revision)


def validate(frame, **kw):
    kw.setdefault('expectation', expectation())
    kw.setdefault('consumption_monotonic_s', frame.header['clocks']['published_monotonic_s'] + 0.01)
    return C.validate_reactive_frame(frame, **kw)


def code_of(call, *args, **kw):
    with pytest.raises(C.ReactiveContractError) as error:
        call(*args, **kw)
    return error.value.code


# -------------------------------------------------------------------------------------------------
# Module hygiene and mirrored platform constants
# -------------------------------------------------------------------------------------------------


def test_mirrored_field_sets_equal_the_platform_originals():
    from raum.perception import current_pose
    from raum.perception.streaming import OBS_FIELDS
    assert C.OBS_FIELDS == OBS_FIELDS
    assert C.FRONTEND_COMMIT_FIELDS == current_pose._FRONTEND_FIELDS
    assert C.FRONTEND_COMMIT_POLICY == current_pose.FRONTEND_POLICY
    assert C.FRONTEND_BOUNDARIES[1] == current_pose.FIRST_VI_BOUNDARY
    assert C.source_id_for(7) == 'stream:%06d' % 7 == 'stream:000007'


def test_model_identity_source_hashes_match_the_abi_manifest_pin():
    sources = {key: C.file_sha256(REPO / path) for key, path in C.MODEL_SOURCE_FILES.items()}
    identity = dict(MODEL, **sources)
    manifest = C.load_manifest(REPO / 'src/raum/native/abi312_v1/manifest.json')
    assert C.check_model_sources(identity, manifest) == identity
    assert code_of(C.check_model_sources, dict(identity, mono_priors_sha256='f' * 64), manifest) == 'model'
    report = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64, num_tokens=1600,
                  precision='bf16', refine_steps=0, calls=[], load_s=3.3)
    assert C.model_identity(report, mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64) == MODEL
    assert code_of(C.model_identity, dict(report, num_tokens=800), mono_priors_sha256='d' * 64,
                   reconstruct_sha256='e' * 64) == 'model'


# -------------------------------------------------------------------------------------------------
# Pyramid and per-level intrinsics (3.4 arrays; depth 0 = unknown)
# -------------------------------------------------------------------------------------------------

def test_pyramid_drops_a_one_pixel_spike_keeps_two_pixel_structure_and_unknown_is_nearest():
    depth = np.full((400, 536), 4., np.float32)
    depth[10, 20] = 1.                       # 1-px spike in block (5, 10): dropped
    depth[30, 40] = depth[31, 40] = 1.5      # 2-px structure in block (15, 20): kept
    depth[50:52, 60] = 2.                    # same, vertical
    depth[70, 80] = 0.                       # one unknown child: dropped like a spike
    depth[90, 100] = depth[91, 101] = 0.     # two unknown children: unknown
    depth[110, 120] = np.nan                 # non-finite is unknown
    p = C.depth_pyramid(depth)
    l1 = p['depth_l1']
    assert l1.shape == (200, 268) and l1.dtype == np.float32
    assert l1[5, 10] == 4. and l1[15, 20] == 1.5 and l1[25, 30] == 2.
    assert l1[35, 40] == 4. and l1[45, 50] == 0. and l1[55, 60] == 4.
    assert [p['depth_l%d' % k].shape for k in C.LEVELS] == [C.level_shape(k) for k in C.LEVELS] == [
        (200, 268), (100, 134), (50, 67), (25, 34), (13, 17)]
    for k in C.LEVELS[1:]:
        assert np.array_equal(p['depth_l%d' % k], C.min_2x2(p['depth_l%d' % (k - 1)]))
    assert p['depth_l2'][22, 25] == 0. and p['depth_l5'][45 // 16, 50 // 16] == 0.   # unknown propagates
    valid = C.unpack_valid(p['valid_l1'], 268)
    assert valid.shape == (200, 268) and not valid[45, 50] and valid.sum() == (l1 > 0).sum()
    scaled = C.depth_pyramid(depth, scale=0.9)
    assert all(np.array_equal(scaled['depth_l%d' % k], C.min_2x2(scaled['depth_l%d' % (k - 1)])) for k in C.LEVELS[1:])
    assert np.allclose(scaled['depth_l1'], l1 * 0.9)


def test_level_intrinsics_use_block_centres_and_prepared_intrinsics_are_anisotropic():
    assert np.allclose(K0, (348.142, 346.410, 267.581, 199.583), atol=1e-3)
    rng = np.random.default_rng(1)
    points = np.column_stack((rng.uniform(-2, 2, 500), rng.uniform(-1.5, 1.5, 500), rng.uniform(0.5, 6, 500)))
    fx, fy, cx, cy = K0
    u0, v0 = fx * points[:, 0] / points[:, 2] + cx, fy * points[:, 1] / points[:, 2] + cy
    inside = (u0 > -0.5) & (u0 < 535.5) & (v0 > -0.5) & (v0 < 399.5)
    col0, row0 = np.floor(u0 + 0.5).astype(int), np.floor(v0 + 0.5).astype(int)
    for level in C.LEVELS:
        fxl, fyl, cxl, cyl = C.pyramid_intrinsics(K0, level)
        u, v = fxl * points[:, 0] / points[:, 2] + cxl, fyl * points[:, 1] / points[:, 2] + cyl
        assert np.array_equal(np.floor(u + 0.5).astype(int)[inside], (col0 >> level)[inside])
        assert np.array_equal(np.floor(v + 0.5).astype(int)[inside], (row0 >> level)[inside])


# -------------------------------------------------------------------------------------------------
# Ring: round trip, head written last, torn reads detected and retried (11.1)
# -------------------------------------------------------------------------------------------------

def test_ring_round_trip_assigns_contiguous_revisions_and_validates():
    buffer, ring = new_ring()
    reader = C.ReactiveRing.attach(buffer)
    assert reader.read_head() == C.RingHead(0, None, None, None)
    published = [publish(ring, seq) for seq in range(3)]
    assert [p.revision for p in published] == [1, 2, 3] and [p.slot for p in published] == [0, 1, 2]
    head = reader.read_head()
    assert head.revision == 3 and head.published_monotonic_s == published[-1].header['clocks']['published_monotonic_s']
    previous = None
    for p in published:
        frame = validate(reader.read_frame(p.revision), previous_revision=previous)
        previous = frame.revision
        header, arrays = parts(p.revision - 1)
        for name, value in arrays.items():
            assert np.array_equal(frame.arrays[name], value) and not frame.arrays[name].flags.writeable
        assert frame.pose_source == 'header' and frame.header['identity']['revision'] == p.revision
        assert np.allclose(frame.T_odo_camera, header['pose']['T_odo_camera'])
    header, arrays = parts(3)
    header['identity']['revision'] = 7
    assert code_of(ring.publish, header, arrays) == 'revision'
    header, arrays = parts(3, instance='reactive-depth:1:2.000000000')
    assert code_of(ring.publish, header, arrays) == 'instance'
    header, arrays = parts(3)
    arrays['depth_l1'] = arrays['depth_l1'].astype(np.float64)
    assert code_of(ring.publish, header, arrays) == 'array'
    with pytest.raises(C.RevisionUnavailable):
        reader.read_frame(4)
    with pytest.raises(C.ReactiveContractError):
        reader.publish(*parts(3))                          # readers are read-only
    assert code_of(C.ReactiveRing.create, buffer, episode_id=EPISODE, stream_instance_id=INSTANCE) == 'ring'


def test_head_pointer_is_written_after_the_slot():
    buffer, ring = new_ring()
    reader = C.ReactiveRing.attach(buffer)
    publish(ring, 0)
    header, arrays = parts(1)
    steps = ring._publish_steps(header, arrays, header['clocks']['inference_completed_monotonic_s'] + 0.002)
    for phase in ('begin', 'body', 'end'):
        assert next(steps) == phase
        assert reader.read_head().revision == 1           # the new revision is not announced yet
    published = next(steps)
    assert reader.read_head().revision == 2 == published.revision
    validate(reader.read_frame(2))


def test_torn_reads_are_detected_and_retried():
    buffer, ring = new_ring()
    reader = C.ReactiveRing.attach(buffer)
    publish(ring, 0)
    header, arrays = parts(1)
    steps = ring._publish_steps(header, arrays, header['clocks']['inference_completed_monotonic_s'] + 0.002)
    assert next(steps) == 'begin'                         # seq_begin written, body and seq_end not yet
    with pytest.raises(C.TornRead):
        reader.read_frame(2, max_attempts=3)
    assert reader.torn_retries == 3
    assert next(steps) == 'body'
    with pytest.raises(C.TornRead):
        reader.read_frame(2, max_attempts=1)
    # The writer completes between attempts: the retry returns the consistent new frame.
    frame = reader.read_frame(2, backoff=lambda attempt: next(steps))
    assert reader.torn_retries == 5 and validate(frame).revision == 2
    # A slot being overwritten by a newer occupant: torn (begin, body) first, then recycled.
    small_buffer, small = new_ring(n_slots=3, bank_frames=2)
    small_reader = C.ReactiveRing.attach(small_buffer)
    for seq in range(3):
        publish(small, seq)
    header, arrays = parts(3)
    steps = small._publish_steps(header, arrays, header['clocks']['inference_completed_monotonic_s'] + 0.002)
    next(steps)
    with pytest.raises(C.SlotRecycled) as error:
        small_reader.read_frame(1, backoff=lambda attempt: next(steps))
    assert error.value.code == 'layer_slot_recycled' and small_reader.torn_retries == 2


def _writer_main(path, frames, epoch):
    """Subprocess writer for the concurrency test: publishes as fast as it can into a 4-slot ring."""
    ring = C.ReactiveRing.create_file(path, episode_id=EPISODE, stream_instance_id=INSTANCE, n_slots=4, bank_frames=2)
    _, arrays = parts(0)
    for seq in range(frames):
        now = time.monotonic()
        header, _unused = parts(seq, t=now - epoch - 0.1, epoch=epoch, done=now - 0.001, arrays=False)
        arrays['depth_l1'] = arrays['depth_l1'].copy()
        arrays['depth_l1'][0, 0] = seq + 1.                 # each revision has distinct bytes
        arrays['depth_l2'] = C.min_2x2(arrays['depth_l1'])
        for k in (3, 4, 5):
            arrays['depth_l%d' % k] = C.min_2x2(arrays['depth_l%d' % (k - 1)])
        arrays['valid_l1'] = C.pack_valid(arrays['depth_l1'])
        ring.publish(header, arrays, published_monotonic_s=time.monotonic())
    ring.close()


def test_concurrent_writer_process_never_yields_a_torn_frame(tmp_path):
    root = Path('/dev/shm') if os.access('/dev/shm', os.W_OK) else tmp_path
    workdir = root / ('raum-reactive-test-%d-%d' % (os.getpid(), time.monotonic_ns()))
    workdir.mkdir()
    path = workdir / 'ring.bin'
    epoch = time.monotonic() - 30.
    script = ("import importlib.util, sys\n"
              "spec = importlib.util.spec_from_file_location('reactive_contract_test', sys.argv[1])\n"
              "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n"
              "module._writer_main(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO / 'src'), os.environ.get('PYTHONPATH')])))
    writer = subprocess.Popen([sys.executable, '-c', script, __file__, str(path), '3000', repr(epoch)], env=env,
                              stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while not path.exists():
            assert writer.poll() is None and time.monotonic() < deadline, writer.stderr.read() if writer.poll() else ''
            time.sleep(0.001)
        reader = C.ReactiveRing.open_file(path)
        expected = expectation(epoch_monotonic_s=epoch)
        ok = recycled = unavailable = 0
        last_head = 0
        while writer.poll() is None:
            head = reader.read_head().revision
            assert head >= last_head                       # revisions are monotonic
            last_head = head
            if head < 4:
                continue
            target = head - reader.n_slots + 1             # the slot the writer overwrites next
            try:
                frame = validate(reader.read_frame(target), expectation=expected,
                                 consumption_monotonic_s=time.monotonic())
            except C.SlotRecycled:
                recycled += 1
                continue
            except C.RevisionUnavailable:
                unavailable += 1
                continue
            assert frame.arrays['depth_l1'][0, 0] == frame.header['identity']['sequence'] + 1.
            ok += 1
        assert writer.wait(timeout=30) == 0, writer.stderr.read()
        reader.close()
        assert ok > 50 and recycled > 0 and unavailable == 0
        assert reader.torn_retries > 0                     # torn copies happened and were retried
    finally:
        if writer.poll() is None:
            writer.kill()
        for item in workdir.iterdir():
            item.unlink()
        workdir.rmdir()


def test_file_backed_ring_on_dev_shm_is_read_only_for_readers(tmp_path):
    root = Path('/dev/shm') if os.access('/dev/shm', os.W_OK) else tmp_path
    workdir = root / ('raum-reactive-test-%d-%d' % (os.getpid(), time.monotonic_ns()))
    workdir.mkdir()
    try:
        path = workdir / 'ring.bin'
        ring = C.ReactiveRing.create_file(path, episode_id=EPISODE, stream_instance_id=INSTANCE)
        assert sorted(p.name for p in workdir.iterdir()) == ['ring.bin']         # tmp renamed into place
        reader = C.ReactiveRing.open_file(path)
        assert reader.identity['stream_instance_id'] == INSTANCE and reader.read_head().revision == 0
        publish(ring, 0)
        assert validate(reader.read_frame(reader.read_head().revision)).revision == 1
        with pytest.raises(TypeError):
            reader._view[0:1] = b'x'
        assert code_of(C.ReactiveRing.create_file, path, episode_id=EPISODE, stream_instance_id=INSTANCE) == 'ring'
        reader.close()
        ring.close()
    finally:
        for item in workdir.iterdir():
            item.unlink()
        workdir.rmdir()


# -------------------------------------------------------------------------------------------------
# validate_reactive_frame (3.7; 11.1)
# -------------------------------------------------------------------------------------------------

def test_wrong_instance_wrong_episode_and_bad_sha_are_rejected():
    buffer, ring = new_ring()
    publish(ring, 0)
    reader = C.ReactiveRing.attach(buffer)
    frame = reader.read_frame(1)
    assert code_of(validate, frame, expectation=expectation(stream_instance_id='reactive-depth:9:1.0')) == 'instance'
    assert code_of(validate, frame, expectation=expectation(episode_id='another-episode')) == 'episode'
    offset = C.ReactiveRing.HEADER_PAGE + ring.layout.entry('depth_l3')[3] + 17
    buffer[offset] ^= 0xFF                                   # corrupt array bytes, seqlock intact
    assert code_of(validate, reader.read_frame(1)) == 'sha256'


def test_revisions_must_be_monotonic_and_equal_the_slot_sequence():
    frame = raw(3)
    assert validate(frame, previous_revision=3).revision == 4
    assert code_of(validate, frame, previous_revision=4) == 'revision'
    assert code_of(validate, frame, previous_revision=5) == 'revision'
    forged = C.RawFrame(revision=9, slot=0, header=frame.header, body=frame.body, layout=frame.layout)
    assert code_of(validate, forged) == 'revision'


CHAIN = ('availability_monotonic_s', 'host_ack_monotonic_s', 'child_received_monotonic_s',
         'inference_started_monotonic_s', 'inference_completed_monotonic_s', 'published_monotonic_s')


@pytest.mark.parametrize('link', range(len(CHAIN) + 1))
def test_every_link_of_the_causal_clock_chain_is_enforced(link):
    def mutate(header):
        clocks = header['clocks']
        if link == 0:                                       # availability before exposure
            clocks['availability_monotonic_s'] = EPOCH + header['identity']['measurement_time_s'] - 1e-6
        elif link < len(CHAIN):                             # each stage before its predecessor
            clocks[CHAIN[link]] = clocks[CHAIN[link - 1]] - 1e-6
    frame = raw(2, mutate=mutate if link < len(CHAIN) else None)
    consumption = frame.header['clocks']['published_monotonic_s'] - 1e-6 if link == len(CHAIN) else None
    kwargs = {} if consumption is None else dict(consumption_monotonic_s=consumption)
    assert code_of(validate, frame, **kwargs) == 'clock'


def test_clock_durations_must_fit_their_intervals():
    def mutate(header):
        header['clocks']['read_decode_s'] = 0.5
    assert code_of(validate, raw(2, mutate=mutate)) == 'clock'
    def negative(header):
        header['clocks']['gpu_inference_s'] = -0.01
    assert code_of(validate, raw(2, mutate=negative)) == 'clock'


def test_a_scale_commit_used_before_it_was_forwarded_is_rejected():
    def late(header):
        header['scale']['commit_host_forwarded_monotonic_s'] = header['clocks']['inference_completed_monotonic_s'] + 1e-6
    assert code_of(validate, raw(2, mutate=late)) == 'scale_commit'
    frame = raw(2)
    forwarded = frame.header['scale']['commit_host_forwarded_monotonic_s']
    assert validate(frame, commits={1: forwarded}).revision == 3
    assert validate(frame, commits={1: dict(host_forwarded_monotonic_s=forwarded)}).revision == 3
    assert code_of(validate, frame, commits={}) == 'scale_commit'               # never forwarded
    assert code_of(validate, frame, commits={1: forwarded + 0.01}) == 'scale_commit'   # differs from the log
    published = frame.header['clocks']['published_monotonic_s']
    def base(header):
        header['pose']['base_commit_revision'] = 2
    assert code_of(validate, raw(2, mutate=base), commits={1: forwarded, 2: published + 0.01}) == 'scale_commit'


@pytest.mark.parametrize('case', ['beyond_availability', 'hold_too_long', 'off_grid', 'hold_inconsistent'])
def test_pose_imu_rows_must_obey_the_availability_rule(case):
    def mutate(header):
        pose, t = header['pose'], header['identity']['measurement_time_s']
        if case == 'beyond_availability':
            pose['imu_end_s'] = imu_end_for(t) + 0.01
            pose['hold_s'] = t - pose['imu_end_s']
        elif case == 'hold_too_long':
            pose['imu_end_s'] = imu_end_for(t) - 0.02
            pose['hold_s'] = t - pose['imu_end_s']
        elif case == 'off_grid':
            pose['imu_end_s'] = imu_end_for(t) - 0.005
            pose['hold_s'] = t - pose['imu_end_s']
        else:
            pose['hold_s'] += 0.001
    assert code_of(validate, raw(2, mutate=mutate)) == 'imu_availability'


@pytest.mark.parametrize('case', ['scaled', 'reflection', 'shear', 'nan', 'last_row', 'shape'])
def test_non_se3_poses_are_rejected(case):
    def mutate(header):
        m = np.asarray(header['pose']['T_odo_camera'])
        if case == 'scaled':
            m[:3, :3] *= 1.001
        elif case == 'reflection':
            m[:3, 0] *= -1
        elif case == 'shear':
            m[0, 1] += 1e-3
        elif case == 'last_row':
            m[3, 0] = 1e-9
        else:
            m = m[:3]
        header['pose']['T_odo_camera'] = m.tolist()
    if case == 'nan':                                       # the packer refuses NaN; forge the parsed header
        frame = raw(2)
        bad = json.loads(json.dumps(frame.header))
        bad['pose']['T_odo_camera'][1][2] = float('nan')
        assert code_of(validate, C.RawFrame(revision=3, slot=0, header=bad, body=frame.body, layout=frame.layout)) == 'pose'
        return
    assert code_of(validate, raw(2, mutate=mutate)) == 'pose'


def test_sigma_terms_must_be_finite_and_nonnegative():
    def pose_sigma(header):
        header['pose']['sigma_v_m_s'] = -0.1
    def scale_sigma(header):
        header['scale']['shape_margin'] = -0.01
    assert code_of(validate, raw(2, mutate=pose_sigma)) == 'sigma'
    assert code_of(validate, raw(2, mutate=scale_sigma)) == 'sigma'


def test_scale_lower_bound_and_method_are_checked():
    def above(header):
        header['scale']['lower'] = header['scale']['value'] * 1.01
    def relation(header):
        header['scale']['lower'] *= 0.99
    def method(header):
        header['scale']['method'] = 'ba_depth_fallback'
    for mutate in (above, relation, method):
        assert code_of(validate, raw(2, mutate=mutate)) == 'scale'
    def occupancy(header):
        header['scale']['method'] = 'occupancy_only'
    assert validate(raw(2, mutate=occupancy)).occupancy_only


def test_a_changed_model_identity_is_rejected_unless_declared_at_setup():
    def tokens(header):
        header['model']['num_tokens'] = 1200
    def checkpoint(header):
        header['model']['checkpoint_sha256'] = '9' * 64
    assert code_of(validate, raw(2, mutate=tokens)) == 'model'
    assert code_of(validate, raw(2, mutate=checkpoint)) == 'model'
    setup = C.make_setup_identity(stream_instance_id=INSTANCE, model_identity=MODEL,
                                  fallback_model_identities=[dict(MODEL, num_tokens=1200)])
    declared = C.expectation_from_setup(json.loads(json.dumps(setup)), episode_id=EPISODE, epoch_monotonic_s=EPOCH,
                                        prepared_intrinsics=K0)
    assert validate(raw(2, mutate=tokens), expectation=declared).header['model']['num_tokens'] == 1200
    assert code_of(validate, raw(2, mutate=checkpoint), expectation=declared) == 'model'


@pytest.mark.parametrize('case', ['nan', 'negative', 'valid_claims_unknown', 'pyramid', 'inventory'])
def test_arrays_must_be_finite_nonnegative_consistent_and_unknown_is_never_valid(case):
    def arrays_mutate(arrays):
        if case == 'nan':
            arrays['depth_l3'] = arrays['depth_l3'].copy(); arrays['depth_l3'][4, 4] = np.nan
        elif case == 'negative':
            arrays['depth_l5'] = arrays['depth_l5'].copy(); arrays['depth_l5'][1, 1] = -1.
        elif case == 'valid_claims_unknown':
            l1 = arrays['depth_l1']
            zero = np.argwhere(l1 == 0)[0]
            bits = C.unpack_valid(arrays['valid_l1'], l1.shape[1]); bits[tuple(zero)] = True
            arrays['valid_l1'] = np.packbits(bits, axis=1, bitorder='big')
        elif case == 'pyramid':
            arrays['depth_l2'] = arrays['depth_l2'].copy(); arrays['depth_l2'][3, 3] += 0.5
    if case == 'inventory':
        frame = raw(2)
        header = json.loads(json.dumps(frame.header))
        header['arrays']['depth_l1']['offset'] += 64
        frame = C.RawFrame(revision=3, slot=0, header=header, body=frame.body, layout=frame.layout)
        assert code_of(validate, frame) == 'array'
        return
    assert code_of(validate, raw(2, arrays_mutate=arrays_mutate)) == 'array'


def test_intrinsics_must_be_positive_and_consistent_with_the_calibration():
    def nonpositive(header):
        header['geometry']['intrinsics']['L5'][0] = 0.
    def calibration(header):
        header['geometry']['intrinsics']['L0'][1] += 0.01
    def level(header):
        header['geometry']['intrinsics']['L3'][2] += 0.01
    def units(header):
        header['geometry']['depth_units'] = 'camera_z_m_raw'
    for mutate in (nonpositive, calibration, level, units):
        assert code_of(validate, raw(2, mutate=mutate)) == 'geometry'
    frame = validate(raw(2))
    assert np.allclose(frame.intrinsics(0), K0) and np.allclose(frame.intrinsics(2), C.pyramid_intrinsics(K0, 2))


def test_schema_groups_are_exact():
    def extra(header):
        header['identity']['gt_pose'] = None
    assert code_of(validate, raw(2, mutate=extra)) == 'schema'
    frame = raw(2)
    header = dict(frame.header, schema='raum_reactive_depth_frame_v0')
    assert code_of(validate, C.RawFrame(revision=3, slot=0, header=header, body=frame.body, layout=frame.layout)) == 'schema'


def test_validated_frame_is_immutable_and_exposes_depth_zero_as_unknown():
    frame = validate(raw(2))
    with pytest.raises(TypeError):
        frame.header['identity']['revision'] = 99
    with pytest.raises(ValueError):
        frame.arrays['depth_l1'][0, 0] = 1.
    assert not frame.T_odo_camera.flags.writeable
    assert np.array_equal(frame.valid_l1, frame.depth(1) > 0) and (frame.depth(1) == 0).any()
    assert frame.scale_lower < frame.header['scale']['value'] and not frame.occupancy_only


# -------------------------------------------------------------------------------------------------
# Offer record and the child-side privilege assertions (3.1; 11.1)
# -------------------------------------------------------------------------------------------------

CAMERA = dict(width=640, height=480, fx=415.69219381653056, fy=415.69219381653056, cx=319.5, cy=239.5)
CALIBRATION = dict(synthesis='causal_delayed_centered_v2', imu_is_si_seconds=True, frequency_hz=100,
                   T_camera_body=np.eye(4).tolist(), gravity_world_m_s2=[0., -9.81, 0.],
                   intrinsics_px=[415.69219381653056, 415.69219381653056, 319.5, 239.5])


def offer_validator(**overrides):
    values = dict(episode_id=EPISODE, epoch_monotonic_s=EPOCH, deadline_monotonic_s=EPOCH + 300., calibration_ids={'cal0'},
                  camera_intrinsics=CAMERA, initial_calibration=CALIBRATION, max_duration_s=300.)
    values.update(overrides)
    return C.OfferValidator(**values)


def imu_rows(first_tick, last_tick):
    ticks = np.arange(first_tick, last_tick + 1)
    rows = np.zeros((len(ticks), 7))
    rows[:, 0] = ticks / 100
    rows[:, 1:4] = np.column_stack((np.sin(ticks), np.cos(ticks), ticks * 1e-3))
    rows[:, 6] = 9.81
    return rows


def packet(seq, rgb_file, *, t=None, rows=None, **obs_overrides):
    t = 0.1 * seq + 0.1034 if t is None else t
    if rows is None:
        rows = imu_rows(0 if seq == 0 else int(math.floor((t - 0.1) * 100)), int(math.floor(t * 100 + 1e-9)) - 1)
    imu = copy.deepcopy(CALIBRATION)
    imu.pop('intrinsics_px')
    observation = dict(pose=None, time=t, step=seq, rgb_path=str(rgb_file) if rgb_file else None, depth_path=None,
                       intrinsics=copy.deepcopy(CAMERA), task=None, stream_frames=[], action_candidates=[],
                       imu_samples=rows, imu_calibration=imu)
    observation.update(obs_overrides)
    return dict(schema='activebench_sensor_packet_v1', sequence=seq, measurement_time_s=t,
                availability_monotonic_s=EPOCH + t + 0.04, calibration_id='cal0',
                rgb_ref=str(rgb_file) if rgb_file else '', imu_ref='imu:%d' % seq,
                controller_anchor_id='%s:anchor:%d' % (EPISODE, seq), motion_generation=0,
                packet_id='%s:sensor:%d' % (EPISODE, seq), observation=observation)


def offer(seq, rgb_file, rgb_index, **kw):
    p = packet(seq, rgb_file, **kw)
    record = C.make_offer_record(p, episode_id=EPISODE, rgb_index=rgb_index,
                                 host_ack_monotonic_s=p['availability_monotonic_s'] + 0.002)
    return C.decode_message(C.encode_message(record))       # what the child receives over the FIFO


def received(record):
    return record['host_ack_monotonic_s'] + 0.001


@pytest.fixture
def rgb(tmp_path):
    path = tmp_path / 'frame.png'
    path.write_bytes(b'png')
    return path


def test_valid_offers_are_accepted_with_lossless_continuous_imu_and_joint_numbering(rgb):
    validator = offer_validator()
    accepted = []
    rgb_index = 0
    for seq in range(4):
        path = None if seq == 2 else rgb                    # a packet without RGB keeps the numbering
        record = offer(seq, path, rgb_index)
        accepted.append(validator.validate(record, received_monotonic_s=received(record)))
        rgb_index += bool(path)
    assert [a.source_id for a in accepted] == ['stream:000000', 'stream:000001', None, 'stream:000002']
    rows = np.concatenate([a.new_imu for a in accepted])
    assert np.array_equal(np.round(rows[:, 0] * 100), np.arange(len(rows))) and accepted[-1].imu_end_s == rows[-1, 0]
    t = accepted[-1].measurement_time_s
    assert (round(rows[-1, 0] * 100) + 1) / 100 <= t + 1e-9
    # Re-sent overlapping rows that are identical are accepted and not duplicated.
    record = offer(4, rgb, 3, rows=imu_rows(round(rows[-1, 0] * 100) - 2, int(math.floor((0.1 * 4 + 0.1034) * 100)) - 1))
    extra = validator.validate(record, received_monotonic_s=received(record))
    assert extra.new_imu[0, 0] == pytest.approx(rows[-1, 0] + 0.01)


@pytest.mark.parametrize('field, value', [
    ('pose', [[1.23456789] * 4] * 4), ('depth_path', '/tmp/depth.png'), ('task', {'goal': 'x'}),
    ('stream_frames', [{'source_id': 'stream:000000'}]), ('action_candidates', [{'pose': 1}]), ('time', 0.2),
    ('intrinsics', dict(CAMERA, fx=416.)), ('rgb_path', '/tmp/other.png')])
def test_observations_with_privileges_or_calibration_changes_are_rejected(rgb, field, value):
    record = offer(0, rgb, 0, **{field: value})
    assert code_of(offer_validator().validate, record, received_monotonic_s=received(record)) == 'privilege'
    if field in ('pose', 'depth_path', 'task'):             # the privileged value itself never reaches the child
        assert record['privileges'][field + '_present'] is True
        assert ('1.23456789', '/tmp/depth.png', '"goal"')[('pose', 'depth_path', 'task').index(field)] not in json.dumps(record)


def test_changed_imu_calibration_is_rejected(rgb):
    imu = copy.deepcopy(CALIBRATION)
    imu.pop('intrinsics_px')
    imu['T_camera_body'] = se3().tolist()
    record = offer(0, rgb, 0, imu_calibration=imu)
    assert code_of(offer_validator().validate, record, received_monotonic_s=received(record)) == 'privilege'


@pytest.mark.parametrize('case', ['beyond_availability', 'off_grid', 'unordered', 'gap', 'conflict', 'nonfinite'])
def test_imu_rows_beyond_the_availability_rule_or_off_contract_are_rejected(rgb, case):
    validator = offer_validator()
    first = offer(0, rgb, 0)
    validator.validate(first, received_monotonic_s=received(first))
    t = 0.2034
    rows = imu_rows(10, 19)
    if case == 'beyond_availability':
        rows = imu_rows(10, 20)                             # (20 + 1) / 100 > 0.2034
    elif case == 'off_grid':
        rows[3, 0] += 0.004
    elif case == 'unordered':
        rows[[2, 3]] = rows[[3, 2]]
    elif case == 'gap':
        rows = np.delete(rows, 4, axis=0)
    elif case == 'conflict':
        rows = imu_rows(8, 19); rows[0, 3] += 1.            # overlap differs from the immutable log
    else:
        rows[2, 2] = np.inf
    if case == 'nonfinite':                                 # the FIFO encoder refuses inf; check the validator itself
        with pytest.raises(ValueError):
            offer(1, rgb, 1, t=t, rows=rows)
        record = C.make_offer_record(packet(1, rgb, t=t, rows=rows), episode_id=EPISODE, rgb_index=1,
                                     host_ack_monotonic_s=EPOCH + t + 0.042)
    else:
        record = offer(1, rgb, 1, t=t, rows=rows.tolist())
    assert code_of(validator.validate, record, received_monotonic_s=received(record)) == 'imu'
    good = offer(1, rgb, 1, t=t)                            # state unchanged by the rejection
    assert validator.validate(good, received_monotonic_s=received(good)).sequence == 1


def test_noncausal_or_misnumbered_offers_are_rejected(rgb):
    record = offer(0, rgb, 0)
    late = dict(record, availability_monotonic_s=EPOCH + record['measurement_time_s'] - 1e-6)
    assert code_of(offer_validator().validate, late, received_monotonic_s=received(record)) == 'clock'
    ack = dict(record, host_ack_monotonic_s=record['availability_monotonic_s'] - 1e-6)
    assert code_of(offer_validator().validate, ack, received_monotonic_s=received(record)) == 'clock'
    assert code_of(offer_validator(deadline_monotonic_s=received(record)).validate, record,
                   received_monotonic_s=received(record)) == 'clock'
    assert code_of(offer_validator().validate, dict(record, episode_id='other'), received_monotonic_s=received(record)) == 'episode'
    assert code_of(offer_validator().validate, dict(record, source_id='stream:000001'),
                   received_monotonic_s=received(record)) == 'offer'
    assert code_of(offer_validator().validate, dict(record, calibration_id='cal9'), received_monotonic_s=received(record)) == 'offer'
    validator = offer_validator()
    validator.validate(record, received_monotonic_s=received(record))
    skipped = offer(2, rgb, 1)
    assert code_of(validator.validate, skipped, received_monotonic_s=received(skipped)) == 'offer'
    reused = dict(offer(1, rgb, 1), controller_anchor_id=record['controller_anchor_id'])
    assert code_of(validator.validate, reused, received_monotonic_s=received(reused)) == 'offer'
    missing = offer(1, Path('/nonexistent/reactive/frame.png'), 1)
    assert code_of(validator.validate, missing, received_monotonic_s=received(missing)) == 'offer'


def test_make_offer_record_never_raises_on_malformed_packets():
    for bad in ({}, {'observation': 5}, {'observation': {'pose': np.eye(4)}, 'rgb_ref': 3}):
        record = C.make_offer_record(bad, episode_id=EPISODE, rgb_index=0, host_ack_monotonic_s=EPOCH)
        assert set(record) == C.OFFER_FIELDS
        assert code_of(offer_validator().validate, record, received_monotonic_s=EPOCH + 1) in ('offer', 'privilege')


# -------------------------------------------------------------------------------------------------
# Commit reference re-validation (3.2) through the production sidecar hook
# -------------------------------------------------------------------------------------------------

NATIVE_PID = 31337


def write_commit(root, revision, *, local=True, mutate=None, forwarded=None, input_time=2.3034):
    root.mkdir(parents=True, exist_ok=True)
    pose = np.asarray(se3(), dtype=np.float32).astype(np.float64)
    completed = EPOCH + input_time + 0.3
    commit = dict(schema=C.FRONTEND_COMMIT_SCHEMA, policy=C.FRONTEND_COMMIT_POLICY, boundary=C.FRONTEND_BOUNDARIES[0],
                  episode_id=EPISODE, native_child_pid=NATIVE_PID,
                  estimator_instance_id='%s:native:%d' % (EPISODE, NATIVE_PID), estimator_gauge_generation=0,
                  commit_revision=revision, target_joint_revision=revision + 3, input_source_id='stream:000022',
                  input_source_index=22, input_time_s=input_time, input_rgb_sha256='1' * 64, source_id='stream:000020',
                  source_index=20, source_time_s=input_time - 0.2, source_rgb_sha256='2' * 64, keyframe_slot=7,
                  retained_keyframe_count=8, imu_count=231, imu_end_s=2.31, imu_sha256='3' * 64,
                  calibration_sha256='4' * 64, metric_initialized=True, inertial_ba_steps=12, finite_state_status=True,
                  finite_state_scope='all_retained_poses_velocities_biases', T_world_camera=pose.tolist(),
                  velocity_world_body_m_s=[0.25, 0., -0.125], gyro_bias_body_rad_s=[0.001953125, 0., 0.],
                  acc_bias_body_m_s2=[0.0625, 0., 0.], gravity_world_m_s2=[0., 0., -9.81], state_storage_dtype='float32',
                  cpu_completed_monotonic_s=completed)
    if local:
        w, h = 67, 50
        arrays = dict(pose_c2w_cv=pose.astype(np.float32), prepared_rgb=np.zeros((h, w, 3), np.uint8),
                      depth=np.full((h, w), 2., np.float32), depth_valid=np.ones((h, w), bool),
                      static_weight=np.ones((h, w), np.float32), intrinsics_px=np.asarray([43.5, 43.3, 33.4, 24.9], np.float32))
        stream = io.BytesIO()
        np.savez(stream, **arrays)
        data = stream.getvalue()
        sidecar = root / ('%08d.local.npz' % revision)
        sidecar.write_bytes(data)
        commit['local_observation'] = dict(
            schema='activebench_frontend_local_observation_v1', path=str(sidecar), sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data), image_size=[w, h], prepared_image_size=[w * 8, h * 8],
            depth_kind='native_video_inverse_disparity_camera_z',
            depth_validity_policy='strict_positive_v1', depth_metric=True,
            rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8', uncertainty_observed=False,
            arrays={k: dict(dtype=v.dtype.str, shape=list(v.shape), sha256=hashlib.sha256(v.tobytes()).hexdigest())
                    for k, v in arrays.items()},
            cpu_capture_started_monotonic_s=completed - 0.01, cpu_capture_completed_monotonic_s=completed - 0.008,
            persistence_started_monotonic_s=completed - 0.006, persistence_completed_monotonic_s=completed - 0.004)
    if mutate is not None:
        mutate(commit)
    data = C.canonical_json(commit)
    path = root / ('%08d.json' % revision)
    path.write_bytes(data)
    reference = dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), commit_revision=revision)
    return C.make_commit_reference(reference, commit, episode_id=EPISODE,
                                   host_forwarded_monotonic_s=completed + 0.01 if forwarded is None else forwarded)


def commit_validator(root, **overrides):
    values = dict(episode_id=EPISODE, epoch_monotonic_s=EPOCH, commit_root=root,
                  sidecar_validator=C.frontend_local_sidecar())
    values.update(overrides)
    return C.CommitValidator(**values)


def test_commit_reference_is_revalidated_with_the_production_sidecar_hook(tmp_path):
    root = tmp_path / 'frontend_pose_commits'
    validator = commit_validator(root)
    ref = C.decode_message(C.encode_message(write_commit(root, 5)))
    record = validator.validate(ref, received_monotonic_s=ref['host_forwarded_monotonic_s'] + 0.001)
    assert record.commit_revision == 5 and record.local['commit_revision'] == 5
    assert np.array_equal(record.local['arrays']['depth'], np.full((50, 67), 2., np.float32))
    assert record.T_world_camera.shape == (4, 4) and not record.velocity_world_body_m_s.flags.writeable
    assert validator.forwarded == {5: ref['host_forwarded_monotonic_s']}
    plain = write_commit(root, 6, local=False)
    assert validator.validate(plain, received_monotonic_s=plain['host_forwarded_monotonic_s']).local is None
    strict = commit_validator(root, require_local=True)
    assert code_of(strict.validate, plain, received_monotonic_s=plain['host_forwarded_monotonic_s']) == 'commit_sidecar'
    with pytest.raises(C.ReactiveContractError):
        commit_validator(root, sidecar_validator=None)


def test_tampered_or_noncausal_commits_are_rejected(tmp_path):
    root = tmp_path / 'frontend_pose_commits'
    def rejected(ref, validator=None, received=None):
        validator = commit_validator(root) if validator is None else validator
        received = ref['host_forwarded_monotonic_s'] + 0.001 if received is None else received
        return code_of(validator.validate, ref, received_monotonic_s=received)
    ref = write_commit(root, 5)
    assert rejected(dict(ref, sha256='0' * 64)) == 'sha256'
    assert rejected(dict(ref, source_index=21)) == 'commit'                       # reference differs from the record
    assert rejected(ref, received=ref['host_forwarded_monotonic_s'] - 1e-6) == 'clock'
    early = write_commit(root, 7, forwarded=EPOCH + 2.3034 + 0.3 - 0.01)           # forwarded before it completed
    assert rejected(early) == 'clock'
    other = tmp_path / 'elsewhere'
    assert rejected(write_commit(other, 5)) == 'commit'                             # outside the owned root
    Path(ref['path']).write_bytes(json.dumps(json.loads(Path(ref['path']).read_bytes()), indent=1).encode())
    assert rejected(dict(ref, sha256=hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest())) == 'commit'
    def shear(commit):
        commit['T_world_camera'][0][1] += 0.01
    assert rejected(write_commit(root, 8, mutate=shear)) == 'pose'
    def velocity(commit):
        commit['velocity_world_body_m_s'] = [0.1, 0., 0.]                           # not float32 storage
    assert rejected(write_commit(root, 9, mutate=velocity)) == 'commit'
    def gravity(commit):
        commit['gravity_world_m_s2'] = [0., 0., 0.]
    assert rejected(write_commit(root, 10, mutate=gravity)) == 'commit'
    def metric(commit):
        commit['metric_initialized'] = False
    assert rejected(write_commit(root, 11, mutate=metric)) == 'commit'
    tampered = write_commit(root, 12)
    sidecar = root / ('%08d.local.npz' % 12)
    data = bytearray(sidecar.read_bytes()); data[-20] ^= 0xFF; sidecar.write_bytes(bytes(data))
    assert rejected(tampered) == 'commit_sidecar'
    validator = commit_validator(root)
    good = write_commit(root, 13)
    validator.validate(good, received_monotonic_s=good['host_forwarded_monotonic_s'])
    assert rejected(write_commit(root, 13), validator) == 'commit'                 # revision not increasing
    def pid(commit):
        commit['native_child_pid'] = NATIVE_PID + 1
        commit['estimator_instance_id'] = '%s:native:%d' % (EPISODE, NATIVE_PID + 1)
    assert rejected(write_commit(root, 14, mutate=pid), validator) == 'commit'     # native process changed


# -------------------------------------------------------------------------------------------------
# Plan reference (3.3)
# -------------------------------------------------------------------------------------------------

def timed_world(current, n=6):
    samples = []
    for i in range(n):
        step = np.eye(4)
        step[:3, :3] = rotation((0., 1., 0.), 0.05 * i)
        step[:3, 3] = (0.02 * i, -0.01 * i, 0.1 * i)       # forward in the camera frame
        samples.append(dict(t=0.2 * i, c2w=(current @ step).tolist(), speed=0.3))
    return samples


def test_plan_reference_places_the_executed_trajectory_in_the_anchor_camera_frame():
    current = se3(axis=(0.2, 1., 0.4), angle=1.1, t=(3., 1.5, -2.))  # includes roll
    world = timed_world(current)
    ref = C.make_plan_reference(episode_id=EPISODE, plan_id='req-1', anchor_id='%s:anchor:9' % EPISODE,
                                reference_time_s=12.3, motion_generation=4, started_s=12.9, current_c2w_cv=current,
                                timed_world=world, turn_end_s=0.4)
    plan = C.validate_plan_reference(C.decode_message(C.encode_message(ref)), episode_id=EPISODE)
    expected = np.asarray([(np.linalg.inv(current) @ np.asarray(s['c2w']))[:3, 3] for s in world])
    assert np.allclose(plan.samples_anchor_cv[:, :3], expected, atol=1e-12)
    assert np.allclose(plan.samples_anchor_cv[:, :3], [(0.02 * i, -0.01 * i, 0.1 * i) for i in range(6)], atol=1e-12)
    assert plan.end_s == pytest.approx(1.0) and plan.turn_end_s == 0.4 and not plan.samples_anchor_cv.flags.writeable
    backwards = dict(ref, samples_anchor_cv=ref['samples_anchor_cv'][::-1])
    assert code_of(C.validate_plan_reference, backwards, episode_id=EPISODE) == 'plan'
    assert code_of(C.validate_plan_reference, dict(ref, started_s=12.0), episode_id=EPISODE) == 'plan'
    assert code_of(C.validate_plan_reference, dict(ref, turn_end_s=5.), episode_id=EPISODE) == 'plan'
    assert code_of(C.validate_plan_reference, ref, episode_id='other') == 'episode'
    ended = C.make_plan_ended(episode_id=EPISODE, plan_id='req-1', end_s=0.6, cause='hover_hold')
    assert C.validate_plan_ended(C.decode_message(C.encode_message(ended)), episode_id=EPISODE) == ended
    assert code_of(C.make_plan_ended, episode_id=EPISODE, plan_id='req-1', end_s=0.6, cause='collision') == 'plan'
    # own_progress_v1: the host's own non-progress end is a contract cause
    own = C.make_plan_ended(episode_id=EPISODE, plan_id='req-1', end_s=1.5, cause='own_non_progress')
    assert C.validate_plan_ended(C.decode_message(C.encode_message(own)), episode_id=EPISODE) == own


# -------------------------------------------------------------------------------------------------
# Decision pin (3.5; 11.8)
# -------------------------------------------------------------------------------------------------

def pin_now(ring):
    return ring.read_head().published_monotonic_s + 1.


def test_the_pinned_revision_is_unchanged_within_a_decision():
    buffer, ring = new_ring()
    for seq in range(40):
        publish(ring, seq)
    reader = C.ReactiveRing.attach(buffer)
    pin = json.loads(json.dumps(pin_of(reader)))     # as carried in the decision message
    assert C.validate_decision_pin(pin) == dict(instance=INSTANCE, head_revision=40,
                                                published_monotonic_s=reader.read_head().published_monotonic_s,
                                                table_revision=0, forwarded_commits=[[1, EPOCH + 0.05]])
    bank = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader))
    assert bank.commit_sequence == bank.head_revision == 40 and len(bank.frames) == 32
    assert [f.revision for f in bank.frames] == list(range(9, 41))
    copies = {f.revision: np.array(f.depth(1)) for f in bank.frames}
    for seq in range(40, 50):                                 # the child keeps publishing during the decision
        publish(ring, seq)
    assert all(np.array_equal(f.depth(1), copies[f.revision]) for f in bank.frames)
    again = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader))
    assert again.snapshot() == bank.snapshot() and again.newest.revision == 40       # never a newer slot
    newer = C.pin_bank(reader, pin_of(reader), expectation=expectation(),
                       consumption_monotonic_s=pin_now(reader), previous_head_revision=40)
    assert newer.head_revision == 50
    assert code_of(C.pin_bank, reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader),
                   previous_head_revision=50) == 'revision'


def test_a_recycled_pinned_slot_refuses_the_decision():
    buffer, ring = new_ring()
    for seq in range(40):
        publish(ring, seq)
    reader = C.ReactiveRing.attach(buffer)
    pin = pin_of(reader)
    for seq in range(40, 56):                                 # 16 spare slots: still intact
        publish(ring, seq)
    assert C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader)).head_revision == 40
    publish(ring, 56)                                         # revision 57 overwrites revision 9's slot
    with pytest.raises(C.SlotRecycled) as error:
        C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader))
    assert error.value.code == 'layer_slot_recycled'


def test_a_slot_recycled_during_the_copy_refuses_the_decision(monkeypatch):
    buffer, ring = new_ring()
    for seq in range(40):
        publish(ring, seq)
    reader = C.ReactiveRing.attach(buffer)
    pin = pin_of(reader)
    original = reader.read_frame
    state = dict(seq=40)
    def read_and_stall(revision, **kw):
        frame = original(revision, **kw)
        while state['seq'] < 40 + 16 + 3:                     # the writer laps the pinned slots mid-copy
            publish(ring, state['seq']); state['seq'] += 1
        return frame
    monkeypatch.setattr(reader, 'read_frame', read_and_stall)
    with pytest.raises(C.SlotRecycled):
        C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(ring) + 10)


def test_the_pin_uses_the_newest_pose_overlay_and_ignores_previous_occupants():
    buffer, ring = new_ring(n_slots=6, bank_frames=4)
    for seq in range(5):
        publish(ring, seq)
    reader = C.ReactiveRing.attach(buffer)
    header = reader.read_frame(4).header
    pose = dict(header['pose'], pose_revision=header['pose']['pose_revision'] + 10,
                T_odo_camera=se3(angle=0.2, t=(1., 2., 3.)).tolist())
    updated = header['clocks']['published_monotonic_s'] + 0.05
    ring.write_pose_overlay(4, pose, updated_monotonic_s=updated)
    assert code_of(ring.write_pose_overlay, 4, dict(pose), updated_monotonic_s=updated) == 'overlay'   # not newer
    bank = C.pin_bank(reader, pin_of(reader), expectation=expectation(), consumption_monotonic_s=updated + 1)
    frame = {f.revision: f for f in bank.frames}[4]
    assert frame.pose_source == 'overlay' and frame.pose_revision == pose['pose_revision']
    assert np.allclose(frame.T_odo_camera, pose['T_odo_camera'])
    assert {f.revision: f.pose_source for f in bank.frames}[5] == 'header'
    for seq in range(5, 10):                                  # revision 10 reuses revision 4's slot
        publish(ring, seq)
    assert reader.read_overlay(10) is None                    # the previous occupant's overlay is not this frame's
    with pytest.raises(C.SlotRecycled):
        reader.read_frame(4)
    header10 = reader.read_frame(10).header
    ring.write_pose_overlay(10, dict(header10['pose'], pose_revision=header10['pose']['pose_revision'] + 1),
                            updated_monotonic_s=header10['clocks']['published_monotonic_s'] + 0.01)
    with pytest.raises(C.SlotRecycled):
        reader.read_overlay(4)                                # the overlay now belongs to the newer occupant
    assert code_of(ring.write_pose_overlay, 4, dict(pose, pose_revision=99)) == 'overlay'   # not resident
    header5 = reader.read_frame(5).header
    at = header5['clocks']['published_monotonic_s'] + 0.01
    pose5 = dict(header5['pose'], pose_revision=20)
    good = dict(schema=C.POSE_OVERLAY_SCHEMA, revision=5, pose=pose5, updated_monotonic_s=at)
    assert np.allclose(C.validate_pose_overlay(good, header5, consumption_monotonic_s=at + 1), pose5['T_odo_camera'])
    early = dict(good, updated_monotonic_s=at - 0.02)
    assert code_of(C.validate_pose_overlay, early, header5, consumption_monotonic_s=at + 1) == 'clock'   # before its frame
    wrong_time = dict(good, pose=dict(pose, pose_revision=20))                                           # frame 4's IMU end
    assert code_of(C.validate_pose_overlay, wrong_time, header5, consumption_monotonic_s=at + 1) == 'imu_availability'
    stale = dict(good, pose=dict(header5['pose'], pose_revision=1))
    assert code_of(C.validate_pose_overlay, stale, header5, consumption_monotonic_s=at + 1) == 'overlay'  # not newer


def test_an_incremental_pin_equals_a_full_pin_and_keeps_the_recycling_refusal():
    buffer, ring = new_ring()
    for seq in range(40):
        publish(ring, seq)
    reader = C.ReactiveRing.attach(buffer)
    first = C.pin_bank(reader, pin_of(reader), expectation=expectation(),
                       consumption_monotonic_s=pin_now(reader))
    for seq in range(40, 45):
        publish(ring, seq)
    header = reader.read_frame(30).header                     # a re-seed re-poses a frame the bank already holds
    pose = dict(header['pose'], pose_revision=header['pose']['pose_revision'] + 7,
                T_odo_camera=se3(angle=0.3, t=(0.1, 0.2, 0.3)).tolist())
    ring.write_pose_overlay(30, pose, updated_monotonic_s=reader.read_head().published_monotonic_s)
    pin = pin_of(reader)
    incremental = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader),
                             previous_bank=first)
    full = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader))
    assert incremental.snapshot() == full.snapshot() and incremental.reused_frames == 27 and full.reused_frames == 0
    assert all(np.array_equal(a.depth(1), b.depth(1)) and np.array_equal(a.T_odo_camera, b.T_odo_camera)
               for a, b in zip(incremental.frames, full.frames))
    by_revision = {f.revision: f for f in incremental.frames}
    assert by_revision[30].pose_source == 'overlay' and by_revision[30].pose_revision == pose['pose_revision']
    assert code_of(C.pin_bank, reader, pin, expectation=expectation(episode_id=EPISODE, model_identity=dict(
        MODEL, num_tokens=1200)), consumption_monotonic_s=pin_now(reader), previous_bank=first) == 'instance'
    for seq in range(45, 62):                                 # revision 62 overwrites revision 14's slot
        publish(ring, seq)
    with pytest.raises(C.SlotRecycled):
        C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader),
                   previous_bank=incremental)


def test_pin_identity_and_head_checks():
    buffer, ring = new_ring()
    reader = C.ReactiveRing.attach(buffer)
    empty = pin_of(reader)
    assert empty == dict(instance=INSTANCE, head_revision=0, published_monotonic_s=None, table_revision=0,
                         forwarded_commits=[[1, EPOCH + 0.05]])
    assert not C.pin_bank(reader, empty, expectation=expectation()).available       # layer unavailable
    for seq in range(3):
        publish(ring, seq)
    pin = pin_of(reader)
    now = pin_now(reader)
    assert code_of(C.pin_bank, reader, dict(pin, instance='reactive-depth:9:1.0'), expectation=expectation(),
                   consumption_monotonic_s=now) == 'instance'
    assert code_of(C.pin_bank, reader, dict(pin, head_revision=4), expectation=expectation(),
                   consumption_monotonic_s=now) == 'pin'
    assert code_of(C.pin_bank, reader, dict(pin, published_monotonic_s=pin['published_monotonic_s'] + 1),
                   expectation=expectation(), consumption_monotonic_s=now) == 'pin'
    assert code_of(C.pin_bank, reader, dict(pin, extra=1), expectation=expectation(), consumption_monotonic_s=now) == 'pin'
    assert code_of(C.pin_bank, reader, pin, expectation=expectation(stream_instance_id='reactive-depth:9:1.0'),
                   consumption_monotonic_s=now) == 'instance'


# -------------------------------------------------------------------------------------------------
# Verdict slot (3.6)
# -------------------------------------------------------------------------------------------------

def verdict(**overrides):
    values = dict(episode_id=EPISODE, stream_instance_id=INSTANCE, plan_id='req-1', revision=12,
                  computed_monotonic_s=EPOCH + 5., verdict='brake', reason='occ', s_obs_m=0.4, s_now_m=0.1,
                  envelope_m=0.6, t_r_s=0.7, frames_used=6, newest_age_s=0.09)
    values.update(overrides)
    return C.make_verdict(**values)


def test_verdict_slot_round_trip_torn_detection_and_status(tmp_path):
    buffer = bytearray(C.VerdictSlot.SIZE)
    slot = C.VerdictSlot.create(buffer)
    reader = C.VerdictSlot.attach(buffer)
    assert reader.read() is None
    assert slot.write(verdict()) == 1 and reader.read() == verdict()
    steps = slot._write_steps(verdict(verdict='ok', reason=None, revision=13))
    next(steps)
    with pytest.raises(C.TornRead):
        reader.read(max_attempts=2)
    assert reader.read(backoff=lambda attempt: next(steps, None))['revision'] == 13
    current = reader.read()
    now = current['computed_monotonic_s'] + 0.1
    assert C.verdict_status(current, plan_id='req-1', stream_instance_id=INSTANCE, now_monotonic_s=now, max_age_s=0.25) == 'current'
    assert C.verdict_status(None, plan_id='req-1', stream_instance_id=INSTANCE, now_monotonic_s=now, max_age_s=0.25) == 'missing'
    assert C.verdict_status(current, plan_id='req-2', stream_instance_id=INSTANCE, now_monotonic_s=now, max_age_s=0.25) == 'mismatched_plan'
    assert C.verdict_status(current, plan_id='req-1', stream_instance_id='x', now_monotonic_s=now, max_age_s=0.25) == 'mismatched_instance'
    assert C.verdict_status(current, plan_id='req-1', stream_instance_id=INSTANCE, now_monotonic_s=now + 1, max_age_s=0.25) == 'stale'
    for bad in (dict(verdict='ok', reason='occ'), dict(reason=None), dict(s_obs_m=None), dict(verdict='go'),
                dict(newest_age_s=-0.1), dict(reason='gt_clearance')):
        assert code_of(verdict, **bad) == 'verdict'
    assert verdict(verdict='no_judgement', reason='stream_stale', s_obs_m=None)['verdict'] == 'no_judgement'
    root = Path('/dev/shm') if os.access('/dev/shm', os.W_OK) else tmp_path
    path = root / ('raum-reactive-verdict-%d-%d.bin' % (os.getpid(), time.monotonic_ns()))
    try:
        writer = C.VerdictSlot.create_file(path)
        file_reader = C.VerdictSlot.open_file(path)
        writer.write(verdict(revision=20))
        assert file_reader.read()['revision'] == 20
        file_reader.close()
        writer.close()
    finally:
        path.unlink()


def status(record, now, a1=0.25):
    return C.verdict_status(record, plan_id='req-1', stream_instance_id=INSTANCE, now_monotonic_s=now, max_age_s=a1)


def test_verdict_freshness_counts_the_newest_frame_age_review_c4():
    record = verdict(newest_age_s=0.2)
    computed = record['computed_monotonic_s']
    assert C.verdict_effective_age_s(record, computed + 0.04) == pytest.approx(0.24)
    assert status(record, computed + 0.04) == 'current'
    assert status(record, computed + 0.06) == 'stale'          # computed 0.06 s ago, but the frame is 0.26 s old
    assert status(record, computed - 0.01) == 'stale'          # computed after now
    assert C.verdict_effective_age_s(record, computed - 0.01) is None
    no_frame = verdict(verdict='no_judgement', reason='stream_stale', s_obs_m=None, newest_age_s=None)
    assert status(no_frame, computed) == 'stale' and C.verdict_effective_age_s(no_frame, computed) is None


# -------------------------------------------------------------------------------------------------
# Rerun 1: setup declarations (C3), scale methods and pose kinds
# -------------------------------------------------------------------------------------------------

def declared(**scale):
    setup = C.make_setup_identity(stream_instance_id=INSTANCE, model_identity=MODEL, **scale)
    return C.expectation_from_setup(json.loads(json.dumps(setup)), episode_id=EPISODE, epoch_monotonic_s=EPOCH,
                                    prepared_intrinsics=K0)


def test_the_setup_identity_fixes_k_grid_and_factor_and_frames_must_match_review_c3():
    setup = C.make_setup_identity(stream_instance_id=INSTANCE, model_identity=MODEL, grid_convention='stride8_offset0_v1')
    assert setup['schema'] == C.SETUP_IDENTITY_SCHEMA and setup['lower_bound_sigmas'] == 2.
    assert setup['grid_convention'] == 'stride8_offset0_v1' and setup['raw_conservative_factor'] == .85
    production = declared(grid_convention='stride8_offset0_v1')
    assert production.grid_declared and validate(raw(2), expectation=production).revision == 3
    def no_slo(header):                                     # the "no s_lo" ablation frame (k = 0)
        header['scale']['lower_bound_sigmas'] = 0.
        header['scale']['lower'] = header['scale']['value']
    assert code_of(validate, raw(2, mutate=no_slo), expectation=production) == 'scale'
    assert code_of(validate, raw(2, mutate=no_slo)) == 'scale'          # default expectation: the design's k = 2
    ablation = declared(lower_bound_sigmas=0., grid_convention='stride8_offset0_v1')
    assert validate(raw(2, mutate=no_slo), expectation=ablation).scale_lower == .95
    assert code_of(validate, raw(2), expectation=ablation) == 'scale'    # k = 2 frames do not pass a k = 0 setup
    def grid(header):
        header['scale']['grid_convention'] = 'stride8_offset3_v1'
    assert code_of(validate, raw(2, mutate=grid), expectation=production) == 'scale'
    assert validate(raw(2, mutate=grid)).revision == 3      # undeclared grid (first-pass expectation)
    assert not expectation().grid_declared
    legacy = dict(schema=C.SETUP_IDENTITY_SCHEMA_V1, stream_instance_id=INSTANCE, model_identity=MODEL,
                  fallback_model_identities=[])
    old = C.expectation_from_setup(legacy, episode_id=EPISODE, epoch_monotonic_s=EPOCH, prepared_intrinsics=K0)
    assert (old.lower_bound_sigmas, old.grid_convention, old.raw_conservative_factor) == (2., None, .85)
    for bad_setup in (dict(legacy, lower_bound_sigmas=2.), dict(setup, schema=C.SETUP_IDENTITY_SCHEMA_V1),
                      {k: v for k, v in setup.items() if k != 'grid_convention'}):
        assert code_of(C.expectation_from_setup, bad_setup, episode_id=EPISODE, epoch_monotonic_s=EPOCH,
                       prepared_intrinsics=K0) == 'expectation'
    for bad in (dict(lower_bound_sigmas=-1.), dict(lower_bound_sigmas=math.inf), dict(grid_convention='stride4_v1'),
                dict(raw_conservative_factor=1.2), dict(raw_conservative_factor=0.)):
        assert code_of(C.make_setup_identity, stream_instance_id=INSTANCE, model_identity=MODEL, **bad) == 'setup'
        assert code_of(expectation, **bad) == 'expectation'
    # Previous-bank reuse is tied to the whole expectation, scale declarations included.
    assert expectation() == expectation() and expectation() != expectation(grid_convention='stride8_offset0_v1')


def test_premetric_frames_need_raw_conservative_scale_and_a_camera_relative_pose():
    frame = validate(raw(2, mutate=premetric), commits={})               # names no commit: nothing to forward
    assert frame.premetric and frame.pose_kind == 'camera_relative_v1'
    assert frame.occupancy_only and not frame.free_capable               # the takeoff query only, never FREE
    assert np.array_equal(frame.T_odo_camera, np.eye(4)) and np.allclose(frame.gravity_camera_unit, [0., .6, .8])
    assert not frame.gravity_camera_unit.flags.writeable
    assert frame.scale_lower == .85 and frame.header['scale']['value'] == 1.
    assert frame.header['scale']['commit_revision'] is None and frame.pose['base_commit_revision'] is None
    def pose_only(header):
        scale = dict(header['scale'])
        premetric(header)
        header['scale'] = scale
    def scale_only(header):
        pose = dict(header['pose'])
        premetric(header)
        header['pose'] = pose
    assert code_of(validate, raw(2, mutate=pose_only)) == 'premetric'
    assert code_of(validate, raw(2, mutate=scale_only)) == 'premetric'
    def pose_case(change):
        def mutate(header):
            premetric(header)
            change(header['pose'])
        return mutate
    shifted = np.eye(4)
    shifted[1, 3] = 0.01
    for change in (lambda p: p.update(T_odo_camera=shifted.tolist()),                    # a translation
                   lambda p: p.update(T_odo_camera=se3(t=(0., 0., 0.)).tolist()),          # a rotation
                   lambda p: p.update(base_commit_revision=1),
                   lambda p: p.update(sigma_v_m_s=0.1),
                   lambda p: p.update(sigma_a_m_s2=0.005),
                   lambda p: p.update(gravity_camera_unit=[0., 1.2, 0.]),
                   lambda p: p.update(gravity_camera_unit=None),
                   lambda p: p.pop('gravity_camera_unit'),
                   lambda p: p.update(kind='world_v1')):
        assert code_of(validate, raw(2, mutate=pose_case(change))) == 'pose'
    def scale_case(change):
        def mutate(header):
            premetric(header)
            change(header['scale'])
        return mutate
    for change in (lambda s: s.update(commit_revision=1, commit_source_id='stream:000000',
                                      commit_host_forwarded_monotonic_s=EPOCH + 0.05),
                   lambda s: s.update(value=0.95),
                   lambda s: s.update(lower=0.8),
                   lambda s: s.update(n_points=10, n_cells=3)):
        assert code_of(validate, raw(2, mutate=scale_case(change))) == 'scale'
    eighty = declared(raw_conservative_factor=.8)
    assert code_of(validate, raw(2, mutate=premetric), expectation=eighty) == 'scale'
    assert validate(raw(2, mutate=scale_case(lambda s: s.update(lower=.8))), expectation=eighty).scale_lower == .8


def unscaled(commit=True):
    def mutate(header):
        old = header['scale']
        named = dict(commit_revision=old['commit_revision'], commit_source_id=old['commit_source_id'],
                     commit_host_forwarded_monotonic_s=old['commit_host_forwarded_monotonic_s']) if commit else {}
        header['scale'] = C.declared_factor_scale('unscaled', raw_conservative_factor=.85, lower_bound_sigmas=2.,
                                                  grid_convention='stride8_offset0_v1', guard_status='sigma_s>0.05',
                                                  sigma_s=.07, sigma_stat=.03, n_points=400, n_cells=12, **named)
    return mutate


def test_unscaled_frames_are_occupancy_only_at_raw_moge_times_the_factor():
    frame = validate(raw(2, mutate=unscaled()), commits=FORWARDED)
    assert frame.occupancy_only and not frame.free_capable and not frame.premetric and frame.pose_kind == 'odo_v1'
    assert frame.scale_lower == .85 and frame.header['scale']['sigma_s'] == .07     # sigma is a diagnostic here
    assert validate(raw(2, mutate=unscaled(commit=False)), commits=FORWARDED).occupancy_only   # the pose names commit 1
    def partial(header):
        unscaled(commit=False)(header)
        header['scale']['commit_revision'] = 1
    assert code_of(validate, raw(2, mutate=partial)) == 'scale'
    def late(header):
        unscaled()(header)
        header['scale']['commit_host_forwarded_monotonic_s'] = header['clocks']['inference_completed_monotonic_s'] + 1e-6
    assert code_of(validate, raw(2, mutate=late)) == 'scale_commit'
    assert code_of(validate, raw(2, mutate=unscaled()), commits={1: EPOCH + 0.06}) == 'scale_commit'
    def statistical_lower(header):
        unscaled()(header)
        header['scale']['lower'] = math.exp(-2 * .07)
    assert code_of(validate, raw(2, mutate=statistical_lower)) == 'scale'
    def relative_pose(header):
        unscaled(commit=False)(header)
        t = header['identity']['measurement_time_s']
        header['pose'] = C.camera_relative_pose(gravity_camera_unit=[0., 1., 0.], sigma_R_rad=0., pose_revision=1,
                                                imu_end_s=imu_end_for(t), hold_s=t - imu_end_for(t))
    assert code_of(validate, raw(2, mutate=relative_pose)) == 'premetric'
    assert code_of(C.declared_factor_scale, 's3_ba_reprojection_v1', raw_conservative_factor=.85, lower_bound_sigmas=2.,
                   grid_convention='stride8_offset0_v1', guard_status='ok') == 'scale'


def test_free_capability_by_scale_method():
    def method(name):
        def mutate(header):
            header['scale']['method'] = name
        return mutate
    for name in ('s3_ba_reprojection_v1', 'sim3_chain_v1', 'relative_chain_v1'):
        frame = validate(raw(2, mutate=method(name)))
        assert frame.free_capable and not frame.occupancy_only and frame.scale_method == name
    assert validate(raw(2, mutate=method('occupancy_only'))).occupancy_only       # first pass: OCC only
    def sim3_without_commit(header):
        header['scale'].update(method='sim3_chain_v1', commit_revision=None)
    assert code_of(validate, raw(2, mutate=sim3_without_commit)) == 'scale'
    assert set(C.SCALE_METHODS) == C.FREE_CAPABLE_SCALE_METHODS | C.DECLARED_FACTOR_SCALE_METHODS | {'occupancy_only'}


def test_kinded_odo_poses_and_the_first_pass_pose_group_are_both_odo_v1():
    legacy = validate(raw(2))
    assert legacy.pose_kind == 'odo_v1' and legacy.gravity_camera_unit is None and set(legacy.pose) == C.POSE_FIELDS
    def kinded(gravity):
        def mutate(header):
            header['pose'] = dict(header['pose'], kind='odo_v1', gravity_camera_unit=gravity)
        return mutate
    frame = validate(raw(2, mutate=kinded([0., 1., 0.])), commits=FORWARDED)
    assert frame.pose_kind == 'odo_v1' and np.array_equal(frame.gravity_camera_unit, [0., 1., 0.])
    assert validate(raw(2, mutate=kinded(None))).gravity_camera_unit is None
    for bad in ([0., 2., 0.], [0., 1.], [0., math.nan, 1.]):
        if any(isinstance(v, float) and math.isnan(v) for v in bad):        # the packer refuses NaN: forge the header
            frame = raw(2, mutate=kinded([0., 1., 0.]))
            forged = json.loads(json.dumps(frame.header))
            forged['pose']['gravity_camera_unit'][1] = float('nan')
            assert code_of(validate, C.RawFrame(revision=3, slot=0, header=forged, body=frame.body,
                                                layout=frame.layout)) == 'pose'
            continue
        assert code_of(validate, raw(2, mutate=kinded(bad))) == 'pose'
    def no_base(header):
        kinded(None)(header)
        header['pose']['base_commit_revision'] = None
    assert code_of(validate, raw(2, mutate=no_base)) == 'pose'
    def half_kinded(header):                                 # kind without gravity_camera_unit
        header['pose'] = dict(header['pose'], kind='odo_v1')
    assert code_of(validate, raw(2, mutate=half_kinded)) == 'pose'


def test_an_overlay_keeps_the_frames_pose_kind():
    odo = raw(2).header
    premetric_header = raw(2, mutate=premetric).header
    at = odo['clocks']['published_monotonic_s'] + 0.01
    t = odo['identity']['measurement_time_s']
    relative = C.camera_relative_pose(gravity_camera_unit=[0., 1., 0.], sigma_R_rad=0., pose_revision=50,
                                      imu_end_s=imu_end_for(t), hold_s=t - imu_end_for(t))
    overlay = dict(schema=C.POSE_OVERLAY_SCHEMA, revision=3, pose=relative, updated_monotonic_s=at)
    assert code_of(C.validate_pose_overlay, overlay, odo, consumption_monotonic_s=at + 1) == 'overlay'
    into_odo = dict(overlay, pose=dict(odo['pose'], pose_revision=50))            # a pre-metric frame re-posed into odo
    assert code_of(C.validate_pose_overlay, into_odo, premetric_header, consumption_monotonic_s=at + 1) == 'overlay'
    same_kind = dict(overlay, pose=dict(relative, gravity_camera_unit=[0., .6, .8]))
    assert np.array_equal(C.validate_pose_overlay(same_kind, premetric_header, consumption_monotonic_s=at + 1), np.eye(4))


# -------------------------------------------------------------------------------------------------
# Rerun 1: anchor/state table (C1), pinned with the head; forwarding evidence (C2)
# -------------------------------------------------------------------------------------------------

def table_rows(first_seq, n, *, metric=True, mark=0.):
    rows = []
    for seq in range(first_seq, first_seq + n):
        t = 0.5 + 0.1 * seq + 0.0034                         # the frame fixture's time base
        end = imu_end_for(t)
        rows.append(dict(anchor_id='sensor-%d' % seq, sequence=seq, measurement_time_s=t,
                         kind='odo_v1' if metric else 'camera_relative_v1',
                         T_odo_camera=(se3(angle=0.01 * seq, t=(mark, 0.05 * seq, 0.)) if metric else np.eye(4)).tolist(),
                         pose_revision=seq + 1, base_commit_revision=1 if metric else None,
                         sigma_v_m_s=0.1 if metric else 0., sigma_a_m_s2=0.005 if metric else 0., sigma_R_rad=0.001,
                         imu_end_s=end, hold_s=t - end))
    return rows


def table_state(rows, *, metric=True):
    end = rows[-1]['imu_end_s']
    return dict(time_s=end + 0.01, kind='odo_v1' if metric else 'camera_relative_v1',
                T_odo_camera=rows[-1]['T_odo_camera'] if metric else np.eye(4).tolist(),
                velocity_odo_m_s=[0.2, 0., 0.1] if metric else None, gravity_camera_unit=[0., 1., 0.],
                pose_revision=rows[-1]['pose_revision'] + 1, base_commit_revision=1 if metric else None,
                sigma_v_m_s=0.1 if metric else 0., sigma_a_m_s2=0.005 if metric else 0., sigma_R_rad=0.002,
                imu_end_s=end)


def table_time(rows):
    return EPOCH + rows[-1]['measurement_time_s'] + 0.05


def test_table_round_trip_anchor_lookup_and_state():
    buffer, ring = new_ring()
    reader = C.ReactiveRing.attach(buffer)
    assert reader.version == 2 and reader.has_table and reader.read_table_head() == C.TableHead(0, None, None)
    publish(ring, 0)
    rows = table_rows(0, 64)
    published = table_time(rows)
    result = ring.publish_table(rows, table_state(rows), published_monotonic_s=published)
    assert (result.revision, result.n_rows, result.head_revision) == (1, 64, 1)
    assert reader.read_table_head() == C.TableHead(1, published, 1)
    table = C.validate_table(reader.read_table(1), expectation=expectation(), consumption_monotonic_s=published + 0.01,
                             commits=FORWARDED)
    assert len(table) == 64 and table.anchor_ids[0] == 'sensor-0' and table.head_revision == 1
    row = table.anchor('sensor-17')
    assert row.sequence == 17 and row.metric and row.base_commit_revision == 1 and row.pose_revision == 18
    assert np.array_equal(row.T_odo_camera, rows[17]['T_odo_camera']) and row.hold_s == pytest.approx(0.0134)
    assert row.sigma_t(2.) == pytest.approx(0.1 * 2 + 0.5 * 0.005 * 4)
    assert not row.T_odo_camera.flags.writeable and not table.rows.flags.writeable
    with pytest.raises(TypeError):
        table.index['sensor-0'] = 5
    assert code_of(table.anchor, 'sensor-999') == 'anchor_unavailable'
    state = table.state
    assert state.metric and state.time_s == pytest.approx(rows[-1]['imu_end_s'] + 0.01)
    assert np.array_equal(state.velocity_odo_m_s, [0.2, 0., 0.1]) and not state.velocity_odo_m_s.flags.writeable
    assert np.array_equal(state.gravity_camera_unit, [0., 1., 0.]) and state.base_commit_revision == 1
    # A rolling TABLE_ROW_DTYPE array (what T3 may keep) publishes the same content as the row mappings.
    again = ring.publish_table(C.table_rows_array(rows), C.table_state_array(table_state(rows)),
                               published_monotonic_s=published)
    second = C.validate_table(reader.read_table(again.revision), expectation=expectation(),
                              consumption_monotonic_s=published, commits=FORWARDED)
    assert again.revision == 2 and np.array_equal(second.rows, table.rows) and second.anchor_ids == table.anchor_ids
    assert np.array_equal(second.state.T_odo_camera, table.state.T_odo_camera)
    assert (second.state.time_s, second.state.pose_revision) == (table.state.time_s, table.state.pose_revision)
    assert code_of(ring.publish_table, table_rows(0, 65), table_state(rows), published_monotonic_s=published) == 'table'
    assert reader.read_table_head().revision == 2                        # refused: nothing written
    with pytest.raises(C.ReactiveContractError):
        reader.publish_table(rows, table_state(rows))                    # readers are read-only


def test_premetric_rows_and_a_premetric_state():
    rows = table_rows(0, 5, metric=False) + table_rows(5, 3)
    table = C.validate_table(C.table_from_parts(rows, table_state(rows), revision=1,
                                                published_monotonic_s=table_time(rows)),
                             expectation=expectation(), consumption_monotonic_s=table_time(rows), commits=FORWARDED)
    assert code_of(table.anchor, 'sensor-2') == 'anchor_unavailable'     # pre-metric: no odo pose
    early = table.anchor('sensor-2', require_metric=False)
    assert early.pose_kind == 'camera_relative_v1' and early.base_commit_revision is None and not early.metric
    assert np.array_equal(early.T_odo_camera, np.eye(4)) and table.anchor('sensor-6').metric
    takeoff = table_rows(0, 4, metric=False)
    before = C.validate_table(C.table_from_parts(takeoff, table_state(takeoff, metric=False), revision=1,
                                                 published_monotonic_s=table_time(takeoff)),
                              expectation=expectation(), consumption_monotonic_s=table_time(takeoff), commits={})
    assert not before.state.metric and before.state.velocity_odo_m_s is None     # unknown, never zero
    assert before.state.base_commit_revision is None


def _break(case, rows, state):
    if case == 'shear':
        rows[3]['T_odo_camera'][0][1] += 1e-3
    elif case == 'reflection':
        rows[3]['T_odo_camera'] = (np.diag([-1., 1., 1., 1.]) @ np.asarray(rows[3]['T_odo_camera'])).tolist()
    elif case == 'last_row':
        rows[3]['T_odo_camera'][3][0] = 1e-9
    elif case == 'nonfinite':
        rows[3]['T_odo_camera'][0][3] = math.inf
    elif case == 'imu_beyond':
        rows[2]['imu_end_s'] += 0.01
        rows[2]['hold_s'] = rows[2]['measurement_time_s'] - rows[2]['imu_end_s']
    elif case == 'hold_long':
        rows[2]['imu_end_s'] -= 0.02
        rows[2]['hold_s'] = rows[2]['measurement_time_s'] - rows[2]['imu_end_s']
    elif case == 'sequence_order':
        rows[3], rows[4] = rows[4], rows[3]
    elif case == 'duplicate_anchor':
        rows[4]['anchor_id'] = rows[3]['anchor_id']
    elif case == 'relative_translation':
        rows[1].update(kind='camera_relative_v1', base_commit_revision=None, sigma_v_m_s=0., sigma_a_m_s2=0.)
    elif case == 'relative_commit':
        rows[1].update(kind='camera_relative_v1', T_odo_camera=np.eye(4).tolist(), sigma_v_m_s=0., sigma_a_m_s2=0.)
    elif case == 'negative_sigma':
        rows[5]['sigma_v_m_s'] = -0.1
    elif case == 'state_velocity_unknown':
        state['velocity_odo_m_s'] = None                    # an odo_v1 state needs its velocity
    elif case == 'state_gravity':
        state['gravity_camera_unit'] = [0., 2., 0.]
    elif case == 'state_older_imu':
        state['imu_end_s'] = rows[-1]['imu_end_s'] - 0.01
        state['time_s'] = state['imu_end_s']
    elif case == 'state_time':
        state['time_s'] = state['imu_end_s'] + 0.05
    else:
        raise AssertionError(case)


TABLE_BREAKS = {'shear': 'pose', 'reflection': 'pose', 'last_row': 'pose', 'nonfinite': 'pose',
                'imu_beyond': 'imu_availability', 'hold_long': 'imu_availability', 'sequence_order': 'table',
                'duplicate_anchor': 'table', 'relative_translation': 'pose', 'relative_commit': 'pose',
                'negative_sigma': 'sigma', 'state_velocity_unknown': 'pose', 'state_gravity': 'pose',
                'state_older_imu': 'imu_availability', 'state_time': 'imu_availability'}


@pytest.mark.parametrize('case', sorted(TABLE_BREAKS))
def test_invalid_tables_are_refused_by_the_writer_and_by_every_reader(case):
    rows = table_rows(0, 8)
    state = table_state(rows)
    _break(case, rows, state)
    _, ring = new_ring(n_slots=4, bank_frames=2, n_tables=2)
    assert code_of(ring.publish_table, rows, state, published_monotonic_s=table_time(rows)) == TABLE_BREAKS[case]
    assert ring.read_table_head().revision == 0                          # nothing was written
    forged = C.table_from_parts(rows, state, revision=1, published_monotonic_s=table_time(rows))   # no content check
    assert code_of(C.validate_table, forged, expectation=expectation(), consumption_monotonic_s=table_time(rows),
                   commits=FORWARDED) == TABLE_BREAKS[case]


def test_table_record_structure_is_exact():
    rows = table_rows(0, 3)
    for change in (lambda r: r.update(extra=1), lambda r: r.pop('hold_s'), lambda r: r.update(kind='world_v1'),
                   lambda r: r.update(anchor_id='x' * (C.ANCHOR_ID_BYTES + 1)), lambda r: r.update(anchor_id=''),
                   lambda r: r.update(anchor_id='a\x00b'), lambda r: r.update(base_commit_revision=0),
                   lambda r: r.update(T_odo_camera=[[1., 0.], [0., 1.]]), lambda r: r.update(pose_revision=0)):
        broken = copy.deepcopy(rows)
        change(broken[1])
        assert code_of(C.table_rows_array, broken) == 'table'
    state = table_state(rows)
    for change in (lambda s: s.update(extra=1), lambda s: s.update(kind='x'), lambda s: s.update(pose_revision=0)):
        broken = dict(state)
        change(broken)
        assert code_of(C.table_state_array, broken) == 'table'
    assert code_of(C.table_rows_array, np.zeros(3, np.float64)) == 'table'
    assert code_of(C.table_state_array, np.zeros(2, C.TABLE_STATE_DTYPE)) == 'table'


def test_table_clocks_revision_and_forwarding_evidence():
    rows = table_rows(0, 8)
    published = table_time(rows)
    good = C.table_from_parts(rows, table_state(rows), revision=1, published_monotonic_s=published)
    assert C.validate_table(good, expectation=expectation(), consumption_monotonic_s=published, commits=FORWARDED)
    def rejected(raw_table, **kw):
        kw.setdefault('consumption_monotonic_s', published + 1)
        kw.setdefault('commits', FORWARDED)
        return code_of(C.validate_table, raw_table, expectation=expectation(), **kw)
    early = C.table_from_parts(rows, table_state(rows), revision=1,
                               published_monotonic_s=EPOCH + rows[-1]['measurement_time_s'] - 0.001)
    assert rejected(early) == 'clock'                                    # published before the newest exposure
    assert rejected(good, consumption_monotonic_s=published - 0.001) == 'clock'
    assert rejected(good, commits={}) == 'scale_commit'                  # base commit never forwarded
    assert rejected(good, commits={1: published + 0.01}) == 'scale_commit'   # forwarded after the table
    assert rejected(C.RawTable(revision=2, slot=-1, body=good.body)) == 'revision'
    assert code_of(C.validate_table, good.body, expectation=expectation()) == 'table'


def test_table_head_is_written_last_torn_reads_are_retried_and_recycling_refuses():
    buffer, ring = new_ring(n_slots=4, bank_frames=2, n_tables=3)
    reader = C.ReactiveRing.attach(buffer)
    rows = table_rows(0, 8)
    ring.publish_table(rows, table_state(rows), published_monotonic_s=table_time(rows))
    steps = ring._publish_table_steps(rows, table_state(rows), table_time(rows))
    assert next(steps) == 'begin'
    assert reader.read_table_head().revision == 1                       # not announced yet
    with pytest.raises(C.TornRead):
        reader.read_table(2, max_attempts=2)
    assert reader.torn_retries == 2
    raw_table = reader.read_table(2, backoff=lambda attempt: next(steps))   # body, end: then consistent
    assert reader.read_table_head().revision == 1 and raw_table.revision == 2
    published = next(steps)
    assert published.revision == 2 and reader.read_table_head().revision == 2
    C.validate_table(raw_table, expectation=expectation(), consumption_monotonic_s=table_time(rows) + 1,
                     commits=FORWARDED)
    for _ in range(2):
        ring.publish_table(rows, table_state(rows), published_monotonic_s=table_time(rows))
    with pytest.raises(C.SlotRecycled) as error:                         # revision 4 reused revision 1's slot
        reader.read_table(1)
    assert error.value.code == 'layer_slot_recycled' and not reader.table_slot_holds(1) and reader.table_slot_holds(4)
    with pytest.raises(C.RevisionUnavailable):
        reader.read_table(5)


def test_a_version_1_ring_has_no_table_and_its_pins_say_so():
    buffer, ring = new_ring(n_tables=0)
    reader = C.ReactiveRing.attach(buffer)
    assert len(buffer) == C.ReactiveRing.HEADER_PAGE + C.RING_SLOTS * (ring.layout.slot_size + C.ReactiveRing.OVERLAY_SIZE)
    assert reader.version == 1 and not reader.has_table and 'n_tables' not in reader.identity
    publish(ring, 0)
    pin = pin_of(reader)
    assert pin['table_revision'] is None
    bank = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=pin_now(reader))
    assert bank.table is None and bank.table_revision is None and bank.available
    rows = table_rows(0, 2)
    assert code_of(ring.publish_table, rows, table_state(rows)) == 'ring'
    assert code_of(reader.read_table_head) == 'ring'
    assert code_of(C.ReactiveRing.create, bytearray(C.ReactiveRing.required_size(n_tables=0)), episode_id=EPISODE,
                   stream_instance_id=INSTANCE) == 'ring'               # a version 2 ring does not fit


def test_pin_bank_requires_forwarding_evidence_and_checks_it_review_c2():
    buffer, ring = new_ring()
    for seq in range(5):
        publish(ring, seq)
    reader = C.ReactiveRing.attach(buffer)
    now = pin_now(reader)
    bare = C.make_decision_pin(reader)                                   # no forwarding log
    assert bare['forwarded_commits'] is None
    assert code_of(C.pin_bank, reader, bare, expectation=expectation(), consumption_monotonic_s=now) == \
        'forwarding_evidence'
    own = C.pin_bank(reader, bare, expectation=expectation(), consumption_monotonic_s=now, commits=FORWARDED)
    assert own.forwarding_evidence == 'consumer' and dict(own.forwarded) == FORWARDED
    pin = json.loads(json.dumps(pin_of(reader)))                         # as the goal child receives it
    bank = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=now)
    assert bank.forwarding_evidence == 'pin' and dict(bank.forwarded) == FORWARDED and bank.snapshot() == own.snapshot()
    both = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=now, commits=FORWARDED)
    assert both.forwarding_evidence == 'pin+consumer'
    def refused(pin_, **kw):
        return code_of(C.pin_bank, reader, pin_, expectation=expectation(), consumption_monotonic_s=now, **kw)
    assert refused(pin_of(reader, forwarded={2: EPOCH + 0.05})) == 'scale_commit'      # named commit not in the log
    assert refused(pin_of(reader, forwarded={1: EPOCH + 0.06})) == 'scale_commit'      # another forwarding time
    assert refused(pin_of(reader, forwarded={})) == 'scale_commit'
    assert refused(pin, commits={1: EPOCH + 0.07}) == 'scale_commit'                   # pin and consumer disagree
    # An overlay re-posing a frame onto commit 2 needs commit 2 forwarded no later than the overlay was written.
    header = reader.read_frame(5).header
    updated = header['clocks']['published_monotonic_s'] + 0.05
    ring.write_pose_overlay(5, dict(header['pose'], pose_revision=99, base_commit_revision=2),
                            updated_monotonic_s=updated)
    assert refused(pin_of(reader, forwarded={1: EPOCH + 0.05, 2: updated + 0.01})) == 'scale_commit'
    assert C.pin_bank(reader, pin_of(reader, forwarded={1: EPOCH + 0.05, 2: updated}), expectation=expectation(),
                      consumption_monotonic_s=now).newest.pose_revision == 99
    # The pin ships the newest PIN_FORWARDED_TAIL entries, sorted; malformed logs are refused.
    log = {r: EPOCH + 0.01 * r for r in range(300, 0, -1)}
    tail = pin_of(reader, forwarded=log)['forwarded_commits']
    assert len(tail) == C.PIN_FORWARDED_TAIL and tail[0] == [300 - C.PIN_FORWARDED_TAIL + 1, log[173]] and tail[-1][0] == 300
    assert C.forwarding_log({3: dict(host_forwarded_monotonic_s=2.)}) == [[3, 2.]]
    for bad in ([[1, 2.], [1, 3.]], [[2, 1.], [1, 1.]], [[0, 1.]], [[1, 'x']], [[1]], 'log'):
        assert code_of(C.validate_decision_pin, dict(pin, forwarded_commits=bad)) == 'pin'
    assert code_of(C.validate_decision_pin, dict(pin, table_revision=-1)) == 'pin'
    assert code_of(pin_of, reader, forwarded={0: 1.}) == 'pin'
    # A first-pass pin (three fields) still parses; it carries no evidence, so the caller must supply its own.
    legacy = {k: pin[k] for k in C.PIN_FIELDS_V1}
    assert C.validate_decision_pin(legacy) is legacy
    assert refused(legacy) == 'forwarding_evidence'
    assert C.pin_bank(reader, legacy, expectation=expectation(), consumption_monotonic_s=now,
                      commits={1: EPOCH + 0.05, 2: updated}).table is None


def test_the_pin_carries_the_table_revision_and_pin_bank_copies_exactly_that_table():
    buffer, ring = new_ring(n_tables=4)
    reader = C.ReactiveRing.attach(buffer)
    for seq in range(6):
        publish(ring, seq)
    assert pin_of(reader)['table_revision'] == 0
    assert C.pin_bank(reader, pin_of(reader), expectation=expectation(), consumption_monotonic_s=pin_now(reader)).table is None
    def table(mark):
        rows = table_rows(0, 6, mark=mark)
        return ring.publish_table(rows, table_state(rows), published_monotonic_s=table_time(rows))
    table(1.)
    pin = pin_of(reader)
    assert pin['table_revision'] == 1
    table(2.)
    table(3.)                                                            # the child keeps publishing
    now = pin_now(reader) + 1.
    first = C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=now)
    assert first.table.revision == first.table_revision == 1 and first.snapshot()[3] == 1
    assert first.table.anchor('sensor-3').T_odo_camera[0, 3] == 1.      # the pinned version, not the newest
    newer = C.pin_bank(reader, pin_of(reader), expectation=expectation(), consumption_monotonic_s=now,
                       previous_bank=first)
    assert newer.table.revision == 3 and not newer.reused_table and newer.table.anchor('sensor-3').T_odo_camera[0, 3] == 3.
    same = C.pin_bank(reader, pin_of(reader), expectation=expectation(), consumption_monotonic_s=now, previous_bank=newer)
    assert same.reused_table and same.table is newer.table and same.reused_frames == 6
    assert same.snapshot() == C.pin_bank(reader, pin_of(reader), expectation=expectation(),
                                         consumption_monotonic_s=now).snapshot()
    assert code_of(C.pin_bank, reader, dict(pin, table_revision=99), expectation=expectation(),
                   consumption_monotonic_s=now) == 'pin'
    table(4.)
    table(5.)                                                            # revision 5 overwrites revision 1's slot
    with pytest.raises(C.SlotRecycled):
        C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=now)
    with pytest.raises(C.SlotRecycled):                                  # reuse keeps the refusal
        C.pin_bank(reader, pin, expectation=expectation(), consumption_monotonic_s=now, previous_bank=first)


def test_the_bank_keeps_premetric_frames_apart_from_odo_frames():
    buffer, ring = new_ring()
    reader = C.ReactiveRing.attach(buffer)
    for seq in range(2):
        publish(ring, seq, mutate=premetric)                             # before the first metric commit
    takeoff = C.pin_bank(reader, pin_of(reader, forwarded={}), expectation=expectation(),
                         consumption_monotonic_s=pin_now(reader))        # pre-metric frames name no commit
    assert not takeoff.available and takeoff.newest is None and takeoff.frames == ()
    assert [f.revision for f in takeoff.premetric_frames] == [1, 2] and takeoff.newest_any.revision == 2
    for seq in range(2, 5):
        publish(ring, seq)
    bank = C.pin_bank(reader, pin_of(reader), expectation=expectation(), consumption_monotonic_s=pin_now(reader),
                      previous_bank=takeoff)
    assert [f.revision for f in bank.frames] == [3, 4, 5] and [f.revision for f in bank.premetric_frames] == [1, 2]
    assert all(not f.premetric for f in bank.frames) and all(f.premetric for f in bank.premetric_frames)
    assert bank.available and bank.newest.revision == 5 == bank.newest_any.revision and bank.reused_frames == 2
    assert [f.revision for f in bank.all_frames] == [1, 2, 3, 4, 5]
    assert [r for r, _ in bank.snapshot()[2]] == [1, 2, 3, 4, 5]


def test_readers_back_off_by_default_so_a_descheduled_writer_does_not_fail_the_read(monkeypatch):
    buffer, ring = new_ring()
    reader = C.ReactiveRing.attach(buffer)
    publish(ring, 0)
    header, arrays = parts(1)
    steps = ring._publish_steps(header, arrays, header['clocks']['inference_completed_monotonic_s'] + 0.002)
    next(steps)                                                          # the writer stalls mid-write
    calls, real = [], C.default_backoff
    def spy(attempt):
        calls.append(attempt)
        if attempt == 20:                                                # ... and resumes ~10 ms later
            next(steps)
            next(steps)
        real(attempt)
    monkeypatch.setattr(C, 'default_backoff', spy)
    frame = reader.read_frame(2)                                         # no explicit backoff
    assert calls == list(range(21)) and validate(frame).revision == 2
    started = time.perf_counter()
    for attempt in range(64):
        real(attempt)
    assert 0.03 < time.perf_counter() - started < 0.5                    # about 45 ms in all


def _table_writer_main(path, tables, epoch, with_frames):
    """Subprocess writer for the table stress: publishes tables (and frames) as fast as it can into a ring with
    two table versions, so every read of the older version races the next write. Every row and the state carry
    the table revision; one write in three stalls 50 us between body and seq_end (a slow writer)."""
    ring = C.ReactiveRing.create_file(path, episode_id=EPISODE, stream_instance_id=INSTANCE, n_slots=4, bank_frames=2,
                                      n_tables=2)
    base = table_rows(0, 64)
    rows, state = C.table_rows_array(base), C.table_state_array(table_state(base))
    _, arrays = parts(0)
    for revision in range(1, tables + 1):
        if with_frames:
            now = time.monotonic()
            header, _unused = parts(revision - 1, t=now - epoch - 0.1, epoch=epoch, done=now - 0.001, arrays=False)
            header['scale']['commit_host_forwarded_monotonic_s'] = epoch + 0.01
            ring.publish(header, arrays, published_monotonic_s=time.monotonic())
        seq = np.arange(64) + revision
        t = 0.1 * seq + 0.0034
        end = (np.floor(t * 100 + 1e-9) - 1) / 100
        rows['sequence'], rows['measurement_time_s'], rows['imu_end_s'], rows['hold_s'] = seq, t, end, t - end
        rows['anchor_id'] = np.array(['sensor-%d' % s for s in seq], dtype=rows.dtype['anchor_id'])
        rows['T_odo_camera'][:, 0, 3] = revision
        rows['pose_revision'] = revision
        state['imu_end_s'], state['time_s'], state['pose_revision'] = end[-1], end[-1] + 0.01, revision
        state['T_odo_camera'][0, 0, 3] = revision
        for phase in ring._publish_table_steps(rows, state, time.monotonic()):
            if phase == 'body' and revision % 3 == 0:
                stall = time.perf_counter() + 50e-6
                while time.perf_counter() < stall:
                    pass
    ring.close()


def _start_table_writer(tmp_path, tables, with_frames):
    root = Path('/dev/shm') if os.access('/dev/shm', os.W_OK) else tmp_path
    workdir = root / ('raum-reactive-table-test-%d-%d' % (os.getpid(), time.monotonic_ns()))
    workdir.mkdir()
    path = workdir / 'ring.bin'
    epoch = time.monotonic() - (0.1 * (tables + 64) + 100.)          # every synthetic packet time lies in the past
    script = ("import importlib.util, sys\n"
              "spec = importlib.util.spec_from_file_location('reactive_contract_test', sys.argv[1])\n"
              "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n"
              "module._table_writer_main(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5] == '1')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO / 'src'), os.environ.get('PYTHONPATH')])))
    writer = subprocess.Popen([sys.executable, '-c', script, __file__, str(path), str(tables), repr(epoch),
                               '1' if with_frames else '0'], env=env, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 30
    while not path.exists():
        assert writer.poll() is None and time.monotonic() < deadline, writer.stderr.read() if writer.poll() else ''
        time.sleep(0.001)
    return writer, workdir, path, epoch


def _cleanup(writer, workdir):
    if writer.poll() is None:
        writer.kill()
    for item in workdir.iterdir():
        item.unlink()
    workdir.rmdir()


def test_concurrent_table_writer_process_never_yields_a_torn_or_mixed_table(tmp_path):
    writer, workdir, path, epoch = _start_table_writer(tmp_path, 10000, False)
    try:
        reader = C.ReactiveRing.open_file(path)
        expected, commits = expectation(epoch_monotonic_s=epoch), {1: epoch + 0.01}
        ok = recycled = 0
        last = 0
        while writer.poll() is None:
            head = reader.read_table_head().revision
            assert head >= last
            last = head
            if head < 3:
                continue
            target = head - 1                                            # the version the writer overwrites next
            try:
                table = C.validate_table(reader.read_table(target), expectation=expected,
                                         consumption_monotonic_s=time.monotonic(), commits=commits)
            except C.SlotRecycled:
                recycled += 1
                continue
            assert table.revision == target and table.state.pose_revision == target
            assert np.all(table.rows['T_odo_camera'][:, 0, 3] == target) and np.all(table.rows['pose_revision'] == target)
            assert np.array_equal(table.rows['sequence'], np.arange(64) + target)
            assert table.anchor_ids[0] == 'sensor-%d' % target and table.state.T_odo_camera[0, 3] == target
            ok += 1
        assert writer.wait(timeout=60) == 0, writer.stderr.read()
        reader.close()
        assert ok > 50 and recycled > 0 and reader.torn_retries > 0, (ok, recycled, reader.torn_retries)
    finally:
        _cleanup(writer, workdir)


def test_concurrent_pins_see_the_table_and_frames_of_one_pin(tmp_path):
    writer, workdir, path, epoch = _start_table_writer(tmp_path, 1500, True)
    try:
        reader = C.ReactiveRing.open_file(path)
        expected = expectation(epoch_monotonic_s=epoch)
        log = {1: epoch + 0.01}
        ok = refused = 0
        bank = None
        while writer.poll() is None:
            pin = pin_of(reader, forwarded=log)
            if pin['head_revision'] < 3 or not pin['table_revision']:
                continue
            try:
                bank = C.pin_bank(reader, pin, expectation=expected, consumption_monotonic_s=time.monotonic(),
                                  previous_bank=bank)
            except C.SlotRecycled:
                refused += 1
                bank = None
                continue
            assert bank.head_revision == pin['head_revision'] and bank.table.revision == pin['table_revision']
            assert [f.revision for f in bank.frames] == [pin['head_revision'] - 1, pin['head_revision']]
            assert pin['table_revision'] >= pin['head_revision'] - 1             # read right after the head
            assert np.all(bank.table.rows['T_odo_camera'][:, 0, 3] == bank.table.revision)
            assert bank.table.head_revision == bank.table.revision               # written after its frame
            ok += 1
        assert writer.wait(timeout=60) == 0, writer.stderr.read()
        reader.close()
        assert ok > 20, (ok, refused)
    finally:
        _cleanup(writer, workdir)
