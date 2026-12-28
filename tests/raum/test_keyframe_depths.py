"""S6: reactive/keyframe_depths.py (the planning map's rays from scale-aligned MoGe frames) and the evidence hook."""
import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from raum.reactive import contract as C
from raum.reactive.keyframe_depths import KeyframeDepthArchive

EPISODE, EPOCH = 'ep-s6', 50.
INSTANCE = C.make_stream_instance_id(1, EPOCH)
MODEL = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64, num_tokens=1600,
             precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)
K = C.prepared_intrinsics((415.69219381653056, 415.69219381653056, 319.5, 239.5))


def reactive_frame(seq, t, *, depth_m=2., value=1.2, method='s3_ba_reprojection_v1', revision=None):
    """A validated contract frame: prepared depth ``depth_m`` stored scaled by the lower bound value exp(-2 sigma_s)."""
    done = EPOCH + t + .09
    lower = value * math.exp(-2. * .01)
    identity = dict(episode_id=EPISODE, stream_instance_id=INSTANCE, sequence=seq, source_id=C.source_id_for(seq),
                    measurement_time_s=t, controller_anchor_id='sensor-%d' % seq, motion_generation=0,
                    rgb_sha256=hashlib.sha256(b'x%d' % seq).hexdigest())
    clocks = dict(availability_monotonic_s=EPOCH + t + .03, host_ack_monotonic_s=EPOCH + t + .04,
                  child_received_monotonic_s=EPOCH + t + .045, mailbox_wait_s=.001, read_decode_s=.003,
                  inference_started_monotonic_s=done - .03, inference_completed_monotonic_s=done, gpu_inference_s=.028,
                  dropped_since_previous=0)
    scale = dict(value=value, lower=lower, sigma_stat=.01, sigma_s=.01, lower_bound_sigmas=2., shape_margin=.05,
                 method=method, commit_revision=1, commit_source_id='stream:000003',
                 commit_host_forwarded_monotonic_s=EPOCH + .5, n_points=900, n_cells=60, n_occluded_rejected=0,
                 grid_convention='stride8_offset0_v1', guard_status='ok')
    pose = dict(T_odo_camera=np.eye(4).tolist(), sigma_v_m_s=.01, sigma_a_m_s2=.005, sigma_R_rad=0., pose_revision=1,
                base_commit_revision=1, imu_end_s=round(t - .01, 2), hold_s=round(t - round(t - .01, 2), 6))
    header = C.make_frame_header(identity=identity, clocks=clocks, model=MODEL, scale=scale, pose=pose,
                                 prepared_intrinsics=K)
    arrays = C.depth_pyramid(np.full((400, 536), depth_m, np.float32), scale=lower)
    frame = C.frame_from_parts(header, arrays, revision=revision or seq, published_monotonic_s=done + .001)
    expectation = C.ReactiveExpectation(episode_id=EPISODE, stream_instance_id=INSTANCE, epoch_monotonic_s=EPOCH,
                                        model_identity=MODEL, prepared_intrinsics=K)
    return C.validate_reactive_frame(frame, expectation=expectation, consumption_monotonic_s=done + .01,
                                     commits={1: EPOCH + .5})


def test_archive_harvests_scaled_frames_and_answers_exact_nearest_or_none():
    a = KeyframeDepthArchive()
    frames = [reactive_frame(10, 1.0008, depth_m=2., value=1.2),
              reactive_frame(12, 1.2008, depth_m=3., value=1.),
              SimpleNamespace(header=dict(identity=dict(source_id=C.source_id_for(14), measurement_time_s=1.4008),
                                          scale=dict(method='unscaled', lower=.5, value=1.)),
                              depth=lambda level: np.ones((50, 67), np.float32))]
    assert a.harvest(frames) == 2 and len(a) == 2 and a.counts['skipped_unscaled'] == 1
    depth, valid, receipt = a.lookup(C.source_id_for(10), 1.0008)
    assert receipt['match'] == 'exact' and depth.shape == (50, 67) and valid.all()
    np.testing.assert_allclose(depth, 2. * 1.2, rtol=1e-6)        # stored x lower, returned x value
    depth, _, receipt = a.lookup(C.source_id_for(11), 1.1008)        # a packet without its own frame
    assert receipt['match'] == 'nearest' and receipt['dt_s'] == pytest.approx(.1) and receipt['source_id'] in (
        C.source_id_for(10), C.source_id_for(12))
    assert a.lookup(C.source_id_for(99), 9.) is None                 # nothing within 0.11 s
    assert a.harvest(frames) == 0                                    # idempotent
    depth, _, receipt = a.lookup(C.source_id_for(12), 1.2008)
    np.testing.assert_allclose(depth, 3., rtol=1e-6)                 # the pyramid is scaled by lower; rays use value


def test_evidence_substitutes_the_keyframe_depth_and_counts(monkeypatch):
    from raum.planning import evidence as E
    ev = object.__new__(E.R3ConEvidence)
    ev.ray_depth_source, ev.ray_depth_provider = 'native_v1', None
    assert ev._ray_depth_begin() is None and ev._ray_depth_receipt is None
    ev.ray_depth_source = 'moge_frames_v1'
    assert ev._ray_depth_begin() is None and ev._ray_depth_receipt['fallback'] == 'native_v1_archive_empty'
    archive = KeyframeDepthArchive()
    archive.harvest([reactive_frame(10, 1.0008, depth_m=2.)])
    ev.ray_depth_provider = archive.lookup
    counts = ev._ray_depth_begin()
    native = np.full((50, 67), 7., np.float32)
    depth, mask = ev._ray_depth(counts, C.source_id_for(10), 1.0008, native, native > 0)
    assert depth[0, 0] == pytest.approx(2.4) and mask.all() and counts['exact'] == 1
    depth, mask = ev._ray_depth(counts, C.source_id_for(11), 1.1008, native, None)
    assert counts['nearest'] == 1 and mask is None and counts['nearest_dt_max_s'] == pytest.approx(.1)
    depth, mask = ev._ray_depth(counts, C.source_id_for(50), 5., native, native > 0)
    assert counts['none'] == 1 and not depth.any() and not mask.any()     # no rays for that keyframe
    with pytest.raises(ValueError, match='ray depth source'):
        E.R3ConEvidence.__init__(ev, repo_root='.', volume=[[0, 0, 0], [1, 1, 1]], ray_depth_source='ba_v0')


def test_map_kwargs_carry_the_ray_depth_source_only_when_set():
    from raum.planning.revisioned_map import RevisionedR3ConEvidenceMap
    base = RevisionedR3ConEvidenceMap(repo_root='.', volume=[[0, 0, 0], [1, 1, 1]], occupancy_source='gaussian_v1')
    assert 'ray_depth_source' not in base._kwargs and base.ray_depth_provider is None
    s6 = RevisionedR3ConEvidenceMap(repo_root='.', volume=[[0, 0, 0], [1, 1, 1]], occupancy_source='gaussian_v1',
                                    ray_depth_source='moge_frames_v1')
    assert s6._kwargs['ray_depth_source'] == 'moge_frames_v1' and s6._options['ray_depth_source'] == 'moge_frames_v1'


def test_archive_level_1_gives_the_finer_grid_and_the_evidence_follows_it():
    """ray_depth_level 1: 268 x 200 rays; the evidence takes the level's grid and intrinsics."""
    from raum.planning import evidence as E
    a = KeyframeDepthArchive(level=1)
    a.harvest([reactive_frame(10, 1.0008, depth_m=2.)])
    (h, w), Kl = a.grid()
    assert (h, w) == (200, 268) and Kl[0, 0] == pytest.approx(K[0] / 2.) and Kl.shape == (3, 3)
    depth, valid, receipt = a.lookup(C.source_id_for(10), 1.0008)
    assert depth.shape == (200, 268) and receipt['match'] == 'exact'
    ev = object.__new__(E.R3ConEvidence)
    ev.ray_depth_source, ev.ray_depth_provider = 'moge_frames_v1', a.lookup
    counts = ev._ray_depth_begin()
    assert ev._ray_depth_grid()[0] == (200, 268) and counts['level'] == 1 and counts['grid'] == [200, 268]
    native = np.full((50, 67), 7., np.float32)
    depth, mask = ev._ray_depth(counts, C.source_id_for(50), 5., native, native > 0, (200, 268))
    assert depth.shape == (200, 268) and mask.shape == (200, 268) and counts['none'] == 1
    with pytest.raises(ValueError, match='level'):
        KeyframeDepthArchive(level=0)
