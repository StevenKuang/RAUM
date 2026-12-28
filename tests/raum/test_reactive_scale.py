"""reactive/scale.py (section 4.4 of the reactive layer's design; rerun 1 and review items L1, L2, L3, L7).

First pass: a synthetic scale of 0.9 with shape distortion is recovered within 2 sigma; a 60 % occluding mover is
rejected (s3 guard, then the chain break); low overlap falls back to the chain and sigma grows until occupancy_only;
s_lo <= s and the contract scale group validates; the three grid conventions on a known offset; the 2 s commit rule;
and one real cached frame (mp3d) per convention when the archive is mounted.

Rerun 1: the scale lock-out recovers after the break (replay_scale_repro.py: wall at 2 m, s_true 1 -> 0.4 -> 1) in
both recipes, and the historical previous_v0 reference reproduces it; a majority mover is not adopted as the scale
through the frame-median reference (see-through guard; without it the mover's ratio becomes the scale);
sim3_chain_v1 tracks a drifting MoGe scale between BA anchors with growing sigma and at most 3 references; a failed
step (|log c| > 0.3, a mover filling the view) publishes unscaled without updating the state and sigma grows; sigma_s
> 0.05 publishes unscaled (value 1, lower 0.85, OCC only); unscaled and raw_conservative_v1 groups validate in a
frame; empty projections do not crash (L3); the commit age reads the latest forwarded commit, repeats included
(L7); the near-range margin e_near (fallback e) and its publisher helper; raw_conservative_v1 before the first
commit; repose; recipe/option validation; the scatter-min z-buffer keeps the first-pass lexsort choice.
"""
import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.configuration import expand_text
from raum.reactive import contract as C
from raum.reactive import scale as S

K = np.array(C.prepared_intrinsics((415.69219381653056, 415.69219381653056, 319.5, 239.5)))
K8 = K / 8.
W, H = C.PREPARED_SIZE
U, V = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
RAYS = np.dstack(((U - K[2]) / K[0], (V - K[3]) / K[1], np.ones_like(U)))


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def se3(R=np.eye(3), t=(0., 0., 0.)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def render_room(T_odo_cam, *, size=(6., 3., 8.), center=(0., 0., 1.), boxes=()):
    """Camera-z depth of the inside of an axis-aligned room plus boxes (all in odo)."""
    R, t = T_odo_cam[:3, :3], T_odo_cam[:3, 3]
    d = RAYS @ R.T
    lo = np.asarray(center) - np.asarray(size) / 2
    hi = np.asarray(center) + np.asarray(size) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = np.maximum((lo - t) / d, (hi - t) / d)
    best = np.nanmin(np.where(tt > 0, tt, np.inf), axis=2)
    for blo, bhi in boxes:
        blo, bhi = np.asarray(blo, float), np.asarray(bhi, float)
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (blo - t) / d, (bhi - t) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=2)
        tmax = np.nanmin(np.maximum(t1, t2), axis=2)
        hit = (tmax >= tmin) & (tmin > 0)
        best = np.where(hit & (tmin < best), tmin, best)
    return best


def ba_grid(depth, offset=3):
    """BA depth on the 1/8 grid sampled from prepared depth at 8u + offset (the disparity seeding uses 3)."""
    return depth[offset::8, offset::8][:50, :67].astype(np.float32), np.ones((50, 67), bool)


def commit_depth(depth, T, revision=1, t=10., offset=3):
    ba, valid = ba_grid(depth, offset)
    return S.CommitDepth(commit_revision=revision, source_id='stream:%06d' % revision, source_time_s=t,
                         host_forwarded_monotonic_s=100. + revision, ba_depth=ba, ba_valid=valid, K8=K8,
                         T_odo_camera=T)


BOXES = (((-1.2, -.6, 2.2), (-.4, .9, 2.8)), ((.5, -1.2, 3.1), (1.6, .3, 3.6)), ((-.3, .6, 1.6), (.4, 1.4, 2.1)))


# -------------------------------------------------------------------------------------------------

def test_scale_0p9_with_shape_distortion_recovered_within_2_sigma():
    rng = np.random.default_rng(3)
    T_c = se3(rot_y(.05), (0., 0., -.1))
    T_f = se3(rot_y(-.08), (.12, 0., .05))
    gt_c = render_room(T_c, boxes=BOXES)
    gt_f = render_room(T_f, boxes=BOXES)
    checker = np.where(((U // 32) + (V // 32)) % 2 == 0, .08, -.08)        # +-8 % shape distortion in blocks
    moge = gt_f / .9 * np.exp(checker + rng.normal(0., .03, gt_f.shape))
    commit = commit_depth(gt_c, T_c)
    tracker = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1')
    est = tracker.update(measurement_time_s=10.3, moge=moge.astype(np.float32), T_odo_camera=T_f, commit=commit)
    assert est.method == S.S3 and est.guard_status == 'ok'
    assert abs(math.log(est.value / .9)) <= 2 * est.sigma_s, (est.value, est.sigma_s)
    assert est.n_cells >= S.MIN_CELLS and est.s3_fit.inlier_share >= .5
    assert est.shape_margin >= .07                                  # the margin sees the distortion
    assert est.lower <= est.value and est.lower == pytest.approx(est.value * math.exp(-2 * est.sigma_s))
    scale = est.contract_scale()
    assert set(scale) == C.SCALE_FIELDS


def test_contract_scale_group_validates_in_a_frame():
    T = se3()
    gt = render_room(T, boxes=BOXES)
    tracker = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1')
    est = tracker.update(measurement_time_s=10.1, moge=(gt / 1.1).astype(np.float32), T_odo_camera=T,
                         commit=commit_depth(gt, T))
    assert est.value == pytest.approx(1.1, rel=1e-3)
    episode, instance, epoch = 'ep-scale', C.make_stream_instance_id(7, 1.), 1.
    model = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64,
                 num_tokens=1600, precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)
    t = 10.1
    done = epoch + t + .2
    identity = dict(episode_id=episode, stream_instance_id=instance, sequence=1, source_id='stream:000001',
                    measurement_time_s=t, controller_anchor_id='a1', motion_generation=0, rgb_sha256='f' * 64)
    clocks = dict(availability_monotonic_s=epoch + t + .03, host_ack_monotonic_s=epoch + t + .04,
                  child_received_monotonic_s=epoch + t + .05, mailbox_wait_s=0., read_decode_s=.003,
                  inference_started_monotonic_s=done - .03, inference_completed_monotonic_s=done,
                  gpu_inference_s=.03, dropped_since_previous=0)
    scale = est.contract_scale()
    scale['commit_host_forwarded_monotonic_s'] = epoch + 5.
    pose = dict(T_odo_camera=np.eye(4).tolist(), sigma_v_m_s=.1, sigma_a_m_s2=.05, sigma_R_rad=0., pose_revision=1,
                base_commit_revision=1, imu_end_s=10.09, hold_s=t - 10.09)
    header = C.make_frame_header(identity=identity, clocks=clocks, model=model, scale=scale, pose=pose,
                                 prepared_intrinsics=K)
    frame = C.frame_from_parts(header, C.depth_pyramid(gt.astype(np.float32), scale=est.lower), revision=1,
                               published_monotonic_s=done + .001)
    exp = C.ReactiveExpectation(episode_id=episode, stream_instance_id=instance, epoch_monotonic_s=epoch,
                                model_identity=model, prepared_intrinsics=K)
    valid = C.validate_reactive_frame(frame, expectation=exp, consumption_monotonic_s=done + .01)
    assert valid.scale_lower == pytest.approx(est.lower)


def test_sixty_percent_occluding_mover_is_rejected_then_the_chain_breaks():
    T = se3()
    gt = render_room(T, boxes=BOXES)
    tracker = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1')
    commit = commit_depth(gt, T)
    first = tracker.update(measurement_time_s=10.1, moge=gt.astype(np.float32), T_odo_camera=T, commit=commit)
    assert first.method == S.S3 and first.value == pytest.approx(1., rel=1e-3)
    mover = gt.copy()
    mover[:, :int(.6 * W)] = .8                                    # a mover 0.8 m away fills 60 % of the view
    est = tracker.update(measurement_time_s=10.2, moge=mover.astype(np.float32), T_odo_camera=T, commit=commit)
    fit = est.s3_fit
    assert fit.n_occluded_rejected >= .55 * fit.n_cells_in_view
    assert fit.inlier_share < .5 and est.guard_status.startswith('s3_inlier_share')
    # the chain against the previous frame sees the mover as a scale jump: |log c| > 0.3 breaks to occupancy_only
    assert est.method == S.OCCUPANCY_ONLY and 'chain_log_c' in est.guard_status
    assert est.value == pytest.approx(first.value)                  # a broken step does not move the value


def test_low_overlap_falls_back_to_the_chain_and_sigma_grows_until_occupancy_only():
    rng = np.random.default_rng(11)
    T_c = se3()
    gt_c = render_room(T_c, boxes=BOXES)
    tracker = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1')
    commit = commit_depth(gt_c, T_c)
    est = tracker.update(measurement_time_s=10., moge=gt_c.astype(np.float32), T_odo_camera=T_c, commit=commit)
    assert est.method == S.S3
    methods, sigmas = [], []
    for k in range(1, 40):
        T_f = se3(rot_y(math.radians(8.) * k), (0., 0., 0.))   # turning away from the commit frame, 8 deg per frame
        gt_f = render_room(T_f, boxes=BOXES)
        moge = gt_f * np.exp(rng.normal(0., .25, gt_f.shape))
        est = tracker.update(measurement_time_s=10. + .05 * k, moge=moge.astype(np.float32), T_odo_camera=T_f,
                             commit=commit)
        methods.append(est.method)
        sigmas.append(est.sigma_s)
        if est.method == S.OCCUPANCY_ONLY:
            break
    assert S.CHAIN in methods and methods[-1] == S.OCCUPANCY_ONLY
    first_chain = methods.index(S.CHAIN)
    assert all(m == S.S3 for m in methods[:first_chain])
    chain_sigmas = [s for m, s in zip(methods, sigmas) if m == S.CHAIN]
    assert all(b > a for a, b in zip(chain_sigmas, chain_sigmas[1:]))  # sigma grows by sigma_c per step
    assert 'chain_sigma_s' in est.guard_status and est.sigma_s > S.MAX_SIGMA_S
    assert est.occupancy_only and est.lower <= est.value


def test_no_commit_for_more_than_two_seconds_is_occupancy_only():
    T = se3()
    gt = render_room(T, boxes=BOXES)
    tracker = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1')
    commit = commit_depth(gt, T, t=10.)
    assert tracker.update(measurement_time_s=10.1, moge=gt.astype(np.float32), T_odo_camera=T,
                          commit=commit).method == S.S3
    est = tracker.update(measurement_time_s=12.2, moge=gt.astype(np.float32), T_odo_camera=T, commit=commit)
    assert est.method == S.OCCUPANCY_ONLY and 'no_commit_2s' in est.guard_status
    assert tracker.update(measurement_time_s=12.3, moge=gt.astype(np.float32), T_odo_camera=T, commit=None) is None


@pytest.mark.parametrize('true_offset,expected', [(3, 'stride8_offset3_v1'), (0, 'stride8_offset0_v1')])
def test_grid_conventions_on_a_known_offset(true_offset, expected):
    """BA sampled at 8u + true_offset of a scene with 8-pixel structure: the convention with the lowest pooled
    log-ratio MAD is the true one; the scale difference between conventions is reported."""
    T_c = se3()
    fits = {name: [] for name in S.GRID_OFFSETS}
    for k in range(4):
        T_f = se3(rot_y(.004 * k), (.003 * k, 0., 0.))
        # a slatted wall (0.2 m deep slats with a period of 8 prepared pixels at the wall distance)
        gt_c = render_room(T_c, boxes=BOXES)
        gt_f = render_room(T_f, boxes=BOXES)
        # asymmetric within each 8-pixel period, so neither the block median nor the other offset matches
        slat_c = 1. + .25 * np.sin(2 * np.pi * (U - 3.) / 8. + np.pi / 4)
        slat_f = slat_c
        ba, valid = ba_grid(gt_c * slat_c, true_offset)
        commit = S.CommitDepth(commit_revision=1, source_id='stream:000001', source_time_s=10.,
                               host_forwarded_monotonic_s=1., ba_depth=ba, ba_valid=valid, K8=K8, T_odo_camera=T_c)
        moge = (gt_f * slat_f / .95).astype(np.float32)
        for name in S.GRID_OFFSETS:
            fits[name].append(S.s3_fit(moge, commit.ba_depth, commit.ba_valid, K8, np.linalg.inv(T_f) @ T_c, K,
                                       grid_convention=name))
    choice = S.select_grid_convention(fits)
    assert choice['choice'] == expected, choice
    assert choice['mad'][expected] < .5 * min(v for n, v in choice['mad'].items() if n != expected)
    assert set(choice['scale_difference_vs_choice']) == set(S.GRID_OFFSETS)
    assert choice['scale_difference_vs_choice'][expected] == 0.


def test_huber_location_resists_outliers():
    rng = np.random.default_rng(0)
    r = np.concatenate((rng.normal(.1, .02, 700), rng.normal(1.5, .1, 300)))
    mu, mad = S.huber_location(r)
    # Huber (the design's estimator) is bounded-influence, not redescending: 30 % gross outliers at +1.4 still
    # shift it by ~0.02 in log (the occlusion test and the inlier-share guard handle movers)
    assert abs(mu - .1) < .03 and mad < .05
    assert abs(S.huber_location(r[:700])[0] - .1) < .005


# -------------------------------------------------------------------------------------------------
# Rerun 1
# -------------------------------------------------------------------------------------------------

REPRO_K = np.array([348.142, 346.410, 267.581, 199.583])      # replay_scale_repro.py
REPRO_TRUTH = [1.] * 3 + [.7, .5, .4, .4] + [1.] * 8
EYE = np.eye(4)


def rerun1(**kw):
    kw.setdefault('epoch_monotonic_s', 0.)
    return S.ScaleTracker(K_prepared=kw.pop('K', K), grid_convention=kw.pop('grid_convention', 'stride8_offset3_v1'),
                          recipe='rerun1_v1', **kw)


def flat_commit(depth_m, *, revision=1):
    return S.CommitDepth(commit_revision=revision, source_id='stream:%06d' % revision, source_time_s=0.,
                         host_forwarded_monotonic_s=0., ba_depth=np.full((50, 67), depth_m, np.float32),
                         ba_valid=np.ones((50, 67), bool), K8=REPRO_K / 8., T_odo_camera=EYE)


def repro_run(**kw):
    """replay_scale_repro.py: a static camera facing a wall at 2 m (exact BA); raw MoGe = 2 m / s_true."""
    tracker = S.ScaleTracker(K_prepared=REPRO_K, **kw)
    commit = flat_commit(2.)
    return [tracker.update(measurement_time_s=.1 * k, moge=np.full((400, 536), 2. / s, np.float32), T_odo_camera=EYE,
                           commit=commit, sequence=k) for k, s in enumerate(REPRO_TRUTH)]


@pytest.mark.parametrize('kw', [dict(), dict(recipe='rerun1_v1', epoch_monotonic_s=0.)], ids=['first_pass', 'rerun1'])
def test_scale_lock_out_recovers_after_the_break(kw):
    """L1: s3 tracks the fall to 0.4; the one-frame return to 1.0 (all cells nearer than 0.8 z_BA against the
    validated 0.4) breaks for that frame only; the next frame's occlusion reference is the frame's own median, not
    the drifted 0.4, and s3 recovers at 1.0 and stays there."""
    out = repro_run(**kw)
    for e, s in zip(out[:7], REPRO_TRUTH[:7]):
        assert e.method == S.S3 and e.value == pytest.approx(s, rel=1e-6)
    assert out[1].s3_fit.reference == 'previous'
    broken = out[7]
    assert not broken.free_capable and broken.occupancy_only
    assert broken.s3_fit.reference == 'previous' and broken.s3_fit.n_cells == 0       # the validated 0.4 rejects all
    assert out[8].method == S.S3 and out[8].s3_fit.reference == 'frame_median'
    for e in out[8:]:
        assert e.method == S.S3 and e.value == pytest.approx(1., rel=1e-6) and e.free_capable
    assert out[9].s3_fit.reference == 'previous'


def test_previous_v0_reproduces_the_first_pass_lock_out():
    out = repro_run(occlusion_reference='previous_v0')
    assert all(e.method == S.OCCUPANCY_ONLY and abs(e.value - .4) < .05 for e in out[7:])


def majority_mover_run(**kw):
    """Flat wall at 3 m (exact BA from before the mover); then a flat mover at 1 m over 60 % of the view, three
    frames: its BA / MoGe ratio (3) is uniform, the static rest keeps ratio 1."""
    tracker = S.ScaleTracker(K_prepared=REPRO_K, **kw)
    commit = flat_commit(3.)
    static = np.full((400, 536), 3., np.float32)
    mover = static.copy()
    mover[:, :int(.6 * 536)] = 1.
    return [tracker.update(measurement_time_s=.1 * k, moge=m, T_odo_camera=EYE, commit=commit, sequence=k)
            for k, m in enumerate([static, mover, mover, mover])]


@pytest.mark.parametrize('kw', [dict(), dict(recipe='rerun1_v1', epoch_monotonic_s=0.)], ids=['first_pass', 'rerun1'])
def test_a_majority_mover_is_not_adopted_as_the_scale_through_the_frame_median(kw):
    out = majority_mover_run(**kw)
    assert out[0].method == S.S3 and out[0].value == pytest.approx(1.)
    assert out[1].s3_fit.reference == 'previous' and out[1].guard_status.startswith('s3_inlier_share')
    for e in out[2:]:
        assert not e.free_capable
        assert e.s3_fit.reference == 'frame_median' and e.guard_status.startswith('s3_see_through')
        assert e.s3_fit.value == pytest.approx(3., rel=1e-3) and e.s3_fit.see_through_share > .3
        assert e.lower <= 1.                                   # the depth is never pushed out to the wall
    # the reason for the guard: without it the mover's ratio becomes the scale (depth 3x too far) and then the
    # validated reference of the next frame
    off = majority_mover_run(frame_median_guard=False, **kw)
    assert off[2].method == S.S3 and off[2].value == pytest.approx(3., rel=1e-3)
    assert off[3].method == S.S3 and off[3].s3_fit.reference == 'previous'


def moving_sequence(n, *, jump_at=None, jump=1.5, noise=.02, seed=5):
    """s3 at frame 0 (scale 0.9), then frames whose commit has no BA point in view (s3 cannot run): the raw MoGe
    scale drifts by 1 % per frame while the camera moves 2 cm and turns 0.6 deg per frame."""
    rng = np.random.default_rng(seed)
    tracker = rerun1()
    T0 = se3()
    gt0 = render_room(T0, boxes=BOXES)
    commit = commit_depth(gt0, T0)
    empty = dataclasses.replace(commit, commit_revision=2, source_id='stream:000002',
                                ba_valid=np.zeros_like(commit.ba_valid))
    out = [tracker.update(measurement_time_s=10., moge=(gt0 / .9).astype(np.float32), T_odo_camera=T0, commit=commit,
                          sequence=0)]
    truth = [.9]
    for k in range(1, n):
        Tk = se3(rot_y(.01 * k), (.02 * k, 0., .01 * k))
        gt = render_room(Tk, boxes=BOXES)
        s_true = .9 * 1.01 ** k
        factor = jump if k == jump_at else 1.
        moge = gt / (s_true * factor) * np.exp(rng.normal(0., noise, gt.shape))
        out.append(tracker.update(measurement_time_s=10. + .1 * k, moge=moge.astype(np.float32), T_odo_camera=Tk,
                                  commit=empty, latest_forwarded_monotonic_s=10. + .1 * k, sequence=k))
        truth.append(s_true)
    return tracker, out, truth


def test_sim3_chain_tracks_a_drifting_moge_scale_between_anchors():
    tracker, out, truth = moving_sequence(9)
    assert out[0].method == S.S3
    sim3 = out[1:]
    assert all(e.method == S.SIM3 and e.free_capable and e.guard_status == 's3_n_cells;sim3_ok' for e in sim3)
    for e, s in zip(sim3, truth[1:]):
        assert abs(math.log(e.value / s)) < .01, (e.value, s)            # 1 % over 8 chained steps
        assert abs(e.log_c) <= S.MAX_LOG_C and e.chain_fit.inlier_share >= S.MIN_INLIER_SHARE
        assert e.lower == pytest.approx(e.value * math.exp(-2 * e.sigma_s))
        assert e.commit_revision == 1                    # provenance: the commit that anchored the last s3
    sigmas = [e.sigma_s for e in sim3]
    assert all(b > a for a, b in zip(sigmas, sigmas[1:]))                  # sigma grows by sigma_c per step
    assert [len(e.references) for e in sim3] == [1, 2, 3, 3, 3, 3, 3, 3]   # the last <= 3 scaled frames
    assert sim3[-1].references == (5, 6, 7)
    assert sim3[-1].sigma_s == pytest.approx(sim3[-2].sigma_s + sim3[-1].sigma_stat)
    assert [r[0] for r in tracker.references] == [6, 7, 8]


def test_sim3_failed_step_publishes_unscaled_without_update_and_sigma_grows():
    tracker, out, truth = moving_sequence(11, jump_at=9)
    before, failed, after = out[8], out[9], out[10]
    assert before.method == S.SIM3
    # rerun 1b: a 1.5x MoGe jump puts every reference point outside the symmetric rejection band (|log| > 0.223),
    # so the step fails without overlap (or on the rejected share) before the |log c| guard
    assert failed.method == S.UNSCALED
    assert any(g in failed.guard_status for g in ('sim3_no_overlap', 'sim3_n_cells', 'sim3_rejected_share',
                                                  'sim3_log_c'))
    assert failed.value == 1. and failed.lower == pytest.approx(S.RAW_FACTOR) and failed.factor == S.RAW_FACTOR
    assert failed.occupancy_only and not failed.free_capable
    assert failed.tracked_value == before.value                          # no update
    assert failed.references == (6, 7, 8)
    assert after.method == S.SIM3 and after.references == (6, 7, 8)     # the failed frame is not a reference
    # sigma grows: the failed step's sigma_c is carried into the next step
    # a step without a fit carries the last good sigma_c (here the previous step's) into the growth
    grown = failed.sigma_stat if failed.chain_fit is not None and failed.chain_fit.n_cells else before.sigma_stat
    assert after.sigma_s == pytest.approx(before.sigma_s + grown + after.sigma_stat)
    assert abs(math.log(after.value / truth[10])) < .015


def test_sim3_mover_filling_the_view_fails_the_step():
    T = se3()
    gt = render_room(T, boxes=BOXES)
    tracker = rerun1()
    commit = commit_depth(gt, T)
    empty = dataclasses.replace(commit, ba_valid=np.zeros_like(commit.ba_valid), commit_revision=2,
                                source_id='stream:000002')
    first = tracker.update(measurement_time_s=10.1, moge=gt.astype(np.float32), T_odo_camera=T, commit=commit,
                           sequence=0)
    assert first.method == S.S3
    mover = gt.copy()
    mover[:, :int(.6 * W)] = .8
    est = tracker.update(measurement_time_s=10.2, moge=mover.astype(np.float32), T_odo_camera=T, commit=empty,
                         sequence=1)
    assert est.method == S.UNSCALED and 'sim3_' in est.guard_status
    fit = est.chain_fit                    # rerun 1b: the mover's 60 % of the points are rejected (occluded)
    assert ('sim3_rejected_share' in est.guard_status and fit.n_occluded_rejected > .5 * fit.n_points) or \
        fit.inlier_share < S.MIN_INLIER_SHARE or abs(est.log_c) > S.MAX_LOG_C
    assert est.tracked_value == pytest.approx(first.value)


def test_sigma_above_the_bound_publishes_unscaled():
    """L2: low overlap and noisy MoGe: s3 fails, sim3 sigma grows until sigma_s > 0.05 -> unscaled (value 1,
    lower 0.85, OCC only, the metric state as tracked_value / tracked_sigma_s); no collapse of s_lo."""
    rng = np.random.default_rng(11)
    T_c = se3()
    gt_c = render_room(T_c, boxes=BOXES)
    tracker = rerun1()
    commit = commit_depth(gt_c, T_c)
    est = tracker.update(measurement_time_s=10., moge=gt_c.astype(np.float32), T_odo_camera=T_c, commit=commit,
                         sequence=0)
    assert est.method == S.S3
    methods = []
    for k in range(1, 60):
        T_f = se3(rot_y(math.radians(8.) * k), (0., 0., 0.))
        gt_f = render_room(T_f, boxes=BOXES)
        moge = gt_f * np.exp(rng.normal(0., .25, gt_f.shape))
        est = tracker.update(measurement_time_s=10. + .03 * k, moge=moge.astype(np.float32), T_odo_camera=T_f,
                             commit=commit, latest_forwarded_monotonic_s=10. + .03 * k, sequence=k)
        methods.append(est.method)
        if est.method == S.UNSCALED:
            break
    # rerun 1b: with 25 % pixel noise most points leave the symmetric rejection band, so sim3 may fail on the
    # rejected share before its sigma exceeds the bound; either way the frame is unscaled, never occupancy_only
    assert methods[-1] == S.UNSCALED and S.OCCUPANCY_ONLY not in methods
    assert 'sim3_' in est.guard_status
    assert est.value == 1. and est.lower == pytest.approx(.85) and est.occupancy_only
    assert est.tracked_value is not None and est.tracked_value > .5          # the metric state did not collapse
    scale = est.contract_scale()
    assert set(scale) == C.SCALE_FIELDS and scale['method'] == S.UNSCALED and scale['lower'] == pytest.approx(.85)


def frame_with(scale, pose, *, t=10.1, epoch=1.):
    episode, instance = 'ep-scale', C.make_stream_instance_id(7, 1.)
    model = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64,
                 num_tokens=1600, precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)
    done = epoch + t + .2
    identity = dict(episode_id=episode, stream_instance_id=instance, sequence=1, source_id='stream:000001',
                    measurement_time_s=t, controller_anchor_id='a1', motion_generation=0, rgb_sha256='f' * 64)
    clocks = dict(availability_monotonic_s=epoch + t + .03, host_ack_monotonic_s=epoch + t + .04,
                  child_received_monotonic_s=epoch + t + .05, mailbox_wait_s=0., read_decode_s=.003,
                  inference_started_monotonic_s=done - .03, inference_completed_monotonic_s=done,
                  gpu_inference_s=.03, dropped_since_previous=0)
    header = C.make_frame_header(identity=identity, clocks=clocks, model=model, scale=scale, pose=pose,
                                 prepared_intrinsics=K)
    frame = C.frame_from_parts(header, C.depth_pyramid(np.full((H, W), 2., np.float32), scale=scale['lower']),
                               revision=1, published_monotonic_s=done + .001)
    setup = C.make_setup_identity(stream_instance_id=instance, model_identity=model, grid_convention='stride8_offset3_v1')
    exp = C.expectation_from_setup(setup, episode_id=episode, epoch_monotonic_s=epoch, prepared_intrinsics=K)
    return C.validate_reactive_frame(frame, expectation=exp, consumption_monotonic_s=done + .01)


ODO_POSE = dict(T_odo_camera=np.eye(4).tolist(), sigma_v_m_s=.1, sigma_a_m_s2=.005, sigma_R_rad=0., pose_revision=1,
                base_commit_revision=1, imu_end_s=10.09, hold_s=.01)


def test_unscaled_and_raw_conservative_groups_validate_in_a_frame():
    # unscaled: names the anchor commit (forwarded before inference completed)
    tracker = rerun1(epoch_monotonic_s=1.)                       # the frame's epoch (frame_with)
    T = se3()
    gt = render_room(T, boxes=BOXES)
    commit = S.CommitDepth(commit_revision=1, source_id='stream:000001', source_time_s=10., host_forwarded_monotonic_s=11.,
                           ba_depth=np.zeros((50, 67), np.float32), ba_valid=np.zeros((50, 67), bool), K8=K8,
                           T_odo_camera=T)
    est = tracker.update(measurement_time_s=10.1, moge=gt.astype(np.float32), T_odo_camera=T, commit=commit)
    assert est.method == S.UNSCALED and est.guard_status == 's3_n_cells;sim3_no_reference'
    assert est.tracked_value is None and est.commit_revision == 1
    valid = frame_with(est.contract_scale(), ODO_POSE)
    assert valid.scale_lower == pytest.approx(.85) and valid.occupancy_only
    # raw_conservative_v1: before the first commit, camera-relative pose, no commit named
    pre = rerun1().update(measurement_time_s=10.1, moge=gt.astype(np.float32), commit=None)
    assert pre.method == S.RAW_CONSERVATIVE and pre.commit_revision is None
    pose = C.camera_relative_pose(gravity_camera_unit=(0., 1., 0.), sigma_R_rad=.01, pose_revision=1, imu_end_s=10.09,
                                  hold_s=.01)
    valid = frame_with(pre.contract_scale(), pose)
    assert valid.scale_lower == pytest.approx(.85) and valid.occupancy_only


def test_empty_projection_does_not_crash():
    """L3: block8_median_v1 with no BA point in view (the commit's points fall behind the camera, or none valid)."""
    empty = S._moge_at(np.ones((400, 536)), np.zeros(0, int), np.zeros(0, int), 'block8_median_v1')
    assert empty.shape == (0,)
    T = se3()
    gt = render_room(T, boxes=BOXES)
    behind = se3(rot_y(math.pi), (0., 0., 0.))                   # the commit camera faces the other way
    commit = commit_depth(gt, behind)
    for conv in S.GRID_OFFSETS:
        fit = S.s3_fit(gt.astype(np.float32), commit.ba_depth, commit.ba_valid, K8, np.linalg.inv(T) @ behind, K,
                       grid_convention=conv)
        assert fit.n_cells == 0 and S.s3_guard(fit) == 'n_cells'
        fit = S.s3_fit(gt.astype(np.float32), commit.ba_depth, np.zeros_like(commit.ba_valid), K8, np.eye(4), K,
                       grid_convention=conv)
        assert fit.n_cells == 0 and S.s3_guard(fit) == 'n_cells'
        for kw in (dict(), dict(recipe='rerun1_v1', epoch_monotonic_s=0.)):
            tracker = S.ScaleTracker(K_prepared=K, grid_convention=conv, **kw)
            est = tracker.update(measurement_time_s=10.1, moge=gt.astype(np.float32), T_odo_camera=T, commit=commit)
            assert est.occupancy_only and est.guard_status.startswith('s3_n_cells')


def test_commit_age_reads_the_latest_forwarded_commit():
    """L7: in a hover the frontend keeps forwarding commits that repeat the same keyframe; with
    latest_forwarded_v1 the 2 s rule reads the newest forwarding (repeats included), not the keyframe's age."""
    epoch = 1000.
    T = se3()
    gt = render_room(T, boxes=BOXES)
    ba, valid = ba_grid(gt)
    commit = S.CommitDepth(commit_revision=1, source_id='stream:000001', source_time_s=10.,
                           host_forwarded_monotonic_s=epoch + 10.2, ba_depth=ba, ba_valid=valid, K8=K8, T_odo_camera=T)
    moge = gt.astype(np.float32)
    new = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1', recipe='rerun1_v1', epoch_monotonic_s=epoch)
    old = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1')
    for tracker in (new, old):
        assert tracker.update(measurement_time_s=10.3, moge=moge, T_odo_camera=T, commit=commit).method == S.S3
    hover = new.update(measurement_time_s=12.5, moge=moge, T_odo_camera=T, commit=commit,
                       latest_forwarded_monotonic_s=epoch + 12.4)       # a repeat of the same keyframe at 12.4
    assert hover.method == S.S3 and hover.commit_age_s == pytest.approx(.1)
    first_pass = old.update(measurement_time_s=12.5, moge=moge, T_odo_camera=T, commit=commit,
                            latest_forwarded_monotonic_s=epoch + 12.4)
    assert first_pass.method == S.OCCUPANCY_ONLY and 'no_commit_2s' in first_pass.guard_status
    assert first_pass.commit_age_s == pytest.approx(2.5)
    silent = new.update(measurement_time_s=14.6, moge=moge, T_odo_camera=T, commit=commit,
                        latest_forwarded_monotonic_s=epoch + 12.4)       # nothing forwarded for 2.2 s
    assert silent.method == S.UNSCALED and 'no_commit_2s' in silent.guard_status
    assert silent.commit_age_s == pytest.approx(2.2)
    with pytest.raises(C.ReactiveContractError):
        S.ScaleTracker(K_prepared=K, recipe='rerun1_v1')              # the reading needs the epoch


def test_near_range_margin_and_the_publisher_helper():
    """e_near = 1.4826 MAD of the s3 log residuals over the cells with z_BA < 1.5 m: a near box with a strong
    MoGe shape error widens it beyond e; publisher: pixels 0 < d < 1.5 m divided by 1 + max(e, e_near)."""
    rng = np.random.default_rng(2)
    T = se3()
    near_box = (((-1.5, -1.5, .9), (0., 1.5, 1.1)),)                 # a box face at 0.9 m covering the left half
    gt = render_room(T, boxes=BOXES + near_box)
    distortion = np.where(gt < 1.5, rng.normal(0., .12, gt.shape), rng.normal(0., .01, gt.shape))
    moge = (gt * np.exp(distortion)).astype(np.float32)
    est = rerun1().update(measurement_time_s=10.1, moge=moge, T_odo_camera=T, commit=commit_depth(gt, T))
    fit = est.s3_fit
    assert est.method == S.S3 and fit.n_near >= S.MIN_NEAR_CELLS
    assert fit.near_margin > 2 * est.shape_margin and est.near_shape_margin == fit.near_margin
    # the layer applies (1 + e) itself; the publisher adds only the remainder (no double margin)
    assert est.near_divisor == pytest.approx((1. + fit.near_margin) / (1. + est.shape_margin))
    depth = np.array([[0., 1., 1.49], [1.5, 2., 4.]], np.float32)
    out = S.apply_near_margin(depth, est)
    np.testing.assert_allclose(out, [[0., 1. / est.near_divisor, 1.49 / est.near_divisor], [1.5, 2., 4.]], rtol=1e-6)
    assert out.dtype == np.float32 and depth[0, 1] == 1.                 # a new array
    S.apply_near_margin(depth, 1.25, out=depth)                          # in place, explicit divisor
    assert depth[0, 1] == pytest.approx(.8)
    # no near cells: fallback e
    far = render_room(T, boxes=())
    est = rerun1().update(measurement_time_s=10.1, moge=far.astype(np.float32), T_odo_camera=T,
                          commit=commit_depth(far, T))
    assert est.s3_fit.near_margin is None and est.near_shape_margin == est.shape_margin
    # the first-pass recipe exposes no near margin
    est = S.ScaleTracker(K_prepared=K, grid_convention='stride8_offset3_v1').update(
        measurement_time_s=10.1, moge=moge, T_odo_camera=T, commit=commit_depth(gt, T))
    assert est.near_shape_margin is None and est.near_divisor == 1.
    with pytest.raises(C.ReactiveContractError):
        S.apply_near_margin(depth, .5)


def test_raw_conservative_before_the_first_commit():
    T = se3()
    gt = render_room(T, boxes=BOXES)
    tracker = rerun1()
    pre = tracker.update(measurement_time_s=.1, moge=gt.astype(np.float32), commit=None)
    assert pre.method == S.RAW_CONSERVATIVE and pre.guard_status == 'pre_metric'
    assert pre.value == 1. and pre.lower == pytest.approx(.85) and pre.occupancy_only and not pre.free_capable
    assert (pre.commit_revision, pre.commit_source_id, pre.commit_host_forwarded_monotonic_s) == (None, None, None)
    assert pre.n_points == pre.n_cells == pre.n_occluded_rejected == 0
    scale = pre.contract_scale()
    assert set(scale) == C.SCALE_FIELDS and scale['commit_revision'] is None
    first = tracker.update(measurement_time_s=10.1, moge=gt.astype(np.float32), T_odo_camera=T,
                           commit=commit_depth(gt, T))
    assert first.method == S.S3 and first.s3_fit.reference == 'frame_median'      # no reference from pre-metric
    assert tracker.update(measurement_time_s=10.2, moge=gt.astype(np.float32), commit=None) is None
    # the first-pass recipe publishes nothing before the first commit
    assert S.ScaleTracker(K_prepared=K).update(measurement_time_s=.1, moge=gt, commit=None) is None


def test_repose_replaces_the_reference_pose():
    """A sim3 step uses one pose revision for both frames: frame 0 and its commit are posed in an old revision
    (0.3 m off, s3 exact since both share it); a re-seed re-poses frame 0 to T0 and frame 1 arrives in the new
    revision. Without repose the stored reference pose biases the step; after repose the step is exact again."""
    T0, T1 = se3(), se3(rot_y(.02), (.05, 0., .05))
    gt0, gt1 = render_room(T0, boxes=BOXES), render_room(T1, boxes=BOXES)
    stale = se3(t=(0., 0., .3))
    results = {}
    for name, fix in (('stale', False), ('reposed', True)):
        tracker = rerun1()
        commit = commit_depth(gt0, stale)
        empty = dataclasses.replace(commit, ba_valid=np.zeros_like(commit.ba_valid))
        assert tracker.update(measurement_time_s=10., moge=gt0.astype(np.float32), T_odo_camera=stale, commit=commit,
                              sequence=0).method == S.S3
        if fix:
            assert tracker.repose([SimpleNamespace(sequence=0, T_odo_camera=T0), (99, T1)]) == 1
        results[name] = tracker.update(measurement_time_s=10.1, moge=gt1.astype(np.float32), T_odo_camera=T1,
                                       commit=empty, sequence=1)
    assert results['reposed'].method == S.SIM3 and results['reposed'].value == pytest.approx(1., abs=2e-3)
    assert abs(results['stale'].tracked_value - 1.) > 5 * abs(results['reposed'].value - 1.)


def test_recipes_and_options_are_validated_and_declared():
    assert S.RECIPES['rerun1_v1'] == dict(chain_method=S.SIM3, break_method=S.UNSCALED,
                                          commit_age_reading='latest_forwarded_v1', near_margin=True,
                                          pre_metric=S.RAW_CONSERVATIVE, occlusion_reference='validated_previous_v1',
                                          frame_median_guard=True)
    default = S.ScaleTracker(K_prepared=K)
    assert default.recipe == 'first_pass_v0' and default.chain_method == S.CHAIN
    assert default.break_method == S.OCCUPANCY_ONLY and default.pre_metric is None
    described = rerun1().describe()
    assert described['recipe'] == 'rerun1_v1' and described['max_see_through_share'] == S.MAX_SEE_THROUGH_SHARE
    assert described['sim3_references'] == 3 and described['raw_factor'] == pytest.approx(.85)
    ablation = rerun1(near_margin=False)
    assert ablation.near_margin is False and ablation.chain_method == S.SIM3
    for bad in (dict(recipe='nope'), dict(chain_method='ransac'), dict(break_method='free'),
                dict(commit_age_reading='x'), dict(raw_factor=0.), dict(occlusion_reference='gt'),
                dict(frame_median_guard='yes')):
        with pytest.raises(C.ReactiveContractError):
            S.ScaleTracker(K_prepared=K, epoch_monotonic_s=0., **bad)
    with pytest.raises(C.ReactiveContractError):
        rerun1().update(measurement_time_s=10., moge=np.ones((H, W), np.float32), commit=commit_depth(
            render_room(se3(), boxes=BOXES), se3()))                     # a commit frame needs its chain pose
    assert S.RAW_FACTOR == C.RAW_CONSERVATIVE_FACTOR and S.UNSCALED in C.SCALE_METHODS
    assert S.FREE_CAPABLE_METHODS == C.FREE_CAPABLE_SCALE_METHODS
    assert S.DECLARED_FACTOR_METHODS == C.DECLARED_FACTOR_SCALE_METHODS


def test_zbuffer_keeps_the_nearest_point_per_cell_with_the_lowest_index_on_ties():
    x = np.array([3., 4., 5., 20., 21., 3.])
    y = np.array([3., 3., 4., 3., 3., 3.])
    z = np.array([2., 1., 1., 3., 3., 1.])
    keep, col, row = S._cell_zbuffer(x, y, z, (32, 16))
    assert list(keep) == [1, 3]                        # cell 0: z 1 at indices 1, 2, 5 -> 1; cell 2: tie 3, 4 -> 3
    cells = (np.floor(y + .5).astype(int) // 8) * 4 + np.floor(x + .5).astype(int) // 8
    order = np.lexsort((z, cells))
    first = np.ones(len(order), bool)
    first[1:] = cells[order][1:] != cells[order][:-1]
    assert list(keep) == list(order[first])            # the first-pass lexsort choice


def test_near_margin_commutes_with_the_pyramid():
    """The publisher may apply the near margin to every level of the s_lo pyramid instead of the full-resolution
    depth: d -> d / (1 + m) below 1.5 m is non-decreasing, so it commutes with min_2x2 (and the L1 second-smallest);
    unknown stays unknown."""
    rng = np.random.default_rng(4)
    T = se3(rot_y(.3), (.4, .2, .5))
    depth = render_room(T, boxes=BOXES) * np.exp(rng.normal(0., .05, (H, W)))
    depth[rng.random((H, W)) < .03] = 0.
    pyramid = C.depth_pyramid(depth.astype(np.float32), scale=.93)
    margined = {k: S.apply_near_margin(v, 1.12) for k, v in pyramid.items() if k.startswith('depth_l')}
    assert (margined['depth_l1'] < pyramid['depth_l1']).any() and (margined['depth_l1'] == pyramid['depth_l1']).any()
    level = margined['depth_l1']
    for k in range(2, 6):
        level = C.min_2x2(level)
        assert np.array_equal(level, margined['depth_l%d' % k]), k
    assert np.array_equal(C.pack_valid(margined['depth_l1']), pyramid['valid_l1'])


def test_rotation_only_keyframes_are_not_scale_anchors():
    """During a hover with in-place turns the keyframes keep their position (baselines of a few
    mm) and the BA depth of the newly seen parts is unconstrained (s3 drifted 1.0 -> 0.2). rerun1b_v1 keeps the last
    commit whose keyframe had a 5 cm baseline as the s3 anchor; rerun1_v1 adopts the corrupted depth."""
    def run(recipe):
        tracker = S.ScaleTracker(K_prepared=K, recipe=recipe, epoch_monotonic_s=0.)
        out = []
        for k in range(3):                       # climbing, 0.3 m apart: valid anchors, true depth
            T = se3(t=(0., -.3 * k, 0.))
            gt = render_room(T, boxes=BOXES)
            c = dataclasses.replace(commit_depth(gt, T, revision=k + 1, t=10. + k), host_forwarded_monotonic_s=10.05 + k)
            out.append(tracker.update(measurement_time_s=10.1 + k, moge=gt.astype(np.float32), T_odo_camera=T,
                                      commit=c, latest_forwarded_monotonic_s=10.05 + k, sequence=k))
        for k in range(3, 9):                    # hover turning: new keyframes at the same position looking
            T = se3(rot_y(math.radians(40. + 8. * (k - 3))), (0., -.6, .001 * k))   # elsewhere, BA depth 0.2 x
            gt = render_room(T, boxes=BOXES)
            c = dataclasses.replace(commit_depth(gt * .2, T, revision=k + 1, t=10. + k),
                                    host_forwarded_monotonic_s=10.05 + k)
            out.append(tracker.update(measurement_time_s=10.1 + k, moge=gt.astype(np.float32), T_odo_camera=T,
                                      commit=c, latest_forwarded_monotonic_s=10.05 + k, sequence=k))
        return tracker, out
    tracker, out = run('rerun1b_v1')
    hover = out[3:]
    assert all(e.method in (S.S3, S.SIM3) and e.free_capable for e in hover)      # sim3 once the view left it
    assert all(abs(math.log(e.value)) < .05 for e in hover), [round(e.value, 3) for e in hover]
    assert all(e.guard_status == 'ok_baseline_anchor' and e.commit_revision == 3 for e in hover if e.method == S.S3)
    assert sum(e.method == S.S3 for e in hover) >= 4
    assert tracker._baselines[4] < .01 and tracker._baselines[3] == pytest.approx(.6)
    _, legacy = run('rerun1_v1')
    assert abs(math.log(legacy[-1].value / .2)) < .05            # the first reading adopts the corrupted depth


def _band_anchor_run(recipe):
    """Three climbing keyframes with true BA depth, then four keyframes with a real 0.16 m translation each (a valid
    baseline) whose BA depth collapsed to 0.53 x (as in one flight at 110.4 s); MoGe = GT throughout (true scale 1)."""
    tracker = S.ScaleTracker(K_prepared=K, recipe=recipe, epoch_monotonic_s=0.)
    out = []
    for k in range(7):
        if k < 3:
            T, factor = se3(t=(0., -.3 * k, 0.)), 1.
        else:
            T, factor = se3(t=(.16 * (k - 2), -.6, 0.)), .53
        gt = render_room(T, boxes=BOXES)
        c = dataclasses.replace(commit_depth(gt * factor, T, revision=k + 1, t=10. + k),
                                host_forwarded_monotonic_s=10.05 + k)
        out.append(tracker.update(measurement_time_s=10.1 + k, moge=gt.astype(np.float32), T_odo_camera=T, commit=c,
                                  latest_forwarded_monotonic_s=10.05 + k, sequence=k))
    return tracker, out


def test_scale_band_rejects_a_collapsed_anchor_and_keeps_the_previous_one():
    """One flight (110.4 s): after a long rotation-only hover the first translation's keyframe had a real 16 cm
    baseline, so rerun1b_v1 promoted it, but its BA depth was 0.53 x: s3 jumped 0.99 -> 0.53 and the sim3 chain kept
    0.53 for 35 s. rerun1c_v1: an s3 outside SCALE_BAND (MoGe-2's plausible scale, 0.8-1.8) is rejected; the
    promoted anchor reverts to the last accepted one, whose own s3 is used."""
    tracker, out = _band_anchor_run('rerun1c_v1')
    moved = out[3:]
    assert all(e.free_capable and abs(math.log(e.value)) < .05 for e in moved), \
        [(e.method, e.guard_status, round(e.value, 3)) for e in moved]
    assert all(e.guard_status == 'ok_band_kept_anchor' and e.commit_revision == 3 for e in moved if e.method == S.S3)
    assert sum(e.method == S.S3 for e in moved) >= 3
    assert tracker.band_rejections['s3'] >= 1 and tracker.band_rejections['anchor_reverted'] >= 1
    assert tracker.describe()['scale_band'] == S.SCALE_BAND == (.8, 1.8)
    _, legacy = _band_anchor_run('rerun1b_v1')
    assert abs(math.log(legacy[-1].value / .53)) < .05           # rerun1b_v1 adopts the collapsed BA depth


def _band_sim3_run(recipe):
    """s3 at frame 0 (true scale 1), then frames without BA points in view whose MoGe scale drifts by 8 % per frame
    (true scale 0.92 ** k: every step within the chain's own bounds)."""
    tracker = S.ScaleTracker(K_prepared=K, recipe=recipe, epoch_monotonic_s=0., grid_convention='stride8_offset3_v1')
    T0 = se3()
    gt0 = render_room(T0, boxes=BOXES)
    commit = commit_depth(gt0, T0)
    empty = dataclasses.replace(commit, commit_revision=2, source_id='stream:000002',
                                ba_valid=np.zeros_like(commit.ba_valid))
    out = [tracker.update(measurement_time_s=10., moge=gt0.astype(np.float32), T_odo_camera=T0, commit=commit,
                          sequence=0)]
    for k in range(1, 7):
        Tk = se3(rot_y(.01 * k), (.02 * k, 0., .01 * k))
        gt = render_room(Tk, boxes=BOXES)
        out.append(tracker.update(measurement_time_s=10. + .1 * k, moge=(gt / .92 ** k).astype(np.float32),
                                  T_odo_camera=Tk, commit=empty, latest_forwarded_monotonic_s=10. + .1 * k,
                                  sequence=k))
    return tracker, out


def test_scale_band_breaks_a_sim3_chain_that_leaves_it():
    """rerun1c_v1: the sim3 chain does not carry a scale outside SCALE_BAND (one flight kept 0.53-0.6 for 35 s and
    20 s). Here the chained value follows MoGe's drift while inside the band and breaks to unscaled (no update, the
    metric state kept in tracked_value) once it would leave it; rerun1b_v1 keeps chaining."""
    tracker, out = _band_sim3_run('rerun1c_v1')
    assert out[0].method == S.S3 and [e.method for e in out[1:3]] == [S.SIM3, S.SIM3]
    assert abs(math.log(out[2].value / .92 ** 2)) < .02
    broken = out[3:]
    assert all(e.method == S.UNSCALED and not e.free_capable for e in broken), [(e.method, e.guard_status) for e in broken]
    assert 'sim3_band' in broken[0].guard_status and tracker.band_rejections['sim3'] >= 1
    assert broken[0].tracked_value == pytest.approx(out[2].value)
    _, legacy = _band_sim3_run('rerun1b_v1')
    assert legacy[3].method == S.SIM3 and abs(math.log(legacy[3].value / .92 ** 3)) < .02


def test_scale_band_option_is_validated():
    for bad in ((1.2, 2.), (.5, .9), (0., 2.), ('a', 2.), (.8,)):
        with pytest.raises(C.ReactiveContractError):
            S.ScaleTracker(K_prepared=K, recipe='rerun1c_v1', epoch_monotonic_s=0., scale_band=bad)
    assert S.ScaleTracker(K_prepared=K, recipe='rerun1c_v1', epoch_monotonic_s=0., scale_band=None).scale_band is None
    assert S.RECIPES['rerun1c_v1'] == dict(S.RECIPES['rerun1b_v1'], scale_band=S.SCALE_BAND)


def test_sim3_references_expire_by_motion_time_not_elapsed_time():
    """reference_age_v2 (L1m flight 2): at rest in front of a textureless wall the BA depth had no points for 40 s;
    the 2 s elapsed-time reference age made every frame 'sim3_no_reference' (unscaled) although the camera had not
    moved. A reference stays usable while the vehicle has translated for at most 2 s since it."""
    rng = np.random.default_rng(3)
    tracker = rerun1()
    T0 = se3()
    gt0 = render_room(T0, boxes=BOXES)
    commit = commit_depth(gt0, T0)
    empty = dataclasses.replace(commit, commit_revision=2, source_id='stream:000002',
                                ba_valid=np.zeros_like(commit.ba_valid))
    first = tracker.update(measurement_time_s=10., moge=(gt0 / .9).astype(np.float32), T_odo_camera=T0, commit=commit,
                           sequence=0, motion_time_s=5.)
    assert first.method == S.S3
    # 10 s later, the vehicle has not translated (motion time unchanged): the reference still serves
    moge = (gt0 / .9 * np.exp(rng.normal(0., .02, gt0.shape))).astype(np.float32)
    later = tracker.update(measurement_time_s=20., moge=moge, T_odo_camera=T0, commit=empty,
                           latest_forwarded_monotonic_s=20., sequence=1, motion_time_s=5.)
    assert later.method == S.SIM3 and later.guard_status == 's3_n_cells;sim3_ok' and later.free_capable
    assert abs(math.log(later.value / .9)) < .01
    # another frame after 3 s of translation since the references: nothing to chain from
    gone = tracker.update(measurement_time_s=21., moge=moge, T_odo_camera=T0, commit=empty,
                          latest_forwarded_monotonic_s=21., sequence=2, motion_time_s=8.1)
    assert gone.method == S.UNSCALED and 'sim3_no_reference' in gone.guard_status
    # without motion times (older archives) the elapsed-time rule applies
    plain = rerun1()
    plain.update(measurement_time_s=10., moge=(gt0 / .9).astype(np.float32), T_odo_camera=T0, commit=commit, sequence=0)
    old = plain.update(measurement_time_s=20., moge=moge, T_odo_camera=T0, commit=empty,
                       latest_forwarded_monotonic_s=20., sequence=1)
    assert old.method == S.UNSCALED and 'sim3_no_reference' in old.guard_status
