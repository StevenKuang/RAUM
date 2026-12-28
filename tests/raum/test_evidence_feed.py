"""EvidenceFeed (2026-11-08): fast frames wait for the anchor alignment, then integrate; the window replays after a
map-lane rebuild; unscaled frames are skipped."""
from types import SimpleNamespace
import numpy as np

from raum.planning.evidence_feed import EvidenceFeed
from raum.reactive import contract as C

H, W = 48, 64
K = (50., 50., 32., 24.)


def _frame(sid, t, depth, T_odo, method=None):
    method = method or 's3_ba_reprojection_v1'
    header = dict(identity=dict(source_id=sid, measurement_time_s=t), scale=dict(method=method, lower=1., value=1.))
    return SimpleNamespace(header=header, T_odo_camera=np.asarray(T_odo, float),
                           depth=lambda level, d=depth: d, intrinsics=lambda level: K)


def _wall(z=2.0):
    return np.full((H, W), z, np.float32)


def test_fast_frames_wait_for_alignment_then_integrate_and_unscaled_are_skipped():
    feed = EvidenceFeed([[-4, -4, -4], [4, 4, 4]], device='cpu', min_hits=1)
    assert feed.harvest_fast([_frame('a', 1., _wall(), np.eye(4)), _frame('b', 1.2, _wall(), np.eye(4), method='unscaled_x')]) == 1
    assert feed.grid.counts()['occupied'] == 0 and feed.receipt()['pending'] == 1
    feed.align(np.eye(4), np.eye(4))                      # odometry frame == planner frame
    assert feed.receipt()['pending'] == 0 and feed.grid.counts()['occupied'] > 0
    assert feed.counts['fast_skipped_unscaled'] == 1
    # the alignment maps odometry poses into the planner frame: a 1 m x offset shifts the wall
    feed2 = EvidenceFeed([[-4, -4, -4], [4, 4, 4]], device='cpu', min_hits=1)
    shift = np.eye(4); shift[0, 3] = 1.
    feed2.harvest_fast([_frame('a', 1., _wall(), np.eye(4))])
    feed2.align(shift, np.eye(4))
    linear, _ = feed2.grid.cells([[1., 0., 2.]])
    assert feed2.grid.occupied().cpu().numpy()[int(linear[0])]


def test_rebuild_slow_resets_integrates_keyframes_and_replays_the_fast_window():
    feed = EvidenceFeed([[-4, -4, -4], [4, 4, 4]], device='cpu', fast_window_s=10., min_hits=1)
    feed.align(np.eye(4), np.eye(4))
    feed.harvest_fast([_frame('f1', 100., _wall(1.0), np.eye(4))])          # a fast hit at 1 m
    kf = SimpleNamespace(depth=_wall(3.0), depth_valid=None, pose_c2w_cv=np.eye(4), time_s=50.)
    receipt = feed.rebuild_slow([kf], np.array([[50., 0, 32.], [0, 50., 24.], [0, 0, 1]]))
    assert receipt['keyframes'] == 1 and receipt['fast_replayed'] == 1
    occ = feed.grid.occupied().cpu().numpy()
    near, _ = feed.grid.cells([[0., 0., 1.0]]); far, _ = feed.grid.cells([[0., 0., 3.0]])
    assert occ[int(near[0])] and occ[int(far[0])]       # the newer fast hit stays; the keyframe wall too
    feed.harvest_fast([_frame('f2', 120., _wall(3.0), np.eye(4))])        # 20 s later the person is gone
    occ = feed.grid.occupied().cpu().numpy()
    assert not occ[int(near[0])] and occ[int(far[0])]
    assert feed.receipt()['fast_window'] == 1                             # f1 left the 10 s window


def test_only_s3_scaled_frames_feed_the_fast_lane():
    """sim3_chain_v1 / relative_chain_v1 frames are FREE-capable for the layer but not for the grid (their scale
    chains through the hover's degenerate BA depth: 1.28-1.65 x GT in the audited flight)."""
    assert 'sim3_chain_v1' in C.FREE_CAPABLE_SCALE_METHODS
    feed = EvidenceFeed([[-4, -4, -4], [4, 4, 4]], device='cpu', min_hits=1)
    taken = feed.harvest_fast([_frame('a', 1., _wall(), np.eye(4), method='sim3_chain_v1'),
                               _frame('b', 1.2, _wall(), np.eye(4), method='relative_chain_v1'),
                               _frame('c', 1.4, _wall(), np.eye(4))])
    assert taken == 1
    assert feed.counts['fast_skipped_sim3_chain_v1'] == 1 and feed.counts['fast_skipped_relative_chain_v1'] == 1
    assert feed.counts['fast_skipped_unscaled'] == 0


def test_skipped_frames_are_counted_once_even_when_the_ring_hands_them_back_again():
    feed = EvidenceFeed([[-4, -4, -4], [4, 4, 4]], device='cpu', min_hits=1)
    frames = [_frame('a', 1., _wall(), np.eye(4), method='sim3_chain_v1'), _frame('b', 1.2, _wall(), np.eye(4), method='unscaled_x')]
    feed.harvest_fast(frames); feed.harvest_fast(frames); feed.harvest_fast(frames)
    assert feed.counts['fast_skipped_sim3_chain_v1'] == 1 and feed.counts['fast_skipped_unscaled'] == 1
