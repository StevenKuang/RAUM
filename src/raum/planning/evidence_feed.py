"""The two feeders of the evidence grid (planning/evidence_grid.py) and the admission constants.

Map lane: at every planning-map rebuild the retained keyframes are re-integrated from scratch with their refined
poses (``rebuild_slow``: the EvidenceFrames the planning evidence built, depth already selected by the recipe's
ray source, the frame's validity mask as suppression). Fast lane: the reactive MoGe-2 stream's free-capable frames
(``harvest_fast``: scaled with the frame's scale estimate like keyframe_depths.KeyframeDepthArchive) integrated as
they arrive, once the odometry frame is aligned to the planner frame by a decision anchor (``align``: the planner's
anchor pose and the anchor's odometry pose, exactly the pair the admission uses); a bounded window of fast frames
is replayed after each rebuild so the rebuilt grid starts with the recent fast evidence.
"""
from __future__ import annotations

import collections
import time

import numpy as np

from raum.planning.evidence_grid import EvidenceGrid
from raum.reactive import contract as C

BODY_SWEEP_MARGIN_M = .05      # on top of the declared body radius + contact (0.155 m)
BODY_SWEEP_FLOOR_M = .5        # the body centre stays this far above the floor seen under it
FAST_WINDOW_S = 60.
FAST_LEVEL = 2                 # 134 x 100 MoGe pyramid level for the fast lane
MAX_PENDING = 600
# The fast lane takes only the s3-scaled frames: the GT audit of a 300 s flight on apartment_1 measured est/GT depth
# 0.95-1.04 for s3_ba_reprojection_v1 frames in every 30 s bin but 1.28-1.65 for sim3_chain_v1 frames from 60 to
# 240 s (a chain through the hover's degenerate BA depth); relative_chain_v1 inherits the same chain.
FAST_SCALE_METHODS = frozenset(('s3_ba_reprojection_v1',))
# Fast frames write hits only within this range (they still carve free space to max_range_m): the 134 x 100 level-2
# frames' far pixels made 50-66 % of the grid's false occupied cells beyond 4 m (audits of two flights); offline the
# 2.5 m cap cut the false share 3-7 x, retained 89 % of one flight's admitted rows (63 % without) and kept all 5 + 1
# contacts caught. The map lane (keyframes, full resolution) is uncapped.
FAST_HIT_RANGE_M = 2.5


class EvidenceFeed:
    def __init__(self, volume, *, size_m=.1, device='cpu', fast_level=FAST_LEVEL, fast_window_s=FAST_WINDOW_S,
                 max_range_m=6., min_hits=2, record=None, fast_hit_range_m=FAST_HIT_RANGE_M, fast_free_backoff_m=None):
        volume = np.asarray(volume, float).reshape(2, 3)
        self.fast_hit_range_m = float(fast_hit_range_m)
        # fast_free_backoff_m: the fast lane's free samples stop this far short of its measured depth (None = one cell)
        self.fast_free_backoff_m = None if fast_free_backoff_m is None else float(fast_free_backoff_m)
        self.grid = EvidenceGrid.for_volume(volume[0], volume[1], size_m, device=device, min_hits=min_hits)
        self.fast_level = int(fast_level)
        self.fast_window_s = float(fast_window_s)
        self.max_range_m = float(max_range_m)
        self.T_planner_odo = None
        self._pending = collections.deque()
        self._fast = collections.deque()          # (t, depth, K, T_odo_camera) of the window
        self._seen = set()
        self._skipped = set()
        self.counts = collections.Counter()
        self._record = record

    # ------------------------------------------------------------------------------------------ fast lane
    def harvest_fast(self, frames):
        """Store and (when aligned) integrate the free-capable reactive frames; returns the number taken."""
        added = 0
        for f in frames:
            header = getattr(f, 'header', None)
            if not header:
                continue
            sid = header['identity'].get('source_id')
            if sid is None or sid in self._seen:
                continue
            method = header['scale']['method']
            if method not in FAST_SCALE_METHODS:
                # counted once per frame (the ring hands the same frames back at every pin; a skipped frame is
                # not marked seen because a later header could carry a different scale method)
                if sid not in self._skipped:
                    self._skipped.add(sid)
                    self.counts['fast_skipped_unscaled' if method not in C.FREE_CAPABLE_SCALE_METHODS
                                else 'fast_skipped_' + str(method)] += 1
                continue
            lower, value = float(header['scale']['lower']), float(header['scale']['value'])
            if not (lower > 0 and value > 0 and np.isfinite(lower) and np.isfinite(value)):
                self.counts['fast_skipped_scale'] += 1
                continue
            raw = np.asarray(f.depth(self.fast_level), np.float32)
            depth = np.where(raw > 0, raw * np.float32(value / lower), np.float32(0.)).astype(np.float32)
            K = tuple(float(v) for v in f.intrinsics(self.fast_level))
            t = float(header['identity']['measurement_time_s'])
            item = (t, depth, K, np.asarray(f.T_odo_camera, np.float64).copy())
            self._seen.add(sid)
            self._fast.append(item)
            self._pending.append(item)
            while len(self._pending) > MAX_PENDING:
                self._pending.popleft()
                self.counts['fast_dropped_pending'] += 1
            added += 1
        if self._fast:
            newest = self._fast[-1][0]
            while self._fast and newest - self._fast[0][0] > self.fast_window_s:
                self._fast.popleft()
        self.counts['fast_taken'] += added
        self._drain()
        return added

    def align(self, current_c2w_cv, anchor_T_odo_camera):
        """Odometry -> planner frame from a decision anchor: its planner-frame pose and its odometry pose."""
        current = np.asarray(current_c2w_cv, np.float64).reshape(4, 4)
        odo = np.asarray(anchor_T_odo_camera, np.float64).reshape(4, 4)
        self.T_planner_odo = current @ np.linalg.inv(odo)
        self.counts['aligned'] += 1
        self._drain()

    def _drain(self):
        if self.T_planner_odo is None:
            return
        started = time.monotonic()
        n = 0
        while self._pending:
            t, depth, K, T_odo = self._pending.popleft()
            self.grid.integrate(depth, K, self.T_planner_odo @ T_odo, t, max_range_m=self.max_range_m,
                                hit_range_m=self.fast_hit_range_m, lane='fast',
                                free_backoff_m=self.fast_free_backoff_m)
            n += 1
        if n:
            self.counts['fast_integrated'] += n
            self.counts['fast_wall_s'] += time.monotonic() - started

    # ------------------------------------------------------------------------------------------ map lane
    def rebuild_slow(self, frames, intrinsics):
        """Reset the grid, integrate the retained keyframes (EvidenceFrame: planner-frame pose, metric camera-z
        depth with 0 = unknown, optional validity mask), then replay the fast window."""
        started = time.monotonic()
        K = np.asarray(intrinsics, np.float64)
        if K.shape == (3, 3):
            K = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        # built into a fresh grid and swapped in at the end: readers on other threads (the admission, the
        # execution monitor) never see a half-built grid (a reset grid reads as unknown / free for ~0.8 s)
        grid = EvidenceGrid(self.grid.origin.cpu().numpy(), [int(d) for d in self.grid.dim], self.grid.size,
                            device=self.grid.device, min_hits=self.grid.min_hits)
        n = 0
        for frame in frames:
            depth = np.asarray(frame.depth, np.float32)
            valid = depth > 0
            if getattr(frame, 'depth_valid', None) is not None:
                valid &= np.asarray(frame.depth_valid, bool)
            grid.integrate(depth, K, frame.pose_c2w_cv, float(frame.time_s), valid, max_range_m=self.max_range_m,
                           lane='map')
            n += 1
        replayed = 0
        if self.T_planner_odo is not None:
            for t, depth, Kf, T_odo in list(self._fast):
                grid.integrate(depth, Kf, self.T_planner_odo @ T_odo, t, max_range_m=self.max_range_m,
                               hit_range_m=self.fast_hit_range_m, lane='fast',
                                free_backoff_m=self.fast_free_backoff_m)
                replayed += 1
        grid.revision += self.grid.revision        # monotone across swaps (consumers cache by revision)
        self.grid = grid
        self.counts['rebuilds'] += 1
        receipt = dict(keyframes=n, fast_replayed=replayed, wall_s=time.monotonic() - started, **self.grid.counts())
        if self._record is not None:
            self._record(dict(event='evidence_grid_rebuilt', **receipt))
        return receipt

    def receipt(self):
        return dict(counts=dict(self.counts), aligned=self.T_planner_odo is not None, pending=len(self._pending),
                    fast_window=len(self._fast), grid=self.grid.counts())
