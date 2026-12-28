"""ray_depth_source moge_frames_v1: the native planning map's rays from the
reactive stream's scale-aligned MoGe-2 frames instead of the keyframes' 1/8 BA depth.

``KeyframeDepthArchive`` keeps, per source id, the L3 level (67 x 50: the 1/8 grid the native publication uses) of
every free-capable reactive frame a consumer has seen (the goal child harvests each decision's pinned bank), converted
to metric camera-z depth with the frame's scale estimate (the stored pyramid is scaled by the lower bound s_lo; rays
use the point estimate ``value``; 0 = unknown). ``lookup`` answers a native keyframe by its source id, else by the
nearest frame within ``nearest_s`` of its time (the stream infers at <= 5 Hz against 10 Hz packets: in one flight
only 52 % of the keyframes had a same-source frame), else None (no rays; counted). Occupancy-only / unscaled frames
never give rays. No BA depth enters through this module; the caller's declared fallback is counted separately."""
import bisect
import collections
import threading

import numpy as np

from raum.reactive import contract as C

POLICY = 'moge_frames_v1'
NEAREST_S = .11        # one packet interval (0.1 s) plus slack


class KeyframeDepthArchive:
    def __init__(self, *, nearest_s=NEAREST_S, max_frames=8192, level=3):
        # pyramid level of the ray depth: 3 = 67 x 50 (the native 1/8 grid), 2 = 134 x 100, 1 = 268 x 200
        if level not in (1, 2, 3):
            raise ValueError('ray depth level must be 1, 2 or 3')
        self.level = int(level)
        self.size = self.intrinsics = None          # (H, W) and [fx, fy, cx, cy] of the level, from the first frame
        self.nearest_s = float(nearest_s)
        self.max_frames = int(max_frames)
        self._lock = threading.Lock()
        self._by_source = collections.OrderedDict()    # source_id -> (time_s, depth (50 x 67) float32 metric, method)
        self._times = []                               # sorted (time_s, source_id) of scaled entries
        self.counts = collections.Counter()

    def __len__(self):
        with self._lock:
            return len(self._by_source)

    def harvest(self, frames):
        """Store the free-capable frames of a pinned bank (contract ``ReactiveFrame`` objects; others ignored)."""
        added = 0
        with self._lock:
            for f in frames:
                header = getattr(f, 'header', None)
                if not header:
                    continue
                sid = header['identity'].get('source_id')
                if sid is None or sid in self._by_source:
                    continue
                if header['scale']['method'] not in C.FREE_CAPABLE_SCALE_METHODS:
                    self.counts['skipped_unscaled'] += 1
                    continue
                lower, value = float(header['scale']['lower']), float(header['scale']['value'])
                if not (lower > 0 and value > 0 and np.isfinite(lower) and np.isfinite(value)):
                    self.counts['skipped_scale'] += 1
                    continue
                raw = np.asarray(f.depth(self.level), np.float32)
                if self.size is None:
                    self.size, self.intrinsics = tuple(raw.shape), tuple(float(v) for v in f.intrinsics(self.level))
                elif tuple(raw.shape) != self.size:
                    self.counts['skipped_shape'] += 1
                    continue
                depth = np.where(raw > 0, raw * np.float32(value / lower), np.float32(0.)).astype(np.float32)
                t = float(header['identity']['measurement_time_s'])
                self._by_source[sid] = (t, depth, header['scale']['method'])
                bisect.insort(self._times, (t, sid))
                added += 1
                while len(self._by_source) > self.max_frames:
                    old_sid, (old_t, _, _) = self._by_source.popitem(last=False)
                    self._times.remove((old_t, old_sid))
        self.counts['harvested'] += added
        return added

    def grid(self):
        """((H, W), K 3x3) of the stored level, or None before the first frame."""
        if self.size is None:
            return None
        fx, fy, cx, cy = self.intrinsics
        return self.size, np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])

    def lookup(self, source_id, time_s):
        """(depth (H, W) metric float32, valid (H, W) bool, receipt) or None. receipt: match 'exact' | 'nearest',
        dt_s, scale method."""
        with self._lock:
            entry = self._by_source.get(source_id)
            if entry is not None:
                t, depth, method = entry
                return depth, depth > 0, dict(match='exact', dt_s=0., scale_method=method)
            if not self._times:
                return None
            i = bisect.bisect_left(self._times, (float(time_s), ''))
            best = None
            for j in (i - 1, i):
                if 0 <= j < len(self._times):
                    dt = abs(self._times[j][0] - float(time_s))
                    if dt <= self.nearest_s and (best is None or dt < best[0]):
                        best = (dt, self._times[j][1])
            if best is None:
                return None
            t, depth, method = self._by_source[best[1]]
            return depth, depth > 0, dict(match='nearest', dt_s=float(best[0]), scale_method=method,
                                          source_id=best[1])
