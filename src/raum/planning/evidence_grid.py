"""One occupancy grid with evidence: a single, quickly updated grid that carries its evidence.

The grid lives in the planner frame (the gravity-aligned estimator frame the routes are planned in) at a fine
resolution (0.1 m by default: the body radius is 0.155 m and a 0.6 m door must stay open; the 0.2 m dilated
route graph closed doors and missed 96 of 104 contact cells in a benchmark of flights). Every cell keeps the
newest time it was seen FREE (a depth ray passed through it) and the newest time it was HIT (a depth ray ended
in it) plus a hit count. The cell state is decided by the timestamps: a cell is OCCUPIED while its newest hit is
newer than its newest free evidence (``hit_t > free_t``) and at least ``min_hits`` frames hit it, FREE while free
evidence is at least as new as any hit, and UNKNOWN without evidence. So a moving person leaves hits that are
cleared by the next ray that sees through where they stood (the occluder left), while a wall keeps collecting
newer hits and never clears. Free evidence wins a same-time tie (strict precedence, GT audit of
a 300 s flight on apartment_1: 86 % of the refusals' blocking cells were phantom cells 0.3 m in front of the real surface,
re-hit by the same under-scaled pixels every frame while the neighbouring rays of the same frame saw through them)
and the last free sample stops a whole cell before the measured surface (``SURFACE_BACKOFF``), so a hit cell is
only freed by rays that genuinely pass it.

Two feeders write the same cells: the native keyframes' depth (the map lane: the retained keyframes are
re-integrated from scratch at every planning-map rebuild with their refined poses) and the reactive MoGe-2 stream's
scale-aligned frames (the fast lane, ~5 Hz, integrated as they arrive; a bounded window of them is replayed at a
rebuild so the rebuilt grid starts with the recent fast evidence). Rays carry no uncertainty here: the feeders
pass only the pixels their own suppression masks admit.

Consumers: the planning map's coarse masks (``coarse_masks``: the R3CON VoxelMap resolution), the admission's
swept-body test (``sweep``: the first command sample whose body sphere meets an occupied cell, by a max-pool
dilation of the occupied cells by the body radius) and the floor rule (``floor_below``). Pure torch on the
grid's device; linear cell ids follow R3CON VoxelMap order (ix * dim_y * dim_z + iy * dim_z + iz).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

DEFAULT_SIZE_M = .1
STEP_FRACTION = .5           # ray samples every half cell
SURFACE_BACKOFF = 1.         # the last free sample stops one cell before the measured surface (audit: 0.5 let the
                             # neighbouring rays of a frame tie-clear the hit cell of a grazed real wall)
FLOOR_RADIUS_M = .1          # floor_below's horizontal radius: the body's own 3 x 3 column (audit: 0.3 m -> a 7 x 7
                             # column that fired on phantom cells (80 %) and lateral walls 0.36-0.42 m away (14 %))
NO_TIME = -1e30
# admission_escape leave_v1 (sweep_leaving): a command that starts inside the swept radius may travel this far before
# its samples pass the flown test, and its clearance may dip this much below its running maximum on the way (the
# 0.1 s sampling of a curved start); it never falls below the clearance at the start.
LEAVE_MAX_M = .5
LEAVE_TOL_M = .01


def _tensor(value, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)


def _column_any(cells, r):
    """Per cell of a dense bool array: any cell of its layer within ``r`` cells in x and in y is set (the body's
    column of floor_below and column_observed: a (2r+1) x (2r+1) square, clipped at the array's edge)."""
    out = cells.copy()
    for axis in (0, 1):
        source = out.copy()
        n = source.shape[axis]
        for shift in range(1, min(r, n - 1) + 1):
            near, far = [slice(None)] * 3, [slice(None)] * 3
            near[axis], far[axis] = slice(0, n - shift), slice(shift, n)
            out[tuple(near)] |= source[tuple(far)]
            out[tuple(far)] |= source[tuple(near)]
    return out


class EvidenceGrid:
    def __init__(self, origin: Sequence[float], dim: Sequence[int], size_m: float = DEFAULT_SIZE_M,
                 device: str | torch.device = 'cpu', min_hits: int = 2):
        if size_m <= 0 or len(dim) != 3 or any(int(d) <= 0 for d in dim):
            raise ValueError('evidence grid needs a positive cell size and a positive 3-D dim')
        if type(min_hits) is not int or min_hits < 1:
            raise ValueError('min_hits must be a positive integer')
        self.device = torch.device(device)
        self.size = float(size_m)
        self.origin = _tensor(origin, self.device, torch.float64).reshape(3)
        self.dim = torch.as_tensor([int(d) for d in dim], dtype=torch.int64, device=self.device)
        self.count = int(torch.prod(self.dim))
        self.min_hits = int(min_hits)          # frames (not pixels) that hit the cell: one stray frame is no obstacle
        self.hit_t = torch.full((self.count,), NO_TIME, dtype=torch.float32, device=self.device)
        self.free_t = torch.full((self.count,), NO_TIME, dtype=torch.float32, device=self.device)
        # the map lane's own newest hit / free times: the fast lane's free evidence cannot clear a cell the map
        # lane itself holds occupied (lane precedence, see occupied())
        self.hit_t_map = torch.full((self.count,), NO_TIME, dtype=torch.float32, device=self.device)
        self.free_t_map = torch.full((self.count,), NO_TIME, dtype=torch.float32, device=self.device)
        self.hits = torch.zeros((self.count,), dtype=torch.int32, device=self.device)
        self.revision = 0
        self._blocked_cache = None   # (revision, radius_m) -> dilated occupied mask

    @classmethod
    def for_volume(cls, lo: Sequence[float], hi: Sequence[float], size_m: float = DEFAULT_SIZE_M, **kw):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        dim = np.maximum(np.ceil((hi - lo) / size_m - 1e-9), 1).astype(int)
        return cls(lo, dim, size_m, **kw)

    # ------------------------------------------------------------------------------------------ geometry
    def cells(self, points):
        """Linear ids and inside mask of world points (planner frame)."""
        p = torch.as_tensor(points, dtype=torch.float64, device=self.device).reshape(-1, 3)
        index = torch.floor((p - self.origin) / self.size).to(torch.int64)
        inside = torch.all((index >= 0) & (index < self.dim), dim=-1)
        linear = index[:, 0] * (self.dim[1] * self.dim[2]) + index[:, 1] * self.dim[2] + index[:, 2]
        return torch.where(inside, linear, torch.zeros_like(linear)), inside

    def reset(self):
        self.hit_t.fill_(NO_TIME)
        self.free_t.fill_(NO_TIME)
        self.hit_t_map.fill_(NO_TIME)
        self.free_t_map.fill_(NO_TIME)
        self.hits.zero_()
        self.revision += 1
        self._blocked_cache = None

    # ------------------------------------------------------------------------------------------ feeders
    def integrate(self, depth, intrinsics, c2w_cv, time_s: float, valid=None, *, max_range_m: float = 6.,
                  hit_range_m: Optional[float] = None, lane: str = 'map', free_backoff_m: Optional[float] = None,
                  chunk_samples: int = 1 << 22) -> dict:
        """Integrate one depth image: ``depth`` (H, W) metric camera-z (OpenCV camera, +z forward), ``intrinsics``
        (fx, fy, cx, cy) of that grid, ``c2w_cv`` the camera-to-world pose in the planner frame, ``valid`` the
        feeder's suppression mask (True = usable pixel; None = depth > 0). Pixels beyond max_range_m carve free
        space up to max_range_m and leave no hit; with ``hit_range_m`` (< max_range_m) pixels beyond it still carve
        free space up to their depth but leave no hit (a coarse feeder's far pixels). ``lane`` 'map' (the keyframes:
        refined poses, full resolution) or 'fast' (the reactive stream): both write hit_t / free_t, only the map lane
        writes hit_t_map / free_t_map. Returns counts."""
        if lane not in ('map', 'fast'):
            raise ValueError("lane must be 'map' or 'fast'")
        dev = self.device
        d = torch.as_tensor(np.asarray(depth, np.float32), device=dev)
        if d.ndim != 2:
            raise ValueError('depth must be (H, W)')
        h, w = d.shape
        ok = torch.isfinite(d) & (d > 0)
        if valid is not None:
            ok &= torch.as_tensor(np.asarray(valid, bool), device=dev)
        if not bool(ok.any()):
            return dict(rays=0, hits=0, free_samples=0)
        fx, fy, cx, cy = (float(v) for v in intrinsics)
        T = _tensor(c2w_cv, dev, torch.float64).reshape(4, 4)
        vs, us = torch.nonzero(ok, as_tuple=True)
        z = d[vs, us].to(torch.float64)
        beyond = z > max_range_m
        z = torch.where(beyond, torch.full_like(z, max_range_m), z)
        dirs_cam = torch.stack([(us.double() + .5 - cx) / fx, (vs.double() + .5 - cy) / fy, torch.ones_like(z)], 1)
        dirs = dirs_cam @ T[:3, :3].T                                    # world direction per unit camera-z
        origin = T[:3, 3]
        norm = torch.linalg.norm(dirs, dim=1)
        unit = dirs / norm[:, None]
        # free up to one cell before the measured surface, or ``free_backoff_m`` short of it for a feeder whose depth
        # is biased deep (the fast lane: +0.08-0.12 m at < 1 m; its free samples cleared its own hits in 49 of 53
        # contact cells of a benchmark of flights)
        backoff = SURFACE_BACKOFF * self.size if free_backoff_m is None else max(float(free_backoff_m), SURFACE_BACKOFF * self.size)
        reach = z * norm - backoff
        hit_pts = origin[None, :] + dirs * z[:, None]
        hit_linear, hit_inside = self.cells(hit_pts)
        hit_keep = hit_inside & ~beyond
        if hit_range_m is not None:
            hit_keep &= z <= float(hit_range_m)
        own_hit = torch.where(hit_keep, hit_linear, torch.full_like(hit_linear, -1))   # a ray never frees its own hit cell
        step = STEP_FRACTION * self.size
        samples = int(math.ceil(float(reach.max().item()) / step)) + 1 if len(reach) else 0
        t = float(time_s)
        free_samples = 0
        if samples > 0:
            s = torch.arange(samples, device=dev, dtype=torch.float64) * step
            rows = max(1, chunk_samples // samples)
            for first in range(0, len(reach), rows):
                u, r = unit[first:first + rows], reach[first:first + rows]
                pts = origin[None, None, :] + u[:, None, :] * s[None, :, None]
                linear, inside = self.cells(pts.reshape(-1, 3))
                keep = inside & (s[None, :] <= r[:, None]).reshape(-1)
                keep &= linear != own_hit[first:first + rows].repeat_interleave(len(s))
                ids = linear[keep]
                self.free_t[ids] = torch.maximum(self.free_t[ids], torch.full_like(self.free_t[ids], t))
                if lane == 'map':
                    self.free_t_map[ids] = torch.maximum(self.free_t_map[ids], torch.full_like(self.free_t_map[ids], t))
                free_samples += int(keep.sum())
        linear, keep = hit_linear, hit_keep
        ids = torch.unique(linear[keep])                                 # one hit per cell per frame
        if len(ids):
            self.hit_t[ids] = torch.maximum(self.hit_t[ids], torch.full_like(self.hit_t[ids], t))
            if lane == 'map':
                self.hit_t_map[ids] = torch.maximum(self.hit_t_map[ids], torch.full_like(self.hit_t_map[ids], t))
            self.hits.index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        self.revision += 1
        self._blocked_cache = None
        return dict(rays=int(len(z)), hits=int(len(ids)), free_samples=free_samples)

    # ------------------------------------------------------------------------------------------ state
    def occupied(self) -> torch.Tensor:
        """Occupied when the newest evidence overall is a hit, or when the map lane's own newest evidence is a hit
        (the fast lane cannot clear a keyframe-held cell: in one flight the fast frames' near-range depth ran 0.08-0.12 m
        deep and their free samples swept the wall cells the keyframes had placed correctly; the map lane alone
        would have refused the contact command). Later keyframe rays still clear an old keyframe hit."""
        enough = (self.hits >= self.min_hits) & (self.hit_t > NO_TIME)
        return enough & ((self.hit_t > self.free_t) | (self.hit_t_map > self.free_t_map))

    def free(self) -> torch.Tensor:
        return (self.free_t > NO_TIME) & ~self.occupied()

    def counts(self) -> dict:
        occ, free = self.occupied(), self.free()
        return dict(occupied=int(occ.sum()), free=int(free.sum()), unknown=int(self.count - occ.sum() - free.sum()),
                    revision=self.revision)

    def coarse_masks(self, origin, size_m: float, dim) -> tuple[torch.Tensor, torch.Tensor]:
        """(occupied, free) boolean masks of a coarser grid (an R3CON VoxelMap) over the same frame: a coarse cell
        is occupied when any fine cell inside it is occupied, free when none is occupied and any fine cell inside it
        is free; the rest is unknown."""
        corigin = _tensor(origin, self.device, torch.float64).reshape(3)
        cdim = torch.as_tensor([int(d) for d in dim], dtype=torch.int64, device=self.device)
        ccount = int(torch.prod(cdim))
        ids = torch.arange(self.count, device=self.device)
        ix = ids // (self.dim[1] * self.dim[2]); rest = ids % (self.dim[1] * self.dim[2])
        iy = rest // self.dim[2]; iz = rest % self.dim[2]
        centres = self.origin[None, :] + (torch.stack([ix, iy, iz], 1).double() + .5) * self.size
        cindex = torch.floor((centres - corigin) / float(size_m)).to(torch.int64)
        inside = torch.all((cindex >= 0) & (cindex < cdim), dim=-1)
        clinear = cindex[:, 0] * (cdim[1] * cdim[2]) + cindex[:, 1] * cdim[2] + cindex[:, 2]
        occ = torch.zeros(ccount + 1, dtype=torch.bool, device=self.device)
        free = torch.zeros_like(occ)
        occ[torch.where(inside & self.occupied(), clinear, ccount)] = True
        free[torch.where(inside & self.free(), clinear, ccount)] = True
        occ, free = occ[:ccount], free[:ccount]
        return occ, free & ~occ

    # ------------------------------------------------------------------------------------------ queries
    def blocked(self, radius_m: float) -> torch.Tensor:
        """Cells whose centre lies within radius_m of an occupied cell (max-pool dilation, Chebyshev radius in
        cells rounded up): where the body centre may not be."""
        key = (self.revision, round(float(radius_m), 4))
        if self._blocked_cache is not None and self._blocked_cache[0] == key:
            return self._blocked_cache[1]
        r = int(math.ceil(float(radius_m) / self.size - 1e-9))
        occ = self.occupied().reshape(1, 1, *[int(d) for d in self.dim]).float()
        if r > 0:
            # a spherical structuring element: cell centres within radius_m of an occupied cell centre (a max-pool
            # cube would reach sqrt(3) x radius_m at its corners and close doors / furniture gaps)
            g = torch.arange(-r, r + 1, device=self.device, dtype=torch.float32) * self.size
            gx, gy, gz = torch.meshgrid(g, g, g, indexing='ij')
            kernel = ((gx * gx + gy * gy + gz * gz) <= float(radius_m) ** 2 + 1e-9).float()[None, None]
            occ = torch.nn.functional.conv3d(occ, kernel, padding=r)
        out = occ.reshape(-1) > .5
        self._blocked_cache = (key, out)
        return out

    def box_state(self, lower, upper, radius_m: float):
        """``(occupied, free, known, blocked)`` of the index box [lower, upper) (clipped to the grid) as CPU bool
        arrays: ``occupied()``, ``free()``, cells with evidence of either kind (``column_observed``'s) and
        ``blocked(radius_m)``, each restricted to the box. The cell states are computed on the box alone and only
        the box leaves the grid's device (route_repair: the detour search reads some ten thousand cells around the
        replaced span, never the 12.8 M cells of the flown volume); ``blocked`` is the cached dilation the sweep of
        the same revision has already built."""
        dim = [int(d) for d in self.dim]
        lo = [min(max(int(a), 0), d) for a, d in zip(lower, dim)]
        hi = [min(max(int(b), a), d) for a, b, d in zip(lo, upper, dim)]
        crop = lambda field: field.reshape(*dim)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        fields = [crop(f) for f in (self.hits, self.hit_t, self.free_t, self.hit_t_map, self.free_t_map)]
        if self.device.type == 'cpu':
            # as numpy views: torch runs an element-wise operation on more than 32768 elements on its thread pool,
            # and waking it costs milliseconds per operation where the recipe does not pin OMP_NUM_THREADS
            fields = [f.numpy() for f in fields]
        hits, hit_t, free_t, hit_t_map, free_t_map = fields
        occupied = (hits >= self.min_hits) & (hit_t > NO_TIME) & ((hit_t > free_t) | (hit_t_map > free_t_map))
        free = (free_t > NO_TIME) & ~occupied
        known = (free_t > NO_TIME) | (hit_t > NO_TIME)
        return tuple(np.array(mask.cpu().numpy() if isinstance(mask, torch.Tensor) else mask, dtype=bool)
                     for mask in (occupied, free, known, crop(self.blocked(radius_m))))

    def hit_at(self, points, radius_m: float) -> torch.Tensor:
        """Per point: its body sphere (radius_m) meets an occupied cell, i.e. the point's cell lies in
        ``blocked(radius_m)``, or the point lies outside the grid (unknown volume). The point rule of ``sweep``;
        route_rules check_v1 applies it to the centres of the route graph's cells in one pass."""
        pts = torch.as_tensor(np.asarray(points, np.float64), device=self.device).reshape(-1, 3)
        if len(pts) == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        linear, inside = self.cells(pts)
        return ~inside | self.blocked(radius_m)[linear]

    def cells_from_blocked(self, points, radius_m: float, steps) -> np.ndarray:
        """Per point the smallest of ``steps`` (cells) within which a cell of ``blocked(radius_m)`` lies, counted
        along each axis from the point's own cell; 0 for a point in ``blocked(radius_m)`` or outside the grid, and
        ``max(steps) + 1`` when there is none: how much room a point has beyond the swept radius, in cells. The
        blocked mask is grown on the box of the points only (route_rules check_v2: the search's clearance
        preference; it decides no admission)."""
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        steps = sorted(int(step) for step in steps)
        out = np.full(len(pts), steps[-1] + 1, np.int64)
        if len(pts) == 0:
            return out
        index = torch.floor((torch.as_tensor(pts, device=self.device) - self.origin) / self.size).to(torch.int64)
        inside = torch.all((index >= 0) & (index < self.dim), dim=-1)
        keep = inside.cpu().numpy()
        out[~keep] = 0
        if not keep.any():
            return out
        index = index[inside]
        lo = torch.clamp(index.min(dim=0).values - steps[-1], min=0)
        hi = torch.minimum(index.max(dim=0).values + steps[-1] + 1, self.dim)
        box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        crop = self.blocked(radius_m).reshape(*[int(d) for d in self.dim])[box].float()[None, None]
        local = index - lo
        at = lambda cells: cells[0, 0][local[:, 0], local[:, 1], local[:, 2]] > .5
        found = torch.full((len(index),), steps[-1] + 1, dtype=torch.int64, device=self.device)
        for step in reversed(steps):
            grown = crop
            for axis in range(3):                              # a cube of 2 * step + 1 cells, one axis at a time
                kernel, padding = [1, 1, 1], [0, 0, 0]
                kernel[axis], padding[axis] = 2 * step + 1, step
                grown = torch.nn.functional.max_pool3d(grown, kernel, stride=1, padding=padding)
            found[at(grown)] = step
        found[at(crop)] = 0
        out[keep] = found.cpu().numpy()
        return out

    def sweep(self, points, radius_m: float) -> Optional[int]:
        """Index of the first point whose body sphere (radius_m) meets an occupied cell; None when the whole
        polyline is clear. Points outside the grid count as blocked (unknown volume)."""
        hit = self.hit_at(points, radius_m)
        if len(hit) == 0:
            return None
        where = torch.nonzero(hit, as_tuple=False)
        return None if len(where) == 0 else int(where[0, 0])

    def clearance(self, points, reach_m: float) -> np.ndarray:
        """Per point: distance from the point itself (not from its cell's centre) to the nearest occupied cell centre
        within ``reach_m``; inf when no occupied cell lies that near, 0 for a point outside the grid (unknown
        volume). The continuous counterpart of ``blocked``: it does not jump when a point crosses a cell boundary."""
        pts = torch.as_tensor(np.asarray(points, np.float64), device=self.device).reshape(-1, 3)
        if len(pts) == 0:
            return np.zeros(0)
        n = int(math.ceil(float(reach_m) / self.size - 1e-9)) + 1
        g = torch.arange(-n, n + 1, device=self.device, dtype=torch.int64)
        offsets = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        base = torch.floor((pts - self.origin) / self.size).to(torch.int64)
        index = base[:, None, :] + offsets[None, :, :]                       # (points, neighbourhood, 3)
        inside = torch.all((index >= 0) & (index < self.dim), dim=-1)
        linear = index[..., 0] * (self.dim[1] * self.dim[2]) + index[..., 1] * self.dim[2] + index[..., 2]
        occupied = self.occupied()[torch.where(inside, linear, torch.zeros_like(linear))] & inside
        centres = self.origin + (index.double() + .5) * self.size
        distance = torch.linalg.norm(centres - pts[:, None, :], dim=-1)
        distance = torch.where(occupied & (distance <= float(reach_m)), distance, torch.full_like(distance, float('inf')))
        out = distance.min(dim=1).values
        start_inside = torch.all((base >= 0) & (base < self.dim), dim=-1)
        return torch.where(start_inside, out, torch.zeros_like(out)).cpu().numpy()

    def sweep_leaving(self, points, radius_m: float, *, need_clear: bool = True, max_m: float = LEAVE_MAX_M,
                      tol_m: float = LEAVE_TOL_M):
        """admission_escape leave_v1: ``sweep`` for a polyline that may start
        inside the swept radius of occupied evidence. ``(first, receipt)``.

        A start sample that ``sweep`` passes gives the flown result and no receipt. A start sample it blocks (the
        vehicle stands inside its own margin: every command would be refused at sample 0) may leave: up to the
        first sample ``sweep`` passes, the samples' clearance (``clearance``: to the nearest occupied cell centre)
        must never fall below its value at the start and never decrease by more than ``tol_m`` from its running
        maximum, and that first passing sample must come within ``max_m`` of travel; from it on the flown test
        applies. ``first`` is then the first blocked sample after the leaving phase (None: clear to the end). When
        the leaving phase fails, ``first`` is 0 with ``need_clear`` (the admission: refused as flown) and the
        failing sample otherwise (the monitor: brake); without ``need_clear`` a polyline that keeps the two
        clearance conditions but does not reach a passing sample (the monitor's 2.5 s window of a command that
        begins with an in-place turn) is not a failure. Own evidence only."""
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return None, None
        linear, inside = self.cells(torch.as_tensor(pts, device=self.device))
        hit = (~inside | self.blocked(radius_m)[linear]).cpu().numpy()
        if not hit[0]:
            where = np.flatnonzero(hit)
            return (None if len(where) == 0 else int(where[0])), None
        passing = np.flatnonzero(~hit)
        k = int(passing[0]) if len(passing) else None
        phase = pts if k is None else pts[:k + 1]
        along = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(phase, axis=0), axis=1))))
        clear = self.clearance(phase, float(radius_m) + 1.5 * self.size)
        receipt = dict(policy='leave_v1', start_clear_m=float(clear[0]), clear_index=k,
                       length_m=float(along[-1]), max_m=float(max_m))
        failed = lambda reason, index: ((0 if need_clear else int(index)), dict(receipt, status='refused', reason=reason,
                                                                             index=int(index)))
        if not bool(inside[0]):
            return failed('start_outside_grid', 0)
        running = np.maximum.accumulate(clear)
        deeper = np.flatnonzero((clear[1:] < clear[0] - 1e-9) | (clear[1:] < running[:-1] - float(tol_m))) + 1
        if len(deeper):
            return failed('clearance_decreases', deeper[0])
        far = np.flatnonzero(along > float(max_m) + 1e-9)
        if len(far) and (k is None or far[0] <= k):
            return failed('not_clear_within_bound', far[0])
        if k is None:
            if need_clear:
                return failed('never_clear', len(pts) - 1)
            return None, dict(receipt, status='leaving')
        rest = np.flatnonzero(hit[k:])
        return (None if len(rest) == 0 else int(k + rest[0])), dict(receipt, status='left')

    def floor_below(self, point, radius_m: float = FLOOR_RADIUS_M, max_drop_m: float = 3.) -> Optional[float]:
        """Height (planner-frame z) of the highest occupied cell below ``point`` within a horizontal radius
        (cells whose centre column lies within ceil(radius_m / size) cells: the default is the body's own 3 x 3
        column), down to max_drop_m; None without any."""
        p = np.asarray(point, np.float64).reshape(3)
        r = int(math.ceil(radius_m / self.size))
        origin, dim, dense = self._occupied_cpu()
        c = np.floor((p - origin) / self.size).astype(int)
        if np.any(c < 0) or np.any(c >= dim):
            return None
        x0, x1 = max(c[0] - r, 0), min(c[0] + r + 1, int(dim[0]))
        y0, y1 = max(c[1] - r, 0), min(c[1] + r + 1, int(dim[1]))
        z1 = int(c[2])
        z0 = max(z1 - int(math.ceil(max_drop_m / self.size)), 0)
        if z1 <= z0:
            return None
        where = np.flatnonzero(dense[x0:x1, y0:y1, z0:z1].any(axis=(0, 1)))
        if len(where) == 0:
            return None
        k = int(where[-1]) + z0
        return float(float(origin[2]) + (k + 1) * self.size)   # top face of the occupied cell

    def floor_below_many(self, points, radius_m: float = FLOOR_RADIUS_M, max_drop_m: float = 3.) -> np.ndarray:
        """``floor_below`` for many points in one pass: per point the height of the highest occupied cell below it
        in the body's column (the same column, the same reach, the same top-face height), nan where ``floor_below``
        returns None. One slice of the cached occupied mask around the points instead of one slice per point: the
        body sweep's floor rule asks for a command's samples at once, and route_rules check_v1 for the centres of
        every cell of the route graph."""
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        out = np.full(len(pts), np.nan)
        if len(pts) == 0:
            return out
        r = int(math.ceil(radius_m / self.size))
        drop = int(math.ceil(max_drop_m / self.size))
        origin, dim, dense = self._occupied_cpu()
        c = np.floor((pts - origin) / self.size).astype(int)
        inside = np.all((c >= 0) & (c < dim), axis=1) & (c[:, 2] > 0)        # layer 0 has nothing below it
        if not inside.any():
            return out
        ci = c[inside]
        lo = np.maximum(ci.min(axis=0) - (r, r, drop), 0)
        hi = np.minimum(ci.max(axis=0) + (r + 1, r + 1, 0), dim)             # layers below the highest point only
        column = _column_any(dense[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], r)   # any occupied cell of the body's column
        layers = np.arange(column.shape[2], dtype=np.int16)
        highest = np.maximum.accumulate(np.where(column, layers, np.int16(-1)), axis=2)   # highest occupied layer <= k
        k = highest[ci[:, 0] - lo[0], ci[:, 1] - lo[1], ci[:, 2] - 1 - lo[2]].astype(np.int64) + lo[2]
        found = (k >= lo[2]) & (k >= np.maximum(ci[:, 2] - drop, 0))          # none in the crop, or below the reach
        tops = float(origin[2]) + (k + 1) * self.size                         # top face of the occupied cell
        out[np.flatnonzero(inside)[found]] = tops[found]
        return out

    def _occupied_cpu(self):
        """(origin, dim, dense occupied mask) as numpy arrays, the mask cached per revision like ``blocked``: a body
        sweep asks ``floor_below`` once per command sample, and each call used to compute the mask and read three
        scalars back from the device (14 s of a 300 s flight in a py-spy profile)."""
        cache = getattr(self, '_occupied_cpu_cache', None)
        if cache is None or cache[0] != self.revision:
            dim = self.dim.cpu().numpy()
            dense = self.occupied().reshape(*[int(d) for d in dim]).cpu().numpy()
            cache = self._occupied_cpu_cache = (self.revision, self.origin.cpu().numpy(), dim, dense)
        return cache[1], cache[2], cache[3]

    def column_observed_many(self, points, depth_m: float, radius_m: float = FLOOR_RADIUS_M) -> np.ndarray:
        """``column_observed`` for many points in one pass (the same column, the same layers; a column that leaves
        the grid is not observed): one slice of the evidence around the points."""
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        out = np.zeros(len(pts), bool)
        if len(pts) == 0:
            return out
        r = int(math.ceil(radius_m / self.size))
        depth = int(math.ceil(depth_m / self.size))
        origin, dim = self.origin.cpu().numpy(), self.dim.cpu().numpy()
        c = np.floor((pts - origin) / self.size).astype(int)
        inside = np.all((c >= 0) & (c < dim), axis=1) & (c[:, 2] - depth >= 0)
        if not inside.any():
            return out
        ci = c[inside]
        if depth == 0:
            out[inside] = True
            return out
        lo = np.maximum(ci.min(axis=0) - (r, r, depth), 0)
        hi = np.minimum(ci.max(axis=0) + (r + 1, r + 1, 0), dim)
        box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        dims = [int(d) for d in self.dim]
        known = ((self.free_t.reshape(dims)[box] > NO_TIME) | (self.hit_t.reshape(dims)[box] > NO_TIME)).cpu().numpy()
        count = np.zeros(known.shape[:2] + (known.shape[2] + 1,), np.int32)   # layers below k with evidence in the column
        np.cumsum(_column_any(known, r), axis=2, out=count[:, :, 1:])
        x, y, z = ci[:, 0] - lo[0], ci[:, 1] - lo[1], ci[:, 2] - lo[2]
        out[inside] = count[x, y, z] - count[x, y, z - depth] == depth
        return out

    def column_observed(self, point, depth_m: float, radius_m: float = FLOOR_RADIUS_M) -> bool:
        """True when every cell layer in the ``depth_m`` below ``point`` (the body's column, as floor_below) holds
        at least one cell with evidence (free or occupied): the space under the body has been looked at. A
        descent into an unobserved floor (one flight: layers 0.1-0.3 m below the target carved free by passing rays, the
        floor layer itself never seen) is what this refuses."""
        p = np.asarray(point, np.float64).reshape(3)
        r = int(math.ceil(radius_m / self.size))
        c = np.floor((p - self.origin.cpu().numpy()) / self.size).astype(int)
        if np.any(c < 0) or np.any(c >= self.dim.cpu().numpy()):
            return False
        x0, x1 = max(c[0] - r, 0), min(c[0] + r + 1, int(self.dim[0]))
        y0, y1 = max(c[1] - r, 0), min(c[1] + r + 1, int(self.dim[1]))
        z1 = int(c[2])
        z0 = z1 - int(math.ceil(depth_m / self.size))
        if z0 < 0:
            return False                                             # the column leaves the grid: not observed
        known = ((self.free_t > NO_TIME) | (self.hit_t > NO_TIME)).reshape(*[int(d) for d in self.dim])[x0:x1, y0:y1, z0:z1]
        return bool(known.any(dim=0).any(dim=0).all())
