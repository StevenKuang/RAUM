"""Metric scale of the newest MoGe-2 frame (section 4.4 of the reactive layer's design), with the predeclared
rerun-1 changes.

Pure numpy, deterministic, no side effects at import. Inputs are causal only: the frame's raw MoGe-2 camera-z depth
(prepared 536 x 400), the newest validated frontend commit available before inference completed (its 67 x 50 BA
depth sidecar, ``depth_valid``, 1/8 intrinsics), the forwarding time of the newest forwarded commit and relative poses
from the odometry chain. No GT.

- s3 (primary, ``s3_ba_reprojection_v1``): the commit's BA depth (``depth_valid``, 0.3-5 m) is reprojected with the
  chain's relative pose into frame f at 536 x 400 with a z-buffer over independent 8 x 8 cells; occlusion rejection
  drops cells where ``MoGe * s_ref < 0.8 z_BA`` (a mover now covers the point); Huber IRLS on
  ``log z_BA - log z_MoGe`` from the median gives the scale; ``sigma_stat = 1.4826 MAD / sqrt(n_cells)``.
- Guards: n_cells >= 30, inlier share >= 0.5, sigma_stat <= 0.02.
- Between BA anchors, one of two chain steps (option ``chain_method``):
  - ``relative_chain_v1`` (first pass): ``s_f = s_prev c`` with c the MoGe-to-MoGe relative scale on co-visible
    pixels of the previous frame reprojected with the chain pose; sigma_s grows by sigma_c per step.
  - ``sim3_chain_v1`` (rerun 1): a one-degree robust scale of frame f against the last <= 3 scaled frames through
    the chain's relative poses: their metric MoGe depth (one sample per 8 x 8 cell) is reprojected into f, the log
    depth ratios give one vote per 8 x 8 cell of f, then the median and 3 Huber reweightings (no RANSAC, no
    nearest-neighbour search). Guards n_cells >= 30, inlier share >= 0.5, |log c| <= 0.3 and sigma_s <= 0.05; a
    failed step does not update the scale state (the frame is not a reference) and sigma grows.
- Break (``break_method``): ``occupancy_only`` (first pass) keeps the last metric value with its sigma (clamped at
  1); ``unscaled`` (rerun 1, review L2) publishes depth = raw MoGe x 0.85 (raw MoGe sits near; declared): value 1
  (unaligned), lower = the declared factor, sigma terms diagnostics only. Both are OCC only, never FREE. A frame
  breaks when the chain step fails, sigma_s > 0.05, or no commit for more than 2 s.
- Lower bound ``s_lo = s exp(-2 sigma_s)`` (k = 2, the declared confidence multiplier; k = 0 is the "no s_lo"
  ablation) and the per-frame shape margin ``e = 1.4826 MAD(log ratio)`` on the frame's s3 inliers.
- Near-range shape margin (rerun 1, the one predeclared MoGe-side mitigation; option ``near_margin``):
  ``e_near = 1.4826 MAD`` of the s3 log residuals over the used cells with z_BA < 1.5 m (fallback e when fewer than
  30 such cells); the total margin of pixels nearer than 1.5 m is ``1 + max(e, e_near)`` for OCC and FREE. The
  layer's FREE test already applies the frame margin ``1 + e`` (z (1 + e) + R < D), so the publisher divides those
  pixels only by the remainder ``(1 + max(e, e_near)) / (1 + e)`` (``near_divisor``, ``apply_near_margin``; the
  rerun-1 first implementation divided by the full ``1 + max(e, e_near)`` and so applied e twice near the body).
- Pre-metric frames (rerun 1, option ``pre_metric``): before the first commit the tracker returns
  ``raw_conservative_v1`` (depth = raw MoGe x 0.85, value 1, lower 0.85), for the takeoff overhead query only.
- Grid convention (settled in G1 by the lowest pooled log-ratio MAD): the BA pixel u of the 1/8 grid is the prepared
  ray 8u (``stride8_offset0_v1``, the 1/8 intrinsics = prepared / 8), 8u + 3 (``stride8_offset3_v1``, the
  disparity seeding grid depth_video.py:510) or the 8 x 8 block centre 8u + 3.5 compared with the MoGe block median
  (``block8_median_v1``). ``select_grid_convention`` makes the choice and reports the scale differences.

Recipes (``recipe``): ``first_pass_v0`` (the default; the S1 first pass with its bug fixes) and ``rerun1_v1`` (the
rerun-1 set: sim3_chain_v1, unscaled, the latest-forwarded commit age, e_near, raw_conservative_v1).
Explicit keyword options override a recipe's values (ablations).

Declared interpretations (reported, not hidden):
- One vote per 8 x 8 cell of frame f (s3: the nearest reprojected BA point of the cell): n_cells counts these
  independent cells, the IRLS runs over them.
- Inlier: |r - mu| <= max(3 * 1.4826 MAD, 0.05). Inlier share = inlier cells / all reprojected cells in view,
  occlusion-rejected cells included (a mover filling 60 % of the view then fails the majority guard).
- Occlusion reference (bug fix L1, the scale lock-out; option ``occlusion_reference``): the previous frame's value
  only when that frame was FREE-capable (s3 or a chain step within its guards: a validated, current scale); after a
  break, without a previous frame and after a pre-metric frame, the median BA / MoGe ratio of frame f itself
  (the design's no-previous-scale rule). The drifted value of a broken frame is never the reference, so s3
  recovers once the commit's BA depth is in view again. ``previous_v0`` reproduces the first-pass lock-out
  (historical only). With a frame-median reference the s3 fit must also leave at most 10 % of the in-view cells
  behind their BA surface (scaled MoGe > z_BA / 0.8, the mirror of the occlusion test; guard ``see_through``,
  option ``frame_median_guard``): a mover covering the majority of the view with a uniform depth ratio would
  otherwise become the scale and then the validated reference (synthetic flat wall at 3 m, mover at 1 m over 60 %
  of the view: value 3.0 without the guard). Declared limit of the single-frame majority assumption, unchanged from
  the first pass: a mover covering more than half of the view within 25 % of the background depth is not detected.
- block8_median_v1 compares with the median MoGe of the 8 x 8 window centred on the landing pixel; an empty
  projection gives an empty fit (bug fix L3).
- relative_chain_v1 reprojects the previous frame at stride 4 (134 x 100 rays) with its metric depth (s_prev
  applied), one vote per 8 x 8 cell of frame f, inlier band as above.
- sim3_chain_v1:
  - references are the last <= 3 scaled frames (s3 or sim3 within guards) measured no more than 2 s before f (the
    commit-age horizon); a reference's sample is the raw MoGe at pixel (8 u + 4, 8 v + 4) of each cell, scaled by
    its value, kept in 0.3-5 m (the BA range);
  - every reprojected sample lands on its nearest pixel of f (no search); the vote of a cell of f is the mean log
    ratio of the samples landing in it (from all references);
  - log c = log s_f - log s_ref of the newest reference; sigma_s = the largest reference sigma_s + the accumulated
    growth of failed steps + sigma_c (= 1.4826 MAD / sqrt(n_cells));
  - a failed step adds its sigma_c (or, when it had no computable sigma, the last successful sigma_c) to the growth
    carried into the next step; an s3 frame resets it;
  - the shape margin of a sim3 frame is the larger of the newest reference's margin and the step's 1.4826 MAD; its
    near margin is the newest reference's.
- Commit age (declared reading L7; option ``commit_age_reading``): ``keyframe_source_v0`` (first pass) measures
  ``t_f - source_time_s`` of the anchor's keyframe; ``latest_forwarded_v1`` (rerun 1) measures
  ``epoch + t_f - host_forwarded_monotonic_s`` of the newest commit forwarded before inference completed, also when
  it repeats the same keyframe (in a hover the keyframe's BA depth stays the newest metric evidence).
- e_near is the 1.4826 MAD about the near cells' own median (the e definition restricted to z_BA < 1.5 m, over the
  used cells, inliers and outliers); the near cells' median offset from the fitted scale is reported
  (``near_offset``), not used.
- An occupancy_only frame keeps the last usable value (the chain value when the step was computable) and its sigma_s,
  so its depth stays metric for OCC; it never certifies FREE. An unscaled frame records that value and sigma as
  ``tracked_value`` / ``tracked_sigma_s`` (receipt); its published value is 1 and lower the factor.
- The scale provenance fields (commit revision, source id, forwarding time) name the newest commit used by this
  frame's estimate (for chain, unscaled and occupancy_only frames: the commit that anchored the last s3, else the
  commit given). A raw_conservative_v1 frame names none (None).
- ``repose`` replaces the stored pose of a reference (and of the previous frame) by a newer pose revision of the
  same packet, so a chain step uses one pose revision for both frames.
"""
from __future__ import annotations

import collections
import dataclasses
import math
import numbers
import time
import warnings

import numpy as np

from raum.reactive import contract as C

S3 = 's3_ba_reprojection_v1'
CHAIN = 'relative_chain_v1'
SIM3 = 'sim3_chain_v1'
OCCUPANCY_ONLY = 'occupancy_only'
UNSCALED = 'unscaled'
RAW_CONSERVATIVE = 'raw_conservative_v1'
FREE_CAPABLE_METHODS = frozenset((S3, CHAIN, SIM3))
NON_FREE_METHODS = frozenset((OCCUPANCY_ONLY, UNSCALED, RAW_CONSERVATIVE))
DECLARED_FACTOR_METHODS = frozenset((UNSCALED, RAW_CONSERVATIVE))   # depth = raw MoGe x factor
CHAIN_METHODS = (CHAIN, SIM3)
BREAK_METHODS = (OCCUPANCY_ONLY, UNSCALED)
COMMIT_AGE_READINGS = ('keyframe_source_v0', 'latest_forwarded_v1')
OCCLUSION_REFERENCES = ('validated_previous_v1', 'previous_v0')
PRE_METRIC_POLICIES = (None, RAW_CONSERVATIVE)
GRID_OFFSETS = {'stride8_offset0_v1': 0., 'stride8_offset3_v1': 3., 'block8_median_v1': 3.5}
CELL = 8
BA_RANGE_M = (.3, 5.)
OCCLUSION_RATIO = .8
MIN_CELLS = 30
MIN_INLIER_SHARE = .5
MAX_SIGMA_STAT = .02
MAX_LOG_C = .3
MAX_SIGMA_S = .05
MAX_COMMIT_AGE_S = 2.
LOWER_BOUND_SIGMAS = 2.
INLIER_SIGMAS, INLIER_FLOOR = 3., .05
HUBER_K = 1.345
CHAIN_STRIDE = 4
MAD_TO_SIGMA = 1.4826
RAW_FACTOR = float(getattr(C, 'RAW_CONSERVATIVE_FACTOR', .85))   # declared: raw MoGe sits near
NEAR_RANGE_M = 1.5
MIN_NEAR_CELLS = MIN_CELLS
MAX_SEE_THROUGH_SHARE = .1      # frame-median reference only: cells whose scaled MoGe lies > 1 / 0.8 beyond BA
SIM3_REFERENCES = 3
SIM3_REWEIGHTINGS = 3
SIM3_REFERENCE_MAX_AGE_S = MAX_COMMIT_AGE_S
SIM3_SAMPLE_OFFSET = 4
SIM3_DEPTH_RANGE_M = BA_RANGE_M
ANCHOR_COVISIBLE_DEG = 30.          # rerun1b_v1: keyframes with optical axes within 30 deg share the view
SIM3_LOG_REJECT = -math.log(OCCLUSION_RATIO)    # rerun 1b: |log z / (m s_prev)| > 0.223 rejected (both sides)
# rerun1c_v1: the declared plausibility band of the scale of MoGe-2's own metric depth. Measured
# (GT, diagnosis): s_gt = GT / MoGe p1-p99 0.75-2.07 over cached mp3d, apartment_1 and D3
# interior_0044 flights (1-4 % of frames outside), p10-p90 1.0-1.4 in two further flights. Outside it the value is a
# collapsed (or exploded) BA depth, not a MoGe error: one flight adopted s3 0.53 from a keyframe with a real 16 cm
# baseline whose BA depth was 0.53 x (110 s) and slid to 0.59 on a stale anchor (238 s); the sim3 chain kept both.
SCALE_BAND = (.8, 1.8)

RECIPES = {
    'first_pass_v0': dict(chain_method=CHAIN, break_method=OCCUPANCY_ONLY, commit_age_reading='keyframe_source_v0',
                          near_margin=False, pre_metric=None, occlusion_reference='validated_previous_v1',
                          frame_median_guard=True),
    'rerun1_v1': dict(chain_method=SIM3, break_method=UNSCALED, commit_age_reading='latest_forwarded_v1',
                      near_margin=True, pre_metric=RAW_CONSERVATIVE, occlusion_reference='validated_previous_v1',
                      frame_median_guard=True),
    # An s3 anchor must be a commit whose keyframe has a translation baseline to the recent
    # keyframes (BA depth of rotation-only keyframes is unconstrained: hover + idle turns kept baselines at 1-7 mm
    # and drove s3 from 1.0 to 0.13-0.2 while the BA trajectory moved < 1 cm; a moving flight: 0.2-2.2 m, s3 ~1.0);
    # without one the last baseline commit stays the anchor (its world depth is still valid).
    'rerun1b_v1': dict(chain_method=SIM3, break_method=UNSCALED, commit_age_reading='latest_forwarded_v1',
                       near_margin=True, pre_metric=RAW_CONSERVATIVE, occlusion_reference='validated_previous_v1',
                       frame_median_guard=True, anchor_baseline_m=.05),
    # An s3 or sim3 value outside SCALE_BAND is rejected; a newly promoted anchor whose s3 fails it does
    # not replace the last accepted anchor (the baseline anchor reverts to it, and its own s3 is tried)
    'rerun1c_v1': dict(chain_method=SIM3, break_method=UNSCALED, commit_age_reading='latest_forwarded_v1',
                       near_margin=True, pre_metric=RAW_CONSERVATIVE, occlusion_reference='validated_previous_v1',
                       frame_median_guard=True, anchor_baseline_m=.05, scale_band=SCALE_BAND),
}
DEFAULT_RECIPE = 'first_pass_v0'


@dataclasses.dataclass(frozen=True)
class Fit:
    """One robust log-ratio fit over cells."""
    log_scale: float
    mad: float
    n_cells_in_view: int
    n_cells: int
    n_points: int
    n_occluded_rejected: int
    n_inliers: int
    inlier_share: float
    sigma_stat: float
    shape_margin: float
    residuals: np.ndarray           # log z_ref - log z_moge per used cell (mean not removed)
    near_margin: object = None      # s3: 1.4826 MAD over used cells with z_BA < 1.5 m (None: < 30 such cells)
    n_near: int = 0
    near_offset: object = None      # median near residual - log_scale (reported only)
    reference: object = None        # s3 occlusion reference: 'previous' / 'frame_median'
    reference_value: object = None
    see_through_share: object = None    # s3: in-view cells with MoGe * s_fit > z_BA / 0.8 (behind the BA surface)

    @property
    def value(self):
        return math.exp(self.log_scale)


@dataclasses.dataclass(frozen=True)
class ScaleEstimate:
    value: float
    sigma_stat: float
    sigma_s: float
    lower_bound_sigmas: float
    shape_margin: float
    method: str
    commit_revision: object         # int; None for raw_conservative_v1
    commit_source_id: object
    commit_host_forwarded_monotonic_s: object
    n_points: int
    n_cells: int
    n_occluded_rejected: int
    grid_convention: str
    guard_status: str
    inlier_share: float = None
    log_c: float = None
    s3_fit: object = None
    chain_fit: object = None        # the chain step's fit (relative_chain_v1 or sim3_chain_v1)
    wall_s: float = 0.
    near_shape_margin: object = None    # e_near (fallback e) when the near margin is on, else None
    factor: object = None               # declared-factor methods: lower = factor (raw MoGe x factor)
    tracked_value: object = None        # the metric scale state behind this frame (None before any metric value)
    tracked_sigma_s: object = None
    commit_age_s: object = None
    references: tuple = ()              # sim3: sequences (or times) of the reference frames used
    s3_wall_s: object = None
    chain_wall_s: object = None

    @property
    def lower(self):
        if self.method in DECLARED_FACTOR_METHODS:
            return float(self.factor)
        return self.value * math.exp(-self.lower_bound_sigmas * self.sigma_s)

    @property
    def occupancy_only(self):
        """Never FREE: occupancy_only, unscaled and raw_conservative_v1 frames report OCC only."""
        return self.method in NON_FREE_METHODS

    @property
    def free_capable(self):
        return self.method in FREE_CAPABLE_METHODS

    @property
    def near_divisor(self):
        """Pixels nearer than 1.5 m are published as depth / near_divisor, the part of 1 + max(e, e_near) that the
        layer's own (1 + e) does not apply: (1 + max(e, e_near)) / (1 + e); 1 when off."""
        if self.near_shape_margin is None:
            return 1.
        e = float(self.shape_margin)
        return (1. + max(e, float(self.near_shape_margin))) / (1. + e)

    def _contract_values(self):
        none_or = lambda v, f: None if v is None else f(v)  # noqa: E731
        return dict(value=float(self.value), lower=float(self.lower), sigma_stat=float(self.sigma_stat),
                    sigma_s=float(self.sigma_s), lower_bound_sigmas=float(self.lower_bound_sigmas),
                    shape_margin=float(self.shape_margin), method=self.method,
                    commit_revision=none_or(self.commit_revision, int), commit_source_id=self.commit_source_id,
                    commit_host_forwarded_monotonic_s=none_or(self.commit_host_forwarded_monotonic_s, float),
                    n_points=int(self.n_points), n_cells=int(self.n_cells),
                    n_occluded_rejected=int(self.n_occluded_rejected), grid_convention=self.grid_convention,
                    guard_status=self.guard_status, near_shape_margin=none_or(self.near_shape_margin, float))

    def contract_scale(self):
        """The section 3.4 scale group: exactly the contract's SCALE_FIELDS (a field the contract declares and this
        module cannot fill raises)."""
        values = self._contract_values()
        missing = set(C.SCALE_FIELDS) - set(values)
        if missing:
            raise C.ReactiveContractError('scale', 'contract scale fields unknown to scale.py: %s' % sorted(missing))
        return {k: v for k, v in values.items() if k in C.SCALE_FIELDS}

    def receipt(self):
        """scale.jsonl material."""
        out = self._contract_values()
        s3 = self.s3_fit
        out.update(lower=float(self.lower), inlier_share=self.inlier_share, log_c=self.log_c, wall_s=self.wall_s,
                   s3_wall_s=self.s3_wall_s, chain_wall_s=self.chain_wall_s, factor=self.factor,
                   tracked_value=self.tracked_value, tracked_sigma_s=self.tracked_sigma_s,
                   commit_age_s=self.commit_age_s, references=list(self.references),
                   near_divisor=self.near_divisor,
                   s3_reference=None if s3 is None else s3.reference,
                   s3_n_near=None if s3 is None else s3.n_near,
                   s3_near_margin=None if s3 is None else s3.near_margin,
                   s3_near_offset=None if s3 is None else s3.near_offset)
        return out


# ---------------------------------------------------------------------------------------------
# Robust estimation
# ---------------------------------------------------------------------------------------------

def _median(a):
    """np.median of a non-empty 1-D float array (same partition and mean, without the generic-reduction overhead)."""
    n = a.size
    k = n // 2
    if n % 2:
        return float(np.partition(a, k)[k])
    part = np.partition(a, (k - 1, k))
    return (float(part[k - 1]) + float(part[k])) / 2.


def huber_location(r, *, k=HUBER_K, iterations=20):
    """Huber IRLS location of r starting from the median; returns (mu, mad about mu)."""
    r = np.asarray(r, dtype=np.float64)
    mu = _median(r)
    mad = _median(np.abs(r - mu))
    sigma = MAD_TO_SIGMA * mad
    if sigma <= 0:
        return mu, 0.
    delta = k * sigma
    w, wr = np.empty_like(r), np.empty_like(r)
    for _ in range(iterations):
        new = _huber_step(r, mu, delta, w, wr)
        if abs(new - mu) <= 1e-12:
            mu = new
            break
        mu = new
    return mu, _median(np.abs(r - mu))


def _huber_step(r, mu, delta, w, wr):
    """One Huber reweighting: w = delta / max(|r - mu|, delta) (1 inside the band), returns sum(w r) / sum(w)."""
    np.subtract(r, mu, out=w)
    np.abs(w, out=w)
    np.maximum(w, delta, out=w)
    np.divide(delta, w, out=w)
    np.multiply(w, r, out=wr)
    return float(np.sum(wr) / np.sum(w))


def huber_reweighted(r, *, k=HUBER_K, reweightings=SIM3_REWEIGHTINGS):
    """sim3_chain_v1: the median, then exactly ``reweightings`` Huber reweightings (delta from the median's MAD);
    returns (mu, mad about mu)."""
    r = np.asarray(r, dtype=np.float64)
    mu = _median(r)
    mad = _median(np.abs(r - mu))
    sigma = MAD_TO_SIGMA * mad
    if sigma <= 0:
        return mu, 0.
    delta = k * sigma
    w, wr = np.empty_like(r), np.empty_like(r)
    for _ in range(int(reweightings)):
        mu = _huber_step(r, mu, delta, w, wr)
    return mu, _median(np.abs(r - mu))


def _empty_fit(n_in_view, n_points, n_occluded, **extra):
    return Fit(log_scale=0., mad=math.inf, n_cells_in_view=n_in_view, n_cells=0, n_points=n_points,
               n_occluded_rejected=n_occluded, n_inliers=0, inlier_share=0., sigma_stat=math.inf,
               shape_margin=math.inf, residuals=np.zeros(0), **extra)


def _fit_residuals(r, *, n_in_view, n_points, n_occluded, location=huber_location, near=None, **extra):
    """Fit over per-cell residuals r = log z_ref - log z_moge. ``near``: bool mask of cells with z_ref < 1.5 m."""
    if len(r) == 0:
        return _empty_fit(n_in_view, n_points, n_occluded, **extra)
    mu, mad = location(r)
    sigma = MAD_TO_SIGMA * mad
    dev = np.abs(r - mu)
    inliers = dev <= max(INLIER_SIGMAS * sigma, INLIER_FLOOR)
    n_inliers = int(np.count_nonzero(inliers))
    ri = r[inliers]
    margin = MAD_TO_SIGMA * _median(np.abs(ri - _median(ri))) if n_inliers else math.inf
    near_margin = near_offset = None
    n_near = 0
    if near is not None:
        n_near = int(np.count_nonzero(near))
        if n_near >= MIN_NEAR_CELLS:
            rn = r[near]
            median = _median(rn)
            near_margin = MAD_TO_SIGMA * _median(np.abs(rn - median))
            near_offset = median - mu
    return Fit(log_scale=mu, mad=mad, n_cells_in_view=n_in_view, n_cells=len(r), n_points=n_points,
               n_occluded_rejected=n_occluded, n_inliers=n_inliers, inlier_share=n_inliers / max(1, n_in_view),
               sigma_stat=sigma / math.sqrt(len(r)), shape_margin=margin, residuals=r, near_margin=near_margin,
               n_near=n_near, near_offset=near_offset, **extra)


def _fit(log_ref, log_moge, *, n_in_view, n_points, n_occluded):
    """First-pass helper (kept): fit of log z_ref - log z_moge with the Huber IRLS."""
    return _fit_residuals(np.asarray(log_ref, np.float64) - np.asarray(log_moge, np.float64), n_in_view=n_in_view,
                          n_points=n_points, n_occluded=n_occluded)


# ---------------------------------------------------------------------------------------------
# Reprojection with a cell z-buffer
# ---------------------------------------------------------------------------------------------

def se3_inverse(T):
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    R = T[:3, :3]
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def _project(points_f, K, size):
    fx, fy, cx, cy = (float(v) for v in K)
    w, h = size
    z = points_f[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1. / z
        x = fx * points_f[:, 0] * inv + cx
        y = fy * points_f[:, 1] * inv + cy
    ok = (z > .05) & (x >= -.5) & (x < w - .5) & (y >= -.5) & (y < h - .5)
    return ok, x, y, z


def _cell_zbuffer(x, y, z, size, cell=CELL):
    """Nearest point per cell of ``cell x cell`` prepared pixels: (index of the kept points in cell order, pixel col,
    row). Ties keep the lowest index (the stable lexsort order); one scatter-min, no sort."""
    w, h = size
    col = np.clip(np.floor(x + .5).astype(np.int64), 0, w - 1)
    row = np.clip(np.floor(y + .5).astype(np.int64), 0, h - 1)
    n_cols = (w + cell - 1) // cell
    n_cells = ((h + cell - 1) // cell) * n_cols
    cells = (row // cell) * n_cols + col // cell
    zbuf = np.full(n_cells, np.inf)
    np.minimum.at(zbuf, cells, z)
    candidate = np.flatnonzero(z == zbuf[cells])
    first = np.full(n_cells, len(z), dtype=np.int64)
    np.minimum.at(first, cells[candidate], candidate)
    keep = first[first < len(z)]
    return keep, col[keep], row[keep]


def _moge_at(moge, col, row, convention):
    if convention != 'block8_median_v1':
        return moge[row, col].astype(np.float64)
    if len(row) == 0:
        return np.zeros(0)
    h, w = moge.shape
    offsets = np.arange(-4, 4)
    rr = np.clip(row[:, None, None] + offsets[None, :, None], 0, h - 1)
    cc = np.clip(col[:, None, None] + offsets[None, None, :], 0, w - 1)
    block = moge[rr, cc].astype(np.float64).reshape(len(row), len(offsets) ** 2)
    block = np.where(block > 0, block, np.nan)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)          # all-NaN windows give 0 (unknown) below
        out = np.nanmedian(block, axis=1)
    return np.where(np.isfinite(out), out, 0.)


def ba_points_camera(ba_depth, ba_valid, K8, *, grid_convention, depth_range=BA_RANGE_M):
    """Commit-camera points of the valid in-range 1/8 BA depth on the chosen grid convention (prepared rays
    ``8 u + offset``; the 1/8 intrinsics are prepared / 8)."""
    if grid_convention not in GRID_OFFSETS:
        raise C.ReactiveContractError('scale', 'unknown grid convention %r' % (grid_convention,))
    z = np.asarray(ba_depth, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        valid = np.asarray(ba_valid, dtype=bool) & np.isfinite(z) & (z >= depth_range[0]) & (z <= depth_range[1])
    v, u = np.nonzero(valid)
    fx, fy, cx, cy = (8. * float(k) for k in K8)
    off = GRID_OFFSETS[grid_convention]
    zz = z[v, u]
    return np.column_stack((((8. * u + off) - cx) / fx * zz, ((8. * v + off) - cy) / fy * zz, zz))


def s3_fit(moge_f, ba_depth, ba_valid, K8, T_f_c, K_prepared, *, s_prev=None, grid_convention='stride8_offset0_v1',
           size=C.PREPARED_SIZE, points=None, near_range_m=NEAR_RANGE_M):
    """s3 fit of frame f: BA points of the commit camera c reprojected with ``T_f_c`` (frame-f camera <- commit
    camera), one vote per 8 x 8 cell, occlusion rejection against ``s_prev`` (None: the frame's own median BA / MoGe
    ratio). ``points``: the commit-camera points precomputed by ``ba_points_camera`` (same commit and convention)."""
    moge_f = np.asarray(moge_f)
    P = ba_points_camera(ba_depth, ba_valid, K8, grid_convention=grid_convention) if points is None else points
    reference_kind = 'previous' if s_prev is not None else 'frame_median'
    if len(P) == 0:
        return _empty_fit(0, 0, 0, reference=reference_kind)
    T = np.asarray(T_f_c, dtype=np.float64)
    Pf = P @ T[:3, :3].T + T[:3, 3]
    ok, x, y, z = _project(Pf, K_prepared, size)
    n_points = int(np.count_nonzero(ok))
    if n_points == 0:
        return _empty_fit(0, 0, 0, reference=reference_kind)
    x, y, z = x[ok], y[ok], z[ok]
    keep, col, row = _cell_zbuffer(x, y, z, size)
    z_ba = z[keep]
    m = _moge_at(moge_f, col, row, grid_convention)
    good = (m > 0) & np.isfinite(m)
    z_ba, m = z_ba[good], m[good]
    n_in_view = len(z_ba)
    if n_in_view == 0:
        return _empty_fit(0, n_points, 0, reference=reference_kind)
    reference = float(s_prev) if s_prev is not None else _median(z_ba / m)
    covered = m * reference < OCCLUSION_RATIO * z_ba
    used = ~covered
    z_used = z_ba[used]
    fit = _fit_residuals(np.log(z_used) - np.log(m[used]), n_in_view=n_in_view, n_points=n_points,
                         n_occluded=int(np.count_nonzero(covered)), near=z_used < near_range_m,
                         reference=reference_kind, reference_value=reference)
    if fit.n_cells:
        behind = np.count_nonzero(m * (fit.value * OCCLUSION_RATIO) > z_ba)
        fit = dataclasses.replace(fit, see_through_share=behind / n_in_view)
    return fit


def chain_fit(prev_moge, s_prev, moge_f, T_f_prev, K_prepared, *, size=C.PREPARED_SIZE, stride=CHAIN_STRIDE):
    """relative_chain_v1: relative fit of frame f against the previous frame's metric MoGe depth (s_prev applied),
    reprojected with the chain pose ``T_f_prev``. Its log_scale is log s_f; log c = log s_f - log s_prev."""
    prev = np.asarray(prev_moge, dtype=np.float64)[::stride, ::stride] * float(s_prev)
    h, w = prev.shape
    fx, fy, cx, cy = (float(k) for k in K_prepared)
    vv, uu = np.mgrid[0:h, 0:w]
    xs, ys = uu * stride, vv * stride
    ok = np.isfinite(prev) & (prev > 0)
    z = prev[ok]
    P = np.column_stack(((xs[ok] - cx) / fx * z, (ys[ok] - cy) / fy * z, z))
    T = np.asarray(T_f_prev, dtype=np.float64)
    Pf = P @ T[:3, :3].T + T[:3, 3]
    inside, x, y, zf = _project(Pf, K_prepared, size)
    n_points = int(inside.sum())
    keep, col, row = _cell_zbuffer(x[inside], y[inside], zf[inside], size)
    z_prev = zf[inside][keep]
    m = np.asarray(moge_f, dtype=np.float64)[row, col]
    good = (m > 0) & np.isfinite(m)
    return _fit(np.log(z_prev[good]), np.log(m[good]), n_in_view=int(good.sum()), n_points=n_points, n_occluded=0)


def cell_sample_rays(K_prepared, size=C.PREPARED_SIZE, cell=CELL, offset=SIM3_SAMPLE_OFFSET):
    """Camera rays (z = 1) of the sim3 reference samples: pixel (cell u + offset, cell v + offset) of every cell,
    flattened row-major like ``moge[offset::cell, offset::cell]``."""
    fx, fy, cx, cy = (float(k) for k in K_prepared)
    w, h = size
    xs = np.arange(offset, w, cell, dtype=np.float64)
    ys = np.arange(offset, h, cell, dtype=np.float64)
    X, Y = np.meshgrid((xs - cx) / fx, (ys - cy) / fy)
    return np.column_stack((X.ravel(), Y.ravel(), np.ones(X.size)))


def reference_points(moge, value, rays, *, cell=CELL, offset=SIM3_SAMPLE_OFFSET, depth_range=SIM3_DEPTH_RANGE_M):
    """Metric camera points of one sim3 reference frame: raw MoGe at the cell samples x value, kept in 0.3-5 m."""
    z = np.asarray(moge)[offset::cell, offset::cell].astype(np.float64).ravel()
    z *= float(value)
    with np.errstate(invalid='ignore'):
        ok = (z >= depth_range[0]) & (z <= depth_range[1])          # NaN compares False
    if ok.all():
        return rays * z[:, None]
    return rays[ok] * z[ok, None]


def odo_points(points_camera, T_odo_camera):
    """Reference points moved into odo once (a sim3 step then needs one transform per frame)."""
    T = np.asarray(T_odo_camera, dtype=np.float64)
    return points_camera @ T[:3, :3].T + T[:3, 3]


def sim3_fit(references, moge_f, T_f_inv, K_prepared, *, size=C.PREPARED_SIZE, cell=CELL,
             reweightings=SIM3_REWEIGHTINGS, points_odo=None, s_prev=None):
    """sim3_chain_v1 step of frame f: ``references`` is a sequence of (metric points in the reference camera,
    T_odo_camera of the reference); ``T_f_inv`` = inv(T_odo_camera of f). Every point is moved into f and lands on
    its nearest pixel; a point whose MoGe surface lies in front of it (m s_prev < 0.8 z: occluded in f, the s3 rule)
    or behind it (m s_prev > z / 0.8: disoccluded or see-through) is rejected; the others give log z_ref->f - log MoGe_f, one vote per 8 x 8 cell of f (the mean over its
    samples); median then ``reweightings`` Huber reweightings. log_scale is log s_f. ``points_odo``: the references'
    points already in odo (``odo_points``, stacked), in place of ``references``. ``s_prev``: the newest reference's
    scale (None: the frame's own median ratio).

    Rerun 1b bug fix: the first implementation had no occlusion rejection, so reference points hidden behind a
    nearer surface in f voted log(z / m) > 0 and biased the scale upward (M10b: median s_lo / s_GT 1.085, 42 % of
    sim3 frames above 1.1). Per-point rejection keeps the cell mean (a nearest-point z-buffer would pick the minimum
    of noisy samples and bias the scale down)."""
    Ti = np.asarray(T_f_inv, dtype=np.float64)
    if points_odo is None:
        chunks = [odo_points(pts, T_ref) for pts, T_ref in references if len(pts)]
        if not chunks:
            return _empty_fit(0, 0, 0)
        points_odo = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    if len(points_odo) == 0:
        return _empty_fit(0, 0, 0)
    Q = points_odo @ Ti[:3, :3].T + Ti[:3, 3]
    ok, x, y, z = _project(Q, K_prepared, size)
    n_points = int(np.count_nonzero(ok))
    if n_points == 0:
        return _empty_fit(0, 0, 0)
    col = (x[ok] + .5).astype(np.intp)       # x >= -0.5: truncation is the floor; x < w - 0.5: col <= w - 1
    row = (y[ok] + .5).astype(np.intp)
    z = z[ok]
    m = np.asarray(moge_f)[row, col].astype(np.float64)
    good = (m > 0) & np.isfinite(m)
    if not good.all():
        col, row, m, z = col[good], row[good], m[good], z[good]
    if len(m) == 0:
        return _empty_fit(0, n_points, 0)
    reference = float(s_prev) if s_prev is not None else _median(z / m)
    # symmetric about the reference: occluded (m s < 0.8 z) and disoccluded / see-through (m s > z / 0.8) points
    # are both rejected. A one-sided cut (the s3 rule) truncates pixel noise and drifts the chained scale down
    # (25 % pixel noise: 1.0 -> 0.35); on M10b both give the same frames (with the rejected-share guard of
    # sim3_break: sim3 median s_lo / s_GT 1.079, 9.5 % above 1.1)
    covered = np.abs(np.log(z / (m * reference))) > SIM3_LOG_REJECT
    n_occluded = int(np.count_nonzero(covered))
    if n_occluded:
        used = ~covered
        col, row, m, z = col[used], row[used], m[used], z[used]
    if len(m) == 0:
        return _empty_fit(0, n_points, n_occluded)
    w, h = size
    n_cols = (w + cell - 1) // cell
    n_cells = ((h + cell - 1) // cell) * n_cols
    cells = (row // cell) * n_cols + col // cell
    r = np.log(z / m)
    counts = np.bincount(cells, minlength=n_cells)
    sums = np.bincount(cells, weights=r, minlength=n_cells)
    used = counts > 0
    votes = sums[used] / counts[used]
    location = lambda v: huber_reweighted(v, reweightings=reweightings)  # noqa: E731
    return _fit_residuals(votes, n_in_view=len(votes), n_points=n_points, n_occluded=n_occluded, location=location)


def s3_guard(fit, *, max_see_through=None):
    """'ok' or the first failing guard (n_cells >= 30, inlier share >= 0.5, sigma_stat <= 0.02; with
    ``max_see_through`` and a frame-median occlusion reference also see-through share <= max_see_through)."""
    if fit.n_cells < MIN_CELLS:
        return 'n_cells'
    if fit.inlier_share < MIN_INLIER_SHARE:
        return 'inlier_share'
    if not fit.sigma_stat <= MAX_SIGMA_STAT:
        return 'sigma_stat'
    if (max_see_through is not None and fit.reference == 'frame_median'
            and not (fit.see_through_share or 0.) <= max_see_through):
        return 'see_through'
    return 'ok'


def chain_break(fit, log_c, sigma_s):
    """relative_chain_v1: None or the break reason (|log c| > 0.3, inlier share < 0.5, sigma_s > 0.05)."""
    if fit.n_cells == 0:
        return 'chain_no_overlap'
    if abs(log_c) > MAX_LOG_C:
        return 'chain_log_c'
    if fit.inlier_share < MIN_INLIER_SHARE:
        return 'chain_inlier_share'
    if not sigma_s <= MAX_SIGMA_S:
        return 'chain_sigma_s'
    return None


def sim3_break(fit, log_c, sigma_s):
    """sim3_chain_v1: None or the failed guard (n_cells >= 30, rejected (occluded / see-through) share of the
    projected reference points <= 0.5, inlier share >= 0.5, |log c| <= 0.3, sigma_s <= 0.05)."""
    if fit.n_cells == 0:
        return 'sim3_no_overlap'
    if fit.n_cells < MIN_CELLS:
        return 'sim3_n_cells'
    if fit.n_points and fit.n_occluded_rejected > (1. - MIN_INLIER_SHARE) * fit.n_points:
        # rerun 1b: most reference points rejected (a mover filling the view, a MoGe scale jump): no update
        return 'sim3_rejected_share'
    if fit.inlier_share < MIN_INLIER_SHARE:
        return 'sim3_inlier_share'
    if not abs(log_c) <= MAX_LOG_C:
        return 'sim3_log_c'
    if not sigma_s <= MAX_SIGMA_S:
        return 'sim3_sigma_s'
    return None


def apply_near_margin(depth_m, estimate_or_divisor, *, near_range_m=NEAR_RANGE_M, out=None):
    """The rerun-1 near-range shape margin for the publisher: metric depth with every pixel d < 1.5 m divided by
    1 + max(e, e_near) (multiplied by the float32 factor 1 - (1 - 1 / divisor), branch-free: measured 0.09 ms on
    536 x 400 and 0.02 ms on 268 x 200 whatever the content). Unknown (0) stays 0. Returns a new float32 array
    unless ``out``.

    The map is non-decreasing in d, so it commutes with the pyramid's min / second-smallest: applying it to every
    level of ``contract.depth_pyramid(depth, scale=s_lo)`` equals building the pyramid from the margined depth
    (about a third of the pixels)."""
    divisor = (float(estimate_or_divisor) if isinstance(estimate_or_divisor, numbers.Real)
               else float(estimate_or_divisor.near_divisor))
    if not (math.isfinite(divisor) and divisor >= 1.):
        raise C.ReactiveContractError('scale', 'near-margin divisor must be finite and >= 1')
    depth = np.asarray(depth_m, dtype=np.float32)
    if divisor == 1.:
        if out is None:
            return depth.copy()
        np.copyto(out, depth)
        return out
    factor = np.float32(1.) - np.float32(1. - 1. / divisor) * (depth < np.float32(near_range_m))
    if out is None:
        return depth * factor
    np.multiply(depth, factor, out=out)
    return out


# ---------------------------------------------------------------------------------------------
# Per-frame tracker
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class CommitDepth:
    """The newest validated commit available to the child before inference completed (4.4 anchor)."""
    commit_revision: int
    source_id: str
    source_time_s: float
    host_forwarded_monotonic_s: float
    ba_depth: np.ndarray        # 50 x 67 camera z (m)
    ba_valid: np.ndarray        # 50 x 67 bool
    K8: np.ndarray              # 1/8 intrinsics [fx, fy, cx, cy]
    T_odo_camera: np.ndarray    # the chain's pose of the commit keyframe camera

    @classmethod
    def from_commit_record(cls, record, T_odo_camera):
        """From a contract ``CommitRecord`` whose sidecar was validated by ``frontend_local_sidecar``."""
        if record.local is None:
            raise C.ReactiveContractError('commit_sidecar', 'commit carries no validated local sidecar')
        arrays = record.local['arrays']
        return cls(commit_revision=int(record.ref['commit_revision']), source_id=record.record['source_id'],
                   source_time_s=float(record.record['source_time_s']),
                   host_forwarded_monotonic_s=float(record.ref['host_forwarded_monotonic_s']),
                   ba_depth=np.asarray(arrays['depth']), ba_valid=np.asarray(arrays['depth_valid']),
                   K8=np.asarray(arrays['intrinsics_px'], np.float64), T_odo_camera=np.asarray(T_odo_camera, np.float64))


@dataclasses.dataclass
class _Reference:
    """One scaled frame usable by sim3_chain_v1 (its pose can be replaced by a newer revision)."""
    sequence: object
    time_s: float
    T_odo_camera: np.ndarray
    value: float
    sigma_s: float
    shape_margin: float
    near_shape_margin: object
    points: np.ndarray              # metric points in the reference camera
    points_odo: np.ndarray          # the same in odo (recomputed on repose)
    motion_time_s: object = None    # odometry motion time at the reference (reference_age_v2)


_UNSET = object()


class ScaleTracker:
    """Per-frame scale state of the stream child (4.4). ``update`` is called once per inferred frame in order."""

    def __init__(self, *, K_prepared, grid_convention='stride8_offset0_v1', lower_bound_sigmas=LOWER_BOUND_SIGMAS,
                 size=C.PREPARED_SIZE, max_commit_age_s=MAX_COMMIT_AGE_S, recipe=None, chain_method=_UNSET,
                 break_method=_UNSET, commit_age_reading=_UNSET, near_margin=_UNSET, pre_metric=_UNSET,
                 occlusion_reference=_UNSET, frame_median_guard=_UNSET, raw_factor=RAW_FACTOR, epoch_monotonic_s=None,
                 near_range_m=NEAR_RANGE_M, anchor_baseline_m=_UNSET, scale_band=_UNSET):
        if grid_convention not in GRID_OFFSETS:
            raise C.ReactiveContractError('scale', 'unknown grid convention %r' % (grid_convention,))
        name = DEFAULT_RECIPE if recipe is None else recipe
        if name not in RECIPES:
            raise C.ReactiveContractError('scale', 'unknown scale recipe %r' % (recipe,))
        settings = dict(RECIPES[name])
        settings.setdefault('anchor_baseline_m', None)
        settings.setdefault('scale_band', None)
        for key, value in (('chain_method', chain_method), ('break_method', break_method),
                           ('commit_age_reading', commit_age_reading), ('near_margin', near_margin),
                           ('pre_metric', pre_metric), ('occlusion_reference', occlusion_reference),
                           ('frame_median_guard', frame_median_guard), ('anchor_baseline_m', anchor_baseline_m),
                           ('scale_band', scale_band)):
            if value is not _UNSET:
                settings[key] = value
        base = settings['anchor_baseline_m']
        if base is not None and not (isinstance(base, (int, float)) and math.isfinite(base) and base > 0):
            raise C.ReactiveContractError('scale', 'anchor_baseline_m must be None or finite and > 0')
        band = settings['scale_band']
        if band is not None:
            try:
                lo, hi = (float(x) for x in band)
            except (TypeError, ValueError):
                raise C.ReactiveContractError('scale', 'scale_band must be None or (low, high)') from None
            if not (math.isfinite(lo) and math.isfinite(hi) and 0. < lo < 1. < hi):
                raise C.ReactiveContractError('scale', 'scale_band must satisfy 0 < low < 1 < high (finite)')
            settings['scale_band'] = (lo, hi)
        for key, allowed in (('chain_method', CHAIN_METHODS), ('break_method', BREAK_METHODS),
                             ('commit_age_reading', COMMIT_AGE_READINGS), ('pre_metric', PRE_METRIC_POLICIES),
                             ('occlusion_reference', OCCLUSION_REFERENCES), ('near_margin', (True, False)),
                             ('frame_median_guard', (True, False))):
            if settings[key] not in allowed:
                raise C.ReactiveContractError('scale', '%s must be one of %r, not %r' % (key, allowed, settings[key]))
        if settings['commit_age_reading'] == 'latest_forwarded_v1' and epoch_monotonic_s is None:
            raise C.ReactiveContractError('scale', 'latest_forwarded_v1 commit age needs epoch_monotonic_s')
        if not (math.isfinite(float(raw_factor)) and 0. < float(raw_factor) <= 1.):
            raise C.ReactiveContractError('scale', 'raw_factor must be in (0, 1]')
        self.K = np.asarray(K_prepared, np.float64)
        self.grid_convention, self.k = grid_convention, float(lower_bound_sigmas)
        self.size, self.max_commit_age_s = tuple(size), float(max_commit_age_s)
        self.recipe, self.settings = name, settings
        self.chain_method, self.break_method = settings['chain_method'], settings['break_method']
        self.commit_age_reading, self.near_margin = settings['commit_age_reading'], bool(settings['near_margin'])
        self.pre_metric, self.occlusion_reference = settings['pre_metric'], settings['occlusion_reference']
        self.max_see_through = MAX_SEE_THROUGH_SHARE if settings['frame_median_guard'] else None
        self.raw_factor = float(raw_factor)
        self.epoch = None if epoch_monotonic_s is None else float(epoch_monotonic_s)
        self.near_range_m = float(near_range_m)
        self._prev = None            # (moge raw, T_odo_camera, ScaleEstimate, sequence) of the previous frame
        self._anchor = None          # commit of the last s3
        self._broken = False
        self._commit_seen = False
        self._refs = collections.deque(maxlen=SIM3_REFERENCES)
        self._growth = 0.            # sim3: sigma growth of failed steps since the last successful step
        self._last_sigma_c = 0.
        self._rays = cell_sample_rays(self.K, self.size) if self.chain_method == SIM3 else None
        self._points_key = None
        self._points = None
        self.anchor_baseline_m = None if settings['anchor_baseline_m'] is None else float(settings['anchor_baseline_m'])
        self._keyframes = collections.deque(maxlen=16)   # (source_id, odo position, optical axis) of commit keyframes
        self._baseline_commit = None                    # the newest commit with a keyframe baseline >= the bound
        self._baselines = {}                            # commit revision -> its keyframe baseline (receipts)
        self.scale_band = settings['scale_band']
        self.band_rejections = collections.Counter()    # rerun1c_v1: s3 / sim3 values outside the band (receipts)

    def describe(self):
        """The declared tracker settings (setup receipt)."""
        return dict(recipe=self.recipe, grid_convention=self.grid_convention, lower_bound_sigmas=self.k,
                    max_commit_age_s=self.max_commit_age_s, raw_factor=self.raw_factor,
                    near_range_m=self.near_range_m, sim3_references=SIM3_REFERENCES,
                    sim3_reweightings=SIM3_REWEIGHTINGS, max_see_through_share=self.max_see_through,
                    **self.settings)

    # -------------------------------------------------------------- public
    def update(self, *, measurement_time_s, moge, T_odo_camera=None, commit, latest_forwarded_monotonic_s=None,
               sequence=None, motion_time_s=None):
        """Scale of the frame (raw MoGe ``moge`` 400 x 536, chain pose ``T_odo_camera``) with the newest commit
        available before inference completed (``CommitDepth`` or None) and, for the latest_forwarded_v1 commit age,
        the forwarding time of the newest commit forwarded before inference completed (repeats included; defaults
        to the anchor's own). Before the first commit: ``raw_conservative_v1`` with ``pre_metric`` on, else None (no
        frame is published: "no scale, no permission"). After it, a frame without a commit gets None."""
        started = time.perf_counter()
        self._motion_time_s = None if motion_time_s is None else float(motion_time_s)
        if commit is None:
            if self.pre_metric == RAW_CONSERVATIVE and not self._commit_seen:
                return self.pre_metric_estimate(started=started)
            return None
        if T_odo_camera is None:
            raise C.ReactiveContractError('scale', 'a frame with a commit needs its chain pose T_odo_camera')
        self._commit_seen = True
        moge = np.asarray(moge)
        T_f = np.asarray(T_odo_camera, np.float64)
        T_f_inv = se3_inverse(T_f)
        age = self._commit_age_s(measurement_time_s, commit, latest_forwarded_monotonic_s)
        stale = age > self.max_commit_age_s
        anchor_commit, substituted = commit, False
        if self.anchor_baseline_m is not None:
            anchor_commit = self._baseline_anchor(commit)
            substituted = anchor_commit is not commit
        last = None if self._prev is None else self._prev[2]
        if last is None:
            reference = None
        elif self.occlusion_reference == 'previous_v0':
            reference = last.tracked_value if last.tracked_value is not None else last.value
        else:
            reference = last.value if last.free_capable else None
        fit3, guard, s3_wall = None, 'no_commit_2s', None
        if not stale and anchor_commit is None:
            guard = 'no_baseline_anchor'
        elif not stale:
            t0 = time.perf_counter()
            fit3 = s3_fit(moge, anchor_commit.ba_depth, anchor_commit.ba_valid, anchor_commit.K8,
                          T_f_inv @ anchor_commit.T_odo_camera, self.K,
                          s_prev=reference, grid_convention=self.grid_convention, size=self.size,
                          points=self._commit_points(anchor_commit), near_range_m=self.near_range_m)
            s3_wall = time.perf_counter() - t0
            guard = s3_guard(fit3, max_see_through=self.max_see_through)
            status_ok = 'ok_baseline_anchor' if substituted else 'ok'
            if guard == 'ok' and self.scale_band is not None and not self._in_band(fit3.value):
                guard, kept = self._band_reject(anchor_commit, moge, T_f_inv, reference)
                if kept is not None:
                    anchor_commit, fit3 = kept
                    status_ok = 'ok_band_kept_anchor'
            if guard == 'ok':
                self._anchor, self._broken = anchor_commit, False
                self._growth = 0.
                near = None
                if self.near_margin:
                    near = fit3.near_margin if fit3.near_margin is not None else fit3.shape_margin
                estimate = self._estimate(fit3.value, fit3.sigma_stat, fit3.sigma_stat, fit3.shape_margin, S3,
                                          anchor_commit, fit3, status_ok, fit3=fit3, near=near, age=age,
                                          s3_wall=s3_wall)
                return self._done(estimate, moge, T_f, started, measurement_time_s, sequence)
        if self.chain_method == SIM3:
            estimate = self._sim3_step(moge, T_f_inv, commit, fit3, guard, stale, age, s3_wall, measurement_time_s)
        else:
            estimate = self._relative_chain_step(moge, T_f_inv, commit, fit3, guard, stale, age, s3_wall)
        return self._done(estimate, moge, T_f, started, measurement_time_s, sequence)

    def _in_band(self, value):
        lo, hi = self.scale_band
        return bool(math.isfinite(value) and lo <= value <= hi)

    def _band_reject(self, anchor_commit, moge, T_f_inv, reference):
        """rerun1c_v1: the s3 of ``anchor_commit`` lies outside the scale band. A newly promoted anchor (not the
        last accepted one) does not replace that one: the baseline anchor reverts to it (the rejected keyframe is not
        promoted again) and its own s3 is tried. Returns ('ok', (commit, fit)) when that passes the guard and the
        band, else ('band', None)."""
        self.band_rejections['s3'] += 1
        prev = self._anchor
        if prev is None or prev.source_id == anchor_commit.source_id:
            return 'band', None
        if self._baseline_commit is not None and self._baseline_commit.source_id == anchor_commit.source_id:
            self._baseline_commit = prev
            self.band_rejections['anchor_reverted'] += 1
        fit = s3_fit(moge, prev.ba_depth, prev.ba_valid, prev.K8, T_f_inv @ prev.T_odo_camera, self.K,
                     s_prev=reference, grid_convention=self.grid_convention, size=self.size,
                     points=self._commit_points(prev), near_range_m=self.near_range_m)
        if s3_guard(fit, max_see_through=self.max_see_through) == 'ok' and self._in_band(fit.value):
            self.band_rejections['kept_anchor'] += 1
            return 'ok', (prev, fit)
        return 'band', None

    def _baseline_anchor(self, commit):
        """The s3 anchor under ``anchor_baseline_m``: ``commit`` when its keyframe lies at least that far from a
        co-visible earlier keyframe (optical axes within ``ANCHOR_COVISIBLE_DEG``, among the last 16 distinct commit
        keyframes; a translation to a keyframe that looked elsewhere does not constrain the newly seen depth), else
        the newest earlier commit that did; the first two keyframes count (the takeoff climb's). None before any."""
        T = np.asarray(commit.T_odo_camera, np.float64)
        position, axis = T[:3, 3], T[:3, 2] / max(np.linalg.norm(T[:3, 2]), 1e-12)
        known = {sid for sid, _, _ in self._keyframes}
        if commit.source_id not in known:
            cos_max = math.cos(math.radians(ANCHOR_COVISIBLE_DEG))
            previous = list(self._keyframes)
            covisible = [pos for _, pos, ax in previous if float(ax @ axis) >= cos_max]
            baseline = max((float(np.linalg.norm(position - pos)) for pos in covisible), default=0.)
            self._keyframes.append((commit.source_id, position, axis))
            self._baselines[commit.commit_revision] = baseline
            while len(self._baselines) > 64:
                self._baselines.pop(next(iter(self._baselines)))
            if len(previous) < 2 or baseline >= self.anchor_baseline_m:
                self._baseline_commit = commit
        elif self._baseline_commit is not None and self._baseline_commit.source_id == commit.source_id:
            self._baseline_commit = commit          # the same keyframe re-committed: its newest BA depth
        return self._baseline_commit

    def pre_metric_estimate(self, *, started=None):
        """``raw_conservative_v1``: depth = raw MoGe x the declared factor (value 1, lower = factor); no commit, no
        state change. For the takeoff overhead query only (camera-relative pose)."""
        started = time.perf_counter() if started is None else started
        return ScaleEstimate(value=1., sigma_stat=0., sigma_s=0., lower_bound_sigmas=self.k, shape_margin=0.,
                             method=RAW_CONSERVATIVE, commit_revision=None, commit_source_id=None,
                             commit_host_forwarded_monotonic_s=None, n_points=0, n_cells=0, n_occluded_rejected=0,
                             grid_convention=self.grid_convention, guard_status='pre_metric',
                             near_shape_margin=0. if self.near_margin else None, factor=self.raw_factor,
                             wall_s=time.perf_counter() - started)

    def repose(self, poses):
        """Replace the stored pose of reference frames (and of the previous frame) by newer revisions: ``poses`` is
        an iterable of objects with ``sequence`` and ``T_odo_camera`` (odometry ``ChainPose``) or (sequence, T)
        pairs. Returns the number of packets whose stored pose was replaced."""
        replaced = 0
        for item in poses:
            if hasattr(item, 'sequence'):
                sequence, T = item.sequence, item.T_odo_camera
            else:
                sequence, T = item
            if sequence is None:
                continue
            T = np.array(T, dtype=np.float64)
            matched = False
            for ref in self._refs:
                if ref.sequence == sequence:
                    ref.T_odo_camera = T
                    ref.points_odo = odo_points(ref.points, T)
                    matched = True
            if self._prev is not None and self._prev[3] == sequence:
                self._prev = (self._prev[0], T, self._prev[2], sequence)
                matched = True
            replaced += matched
        return replaced

    @property
    def references(self):
        """(sequence, measurement_time_s, value, sigma_s) of the current sim3 references, oldest first."""
        return tuple((r.sequence, r.time_s, r.value, r.sigma_s) for r in self._refs)

    # -------------------------------------------------------------- steps
    def _commit_age_s(self, measurement_time_s, commit, latest_forwarded_monotonic_s):
        if self.commit_age_reading == 'keyframe_source_v0':
            return float(measurement_time_s) - float(commit.source_time_s)
        latest = float(commit.host_forwarded_monotonic_s)
        if latest_forwarded_monotonic_s is not None:
            latest = max(latest, float(latest_forwarded_monotonic_s))
        return self.epoch + float(measurement_time_s) - latest

    def _commit_points(self, commit):
        key = (commit.commit_revision, commit.source_id, id(commit.ba_depth), id(commit.ba_valid))
        if key != self._points_key:
            self._points = ba_points_camera(commit.ba_depth, commit.ba_valid, commit.K8,
                                            grid_convention=self.grid_convention)
            self._points_key = key
        return self._points

    def _sim3_step(self, moge, T_f_inv, commit, fit3, guard, stale, age, s3_wall, measurement_time_s):
        t = float(measurement_time_s)
        # reference_age_v2 (L1m-02): a reference stays usable while the vehicle has translated for at most
        # SIM3_REFERENCE_MAX_AGE_S since it (the chain's relative pose error grows with motion, not with time; at
        # rest in front of a textureless wall the BA depth has no points for tens of seconds). Without motion times
        # (older archives) the elapsed-time rule applies.
        m_now = getattr(self, '_motion_time_s', None)
        refs = [r for r in self._refs if 0. <= t - r.time_s
                and ((m_now - r.motion_time_s) if m_now is not None and r.motion_time_s is not None
                     else (t - r.time_s)) <= SIM3_REFERENCE_MAX_AGE_S]
        anchor = self._anchor if self._anchor is not None else commit
        newest = refs[-1] if refs else (self._refs[-1] if self._refs else None)
        status_s3 = 's3_%s' % guard
        fitc, log_c, chain_wall, sigma_c = None, None, None, math.nan
        if stale:
            reason = 'no_commit_2s'
        elif not refs:
            reason = 'sim3_no_reference'
        else:
            t0 = time.perf_counter()
            stacked = refs[0].points_odo if len(refs) == 1 else np.concatenate([r.points_odo for r in refs])
            fitc = sim3_fit((), moge, T_f_inv, self.K, size=self.size, points_odo=stacked, s_prev=newest.value)
            chain_wall = time.perf_counter() - t0
            if fitc.n_cells:
                log_c = fitc.log_scale - math.log(newest.value)
                sigma_c = fitc.sigma_stat
            sigma_s = max(r.sigma_s for r in refs) + self._growth + (sigma_c if math.isfinite(sigma_c) else math.inf)
            reason = sim3_break(fitc, log_c if log_c is not None else math.inf, sigma_s)
            if reason is None and self.scale_band is not None and not self._in_band(fitc.value):
                reason = 'sim3_band'                     # rerun1c_v1: the chain does not carry a collapsed scale
                self.band_rejections['sim3'] += 1
        ref_ids = tuple(r.sequence if r.sequence is not None else r.time_s for r in refs)
        if reason is None:
            self._growth = 0.
            self._last_sigma_c = sigma_c
            margin = max(newest.shape_margin, fitc.shape_margin if math.isfinite(fitc.shape_margin) else 0.)
            return self._estimate(fitc.value, sigma_c, sigma_s, margin, SIM3, anchor, fitc,
                                  '%s;sim3_ok' % status_s3, fit3=fit3, fitc=fitc, log_c=log_c,
                                  near=newest.near_shape_margin, age=age, refs=ref_ids, s3_wall=s3_wall,
                                  chain_wall=chain_wall)
        # no update: the frame is not a reference; sigma grows for the next step
        self._growth += sigma_c if math.isfinite(sigma_c) else self._last_sigma_c
        tracked_value = None if newest is None else newest.value
        tracked_sigma = None if newest is None else newest.sigma_s + self._growth
        margin = 0. if newest is None else newest.shape_margin
        near = None
        if self.near_margin:
            near = 0. if newest is None or newest.near_shape_margin is None else newest.near_shape_margin
        return self._break(tracked_value, tracked_sigma, sigma_c if math.isfinite(sigma_c) else 0., margin, anchor,
                           '%s;%s' % (status_s3, reason), fit3=fit3, fitc=fitc, log_c=log_c, near=near, age=age,
                           refs=ref_ids, s3_wall=s3_wall, chain_wall=chain_wall)

    def _relative_chain_step(self, moge, T_f_inv, commit, fit3, guard, stale, age, s3_wall):
        """The first-pass chain fallback (relative_chain_v1) unchanged, with the break representation of
        ``break_method``."""
        near = None
        if self._prev is None:   # nothing to chain from
            value = 1. if fit3 is None or fit3.n_cells == 0 else fit3.value
            sigma_stat = 0. if fit3 is None or not math.isfinite(fit3.sigma_stat) else fit3.sigma_stat
            margin = 0. if fit3 is None or not math.isfinite(fit3.shape_margin) else fit3.shape_margin
            if self.near_margin:
                near = margin
            return self._break(value, MAX_SIGMA_S, sigma_stat, margin, commit, 's3_' + guard, fit3=fit3, near=near,
                               age=age, s3_wall=s3_wall)
        prev_moge, T_prev, prev, _ = self._prev
        prev_value = prev.tracked_value if prev.tracked_value is not None else prev.value
        prev_sigma = prev.tracked_sigma_s if prev.tracked_sigma_s is not None else prev.sigma_s
        t0 = time.perf_counter()
        fitc = chain_fit(prev_moge, prev_value, moge, T_f_inv @ T_prev, self.K, size=self.size)
        chain_wall = time.perf_counter() - t0
        log_c = fitc.log_scale - math.log(prev_value) if fitc.n_cells else 0.
        value = prev_value * math.exp(log_c) if fitc.n_cells else prev_value
        sigma_c = fitc.sigma_stat if math.isfinite(fitc.sigma_stat) else math.inf
        sigma_s = prev_sigma + sigma_c
        anchor = self._anchor if self._anchor is not None else commit
        margin = max(prev.shape_margin, fitc.shape_margin if math.isfinite(fitc.shape_margin) else 0.)
        if self.near_margin:
            near = prev.near_shape_margin if prev.near_shape_margin is not None else margin
        reason = 'no_commit_2s' if stale else chain_break(fitc, log_c, sigma_s)
        step_sigma = sigma_c if math.isfinite(sigma_c) else 0.
        if self._broken or reason is not None:
            self._broken = True
            status = 's3_%s;%s' % (guard, reason or 'chain_after_break')
            # a broken step (mover filling the view, no overlap) does not move the value
            keep = reason in ('chain_log_c', 'chain_no_overlap', 'chain_inlier_share') or not math.isfinite(value)
            return self._break(prev_value if keep else value, min(sigma_s, 1.) if math.isfinite(sigma_s) else 1.,
                               step_sigma, margin, anchor, status, fit3=fit3, fitc=fitc, log_c=log_c, near=near,
                               age=age, s3_wall=s3_wall, chain_wall=chain_wall)
        return self._estimate(value, step_sigma, sigma_s, margin, CHAIN, anchor, fit3, 's3_%s;chain_ok' % guard,
                              fit3=fit3, fitc=fitc, log_c=log_c, near=near, age=age, s3_wall=s3_wall,
                              chain_wall=chain_wall)

    # -------------------------------------------------------------- records
    def _break(self, tracked_value, tracked_sigma, sigma_stat, margin, commit, status, *, fit3=None, fitc=None,
               log_c=None, near=None, age=None, refs=(), s3_wall=None, chain_wall=None):
        """A frame that may report OCC only: occupancy_only (the metric value kept, first pass) or unscaled (raw MoGe
        x the declared factor; value 1, lower = factor; the metric state in tracked_value / tracked_sigma_s)."""
        margin = float(margin) if margin is not None and math.isfinite(margin) else 0.
        if self.break_method == OCCUPANCY_ONLY:
            value = 1. if tracked_value is None else tracked_value
            sigma_s = MAX_SIGMA_S if tracked_sigma is None else min(tracked_sigma, 1.)
            return self._estimate(value, sigma_stat, sigma_s, margin, OCCUPANCY_ONLY, commit, fit3, status,
                                  fit3=fit3, fitc=fitc, log_c=log_c, near=near, age=age, refs=refs, s3_wall=s3_wall,
                                  chain_wall=chain_wall)
        diag_sigma = tracked_sigma if tracked_sigma is not None and math.isfinite(tracked_sigma) else 0.
        estimate = self._estimate(1., sigma_stat if math.isfinite(sigma_stat) else 0., diag_sigma, margin, UNSCALED,
                                  commit, fit3, status, fit3=fit3, fitc=fitc, log_c=log_c, near=near, age=age,
                                  refs=refs, s3_wall=s3_wall, chain_wall=chain_wall)
        return dataclasses.replace(estimate, factor=self.raw_factor, tracked_value=tracked_value,
                                   tracked_sigma_s=tracked_sigma)

    def _estimate(self, value, sigma_stat, sigma_s, margin, method, commit, fit, status, *, fit3=None, fitc=None,
                  log_c=None, near=None, age=None, refs=(), s3_wall=None, chain_wall=None):
        counts = fitc if method in CHAIN_METHODS and fitc is not None else (fit3 if fit3 is not None else fit)
        return ScaleEstimate(value=float(value), sigma_stat=float(sigma_stat), sigma_s=float(sigma_s),
                             lower_bound_sigmas=self.k, shape_margin=float(margin), method=method,
                             commit_revision=commit.commit_revision, commit_source_id=commit.source_id,
                             commit_host_forwarded_monotonic_s=commit.host_forwarded_monotonic_s,
                             n_points=0 if counts is None else counts.n_points,
                             n_cells=0 if counts is None else counts.n_cells,
                             n_occluded_rejected=0 if counts is None else counts.n_occluded_rejected,
                             grid_convention=self.grid_convention, guard_status=status,
                             inlier_share=None if counts is None else counts.inlier_share,
                             log_c=None if log_c is None else float(log_c), s3_fit=fit3, chain_fit=fitc,
                             near_shape_margin=None if near is None else float(near),
                             tracked_value=float(value), tracked_sigma_s=float(sigma_s),
                             commit_age_s=None if age is None else float(age), references=tuple(refs),
                             s3_wall_s=s3_wall, chain_wall_s=chain_wall)

    def _done(self, estimate, moge, T_f, started, measurement_time_s, sequence):
        points = None
        if self.chain_method == SIM3 and estimate.free_capable:
            points = reference_points(moge, estimate.value, self._rays)     # inside wall_s (per-frame cost)
            points_odo = odo_points(points, T_f)
        estimate = dataclasses.replace(estimate, wall_s=time.perf_counter() - started)
        if self.chain_method == SIM3:
            if points is not None:
                self._refs.append(_Reference(
                    sequence=sequence, time_s=float(measurement_time_s), T_odo_camera=T_f, value=estimate.value,
                    sigma_s=estimate.sigma_s, shape_margin=estimate.shape_margin,
                    near_shape_margin=estimate.near_shape_margin, points=points, points_odo=points_odo,
                    motion_time_s=getattr(self, '_motion_time_s', None)))
            self._prev = (None, T_f, estimate, sequence)       # sim3 keeps no previous image
        else:
            self._prev = (moge, T_f, estimate, sequence)
        return estimate


def select_grid_convention(fits_by_convention):
    """G1: the convention with the lowest pooled log-ratio MAD. ``fits_by_convention`` maps convention -> list of
    per-frame ``Fit`` (same frames for every convention; None where a frame had no fit). Residuals are centred on
    each frame's own fitted scale before pooling. Returns dict(choice, mad, n_cells, median_scale,
    scale_difference_vs_choice) with the paired per-frame median of exp(log s_conv - log s_choice) - 1."""
    mads, cells, medians, logs = {}, {}, {}, {}
    for name, fits in fits_by_convention.items():
        if name not in GRID_OFFSETS:
            raise C.ReactiveContractError('scale', 'unknown grid convention %r' % (name,))
        used = [f for f in fits if f is not None and f.n_cells]
        pooled = np.concatenate([f.residuals - f.log_scale for f in used]) if used else np.zeros(0)
        mads[name] = float(np.median(np.abs(pooled - np.median(pooled)))) if len(pooled) else math.inf
        cells[name] = int(len(pooled))
        medians[name] = float(np.median([f.value for f in used])) if used else math.nan
        logs[name] = [None if f is None or not f.n_cells else f.log_scale for f in fits]
    choice = min(sorted(mads), key=lambda n: mads[n])
    difference = {}
    for name, values in logs.items():
        paired = [math.exp(a - b) - 1. for a, b in zip(values, logs[choice]) if a is not None and b is not None]
        difference[name] = float(np.median(paired)) if paired else math.nan
    return dict(choice=choice, mad=mads, n_cells=cells, median_scale=medians, scale_difference_vs_choice=difference)
