"""Local frame-bank layer, admission certification, monitor verdict and takeoff clearance: sections 5 and 6 of the
reactive layer's design with the decisions of its section 18, as changed by the predeclared rerun 1.

Pure numpy, deterministic, no side effects at import. The layer reads only validated reactive frames (contract 3.7:
MoGe-2 min-depth pyramids at the published lower scale, chain poses in odo or camera-relative poses before metric
init, uncertainties, shape margins) and the causal query context (anchor time and sigma_v, the chain's current body
centre, the query time). No GT, no BA depth.

States (kept distinct): FREE, OCC, DYNAMIC (an OCC hit on pixels a frame flags dynamic; blocks exactly as
OCC), UNCONFIRMED (covering frames disagree or fewer than n_free / an OCC-only frame among them), MARGIN (beyond the
sphere but within the shape margin), OCCLUDED (something nearer), INVALID (unknown depth in the footprint),
UNOBSERVED (no frame sees all of it) and EXEMPT (the start sample at the current body). Only FREE and EXEMPT certify;
only OCC and DYNAMIC block; UNOBSERVED never brakes and is never FREE.

5.1 bank: the newest <= 32 published metric frames, older than 3.2 s dropped (compute cap), plus (decision 8, option
    ``memory``) a position-indexed bounded ``SpatialMemory``: one retained frame per 0.5 m camera cell x 45 deg heading
    bin, at most 64, newest wins within a key, the oldest measurement evicted beyond the bound, never expired by time.
    A retained frame keeps the newest pose revision it had while pinned and enters every query exactly like a bank
    frame: its radius R_j grows with its relative sigma_t against the anchor (4.3), so its FREE evidence is used with
    the sample sphere grown by the frame's 2 sigma_t; the newest covering frame wins and n_free is unchanged. Memory
    only adds frames: a query without a fresh frame (none within the bank window at the query time) is
    ``unavailable``.
5.2 body-sphere query per (frame, sample) with R_j = r_body + 2 sigma_t(j) + sigma_R(j) z + quantization (4.3):
    - OCC_j: an observed surface point (valid-min pyramid block at the finest level whose window covers the sphere
      footprint in <= 16 x 16 blocks; the part in front of the near plane for a sphere crossing it) within R_j (+ the
      block's lateral quantization) of the sample centre, points inside the current-body exemption excepted;
    - far regime (z - R >= 0.05 m and the footprint inside the image): D = conservative min over the footprint (window
      <= 8 x 8 blocks); unknown pixel -> INVALID_j; z + R + z e < D -> FREE_j; D < z - R -> OCCLUDED_j; otherwise
      MARGIN_j; a footprint crossing the image border: OCC from the visible part, never FREE;
    - near regime: 3 cm lattice cells over the sphere, cells fully inside the current-body exemption excluded; each
      cell (bounding radius 2.6 cm) tested like a small far sphere; all FREE -> FREE_j; a non-exempt part outside the
      view or behind the near plane -> no coverage.
    Current-body exemption (rerun 1, review L5 / L6): for frame j the vehicle's current body sphere shrunk by the
    frame's 2 sigma_t, B(c, max(0, r_body - k sigma_t(j, now))): surface points inside it never make OCC, near cells
    fully inside it need no observation. The count-based ``exempt_prefix`` of the first pass is removed.
5.3 newest covering frame wins: OCC if the newest covering frame says OCC (blocks at once); FREE only if the n_free
    newest covering frames all say FREE and none is OCC-only (scale methods occupancy_only, unscaled and
    raw_conservative_v1: OCC only, never FREE).
5.5 v_dyn (default 0: out of view = static) inflates R for FREE only by v_dyn (t_q - tau_j).
6.1 ``FrameBank.certify``: d_cert = arc length to the last certified sample before the first uncertified one.
6.2 ``retime_certified_prefix``: the route re-timed from the same start and v0 so that every leg obeys
    v t_r + v^2 / (2 a) <= d_cert - s at its end and the command ends at rest; admission floor 0.2 m.
6.3 ``turn_first_decision``: rotation-only command when the translation is not certified and the turn-end view covers
    the translation; pure turns need no OCC within R_j (+ v_dyn T_turn) of the camera in the newest fresh frame
    (``FrameBank.turn_check`` -> ``mover_at_body``).
6.6 ``monitor_verdict``: brake (OCC approached inside the stop envelope, single frame), shorten (OCC beyond the
    envelope confirmed by the two newest covering frames), no_judgement (no fresh frame or the newest older than A1),
    ok; an in-place turn brakes for OCC within R_j + v_dyn T_turn of the camera (rerun 1: R_j, not r_body).
6.2 ``ReactionTime``: online t_r (rolling p90 of the last 20 checks; bootstrap 1 / decision_hz + 0.2 s, declared).
18.1 ``overhead_clearance`` / ``climb_decision`` (frames in one frame of reference) and ``takeoff_query`` (rerun 1:
    before metric init, the newest pre-metric frame alone, camera-relative with the accelerometer gravity, depth raw
    MoGe x 0.85 (``raw_conservative_v1``)): the climb continues only while the observed overhead clearance exceeds body
    top + margin + stopping distance + the climb since the frame; no platform refusals are read.
3.5 ``FrameBank.from_pinned``: the JIT pin view (snapshot(), commit_sequence, cell_ids of the 0.2 m cells with surface
    evidence in the newest two frames, in the planner grid via ``odometry.planner_from_odo``).

Declared interpretations (reported, not hidden):
- OCC is the observed-surface-point-in-sphere test (the far rule "D in [z - R, z + R]" on a window minimum can be
  masked by a nearer surface inside the window and flags surfaces at the footprint corners); FREE / OCCLUDED /
  INVALID / MARGIN use the far rule's conservative window minimum exactly. ``mover_at_body`` reports surface points at
  the body for turns (nothing is exempt there).
- Near-regime cells are tested on their footprint's conservative minimum (a pixel-wise test of lattice points alone
  leaves gaps between the lattice projections).
- Sample exemption: the start sample is EXEMPT when it lies within ``start_tolerance_m`` (0.06 m, TAKEOVER_POSITION_M)
  of the current body centre (the vehicle is there now; it certifies zero length, d_cert counts from it), and so are
  the samples that follow it at the same position (an in-place turn: the same sphere; pure turns are judged by the
  turn check of 5.5). Every sample that moves (arc turns, the take-over join, translations) is certified like a
  translation (DESIGN 5.5, the strict reading). There is no count-based exemption.
- The exemption shrink uses frame j's sigma_t against the query time (the body centre is the chain state now):
  sigma_v |now - tau_j| + sigma_a (now - tau_j)^2 / 2 with sigma_v = max(frame, anchor) as for R_j.
- Image border (far regime): a footprint that leaves the image cannot certify FREE; a hit in its visible part is OCC.
- sigma_v for frame j against the anchor is max(frame sigma_v, anchor sigma_v); sigma_R(j) = gyro noise density *
  sqrt(|tau_j - t_anchor|) (+ declared rate term, default 0); quantization = the L1 half-pixel diagonal at z.
- Body radius and gyro noise density come from the episode embodiment (body radius + contact) and the calibration
  (``LayerParams.from_setup``). A bare ``LayerParams()`` uses the labelled synthetic fallbacks 0.155 m and 0.0002
  and records ``synthetic_fallback_v1`` in ``setup_source``; every certification receipt carries ``setup_source``.
- Spatial-memory keys: the camera centre's 0.5 m cell in odo and the optical-axis azimuth about ``up_odo`` (given,
  e.g. the chain's -gravity direction; else odo -y, the OpenCV-like estimator world, declared). The keys only choose
  which frames are retained; they never enter a verdict. A retained frame is not re-posed after it left the pinned
  bank (a re-seed re-poses only entries at or after its commit's keyframe time, which lags the head by far less than
  the 4.8 s ring residency). Retained frames enter with their own (grown) radii, also for OCC: newest wins.
- Turn-end coverage (6.3): a body sphere of radius R lies inside a camera's view only beyond s_near = R / sin(half the
  smaller field of view) (about 0.4 m for R = 0.2 m and VFOV 60 deg), so "the turn-end frustum contains the spheres
  of the first 0.7 m" is read as: spheres with s in [s_near, 0.7 m] inside the turn-end view and the sample centres
  with s < s_near in view. A turn with no translation after it is covered vacuously (the command is the turn alone;
  ``vacuous`` is reported; the first pass raised IndexError, review L4).
- Overhead clearance: the lowest of (a) downward-facing near-horizontal surface points (normal within 30 deg of down)
  and (b) any surface point inside the body column (horizontal distance <= r_body), above the body centre and within
  the horizontal radius, per 0.1 m horizontal cell the 10th percentile of the heights, minimum over cells; points
  shrunk toward their camera by the shape margin (1 + e). Without an observed overhead surface, rays that leave the
  disc before their surface bound the clearance from below (per azimuth sector the 95th percentile of the height they
  reach at the disc boundary, minimum over sectors with >= 50 such rays). The column directly above the body is never
  observed by a forward camera; its height is assumed to continue from the observed surroundings (declared local
  continuity; the unobserved shares of the column and of the disc are reported). Before metric init the body centre
  is the camera centre (the IMU body is colocated with the camera, activebench/imu.py).
- Evaluation and cost (G7): states are integer codes internally. All (frame, sample) pairs of a chunk are evaluated
  at once; the OCC point test runs only where the 8 x 8 window minimum admits a surface within reach (exact: no block
  of the 16 x 16 window is nearer than that minimum); the near regime's shell probe and lattice are vectorised over
  pairs; frames go newest first in chunks (2, 6, 24, 2, 6, 16, rest) until every sample is decided, and the vectorised
  newest-wins combination equals a frame-by-frame evaluation (chunking only changes the cost). Pyramids are stacked
  once per frame depth in a slab shared along a bank lineage (``previous``).
- Option ``max_frame_sigma_t_m`` (default None = the design: every frame counts): frames whose sigma_t against the
  anchor exceeds it give no verdict. Without it, old frames' inflated spheres report OCC on distant surfaces and, being
  the newest covering frames of near samples, block them (measured on synthetic geometry).

Measured limitation of the literal 3.2 s bank (synthetic, first pass): from a hover or after an in-place turn the
first ~0.3-0.35 m of a route are never covered by frames taken at the current position (the sphere's sides and the
crescent beside the body are outside the 75 x 60 deg view), so d_cert = 0 unless frames from other positions remain;
decision 8's memory keeps the frames observed on the way in (tests: the from-rest crescent).

Measured consequence of the memory under the declared sigma_t (rerun 1, reported, not tuned): a retained frame's
radius grows as 2 (sigma_v dt + sigma_a dt^2 / 2) with its age dt. Synthetic: after a 3.3 s hover the crescent is
certified for sigma_v <= 0.01 m/s (n_free 2) but not for 0.05 m/s, and after a 10 s hover not even for 0.005 m/s.
Development replay (the decision rows of two flights, current modules): the memory raises FREE samples by 1.1 / 4.4 %
and turns the previously UNOBSERVED samples into OCC (1 086 -> 33 326 / 1 392 -> 15 119): inflated retained spheres
reach a surface, and newest wins.
"""
from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math
import time

import numpy as np

from raum.reactive import contract as C
from raum.reactive import odometry as O

FREE, OCC, DYNAMIC = 'FREE', 'OCC', 'DYNAMIC'
UNCONFIRMED, MARGIN, OCCLUDED, INVALID, UNOBSERVED, EXEMPT = (
    'UNCONFIRMED', 'MARGIN', 'OCCLUDED', 'INVALID', 'UNOBSERVED', 'EXEMPT')
STATES = (FREE, OCC, DYNAMIC, UNCONFIRMED, MARGIN, OCCLUDED, INVALID, UNOBSERVED, EXEMPT)
CERTIFIED = frozenset((FREE, EXEMPT))
BLOCKING = frozenset((OCC, DYNAMIC))
COVERING = frozenset((FREE, OCC, DYNAMIC))
_REPORT_ORDER = (INVALID, OCCLUDED, MARGIN)          # newest non-covering evidence is reported
LMAX = 8
_FREE, _OCC, _DYN, _UNC, _MARGIN, _OCCLUDED, _INVALID, _UNOBS, _EXEMPT = range(len(STATES))
_NAMES = np.array(STATES, dtype=object)
_IS_COVERING = np.isin(np.arange(len(STATES)), (_FREE, _OCC, _DYN))
_IS_BLOCKING = np.isin(np.arange(len(STATES)), (_OCC, _DYN))
_IS_REPORT = np.isin(np.arange(len(STATES)), (_INVALID, _OCCLUDED, _MARGIN))
MEMORY_EVIDENCE = ('free_only_v1', 'all_v0')
SIGMA_T_MODELS = ('velocity_walk_v1', 'dead_reckoning_v0')
SIGMA_T_TIMES = ('motion_v1', 'elapsed_v0')    # sigma_t's time argument: odometry motion time / elapsed time


def _finite_or_none(x):
    """Receipt value: a float, or None where it is not finite (receipts are JSON data; one flight ended at 257 s
    when the -inf 'no overhead evidence' cap reached a row receipt and the admission reply failed to serialize)."""
    x = float(x)
    return x if math.isfinite(x) else None


def _dir_summary(v):
    """Compact receipt of cell directions from the body: elevation / azimuth (deg) and distance quantiles."""
    v = np.asarray(v, np.float64).reshape(-1, 3)
    if not len(v):
        return None
    d = np.linalg.norm(v, axis=1)
    u = v / np.maximum(d[:, None], 1e-9)
    el = np.degrees(np.arcsin(np.clip(-u[:, 1], -1., 1.)))
    az = np.degrees(np.arctan2(u[:, 0], u[:, 2]))
    q = lambda a: [round(float(x), 1) for x in np.percentile(a, [0, 50, 100])]  # noqa: E731
    return dict(n=int(len(v)), elevation_deg=q(el), azimuth_deg=q(az), distance_m=[round(float(x), 3) for x in
                                                                               np.percentile(d, [0, 50, 100])])


def motion_time_at(stack, t):
    """Motion time at episode time t from the stack's frames (linear between frames; before the oldest and after
    the newest the vehicle counts as translating, the conservative reading)."""
    order = np.argsort(stack.tau)
    taus, ms = stack.tau[order], stack.mtime[order]
    t = float(t)
    if t <= taus[0]:
        return float(ms[0] - (taus[0] - t))
    if t >= taus[-1]:
        return float(ms[-1] + (t - taus[-1]))
    return float(np.interp(t, taus, ms))


def motion_offset(stack, fi, t_ref):
    """sigma_t's time argument for frames ``fi`` against episode time ``t_ref``: the motion-time offset (ZUPT-style,
    odometry REST_*: at rest the chain's translation error does not grow), or the elapsed time |tau - t_ref| when a
    frame lacks a motion time (older archives, synthetic frames)."""
    if not stack.has_mtime:
        return np.abs(stack.tau[fi] - float(t_ref))
    return np.abs(stack.mtime[fi] - motion_time_at(stack, t_ref))


def motion_offset_between(stack, t_a, t_b):
    """Motion-time offset between two episode times (elapsed time without motion times)."""
    if stack is None or not stack.has_mtime:
        return abs(float(t_a) - float(t_b))
    return abs(motion_time_at(stack, t_a) - motion_time_at(stack, t_b))


def frame_sigma_t(dt, sigma_v, sigma_a, params):
    """sigma_t of a frame-anchor (or frame-now) offset under ``params.sigma_t_model`` (vectorised)."""
    if params.sigma_t_model == 'velocity_walk_v1':
        return O.sigma_t_walk(dt, sigma_v, sigma_a, params.velocity_correlation_s)
    dt = np.abs(np.asarray(dt, np.float64))
    return np.asarray(sigma_v, np.float64) * dt + .5 * np.asarray(sigma_a, np.float64) * dt * dt
OCC_ONLY_SCALE_METHODS = frozenset(('occupancy_only', 'unscaled', 'raw_conservative_v1'))   # OCC only, never FREE
POSE_KIND_ODO, POSE_KIND_CAMERA_RELATIVE = O.POSE_KIND_ODO, O.POSE_KIND_CAMERA_RELATIVE
POSE_KINDS = (POSE_KIND_ODO, POSE_KIND_CAMERA_RELATIVE)
SYNTHETIC_FALLBACK = 'synthetic_fallback_v1'
FALLBACK_BODY_RADIUS_M = .155        # campaign embodiment body 0.15 + contact 0.005 (labelled fallback only)
FALLBACK_GYRO_NOISE_DENSITY = .0002  # activebench IMU config (labelled fallback only)
MEMORY_POLICY = 'position_heading_v1'
# Near-continuity readings (start-up liveness: one flight admitted 0 of 1176 rows)
CONTINUITY_EVIDENCE = ('seen_not_free_v0', 'conflict_only_v1')
CONTINUITY_MAPS = ('min_all_v0', 'most_certain_v1')
TURN_VIEW_NEAR = ('sphere_v0', 'continuity_v1')
OCCUPANCY_ONLY_FREE = ('unconfirmed_v0', 'no_evidence_v1')
CHUNKS = (2, 6, 24, 2, 6, 16)        # newest-first frame chunks of certify (the bank, then retained frames), then
                                     # the rest; equal results for any schedule, the cost differs
_SQRT1_2 = math.sqrt(2.) / 2.


@dataclasses.dataclass(frozen=True)
class LayerParams:
    """Layer constants (derived in the design's section 8 table); every one is an explicit option. Production
    callers use ``from_setup``: the body radius (+ contact) is read from the episode embodiment and the gyro noise
    density from the calibration. None selects the labelled synthetic fallbacks (recorded in ``setup_source``)."""
    body_radius_m: object = None         # declared body radius + contact (episode embodiment)
    confidence_k: float = 2.             # declared confidence multiplier on sigma_t
    rotation_k: float = 1.               # R_j = ... + sigma_R z (4.3, literal)
    n_free: int = 2                      # chosen in G3/G4 from {1, 2, 3}, then frozen
    confirm_frames: int = 2              # shorten: OCC confirmed by the two newest covering frames (6.6)
    bank_window_s: float = 3.2           # compute cap (5.1)
    bank_frames: int = 32
    v_dyn_m_s: float = 0.                # out of view = static
    lattice_m: float = .03               # near-regime lattice
    near_gap_m: float = .05              # far regime: z - R >= 0.05 m
    min_view_depth_m: float = .05        # cells nearer than this are not observable
    gyro_noise_density: object = None    # calibration gyroscope_noise_density
    sigma_R_rate: float = 0.             # declared extra rotation rate term (default: the design's model)
    quantization: bool = True
    free_window_px: int = 8
    occ_window_px: int = 16
    cell_window_px: int = 4
    shell_probe_directions: int = 64
    approach_m: float = .02              # APPROACH_M (reactive_safety.py)
    admission_floor_m: float = .2        # occupancy_resolution_m
    start_tolerance_m: float = .06       # TAKEOVER_POSITION_M (routes.py)
    sample_step_m: float = .05           # executed prefix densified at 0.05 m (6.1)
    max_frame_sigma_t_m: object = None   # option (default None = the design: every frame counts)
    sigma_t_model: str = 'velocity_walk_v1'  # rerun 1b (odometry.sigma_t_walk); 'dead_reckoning_v0' first pass
    sigma_t_time: str = 'motion_v1'          # motion time (odometry REST_*); 'elapsed_v0' before
    near_continuity_radius_m: float = .6  # near samples by cells + local continuity; 0 = off
    continuity_lattice_m: float = .05    # cell size of the near-body cells
    continuity_angle_deg: float = 30.    # local continuity neighbourhood (declared)
    continuity_frame_radius_m: float = .3  # frames whose camera is within this of the body feed the map / caps
    continuity_evidence: str = 'conflict_only_v1'   # a cell fails only on a fresh frame's depth conflict
    continuity_map: str = 'most_certain_v1'         # per bin, the frames about as certain as the most certain one
    turn_first_min_deg: float = 15.                 # a smaller start turn does not change the view: no turn first
    turn_view_near: str = 'continuity_v1'           # turn-end view: centres only within the near-continuity radius
    occupancy_only_free: str = 'no_evidence_v1'     # an occupancy-only frame's FREE is no covering evidence
    velocity_correlation_s: float = 3.   # T_c of velocity_walk_v1 (= the bank window: fresh frames unchanged)
    memory_cell_m: float = .5            # decision 8: one retained frame per 0.5 m camera cell ...
    memory_heading_bins: int = 8         # ... x 45 deg heading bin ...
    memory_frames: int = 64              # ... at most 64 (in addition to the newest 32 of the bank)
    memory_evidence: str = 'free_only_v1'  # retained frames only promote to FREE ('all_v0': every code, first pass)
    setup_source: tuple = ()             # ((name, 'embodiment' | 'calibration' | 'explicit' | fallback), ...)

    def __post_init__(self):
        source = dict(self.setup_source)
        for name, fallback in (('body_radius_m', FALLBACK_BODY_RADIUS_M),
                               ('gyro_noise_density', FALLBACK_GYRO_NOISE_DENSITY)):
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, fallback)
                source[name] = SYNTHETIC_FALLBACK
            elif source.get(name) == SYNTHETIC_FALLBACK and value != fallback:
                source[name] = 'explicit'
            else:
                source.setdefault(name, 'explicit')
        object.__setattr__(self, 'setup_source', tuple(sorted(source.items())))
        if self.n_free not in (1, 2, 3):
            raise ValueError('n_free must be 1, 2 or 3')
        for name in ('body_radius_m', 'confidence_k', 'rotation_k', 'bank_window_s', 'v_dyn_m_s', 'lattice_m',
                     'near_gap_m', 'min_view_depth_m', 'gyro_noise_density', 'sigma_R_rate', 'approach_m',
                     'admission_floor_m', 'start_tolerance_m', 'sample_step_m', 'memory_cell_m'):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
                raise ValueError('%s must be finite and >= 0' % name)
        if not (self.memory_cell_m > 0 and self.lattice_m > 0):
            raise ValueError('memory_cell_m and lattice_m must be > 0')
        for name, minimum in (('memory_heading_bins', 1), ('memory_frames', 0), ('bank_frames', 1)):
            value = getattr(self, name)
            if not (isinstance(value, int) and value >= minimum):
                raise ValueError('%s must be an integer >= %d' % (name, minimum))
        if not (self.continuity_lattice_m > 0 and self.near_continuity_radius_m >= 0
                and 0 <= self.continuity_angle_deg <= 90):
            raise ValueError('continuity_lattice_m > 0, near_continuity_radius_m >= 0, continuity_angle_deg in [0, 90]')
        for name, allowed in (('continuity_evidence', CONTINUITY_EVIDENCE), ('continuity_map', CONTINUITY_MAPS),
                              ('turn_view_near', TURN_VIEW_NEAR), ('occupancy_only_free', OCCUPANCY_ONLY_FREE)):
            if getattr(self, name) not in allowed:
                raise ValueError('%s must be one of %s' % (name, allowed))
        if not (isinstance(self.turn_first_min_deg, (int, float)) and 0 <= self.turn_first_min_deg <= 180):
            raise ValueError('turn_first_min_deg must be in [0, 180]')
        if self.sigma_t_model not in SIGMA_T_MODELS:
            raise ValueError('sigma_t_model must be one of %s' % (SIGMA_T_MODELS,))
        if self.sigma_t_time not in SIGMA_T_TIMES:
            raise ValueError('sigma_t_time must be one of %s' % (SIGMA_T_TIMES,))
        if not (isinstance(self.velocity_correlation_s, (int, float)) and self.velocity_correlation_s > 0):
            raise ValueError('velocity_correlation_s must be > 0')
        if self.memory_evidence not in MEMORY_EVIDENCE:
            raise ValueError('memory_evidence must be one of %s' % (MEMORY_EVIDENCE,))
        cap = self.max_frame_sigma_t_m
        if cap is not None and not (isinstance(cap, (int, float)) and math.isfinite(cap) and cap > 0):
            raise ValueError('max_frame_sigma_t_m must be None or finite and > 0')

    @classmethod
    def from_setup(cls, *, calibration=None, embodiment=None, **overrides):
        """Parameters of one episode: ``body_radius_m`` = embodiment body radius + contact margin (the episode's
        declared limits, e.g. realtime_protocol limits or a receipt with ``limits``), ``gyro_noise_density`` = the
        calibration's ``gyroscope_noise_density`` (a native calibration with ``config`` or the config itself). An
        explicit override is recorded as 'explicit'; a missing source raises."""
        source, kw = {}, dict(overrides)
        if 'body_radius_m' not in kw:
            if embodiment is None:
                raise ValueError('from_setup needs the episode embodiment (body_radius_m, contact_margin_m)')
            limits = embodiment.get('limits', embodiment)
            kw['body_radius_m'] = float(limits['body_radius_m']) + float(limits.get('contact_margin_m') or 0.)
            source['body_radius_m'] = 'embodiment'
        if 'gyro_noise_density' not in kw:
            if calibration is None:
                raise ValueError('from_setup needs the calibration (gyroscope_noise_density)')
            config = calibration.get('config', calibration)
            kw['gyro_noise_density'] = float(config['gyroscope_noise_density'])
            source['gyro_noise_density'] = 'calibration'
        return cls(setup_source=tuple(source.items()), **kw)


@dataclasses.dataclass(frozen=True)
class QueryContext:
    """Causal context of one query: the route anchor (episode time and sigma_v of its pose base), the chain's current
    body centre in odo (the current-body exemption and the start-sample exemption need it) and the query time. The
    first pass's count-based ``exempt_prefix`` is removed (rerun 1, review L5)."""
    anchor_time_s: float
    now_s: float
    body_center_odo: object = None
    anchor_sigma_v_m_s: float = 0.


# ---------------------------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------------------------

def _max_2x2(array):
    h, w = array.shape
    hh, ww = -(-h // 2) * 2, -(-w // 2) * 2
    if (hh, ww) != (h, w):
        array = np.pad(array, ((0, hh - h), (0, ww - w)), constant_values=False)
    return array[0::2, 0::2] | array[0::2, 1::2] | array[1::2, 0::2] | array[1::2, 1::2]


def _vmax_2x2(array):
    """Max of each 2 x 2 block (valid max: unknown pixels are -inf; odd edges take the existing children)."""
    h, w = array.shape
    hh, ww = -(-h // 2) * 2, -(-w // 2) * 2
    if (hh, ww) != (h, w):
        array = np.pad(array, ((0, hh - h), (0, ww - w)), constant_values=-np.inf)
    return np.maximum(np.maximum(array[0::2, 0::2], array[0::2, 1::2]),
                      np.maximum(array[1::2, 0::2], array[1::2, 1::2])).astype(np.float32)


class _Pyramid:
    """The depth-only part of a frame (shared by its pose revisions): valid-min, valid-max and unknown pyramids
    L1..L8 (L1 = the published second-smallest level, depth already scaled), optional dynamic pyramids, per-level
    intrinsics. The valid-max pyramid only bounds the OCC pretest (no verdict reads it)."""
    __slots__ = ('vmin', 'vmax', 'unk', 'dyn', 'K', 'size', 'f1_min', 'f0_min', 'bounds', 'planes')

    def __init__(self, depth_l1, K_prepared, prepared_size, dynamic_l1=None):
        self.size = tuple(prepared_size)
        d1 = np.asarray(depth_l1, dtype=np.float32)
        if d1.shape != C.level_shape(1, self.size):
            raise C.ReactiveContractError('array', 'depth_l1 shape differs from the prepared pyramid')
        self.K = [np.asarray(K_prepared, np.float64)] + [np.asarray(C.pyramid_intrinsics(K_prepared, k), np.float64)
                                                          for k in range(1, LMAX + 1)]
        unknown = ~(np.isfinite(d1) & (d1 > 0))
        vmin = np.where(unknown, np.float32(np.inf), d1).astype(np.float32)
        self.vmin, self.unk = [None, vmin], [None, unknown]
        self.vmax = [None, np.where(unknown, np.float32(-np.inf), d1).astype(np.float32)]
        for _ in range(2, LMAX + 1):
            self.vmin.append(C.min_2x2(self.vmin[-1]))
            self.vmax.append(_vmax_2x2(self.vmax[-1]))
            self.unk.append(_max_2x2(self.unk[-1]))
        self.dyn = None
        if dynamic_l1 is not None:
            dyn = np.asarray(dynamic_l1, dtype=bool)
            if dyn.shape != d1.shape:
                raise C.ReactiveContractError('array', 'dynamic_l1 shape differs from depth_l1')
            self.dyn = [None, dyn]
            for _ in range(2, LMAX + 1):
                self.dyn.append(_max_2x2(self.dyn[-1]))
        fx, fy, cx, cy = self.K[0]
        w, h = self.size
        self.f1_min = min(self.K[1][0], self.K[1][1])
        self.f0_min = min(fx, fy)
        self.bounds = ((-.5 - cx) / fx, (w - .5 - cx) / fx, (-.5 - cy) / fy, (h - .5 - cy) / fy)
        a_l, a_r, b_t, b_b = self.bounds
        n = np.array([[1., 0., -a_l], [-1., 0., a_r], [0., 1., -b_t], [0., -1., b_b]])
        self.planes = n / np.linalg.norm(n, axis=1, keepdims=True)


def _unit(v):
    if v is None:
        return None
    v = np.asarray(v, np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not (math.isfinite(n) and n > 0):
        raise C.ReactiveContractError('pose', 'gravity / up direction must be finite and non-zero')
    out = v / n
    out.flags.writeable = False
    return out


def reactive_pose_kind(frame):
    """(pose kind, up direction in the camera or None) of a contract ``ReactiveFrame``: its ``pose_kind`` (the pose
    group's ``kind``: 'odo_v1' or 'camera_relative_v1'; first-pass groups without one read as 'odo_v1') and, when the
    pose carries it, up = -``gravity_camera_unit`` (the accelerometer gravity direction in OpenCV camera axes)."""
    pose = getattr(frame, 'pose', None)
    pose = pose if isinstance(pose, Mapping) else {}
    kind = getattr(frame, 'pose_kind', None) or pose.get('kind') or POSE_KIND_ODO
    g = getattr(frame, 'gravity_camera_unit', None)
    if g is None:
        g = pose.get('gravity_camera_unit')
    if g is None:
        return kind, None
    g = np.asarray(g, np.float64).reshape(-1)
    if g.shape != (3,) or not np.isfinite(g).all() or not np.linalg.norm(g) > 0:
        return kind, None                    # no usable direction: the takeoff query refuses (gravity_unavailable)
    return kind, _unit(-g)


class BankFrame:
    """One validated frame prepared for queries: its (shared) pyramid, pose, pose kind and uncertainties."""

    def __init__(self, *, revision, pose_revision, measurement_time_s, T_odo_camera, sigma_v_m_s, sigma_a_m_s2,
                 shape_margin, occupancy_only, depth_l1=None, K_prepared=None, published_monotonic_s=None,
                 dynamic_l1=None, prepared_size=C.PREPARED_SIZE, pose_kind=POSE_KIND_ODO, scale_method=None,
                 up_camera=None, pyramid=None, motion_time_s=None):
        self.revision, self.pose_revision = int(revision), int(pose_revision)
        self.tau = float(measurement_time_s)
        self.mtime = None if motion_time_s is None else float(motion_time_s)   # odometry motion time (REST_*)
        self.published_monotonic_s = published_monotonic_s
        if pose_kind not in POSE_KINDS:
            raise C.ReactiveContractError('pose', 'unknown pose kind %r' % (pose_kind,))
        self.pose_kind, self.scale_method = pose_kind, scale_method
        T = np.array(T_odo_camera, dtype=np.float64)
        T.flags.writeable = False
        self.T_odo_camera = T
        self.R_cw = T[:3, :3].T.copy()
        self.t_cw = -self.R_cw @ T[:3, 3]
        self.center = T[:3, 3].copy()
        self.sigma_v, self.sigma_a = float(sigma_v_m_s), float(sigma_a_m_s2)
        self.shape_margin = float(shape_margin)
        self.occupancy_only = bool(occupancy_only) or scale_method in OCC_ONLY_SCALE_METHODS
        self.up_camera = _unit(up_camera)
        self.pyr = pyramid if pyramid is not None else _Pyramid(depth_l1, K_prepared, prepared_size, dynamic_l1)
        p = self.pyr
        self.size, self.K, self.vmin, self.unk, self.dyn = p.size, p.K, p.vmin, p.unk, p.dyn
        self.vmax = p.vmax
        self.f1_min, self.bounds = p.f1_min, p.bounds

    @property
    def planes(self):
        """Inward unit normals of the four image-border planes through the camera centre."""
        return self.pyr.planes

    def with_pose(self, *, T_odo_camera, pose_revision, sigma_v_m_s=None, sigma_a_m_s2=None, pose_kind=None,
                  up_camera=None, motion_time_s=None):
        """The same frame (shared pyramid) with another pose revision."""
        return BankFrame(revision=self.revision, pose_revision=pose_revision, measurement_time_s=self.tau,
                         T_odo_camera=T_odo_camera, sigma_v_m_s=self.sigma_v if sigma_v_m_s is None else sigma_v_m_s,
                         sigma_a_m_s2=self.sigma_a if sigma_a_m_s2 is None else sigma_a_m_s2,
                         shape_margin=self.shape_margin, occupancy_only=self.occupancy_only,
                         published_monotonic_s=self.published_monotonic_s, pose_kind=pose_kind or self.pose_kind,
                         scale_method=self.scale_method, up_camera=self.up_camera if up_camera is None else up_camera,
                         pyramid=self.pyr, motion_time_s=self.mtime if motion_time_s is None else motion_time_s)

    @classmethod
    def from_reactive(cls, frame, *, dynamic_l1=None, previous=None):
        """From a contract ``ReactiveFrame`` (validated; effective pose from the newest overlay). ``previous``: a
        BankFrame of the same revision whose pyramid is reused (no dynamic mask)."""
        header = frame.header
        kind, up = reactive_pose_kind(frame)
        pose = frame.pose
        relative = kind == POSE_KIND_CAMERA_RELATIVE
        T = np.eye(4) if relative and frame.T_odo_camera is None else frame.T_odo_camera
        kw = dict(T_odo_camera=T, pose_revision=frame.pose_revision,
                  sigma_v_m_s=pose.get('sigma_v_m_s', 0.) if relative else pose['sigma_v_m_s'],
                  sigma_a_m_s2=pose.get('sigma_a_m_s2', 0.) if relative else pose['sigma_a_m_s2'],
                  pose_kind=kind, up_camera=up, motion_time_s=None if relative else pose.get('motion_time_s'))
        if previous is not None and previous.revision == frame.revision and dynamic_l1 is None:
            return previous.with_pose(**kw)
        return cls(revision=frame.revision, measurement_time_s=frame.measurement_time_s, depth_l1=frame.depth(1),
                   K_prepared=frame.intrinsics(0), shape_margin=header['scale']['shape_margin'],
                   occupancy_only=frame.occupancy_only, published_monotonic_s=frame.published_monotonic_s,
                   dynamic_l1=dynamic_l1, prepared_size=tuple(header['geometry']['prepared_size']),
                   scale_method=header['scale']['method'], **kw)

    @classmethod
    def from_depth(cls, prepared_depth, *, scale_lower=1., revision, measurement_time_s, T_odo_camera, K_prepared,
                   sigma_v_m_s=0., sigma_a_m_s2=0., shape_margin=0., occupancy_only=False, pose_revision=1,
                   published_monotonic_s=None, dynamic=None, pose_kind=POSE_KIND_ODO, scale_method=None,
                   up_camera=None, motion_time_s=None):
        """From prepared camera-z depth (400 x 536) through the contract pyramid (replays and tests)."""
        pyramid = C.depth_pyramid(np.asarray(prepared_depth, np.float32), scale=scale_lower)
        dyn = None
        if dynamic is not None:
            d = np.asarray(dynamic, bool)
            dyn = d[0::2, 0::2] | d[0::2, 1::2] | d[1::2, 0::2] | d[1::2, 1::2]
        return cls(revision=revision, pose_revision=pose_revision, measurement_time_s=measurement_time_s,
                   T_odo_camera=T_odo_camera, depth_l1=pyramid['depth_l1'], K_prepared=K_prepared,
                   sigma_v_m_s=sigma_v_m_s, sigma_a_m_s2=sigma_a_m_s2, shape_margin=shape_margin,
                   occupancy_only=occupancy_only, published_monotonic_s=published_monotonic_s, dynamic_l1=dyn,
                   pose_kind=pose_kind, scale_method=scale_method, up_camera=up_camera, motion_time_s=motion_time_s)

    def to_camera(self, points_odo):
        return np.asarray(points_odo, np.float64) @ self.R_cw.T + self.t_cw

    def to_odo(self, points_cam):
        return np.asarray(points_cam, np.float64) @ self.T_odo_camera[:3, :3].T + self.T_odo_camera[:3, 3]

    def back_project(self, level, rows, cols, depth):
        fx, fy, cx, cy = self.K[0]
        s = float(2 ** level)
        u0, v0 = (cols + .5) * s - .5, (rows + .5) * s - .5
        return np.stack(((u0 - cx) / fx * depth, (v0 - cy) / fy * depth, depth), axis=-1)


class _Slab:
    """Stacked pyramids, one slot per frame depth, shared by the banks of one lineage so that a new bank copies only
    its new frames (the first pass re-stacked every frame per bank: 2 ms for 32, 4.8 ms for 96 frames). Every write
    bumps the slot's version; a stack whose slots were rewritten since it was built rebuilds privately."""

    def __init__(self, template):
        self.size, self.K, self.planes = template.size, template.K, template.planes
        self.f1_min, self.f0_min = template.f1_min, template.f0_min
        self.shapes = [None] + [template.vmin[k].shape for k in range(1, LMAX + 1)]
        self.capacity = 0
        self.vmin, self.vmax, self.unk, self.dyn = [None] * (LMAX + 1), [None] * (LMAX + 1), [None] * (LMAX + 1), None
        self.owner = []
        self.version = np.zeros(0, np.int64)
        self.used = np.zeros(0, np.int64)
        self.where = {}
        self.tick = 0

    def compatible(self, pyr):
        return pyr.size == self.size and np.array_equal(pyr.K[0], self.K[0])

    def _grow(self, capacity):
        old = self.capacity
        for k in range(1, LMAX + 1):
            v = np.empty((capacity,) + self.shapes[k], np.float32)
            x = np.empty((capacity,) + self.shapes[k], np.float32)
            u = np.empty((capacity,) + self.shapes[k], bool)
            if old:
                v[:old], x[:old], u[:old] = self.vmin[k], self.vmax[k], self.unk[k]
            self.vmin[k], self.vmax[k], self.unk[k] = v, x, u
            if self.dyn is not None:
                d = np.zeros((capacity,) + self.shapes[k], bool)
                d[:old] = self.dyn[k]
                self.dyn[k] = d
        self.owner += [None] * (capacity - old)
        self.version = np.concatenate((self.version, np.zeros(capacity - old, np.int64)))
        self.used = np.concatenate((self.used, np.full(capacity - old, -1, np.int64)))
        self.capacity = capacity

    def _write(self, s, pyr):
        for k in range(1, LMAX + 1):
            self.vmin[k][s], self.vmax[k][s], self.unk[k][s] = pyr.vmin[k], pyr.vmax[k], pyr.unk[k]
            if self.dyn is not None:
                self.dyn[k][s] = pyr.dyn[k] if pyr.dyn is not None else False

    def slots_for(self, pyramids):
        self.tick += 1
        slots = np.empty(len(pyramids), np.int64)
        missing = []
        for i, pyr in enumerate(pyramids):
            s = self.where.get(id(pyr))
            if s is not None and self.owner[s] is pyr:
                slots[i] = s
                self.used[s] = self.tick
            else:
                missing.append(i)
        if not missing:
            return slots
        if self.dyn is None and any(pyramids[i].dyn is not None for i in missing):
            self.dyn = [None] + [np.zeros((self.capacity,) + self.shapes[k], bool) for k in range(1, LMAX + 1)]
            for s, pyr in enumerate(self.owner):
                if pyr is not None and pyr.dyn is not None:
                    for k in range(1, LMAX + 1):
                        self.dyn[k][s] = pyr.dyn[k]
        free = np.flatnonzero(self.used != self.tick)
        if len(free) < len(missing):
            self._grow(max(2 * self.capacity, self.capacity + len(missing) - len(free)) + 8)
            free = np.flatnonzero(self.used != self.tick)
        free = free[np.argsort(self.used[free], kind='stable')]            # least recently used first
        for i, s in zip(missing, free[:len(missing)]):
            pyr = pyramids[i]
            old = self.owner[s]
            if old is not None and self.where.get(id(old)) == s:
                del self.where[id(old)]
            self._write(s, pyr)
            self.owner[s] = pyr
            self.where[id(pyr)] = s
            self.version[s] += 1
            self.used[s] = self.tick
            slots[i] = s
        return slots


class _Stack:
    """The bank's frames over the slab: pose arrays per stack-local frame index, pyramids per slab slot
    (``slot[local]``)."""

    def __init__(self, frames, slab=None):
        self.frames = tuple(frames)
        f0 = self.frames[0]
        if slab is None or not slab.compatible(f0.pyr):
            slab = _Slab(f0.pyr)
        for f in self.frames[1:]:
            if not slab.compatible(f.pyr):
                raise C.ReactiveContractError('geometry', 'bank frames with different prepared intrinsics')
        self.slab = slab
        self.slot = slab.slots_for([f.pyr for f in self.frames])
        self.versions = slab.version[self.slot].copy()
        self.K, self.size, self.planes = slab.K, slab.size, slab.planes
        self.f1_min, self.f0_min = slab.f1_min, slab.f0_min
        self.R_cw = np.stack([f.R_cw for f in self.frames])
        self.t_cw = np.stack([f.t_cw for f in self.frames])
        self.R_wc = np.stack([f.T_odo_camera[:3, :3] for f in self.frames])
        self.t_wc = np.stack([f.T_odo_camera[:3, 3] for f in self.frames])
        self.tau = np.array([f.tau for f in self.frames])
        mt = [f.mtime for f in self.frames]
        self.has_mtime = all(m is not None for m in mt)          # motion time (odometry REST_*) on every frame
        self.mtime = np.array([self.tau[i] if m is None else m for i, m in enumerate(mt)])
        self.sigma_v = np.array([f.sigma_v for f in self.frames])
        self.sigma_a = np.array([f.sigma_a for f in self.frames])
        self.e = np.array([f.shape_margin for f in self.frames])
        self.occupancy_only = np.array([f.occupancy_only for f in self.frames])

    @property
    def vmin(self):
        return self.slab.vmin

    @property
    def vmax(self):
        return self.slab.vmax

    @property
    def unk(self):
        return self.slab.unk

    @property
    def dyn(self):
        return self.slab.dyn

    def valid(self):
        return bool(np.array_equal(self.slab.version[self.slot], self.versions))

    back_project = BankFrame.back_project


def _sphere_bbox(K, x, y, z, r):
    """Exact prepared-pixel bounding box of spheres entirely in front of the camera (z > r)."""
    fx, fy, cx, cy = K
    rx, ry = np.hypot(x, z), np.hypot(y, z)
    hx = np.arcsin(np.clip(r / rx, 0., 1.))
    hy = np.arcsin(np.clip(r / ry, 0., 1.))
    tx, ty = np.arctan2(x, z), np.arctan2(y, z)
    return (fx * np.tan(tx - hx) + cx, fx * np.tan(tx + hx) + cx, fy * np.tan(ty - hy) + cy, fy * np.tan(ty + hy) + cy)


def _axis_range(a, z, r, zm):
    """Range of A / Z over the disk (centre (a, z), radius r) intersected with Z >= zm (vectorized): the extremes
    lie at the tangent points from the origin (when in the half-plane) or at the chord endpoints on Z = zm."""
    lo, hi = np.full(len(a), np.inf), np.full(len(a), -np.inf)
    dz = zm - z
    chord = np.abs(dz) <= r
    half = np.sqrt(np.maximum(r * r - dz * dz, 0.))
    for value in ((a - half) / zm, (a + half) / zm):
        lo = np.where(chord, np.minimum(lo, value), lo)
        hi = np.where(chord, np.maximum(hi, value), hi)
    rho = np.hypot(a, z)
    outside = rho > r
    th = np.arctan2(a, z)
    hs = np.arcsin(np.clip(r / np.maximum(rho, 1e-12), 0., 1.))
    length = np.sqrt(np.maximum(rho * rho - r * r, 0.))
    for sign in (-1., 1.):
        ang = th + sign * hs
        cz = np.cos(ang)
        valid = outside & (cz > 1e-9) & (length * cz >= zm - 1e-12)
        value = np.tan(np.where(valid, ang, 0.))
        lo = np.where(valid, np.minimum(lo, value), lo)
        hi = np.where(valid, np.maximum(hi, value), hi)
    return lo, hi


def _sphere_bbox_clipped(K, x, y, z, r, zm):
    """Prepared-pixel bounding box of the part of each sphere in front of the plane Z = zm (exact; equal to
    ``_sphere_bbox`` when z - r >= zm). Empty spheres (z + r < zm) give an empty box."""
    fx, fy, cx, cy = K
    ulo, uhi = _axis_range(x, z, r, zm)
    vlo, vhi = _axis_range(y, z, r, zm)
    return fx * ulo + cx, fx * uhi + cx, fy * vlo + cy, fy * vhi + cy


def _clip_box(frame, box):
    w, h = frame.size
    u_lo, u_hi, v_lo, v_hi = box
    inside = (u_lo >= -.5) & (u_hi < w - .5) & (v_lo >= -.5) & (v_hi < h - .5)
    lim = 1e-6
    clipped = (np.clip(u_lo, -.5, w - .5 - lim), np.clip(u_hi, -.5, w - .5 - lim),
               np.clip(v_lo, -.5, h - .5 - lim), np.clip(v_hi, -.5, h - .5 - lim))
    empty = (u_hi < -.5) | (u_lo >= w - .5) | (v_hi < -.5) | (v_lo >= h - .5)
    return inside, empty, clipped


def _window(frame, box, max_px, *, want_points=False, fidx=None, want_max=False):
    """Conservative window query: for each box (prepared px, clipped to the image) the finest level whose pixels
    cover it in <= max_px x max_px, then (valid min, any unknown, level[, valid max with ``want_max``]) or, with
    ``want_points``, the gathered (idx, level, rows, cols, values) for point tests. The max_px x max_px index grid is
    clamped to the box's last row / column, so cells beyond the box repeat in-box blocks (min, max, any and the
    first nearest point are unchanged; no masks). ``frame`` is a BankFrame, or a ``_Stack`` with ``fidx`` the slab
    slot of each box."""
    u_lo, u_hi, v_lo, v_hi = box
    n = len(u_lo)
    span = np.maximum(np.maximum(u_hi - u_lo, v_hi - v_lo), 1e-9)
    level = np.clip(np.ceil(np.log2(span / max(max_px - 1, 1))), 1, LMAX).astype(np.int64)
    vmin = np.full(n, np.inf)
    vmax = np.full(n, -np.inf) if want_max else None
    unknown = np.zeros(n, bool)
    gathered = []
    offs = np.arange(max_px)
    for lev in np.unique(level):
        idx = np.flatnonzero(level == lev)
        s = float(2 ** lev)
        rows_l, cols_l = frame.vmin[lev].shape[-2:]
        c0 = np.clip(np.floor((u_lo[idx] + .5) / s), 0, cols_l - 1).astype(np.int64)
        c1 = np.clip(np.floor((u_hi[idx] + .5) / s), 0, cols_l - 1).astype(np.int64)
        r0 = np.clip(np.floor((v_lo[idx] + .5) / s), 0, rows_l - 1).astype(np.int64)
        r1 = np.clip(np.floor((v_hi[idx] + .5) / s), 0, rows_l - 1).astype(np.int64)
        cols = np.minimum(c0[:, None] + offs, c1[:, None])
        rows = np.minimum(r0[:, None] + offs, r1[:, None])
        rr, cc = rows[:, :, None], cols[:, None, :]
        # one linear index per window cell into the level's flat (slot, row, col) view: np.take gathers
        lin = rr * cols_l + cc
        if fidx is not None:
            lin = lin + (fidx[idx] * (rows_l * cols_l))[:, None, None]
        values = frame.vmin[lev].reshape(-1).take(lin)
        if want_points:
            shape = values.shape
            gathered.append((idx, lev, np.broadcast_to(rr, shape), np.broadcast_to(cc, shape), values))
            continue
        m = len(idx)
        vmin[idx] = values.reshape(m, -1).min(axis=1)
        unknown[idx] = frame.unk[lev].reshape(-1).take(lin).reshape(m, -1).any(axis=1)
        if want_max:
            vmax[idx] = frame.vmax[lev].reshape(-1).take(lin).reshape(m, -1).max(axis=1)
    if want_points:
        return gathered
    return (vmin, unknown, level, vmax) if want_max else (vmin, unknown, level)


# ---------------------------------------------------------------------------------------------
# Per-pair verdicts (integer codes)
# ---------------------------------------------------------------------------------------------

def _fibonacci_directions(n):
    i = np.arange(n) + .5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** .5) * i
    return np.column_stack((np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)))


_GRIDS = {}


def _lattice_grid(spacing, radius):
    """Lattice offsets (multiples of ``spacing``) of the cube covering ``radius`` and their norms (cached)."""
    n = int(math.ceil(radius / spacing))
    key = (float(spacing), n)
    if key not in _GRIDS:
        g = np.arange(-n, n + 1) * spacing
        o = np.stack(np.meshgrid(g, g, g, indexing='ij'), axis=-1).reshape(-1, 3)
        _GRIDS[key] = (o, np.linalg.norm(o, axis=1))
    return _GRIDS[key]


def _occ_points(frame, p_cam, r_occ, body_cam, r_exempt, params, fidx=None):
    """OCC test: an observed surface point within r_occ (+ lateral quantization) of each sample centre, points inside
    the current-body exemption (``body_cam`` one row per pair, radius ``r_exempt`` per pair) excepted. Returns (occ
    mask, hit points camera, dynamic mask)."""
    n = len(p_cam)
    x, y, z = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]
    zm = params.min_view_depth_m
    behind = z + r_occ <= zm
    front = z - r_occ >= zm                     # _sphere_bbox_clipped equals _sphere_bbox there (exact)
    box = [np.zeros(n) for _ in range(4)]
    if front.any():
        for b, v in zip(box, _sphere_bbox(frame.K[0], x[front], y[front], z[front], r_occ[front])):
            b[front] = v
    cross = ~front & ~behind
    if cross.any():
        with np.errstate(divide='ignore', invalid='ignore'):
            for b, v in zip(box, _sphere_bbox_clipped(frame.K[0], x[cross], y[cross], z[cross], r_occ[cross], zm)):
                b[cross] = v
    _, empty, clipped = _clip_box(frame, tuple(box))
    occ = np.zeros(n, bool)
    hits = np.full((n, 3), np.nan)
    dyn = np.zeros(n, bool)
    live = ~(behind | empty)
    if not live.any():
        return occ, hits, dyn
    sub = tuple(c[live] for c in clipped)
    live_idx = np.flatnonzero(live)
    sub_fidx = None if fidx is None else fidx[live]
    fx, fy, cx, cy = frame.K[0]
    for idx, lev, rr, cc, values in _window(frame, sub, params.occ_window_px, want_points=True, fidx=sub_fidx):
        m = len(idx)
        rows, cols = rr.reshape(m, -1), cc.reshape(m, -1)
        vals = values.reshape(m, -1)
        msk = np.isfinite(vals)
        depth = np.where(msk, vals, 0.)
        s = float(2 ** lev)
        X = ((cols + .5) * s - .5 - cx) / fx * depth                          # level block-centre rays at depth
        Y = ((rows + .5) * s - .5 - cy) / fy * depth
        tol = s * math.sqrt(2.) / 2. / min(fx, fy) * depth
        gi = live_idx[idx]
        pc = p_cam[gi]
        d2 = (X - pc[:, :1]) ** 2 + (Y - pc[:, 1:2]) ** 2 + (depth - pc[:, 2:3]) ** 2
        reach = r_occ[gi][:, None] + tol
        ok = msk & (d2 <= reach * reach)
        if body_cam is not None and ok.any():
            bc = body_cam[gi]
            b2 = (X - bc[:, :1]) ** 2 + (Y - bc[:, 1:2]) ** 2 + (depth - bc[:, 2:3]) ** 2
            inner = np.maximum(r_exempt[gi][:, None] - tol, 0.)
            ok &= ~(b2 <= inner * inner)                                        # point (with its tolerance) exempt
        any_ok = ok.any(axis=1)
        if not any_ok.any():
            continue
        a = np.argmin(np.where(ok, d2, np.inf), axis=1)
        sel = np.flatnonzero(any_ok)
        occ[gi[sel]] = True
        hits[gi[sel]] = np.column_stack((X[sel, a[sel]], Y[sel, a[sel]], depth[sel, a[sel]]))
        if frame.dyn is not None:
            key = (rows[sel, a[sel]], cols[sel, a[sel]])
            dyn[gi[sel]] = frame.dyn[lev][key if fidx is None else (sub_fidx[idx][sel],) + key]
    return occ, hits, dyn


def _near_codes(stack, p, rf, body, r_ex, slots, e, params, directions):
    """Near regime, vectorised over pairs: the shell probe (a non-exempt boundary point outside the view or behind
    the near plane means no coverage), then the lattice cells over each surviving sphere (cells fully inside the
    exemption excluded) tested on their footprints' conservative minimum."""
    m = len(p)
    out = np.full(m, _UNOBS, np.uint8)
    zm = params.min_view_depth_m
    planes = stack.planes
    # pre-probe (exact for the verdict): each sphere's extreme point beyond each border plane and the near plane;
    # one outside the view and not exempt means no coverage (the lattice stage would refuse the cell holding it)
    extreme = np.concatenate((-planes, [[0., 0., -1.]]))
    ext = p[:, None, :] + rf[:, None, None] * extreme[None]
    out_ext = np.concatenate((np.einsum('mki,ki->mk', ext[:, :4], planes) < 0, ext[:, 4:, 2] < zm), axis=1)
    if body is not None:
        out_ext &= np.linalg.norm(ext - body[:, None, :], axis=-1) > r_ex[:, None]
    keep = np.flatnonzero(~out_ext.any(axis=1))
    if not len(keep):
        return out
    probe = p[keep, None, :] + rf[keep, None, None] * directions[None]
    bad = (probe[..., 2] < zm) | np.any(probe @ planes.T < 0, axis=-1)
    if body is not None:
        bad &= np.linalg.norm(probe - body[keep, None, :], axis=-1) > r_ex[keep, None]
    alive = keep[~bad.any(axis=1)]
    if not len(alive):
        return out
    H = params.lattice_m * math.sqrt(3.) / 2.                 # bounding radius of a lattice cell
    pa, ra = p[alive], rf[alive]
    grid, gnorm = _lattice_grid(params.lattice_m, float(ra.max()) + H)
    seg, gk = np.nonzero(gnorm[None, :] <= (ra + H)[:, None])
    cells = pa[seg] + grid[gk]
    if body is not None:
        keep = np.linalg.norm(cells - body[alive][seg], axis=1) + H > r_ex[alive][seg]
        seg, cells = seg[keep], cells[keep]
    A = len(alive)
    count = np.bincount(seg, minlength=A)
    result = np.full(A, _UNOBS, np.uint8)
    result[count == 0] = _FREE                                  # the whole sphere lies in the exemption
    if len(seg):
        zc = cells[:, 2]
        bad_cell = (zc - H < zm) | np.any(cells @ planes.T < H, axis=1)
        failed = np.bincount(seg, weights=bad_cell.astype(np.float64), minlength=A) > 0
        ok = ~failed[seg]
        if ok.any():
            cs, sg = cells[ok], seg[ok]
            box = _sphere_bbox(stack.K[0], cs[:, 0], cs[:, 1], cs[:, 2], np.full(len(cs), H))
            inside, _, clipped = _clip_box(stack, box)
            failed |= np.bincount(sg, weights=(~inside).astype(np.float64), minlength=A) > 0
            ok2 = ~failed[sg]
            if ok2.any():
                c2, s2 = cs[ok2], sg[ok2]
                vmin, unk, _ = _window(stack, tuple(c[ok2] for c in clipped), params.cell_window_px,
                                       fidx=slots[alive][s2])
                z2 = c2[:, 2]
                occl = np.bincount(s2, weights=(vmin < z2 - H).astype(np.float64), minlength=A) > 0
                inval = np.bincount(s2, weights=unk.astype(np.float64), minlength=A) > 0
                free = z2 + H + z2 * e[alive][s2] < vmin
                notfree = np.bincount(s2, weights=(~free).astype(np.float64), minlength=A) > 0
                done = (count > 0) & ~failed
                res = np.where(occl, _OCCLUDED, np.where(inval, _INVALID, np.where(notfree, _MARGIN, _FREE)))
                result[done] = res[done]
    out[alive] = result
    return out


def _pair_codes(stack, fi, P, times, ctx, params, directions, free_only=None):
    """Verdict codes of (frame fi[n] (stack-local index), sample n) pairs: (codes uint8, hit points odo, r_occ, near
    mask). The same three-way rules as the first pass's per-frame evaluation; see the module docstring for the exact
    OCC pretest."""
    n = len(P)
    codes = np.full(n, _UNOBS, np.uint8)
    hits_all = np.full((n, 3), np.nan)
    near_all = np.zeros(n, bool)
    if not n:
        return codes, hits_all, np.zeros(0), near_all
    R_cw = stack.R_cw[fi]
    p_all = np.einsum('nij,nj->ni', R_cw, P) + stack.t_cw[fi]
    tau = stack.tau[fi]
    sigma_v = np.maximum(stack.sigma_v[fi], float(ctx.anchor_sigma_v_m_s))
    sigma_a = stack.sigma_a[fi]
    dt = np.abs(tau - float(ctx.anchor_time_s))
    s_t = frame_sigma_t(motion_offset(stack, fi, ctx.anchor_time_s), sigma_v, sigma_a, params)
    s_r = params.gyro_noise_density * np.sqrt(dt) + params.sigma_R_rate * dt
    z_all = p_all[:, 2]
    zz = np.maximum(z_all, 0.)
    quant = zz * (math.sqrt(2.) / (2. * stack.f1_min)) if params.quantization else 0.
    r_occ_all = params.body_radius_m + params.confidence_k * s_t + params.rotation_k * s_r * zz + quant
    if params.v_dyn_m_s:
        r_free_all = r_occ_all + params.v_dyn_m_s * np.maximum(0., np.asarray(times, np.float64) - tau)
    else:
        r_free_all = r_occ_all
    zm = params.min_view_depth_m
    # spheres that miss the view frustum (behind the near plane or beyond a border plane) see nothing: UNOBSERVED
    seen = (z_all + r_free_all > zm) & np.all(p_all @ stack.planes.T > -r_free_all[:, None], axis=1)
    if params.max_frame_sigma_t_m is not None:
        seen &= s_t <= params.max_frame_sigma_t_m
    sel = np.flatnonzero(seen)
    if not len(sel):
        return codes, hits_all, r_occ_all, near_all
    p, ro, rf = p_all[sel], r_occ_all[sel], r_free_all[sel]
    f_loc = fi[sel]
    slots = stack.slot[f_loc]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    body = r_ex = None
    if ctx.body_center_odo is not None:
        c = np.asarray(ctx.body_center_odo, np.float64)
        body = np.einsum('nij,j->ni', R_cw[sel], c) + stack.t_cw[f_loc]
        dmb = motion_offset(stack, f_loc, ctx.now_s)
        r_ex = np.maximum(params.body_radius_m - params.confidence_k * frame_sigma_t(dmb, sigma_v[sel], sigma_a[sel],
                                                                                     params), 0.)
    m = len(sel)
    far = z - rf >= params.near_gap_m
    near = ~far
    box = [np.zeros(m) for _ in range(4)]
    K0 = stack.K[0]
    if far.any():
        for b, v in zip(box, _sphere_bbox(K0, x[far], y[far], z[far], rf[far])):
            b[far] = v
    if near.any():
        with np.errstate(divide='ignore', invalid='ignore'):
            for b, v in zip(box, _sphere_bbox_clipped(K0, x[near], y[near], z[near], rf[near], zm)):
                b[near] = v
    inside, empty, clipped = _clip_box(stack, tuple(box))
    vis = ~empty
    vmin8 = np.full(m, np.inf)
    vmax8 = np.full(m, -np.inf)
    unk8 = np.zeros(m, bool)
    lev8 = np.ones(m, np.int64)
    vi = np.flatnonzero(vis)
    if len(vi):
        v8, u8, l8, x8 = _window(stack, tuple(c[vi] for c in clipped), params.free_window_px, fidx=slots[vi],
                                 want_max=True)
        vmin8[vi], unk8[vi], lev8[vi], vmax8[vi] = v8, u8, l8, x8
    # OCC pretest (exact): the 8 x 8 window over the R_free footprint covers every block of the OCC window at an
    # equal or coarser level, so each OCC block point has depth vmin8 <= D <= vmax8 and lateral tolerance <= c8 D;
    # its distance to the centre is at least |D - z|, so it can be within reach R_occ + c8 D only if
    # D (1 - c8) <= z + R_occ (not all farther) and D (1 + c8) >= z - R_occ (not all nearer: an occluded sphere).
    c8 = np.exp2(lev8) * _SQRT1_2 / stack.f0_min
    cand = vis & ((c8 >= 1.) | (vmin8 * (1. - c8) <= z + ro + 1e-9)) & (vmax8 * (1. + c8) >= z - ro - 1e-9)
    if free_only is not None:
        # a free-only (retained) pair's OCC verdict is discarded by the caller; FREE never needs the OCC test (far:
        # z + R_free + z e < vmin8 excludes every surface point within R_occ <= R_free; near: _near_codes)
        cand &= ~free_only[sel]
    occ = np.zeros(m, bool)
    dyn = np.zeros(m, bool)
    hits = np.full((m, 3), np.nan)
    ci = np.flatnonzero(cand)
    if len(ci):
        o, h, d = _occ_points(stack, p[ci], ro[ci], None if body is None else body[ci],
                              None if r_ex is None else r_ex[ci], params, fidx=slots[ci])
        occ[ci], hits[ci], dyn[ci] = o, h, d
    st = np.full(m, _UNOBS, np.uint8)
    e = stack.e[f_loc]
    fr = far & vis & ~occ
    if fr.any():
        zf, vf, uf, full = z[fr], vmin8[fr], unk8[fr], inside[fr]
        s = np.full(len(zf), _MARGIN, np.uint8)
        s[~full] = _UNOBS
        occluded = vf < zf - ro[fr]
        s[occluded] = _OCCLUDED
        s[uf & ~occluded] = _INVALID
        s[full & ~uf & (zf + rf[fr] + zf * e[fr] < vf)] = _FREE
        st[fr] = s
    rest = near & ~occ
    if rest.any():
        ni = np.flatnonzero(rest)
        st[ni] = _near_codes(stack, p[ni], rf[ni], None if body is None else body[ni],
                             None if r_ex is None else r_ex[ni], slots[ni], e[ni], params, directions)
    if occ.any():
        st[occ] = np.where(dyn[occ], _DYN, _OCC)
        o = np.flatnonzero(occ)
        hits_all[sel[o]] = np.einsum('nij,nj->ni', stack.R_wc[f_loc[o]], hits[o]) + stack.t_wc[f_loc[o]]
    codes[sel] = st
    near_all[sel] = rest
    return codes, hits_all, r_occ_all, near_all


def frame_verdicts(frame, points_odo, times_s, ctx, params, *, lattice=None, directions=None):
    """Per-sample verdict of one frame: (states (object array), hit points odo, dynamic mask, r_occ, near mask).
    ``lattice`` is accepted for compatibility (the lattice spacing is ``params.lattice_m``)."""
    directions = _fibonacci_directions(params.shell_probe_directions) if directions is None else directions
    P = np.asarray(points_odo, np.float64).reshape(-1, 3)
    times = np.broadcast_to(np.asarray(times_s, np.float64), (len(P),))
    codes, hits, r_occ, near = _pair_codes(_Stack([frame]), np.zeros(len(P), np.int64), P, times, ctx, params,
                                           directions)
    return _NAMES[codes], hits, codes == _DYN, r_occ, near


# ---------------------------------------------------------------------------------------------
# Certification over the bank (5.3, 6.1)
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Certification:
    states: tuple
    arc_m: np.ndarray
    d_cert_m: float
    first_uncertified: object          # index or None
    first_uncertified_state: object
    first_blocking: object             # index of the first OCC / DYNAMIC sample or None
    hits_odo: np.ndarray               # newest covering OCC hit per sample (nan otherwise)
    covering: tuple                    # per sample: ((revision, state), ...) newest first, up to the needed count
    occupancy_only_denied: tuple       # per sample: FREE denied by an OCC-only covering frame
    frames_available: int              # fresh + retained frames usable at the query time
    frames_used: int
    newest_age_s: object
    radius_m: dict
    near_evaluations: int
    wall_s: float
    status: str = 'ok'                 # 'ok' | 'unavailable' (no fresh frame: no certification, rerun 1)
    exempt_samples: int = 0
    retained_available: int = 0        # decision-8 memory frames usable at the query time
    memory_frames_used: int = 0        # of frames_used, retained (not fresh) frames
    pairs_evaluated: int = 0
    setup_source: tuple = ()
    continuity_samples: int = 0        # near samples certified by cells + local continuity (S3)
    continuity_cells: int = 0          # of their cells, admitted by the declared local continuity assumption
    continuity_stop: object = None     # where the near-continuity run stopped and why (receipts)

    def counts(self):
        return {s: int(sum(1 for x in self.states if x == s)) for s in STATES if any(x == s for x in self.states)}

    def receipt(self):
        """Per-row material for the catalog's reactive_layer section."""
        return dict(d_cert_m=self.d_cert_m, first_uncertified=self.first_uncertified,
                    first_uncertified_state=self.first_uncertified_state, first_blocking=self.first_blocking,
                    counts=self.counts(), frames_available=self.frames_available, frames_used=self.frames_used,
                    newest_age_s=self.newest_age_s, radius_m=self.radius_m, near_evaluations=self.near_evaluations,
                    wall_s=self.wall_s, status=self.status, exempt_samples=self.exempt_samples,
                    retained_available=self.retained_available, memory_frames_used=self.memory_frames_used,
                    pairs_evaluated=self.pairs_evaluated, setup_source=dict(self.setup_source),
                    continuity_samples=self.continuity_samples, continuity_cells=self.continuity_cells,
                    continuity_stop=self.continuity_stop)


def arc_length(points):
    points = np.asarray(points, np.float64)
    if len(points) < 2:
        return np.zeros(len(points))
    return np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))


def densify(points, times, step_m=.05):
    """Positions (and times) at most step_m apart along the polyline (the executed prefix densified, 6.1)."""
    points, times = np.asarray(points, np.float64), np.asarray(times, np.float64)
    if len(points) < 2:
        return points[:1].copy(), times[:1].copy()
    a, b = points[:-1], points[1:]
    n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / step_m).astype(np.int64))
    seg = np.repeat(np.arange(len(n)), n)
    j = np.arange(len(seg)) - np.repeat(np.cumsum(n) - n, n) + 1
    f = j / n[seg]
    out_p = a[seg] + (b - a)[seg] * f[:, None]
    out_t = times[:-1][seg] + (times[1:] - times[:-1])[seg] * f
    return np.vstack((points[:1], out_p)), np.concatenate((times[:1], out_t))


def _absorb(S, Hh, group, idx, cov_code, cov_frame, cnt, report, hits, done, n_free, confirm, L):
    """Newest-first update of the undecided samples ``idx`` with one chunk's codes S (frames x samples), vectorised;
    equal to absorbing the frames one by one (5.3): covering entries are recorded until the sample is decided (n_free
    entries after a FREE first, ``confirm`` after a blocking first, or a non-FREE covering entry after a FREE first)."""
    Cv = _IS_COVERING[S]
    if Cv.any():
        slot = cnt[idx][None, :] + np.cumsum(Cv, axis=0) - 1
        g, m = np.nonzero(Cv & (slot < L))
        k, sl = idx[m], slot[g, m]
        cov_code[k, sl] = S[g, m]
        cov_frame[k, sl] = group[g]
        first = (sl == 0) & _IS_BLOCKING[S[g, m]]
        hits[k[first]] = Hh[g[first], m[first]]
    inf = _IS_REPORT[S]
    upd = (report[idx] < 0) & inf.any(axis=0)
    if upd.any():
        cols = np.flatnonzero(upd)
        report[idx[cols]] = S[np.argmax(inf[:, cols], axis=0), cols]
    cc = cov_code[idx]
    first = cc[:, 0]
    has = first >= 0
    blocking = has & _IS_BLOCKING[np.maximum(first, 0)]
    need = np.where(blocking, confirm, n_free)
    filled = cc >= 0
    nonfree = filled & (cc != _FREE)
    nonfree[:, 0] = False
    stop = has & (first == _FREE) & nonfree.any(axis=1)
    keep = np.where(stop, np.minimum(np.argmax(nonfree, axis=1) + 1, need), need)
    drop = filled & (np.arange(L)[None, :] >= keep[:, None])
    if drop.any():
        r, c = np.nonzero(drop)
        cov_code[idx[r], c] = -1
        cov_frame[idx[r], c] = -1
    n_filled = filled.sum(axis=1) - drop.sum(axis=1)
    cnt[idx] = n_filled
    done[idx] |= has & ((n_filled >= need) | stop)


class SpatialMemory:
    """Decision 8: position-indexed bounded memory of observed space. One retained frame per
    (0.5 m cell of the camera centre in odo, 45 deg bin of the optical-axis azimuth about ``up_odo``); a newer frame
    replaces the key's frame (newest wins), a newer pose revision of the same frame refreshes it (also when it moves
    to another key), and beyond ``memory_frames`` (64) the frame with the oldest measurement is evicted. Nothing
    expires by time. Frames of another stream instance (another odo frame) reset the memory; camera-relative
    (pre-metric) frames are never retained. The memory never decides a verdict: retained frames enter the bank's
    queries like any frame (their R_j grows with their sigma_t)."""

    def __init__(self, params=None, *, up_odo=None):
        self.params = params or LayerParams()
        self.up_source = 'odo_minus_y_declared' if up_odo is None else 'given'
        up = np.array([0., -1., 0.]) if up_odo is None else np.asarray(up_odo, np.float64)
        n = float(np.linalg.norm(up))
        if not (math.isfinite(n) and n > 0):
            raise ValueError('up_odo must be a finite non-zero vector')
        self.up = up / n
        self._e1, self._e2 = _horizontal_basis(self.up)
        self._entries = {}          # key -> BankFrame
        self._key_of = {}           # revision -> key
        self.instance = None
        self.counts = dict(inserted=0, replaced=0, refreshed=0, moved=0, evicted=0, superseded=0, resets=0)

    def __len__(self):
        return len(self._entries)

    def key(self, frame):
        p = self.params
        cell = tuple(int(c) for c in np.floor(frame.center / p.memory_cell_m))
        axis = frame.T_odo_camera[:3, 2]
        azimuth = math.atan2(float(axis @ self._e2), float(axis @ self._e1))
        heading = int(math.floor((azimuth + math.pi) / (2. * math.pi) * p.memory_heading_bins)) % p.memory_heading_bins
        return cell + (heading,)

    def clear(self):
        self._entries.clear()
        self._key_of.clear()

    def update(self, frames, *, instance=None):
        """Insert validated frames (any order). Returns the counts of this update."""
        before = dict(self.counts)
        if instance is not None and instance != self.instance:
            if self.instance is not None:
                self.clear()
                self.counts['resets'] += 1
            self.instance = instance
        for f in sorted(frames, key=lambda f: (f.revision, f.pose_revision)):
            if f.pose_kind != POSE_KIND_ODO:
                continue
            k = self.key(f)
            prev = self._key_of.get(f.revision)
            if prev is not None:
                cur = self._entries.get(prev)
                if cur is not None and cur.revision == f.revision:
                    if f.pose_revision < cur.pose_revision or (f.pose_revision == cur.pose_revision and prev == k):
                        continue
                    if prev == k:
                        self._entries[k] = f
                        self.counts['refreshed'] += 1
                        continue
                    del self._entries[prev]
                    del self._key_of[f.revision]
                    self.counts['moved'] += 1
            old = self._entries.get(k)
            if old is not None and old.revision > f.revision:
                self.counts['superseded'] += 1          # a newer frame already holds the key
                continue
            if old is not None:
                self._key_of.pop(old.revision, None)
                self.counts['replaced'] += 1
            else:
                self.counts['inserted'] += 1
            self._entries[k] = f
            self._key_of[f.revision] = k
        cap = self.params.memory_frames
        if len(self._entries) > cap:
            order = sorted(self._entries.items(), key=lambda kv: (kv[1].tau, kv[1].revision))
            for k, f in order[:len(self._entries) - cap]:
                del self._entries[k]
                self._key_of.pop(f.revision, None)
                self.counts['evicted'] += 1
        return {name: self.counts[name] - before[name] for name in self.counts}

    @property
    def frames(self):
        """Retained frames, oldest revision first."""
        return tuple(sorted(self._entries.values(), key=lambda f: f.revision))

    def snapshot(self):
        return tuple((f.revision, f.pose_revision) for f in self.frames)

    def receipt(self):
        return dict(policy=MEMORY_POLICY, frames=len(self._entries), up_source=self.up_source,
                    cell_m=self.params.memory_cell_m, heading_bins=self.params.memory_heading_bins,
                    cap=self.params.memory_frames, counts=dict(self.counts))


class FrameBank:
    """The newest <= 32 metric frames (oldest first) of one pinned decision or of the child's own ring, plus the
    decision-8 memory's retained frames when ``memory`` is given (``retained``; default None = the first-pass bank).
    ``previous``: the lineage's previous bank (its pyramid slab is reused). Camera-relative (pre-metric) frames never
    enter certification; they are kept as ``camera_relative`` for ``takeoff_query``."""

    def __init__(self, frames, *, params=None, pinned=None, memory=None, previous=None):
        self.params = params or LayerParams()
        frames = sorted(frames, key=lambda f: f.revision)
        self.camera_relative = tuple(f for f in frames if f.pose_kind == POSE_KIND_CAMERA_RELATIVE)
        metric = [f for f in frames if f.pose_kind == POSE_KIND_ODO]
        if metric:
            newest = metric[-1].tau
            metric = [f for f in metric if newest - f.tau <= self.params.bank_window_s + 1e-9]
        self.frames = tuple(metric[-self.params.bank_frames:])
        self.pinned = pinned
        self.memory = memory
        head = self.frames[-1].revision if self.frames else 0
        if pinned is not None:
            head = max(head, int(pinned.head_revision))
        window = {f.revision: f for f in self.frames}
        self.retained = () if memory is None else tuple(window.get(f.revision, f) for f in memory.frames
                                                         if f.revision <= head)
        union = dict(window)
        for f in self.retained:
            union.setdefault(f.revision, f)
        self.all_frames = tuple(union[r] for r in sorted(union))
        self._index = {f.revision: i for i, f in enumerate(self.all_frames)}
        self._slab = None if previous is None else previous._slab
        self._stack = None
        self._directions = _fibonacci_directions(self.params.shell_probe_directions)
        self._cells = {}

    @property
    def stack(self):
        if not self.all_frames:
            return None
        if self._stack is None or not self._stack.valid():
            slab = self._slab if self._stack is None else None          # rewritten lineage slab: rebuild privately
            self._stack = _Stack(self.all_frames, slab=slab)
            if self.params.sigma_t_time != 'motion_v1':
                self._stack.has_mtime = False          # elapsed_v0: the field is ignored
            self._slab = self._stack.slab
        return self._stack

    @classmethod
    def from_pinned(cls, pinned, *, params=None, previous=None, dynamic=None, memory=None):
        """The JIT pin view of a contract ``PinnedBank``; BankFrames of ``previous`` are reused by exact (revision,
        pose_revision) identity, their pyramids by revision. With ``memory`` the pinned frames are first inserted
        into it (decision 8) and the bank carries its retained frames. The stack is built here (per decision), so
        ``certify`` costs only the per-row work."""
        reuse, by_rev = {}, {}
        if previous is not None:
            reuse = {(f.revision, f.pose_revision): f for f in previous.all_frames + previous.camera_relative}
            by_rev = {f.revision: f for f in previous.all_frames + previous.camera_relative}
        frames = []
        for frame in getattr(pinned, 'all_frames', pinned.frames):     # odo_v1 and pre-metric frames
            bf = reuse.get((frame.revision, frame.pose_revision))
            if bf is None:
                dyn = None if dynamic is None else dynamic.get(frame.revision)
                bf = BankFrame.from_reactive(frame, dynamic_l1=dyn, previous=None if dyn is not None else
                                             by_rev.get(frame.revision))
            frames.append(bf)
        if memory is not None:
            memory.update(frames, instance=pinned.instance)
        bank = cls(frames, params=params, pinned=pinned, memory=memory, previous=previous)
        bank.stack                                       # per-decision work: the new depths enter the slab here
        return bank

    @property
    def available(self):
        return bool(self.frames)

    @property
    def newest(self):
        return self.frames[-1] if self.frames else None

    @property
    def commit_sequence(self):
        """The pinned revision (JIT final check)."""
        return self.pinned.commit_sequence if self.pinned is not None else (self.frames[-1].revision if self.frames
                                                                              else 0)

    def snapshot(self):
        if self.pinned is not None:
            return self.pinned.snapshot()
        return (None, self.commit_sequence, tuple((f.revision, f.pose_revision) for f in self.frames))

    def memory_snapshot(self):
        """Identity of the retained frames this bank carries ((revision, pose_revision), ...)."""
        return tuple((f.revision, f.pose_revision) for f in self.retained)

    def fresh_at(self, now_s):
        """Bank frames measured by now and within the bank window at now, newest first."""
        return [f for f in reversed(self.frames) if f.tau <= now_s + 1e-9
                and now_s - f.tau <= self.params.bank_window_s + 1e-9]

    def frames_at(self, now_s):
        """Frames usable at query time now, newest first: the fresh frames and the retained frames measured by now
        (a retained frame that is also in the bank enters with the bank's pose revision)."""
        fresh = self.fresh_at(now_s)
        if not self.retained:
            return fresh
        have = {f.revision for f in fresh}
        extra = [f for f in self.retained if f.revision not in have and f.tau <= now_s + 1e-9]
        return sorted(fresh + extra, key=lambda f: f.revision, reverse=True)

    def _exempt(self, P, ctx):
        ex = np.zeros(len(P), bool)
        if len(P) and ctx.body_center_odo is not None and \
                np.linalg.norm(P[0] - np.asarray(ctx.body_center_odo, np.float64)) <= self.params.start_tolerance_m:
            same = np.linalg.norm(P - P[0], axis=1) <= 1e-6
            ex[:len(P) if same.all() else int(np.argmin(same))] = True
        return ex

    def certify(self, points_odo, times_s, ctx, *, n_free=None, confirm=None, chunk=None, min_tau_s=None,
                continuity=True):
        """Certify body-centre samples (odo) traversed at episode times ``times_s`` (6.1). Returns a
        ``Certification`` (``status`` 'unavailable' without a fresh frame). ``chunk``: a fixed chunk size instead of
        the default ``CHUNKS`` schedule (cost only)."""
        started = time.perf_counter()
        params = self.params
        n_free = params.n_free if n_free is None else int(n_free)
        confirm = 1 if confirm is None else int(confirm)
        P = np.asarray(points_odo, np.float64).reshape(-1, 3)
        T = np.array(np.broadcast_to(np.asarray(times_s, np.float64), (len(P),)))
        K = len(P)
        arc = arc_length(P)
        fresh = self.fresh_at(ctx.now_s)
        if not fresh:
            return Certification(
                states=(UNOBSERVED,) * K, arc_m=arc, d_cert_m=0., first_uncertified=0 if K else None,
                first_uncertified_state=UNOBSERVED if K else None, first_blocking=None,
                hits_odo=np.full((K, 3), np.nan), covering=((),) * K, occupancy_only_denied=(False,) * K,
                frames_available=0, frames_used=0, newest_age_s=None, radius_m={}, near_evaluations=0,
                wall_s=time.perf_counter() - started, status='unavailable', setup_source=params.setup_source)
        frames = self.frames_at(ctx.now_s)
        if min_tau_s is not None:
            # monitor new_since: only frames measured after the plan's decision (newer evidence than admission)
            frames = [f for f in frames if f.tau > float(min_tau_s) + 1e-9]
        exempt = self._exempt(P, ctx)
        L = max(n_free, confirm, 1)
        cov_code = np.full((K, L), -1, np.int16)
        cov_frame = np.full((K, L), -1, np.int64)
        cnt = np.zeros(K, np.int64)
        report = np.full(K, -1, np.int16)
        hits = np.full((K, 3), np.nan)
        oo_free = np.zeros(K, bool)          # an occupancy-only frame saw the sample clear (receipt)
        done = exempt.copy()
        stack = self.stack
        order = np.array([self._index[f.revision] for f in frames], np.int64)
        # decision 8: what was seen free on the way in stays free until a newer observation overturns it.
        # A retained (not fresh) frame therefore only promotes a sample to FREE; its other codes (OCC from an
        # inflated old sphere, occluded, margin) give no verdict, so it never turns UNOBSERVED into OCC or brakes.
        free_only = None
        if params.memory_evidence == 'free_only_v1' and len(frames) > len(fresh):
            fresh_rev = {f.revision for f in fresh}
            free_only = np.zeros(len(self.all_frames), bool)
            free_only[[self._index[f.revision] for f in frames if f.revision not in fresh_rev]] = True
        sizes = list(CHUNKS) if chunk is None else []
        pos, radii, near_evals, pairs = 0, [], 0, 0
        while pos < len(order) and not done.all():
            if chunk is not None:
                size = max(1, int(chunk))
            else:
                size = sizes.pop(0) if sizes else len(order) - pos
            group = order[pos:pos + size]
            pos += size
            idx = np.flatnonzero(~done)
            G, M = len(group), len(idx)
            fi = np.repeat(group, M)
            ki = np.tile(idx, G)
            fo = None if free_only is None else free_only[fi]
            codes, h, r, near = _pair_codes(stack, fi, P[ki], T[ki], ctx, params, self._directions, free_only=fo)
            if fo is not None:
                codes[fo & (codes != _FREE)] = _UNOBS
            if params.occupancy_only_free == 'no_evidence_v1':
                # One flight (hover: 10-55 % unscaled frames): an occupancy-only frame that sees a sample clear is no
                # evidence either way, so it does not take one of the newest-first n_free covering slots (which made
                # the sample UNCONFIRMED although FREE-capable frames saw it free); its OCC still blocks.
                # unconfirmed_v0 kept its FREE as a covering entry and downgraded the sample in _finish.
                dropped = stack.occupancy_only[fi] & (codes == _FREE)
                oo_free[ki[dropped]] = True
                codes[dropped] = _UNOBS
            near_evals += int(near.sum())
            pairs += len(fi)
            radii.append(r)
            _absorb(codes.reshape(G, M), h.reshape(G, M, 3), group, idx, cov_code, cov_frame, cnt, report, hits, done,
                    n_free, confirm, L)
        cert = self._finish(started, ctx, arc, exempt, cov_code, cov_frame, cnt, report, hits, frames, fresh, radii,
                            near_evals, pairs, n_free, oo_free=oo_free)
        if continuity and params.near_continuity_radius_m > 0 and cert.first_uncertified is not None:
            cert = self._near_continuity(cert, P, ctx, frames, n_free, started)
        return cert

    def _observed_directions(self, frames, body, ctx):
        """Local-continuity map: the nearest observed surface distance from the body per
        direction bin (10 x 10 deg), from every usable frame's level-3 depths (block minima, shrunk toward the camera
        by 1 + e and by the block's lateral half-diagonal, and by the frame's k sigma_t), then the minimum over the
        +-``continuity_angle_deg`` neighbourhood. inf where nothing was observed nearby."""
        params = self.params
        key = (tuple(np.round(np.asarray(body, np.float64), 4)), round(float(ctx.anchor_time_s), 4),
               round(float(ctx.anchor_sigma_v_m_s), 6), tuple(f.revision for f in frames))
        cache = self.__dict__.setdefault('_continuity_cache', {})
        if key in cache:                             # one map per decision (every row shares body and frames)
            return cache[key]
        nb_az, nb_el = 36, 18
        best = np.full(nb_el * nb_az, np.inf)
        most_certain = params.continuity_map == 'most_certain_v1'
        observed = []                                # most_certain_v1: (bins, values, k sigma) per frame
        h_up = h_down = -np.inf                      # overhead / underfoot continuity (odo up = -y): no evidence
        # Review (wf_b4bca2e3): continuity is about rays from the body, so only frames whose camera is at the body
        # (within ``continuity_frame_radius_m``) feed the map and the caps; frames from elsewhere count only through
        # the per-cell seen-through test. Occupancy-only / unscaled frames never give FREE evidence, here either.
        frames = [f for f in frames if not f.occupancy_only and f.pose_kind == POSE_KIND_ODO
                  and np.linalg.norm(f.center - body) <= params.continuity_frame_radius_m]
        for f in frames:
            lev = min(4, len(f.vmin) - 1)
            d = np.asarray(f.vmin[lev], np.float64)
            ok = np.isfinite(d) & (d > 0)
            if not ok.any():
                continue
            fx, fy, cx, cy = f.K[lev]
            rows, cols = np.nonzero(ok)
            depth = d[rows, cols] / (1. + f.shape_margin)
            x = (cols - cx) / fx * depth
            y = (rows - cy) / fy * depth
            pts = np.column_stack((x, y, depth)) @ f.T_odo_camera[:3, :3].T + f.T_odo_camera[:3, 3]
            tol = math.sqrt(2.) / 2. / min(fx, fy) * depth      # f.K[lev] is the level's own (pixel = block)
            dm = float(motion_offset(self.stack, np.array([self._index[f.revision]]), ctx.anchor_time_s)[0])
            sig = float(frame_sigma_t(dm, max(f.sigma_v, float(ctx.anchor_sigma_v_m_s)), f.sigma_a, params))
            v = pts - body
            dist = np.linalg.norm(v, axis=1) - tol - params.confidence_k * sig
            u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            az = np.floor((np.arctan2(u[:, 0], u[:, 2]) + math.pi) / (2 * math.pi) * nb_az).astype(np.int64) % nb_az
            el = np.clip(np.floor((np.arcsin(np.clip(-u[:, 1], -1., 1.)) + math.pi / 2) / math.pi * nb_el), 0,
                         nb_el - 1).astype(np.int64)
            flat = el * nb_az + az
            order = np.lexsort((dist, flat))           # per bin the smallest distance first (no ufunc.at)
            fs = flat[order]
            first = np.concatenate(([True], fs[1:] != fs[:-1]))
            if most_certain:
                observed.append((fs[first], dist[order][first], params.confidence_k * sig))
            else:
                best[fs[first]] = np.minimum(best[fs[first]], dist[order][first])
        if observed:
            # most_certain_v1: per bin, only the frames whose k sigma is within one continuity cell of
            # the bin's most certain observing frame bound it (the newest frames, movers included, stay in; a frame
            # much less certain than another of the same bin adds no evidence). min_all_v0 let every old frame lower
            # its bins by its own k sigma: bootstrap frames 30 s old gave negative bounds around the body.
            floor = np.full(nb_el * nb_az, np.inf)
            for bins, _, ks in observed:
                floor[bins] = np.minimum(floor[bins], ks)
            for bins, values, ks in observed:
                use = ks <= floor[bins] + params.continuity_lattice_m + 1e-12
                best[bins[use]] = np.minimum(best[bins[use]], values[use])
        best = best.reshape(nb_el, nb_az)
        # the caps directly above and below the body (no forward view sees them) continue the observed ceiling /
        # floor: decision 1's overhead clearance (downward-facing near-horizontal surfaces and the body column, else
        # the free rays across the 1 m disc), and the same with up reversed for the floor
        up = np.array([0., -1., 0.])
        fresh = frames
        now = max(f.tau for f in fresh) if fresh else float(ctx.now_s)
        for sign in ((1., -1.) if fresh else ()):
            res = overhead_clearance(fresh, body, sign * up, now_s=now, window_s=params.bank_window_s,
                                     body_radius_m=params.body_radius_m)
            value = res.get('clearance_m') if isinstance(res, dict) else None
            if value is not None and np.isfinite(value):
                value = float(value) - params.confidence_k * float(np.median([f.sigma_v for f in fresh]))   # median frame, 1 s
                if sign > 0:
                    h_up = value
                else:
                    h_down = value
        k = int(round(params.continuity_angle_deg / 10.))
        out = best.copy()
        for de in range(-k, k + 1):
            for da in range(-k, k + 1):
                shifted = np.roll(best, da, axis=1)
                if de > 0:
                    shifted = np.vstack((shifted[de:], np.full((de, nb_az), np.inf)))
                elif de < 0:
                    shifted = np.vstack((np.full((-de, nb_az), np.inf), shifted[:de]))
                out = np.minimum(out, shifted)
        cache.clear()
        cache[key] = (out, h_up, h_down)
        return cache[key]

    def _near_continuity(self, cert, P, ctx, frames, n_free, started):
        """Samples near the body (local continuity). From rest the camera lies
        inside the sphere of the first samples and the thin crescent the motion newly enters (beside, above and
        below the body, 0.1-0.2 m from the camera) is outside every view, so the per-frame rule never certifies
        the first step. A leading UNOBSERVED / UNCONFIRMED sample within ``near_continuity_radius_m`` of the body
        is FREE when every lattice cell of the newly entered region (inside its body sphere, outside the current
        body and outside earlier certified body spheres; 3 x 3 x 3 sub-points per cell) is either
        - observed: inside a frame's view with FREE (z + R + z e < window minimum) in >= ``n_free`` frames, the
          cell inflated per frame like a sample sphere (k sigma_t + sigma_R z + quantization), or
        - by declared local continuity: in no frame's view, and the nearest observed surface in the surrounding
          directions (+-``continuity_angle_deg``, from the body) is farther than the cell plus k sigma.
        A cell seen in a frame but not FREE there fails (observed evidence wins). The leading run stops at the
        first failure. ``continuity_cells`` counts the cells admitted by the assumption (receipts)."""
        params = self.params
        body = ctx.body_center_odo
        if body is None or not frames:
            return cert
        body = np.asarray(body, np.float64)
        states = list(cert.states)
        k0 = cert.first_uncertified
        stack = self.stack
        fi = np.array([self._index[f.revision] for f in frames], np.int64)
        lat = params.continuity_lattice_m
        H = lat * math.sqrt(3.) / 2.
        rb = params.body_radius_m
        grid, gnorm = _lattice_grid(lat, rb + H)
        offsets = grid[gnorm - H <= rb]
        g = (np.arange(3) - 1.) * (lat / 3.)
        sub_offsets = np.stack(np.meshgrid(g, g, g, indexing='ij'), axis=-1).reshape(-1, 3)
        sigma_v = np.maximum(stack.sigma_v[fi], float(ctx.anchor_sigma_v_m_s))
        dt = np.abs(stack.tau[fi] - float(ctx.anchor_time_s))
        s_t = frame_sigma_t(motion_offset(stack, fi, ctx.anchor_time_s), sigma_v, stack.sigma_a[fi], params)
        s_r = params.gyro_noise_density * np.sqrt(dt) + params.sigma_R_rate * dt
        rel = float(frame_sigma_t(motion_offset_between(stack, ctx.now_s, ctx.anchor_time_s),
                                  float(ctx.anchor_sigma_v_m_s), float(np.max(stack.sigma_a[fi])), params))
        r_ex = max(rb - params.confidence_k * rel, 0.)
        conflict_only = params.continuity_evidence == 'conflict_only_v1'
        fresh_rev = {f.revision for f in self.fresh_at(ctx.now_s)}
        retained = np.array([stack.frames[i].revision not in fresh_rev for i in fi], bool)
        certified = [P[i] for i in range(k0) if states[i] in CERTIFIED]
        zm = params.min_view_depth_m
        planes = stack.planes
        K0 = stack.K[0]
        occ_only = np.array([stack.frames[i].occupancy_only for i in fi], bool)
        dmap = None
        upgraded, assumed = [], 0
        stop = None
        for k in range(k0, len(P)):
            if np.linalg.norm(P[k] - body) > params.near_continuity_radius_m:
                stop = dict(sample=k, reason='beyond_radius')
                break
            if states[k] in CERTIFIED:                      # already certified: its sphere counts, go on
                certified.append(P[k])
                continue
            if states[k] not in (UNOBSERVED, UNCONFIRMED):
                stop = dict(sample=k, reason='state', state=states[k])
                break
            cells = P[k] + offsets
            sub = cells[:, None, :] + sub_offsets[None]
            need = (np.linalg.norm(sub - P[k], axis=2) <= rb) & (np.linalg.norm(sub - body, axis=2) > r_ex)
            for c in certified:
                need &= np.linalg.norm(sub - c, axis=2) > rb
            cells = cells[need.any(axis=1)]
            if len(cells):
                F, Cn = len(fi), len(cells)
                pc = np.einsum('fij,cj->fci', stack.R_cw[fi], cells) + stack.t_cw[fi][:, None, :]
                z = pc[..., 2]
                zz = np.maximum(z, 0.)
                quant = zz * (math.sqrt(2.) / (2. * stack.f1_min)) if params.quantization else 0.
                R = H + params.confidence_k * s_t[:, None] + params.rotation_k * s_r[:, None] * zz + quant
                vis = (z - R >= zm) & np.all(pc @ planes.T > R[..., None], axis=-1)
                free = np.zeros((F, Cn), bool)
                conflict = np.zeros((F, Cn), bool)
                fv, cv = np.nonzero(vis)
                if len(fv):
                    q = pc[fv, cv]
                    box = _sphere_bbox(K0, q[:, 0], q[:, 1], q[:, 2], R[fv, cv])
                    inside, _, clipped = _clip_box(stack, box)
                    vmin, unk, _ = _window(stack, clipped, params.cell_window_px, fidx=stack.slot[fi[fv]])
                    e = stack.e[fi[fv]]
                    clear = q[:, 2] + R[fv, cv] + q[:, 2] * e < vmin
                    free[fv, cv] = inside & ~unk & clear
                    conflict[fv, cv] = inside & ~unk & ~clear
                free[occ_only] = False
                nfree = free.sum(axis=0)
                if conflict_only:
                    # conflict_only_v1: only a fresh frame whose depth conflicts with the cell is
                    # evidence against it. An occupancy-only frame that sees the cell clear cannot certify it (no
                    # FREE) but shows no obstacle either; a retained frame only promotes to FREE (decision 8).
                    conflict[retained] = False
                    against = conflict.any(axis=0)
                else:
                    against = vis.sum(axis=0) > nfree           # seen_not_free_v0: any non-FREE seeing frame
                if against.any():                               # observed evidence wins
                    bad = cells[against] - body
                    stop = dict(sample=k, reason='observed_conflict' if conflict_only else 'seen_not_free',
                                cells=int(len(cells)), failing=int(against.sum()), dirs=_dir_summary(bad))
                    break
                lacking = nfree < n_free
                if lacking.any():
                    if dmap is None:
                        dmap, h_up, h_down = self._observed_directions(frames, body, ctx)
                    v = cells[lacking] - body
                    dist = np.linalg.norm(v, axis=1)
                    u = v / np.maximum(dist[:, None], 1e-9)
                    az = (np.floor((np.arctan2(u[:, 0], u[:, 2]) + math.pi) / (2 * math.pi) * 36).astype(np.int64)) % 36
                    elev = np.degrees(np.arcsin(np.clip(-u[:, 1], -1., 1.)))
                    el = np.clip(np.floor((elev + 90.) / 10.), 0, 17).astype(np.int64)
                    margin = H + params.confidence_k * rel     # the map already lowers each point by its own frame's k sigma
                    near = dmap[el, az]
                    # no observation in the neighbourhood is no evidence: the bin minimum must be finite
                    ok = np.isfinite(near) & (near > dist + margin)
                    hgt = -v[:, 1]
                    top, bottom = elev >= 60., elev <= -60.
                    ok |= top & bool(np.isfinite(h_up)) & (hgt + margin < h_up)        # no ceiling evidence: fail
                    ok |= bottom & bool(np.isfinite(h_down)) & (-hgt + margin < h_down)
                    if not ok.all():
                        bad = v[~ok]
                        stop = dict(sample=k, reason='continuity', cells=int(len(cells)),
                                    lacking=int(lacking.sum()), failing=int((~ok).sum()),
                                    dirs=_dir_summary(bad), h_up=_finite_or_none(h_up),
                                    h_down=_finite_or_none(h_down),
                                    near_min=float(np.min(np.where(np.isfinite(near), near, 9.))))
                        break
                    assumed += int(lacking.sum())
            states[k] = FREE
            upgraded.append(k)
            certified.append(P[k])
        self._continuity_stop = stop
        if not upgraded:
            return dataclasses.replace(cert, continuity_stop=stop)
        arc = cert.arc_m
        ok = np.array([s in CERTIFIED for s in states])
        first = None if ok.all() else int(np.argmin(ok))
        d_cert = float(arc[-1]) if first is None and len(arc) else (float(arc[first - 1]) if first else 0.)
        covering = list(cert.covering)
        for k in upgraded:
            covering[k] = (('near_continuity', FREE),)
        return dataclasses.replace(cert, states=tuple(states), d_cert_m=d_cert, first_uncertified=first,
                                   first_uncertified_state=None if first is None else states[first],
                                   covering=tuple(covering), continuity_samples=len(upgraded),
                                   continuity_cells=assumed, continuity_stop=stop,
                                   wall_s=time.perf_counter() - started)

    def _finish(self, started, ctx, arc, exempt, cov_code, cov_frame, cnt, report, hits, frames, fresh, radii,
                near_evals, pairs, n_free, oo_free=None):
        K = len(arc)
        final = np.full(K, _UNOBS, np.int16)
        has = cnt > 0
        first = cov_code[:, 0]
        final[~has] = np.where(report[~has] >= 0, report[~has], _UNOBS)
        blocking = has & _IS_BLOCKING[np.maximum(first, 0)]
        final[blocking] = first[blocking]
        occ_only_frames = np.array([f.occupancy_only for f in self.all_frames], bool)
        recorded = cov_frame >= 0
        occ_only = ((cov_code == _FREE) & recorded & occ_only_frames[np.maximum(cov_frame, 0)]).any(axis=1)
        all_free = (cov_code[:, :n_free] == _FREE).all(axis=1)
        free_first = has & (first == _FREE)
        final[free_first] = np.where(all_free[free_first] & ~occ_only[free_first], _FREE, _UNC)
        final[exempt] = _EXEMPT
        states = tuple(STATES[c] for c in final)
        certified = (final == _FREE) | (final == _EXEMPT)
        first_unc = None if certified.all() else int(np.argmin(certified))
        d_cert = float(arc[-1]) if first_unc is None and K else (float(arc[first_unc - 1]) if first_unc else 0.)
        blocked = np.flatnonzero(_IS_BLOCKING[final])
        revisions = [f.revision for f in self.all_frames]
        covering = tuple(tuple((revisions[cov_frame[k, j]], STATES[cov_code[k, j]]) for j in range(cnt[k]))
                         for k in range(K))
        used = np.unique(cov_frame[recorded])
        fresh_rev = {f.revision for f in fresh}
        memory_used = sum(1 for i in used if revisions[i] not in fresh_rev)
        r_all = np.concatenate(radii) if radii else np.zeros(0)
        return Certification(
            states=states, arc_m=arc, d_cert_m=d_cert, first_uncertified=first_unc,
            first_uncertified_state=None if first_unc is None else states[first_unc],
            first_blocking=int(blocked[0]) if len(blocked) else None, hits_odo=hits, covering=covering,
            occupancy_only_denied=tuple(bool(x) for x in (occ_only if oo_free is None else
                                                           occ_only | (oo_free & (final != _FREE)))),
            frames_available=len(frames),
            frames_used=int(len(used)), newest_age_s=float(ctx.now_s - fresh[0].tau),
            radius_m=dict(min=float(r_all.min()), p50=float(np.median(r_all)), max=float(r_all.max())) if len(r_all)
            else {}, near_evaluations=near_evals, wall_s=time.perf_counter() - started, status='ok',
            exempt_samples=int(exempt.sum()), retained_available=len(frames) - len(fresh),
            memory_frames_used=int(memory_used), pairs_evaluated=int(pairs), setup_source=self.params.setup_source)

    def motion_offset_s(self, t_a, t_b):
        """Motion-time offset between two episode times from this bank's frames (elapsed time without them)."""
        return motion_offset_between(getattr(self, 'stack', None), t_a, t_b)

    def occ_near_body(self, center_odo, radius_m, *, frame=None):
        """5.5 pure turns: the nearest surface point of a frame (default the newest; finest level L1) to the current
        body centre; nothing is exempt (a mover at the body means no turn). Returns (hit within radius, nearest m)."""
        frame = self.newest if frame is None else frame
        if frame is None:
            return None, None
        c = frame.to_camera(np.asarray(center_odo, np.float64)[None])[0]
        d1 = frame.vmin[1]
        rows, cols = np.nonzero(np.isfinite(d1) & (d1 <= np.linalg.norm(c) + radius_m + .05))
        if not len(rows):
            return False, None
        pts = frame.back_project(1, rows, cols, d1[rows, cols].astype(np.float64))
        nearest = float(np.linalg.norm(pts - c, axis=1).min())
        return nearest <= radius_m, nearest

    def turn_check(self, ctx, *, turn_s=0.):
        """5.5 pure turns (turn-first, idle turns and the monitor's in-place branch): OCC within R_j + v_dyn T_turn of
        the camera in the newest fresh frame, R_j = r_body + k sigma_t(j) with sigma_t against the later of the anchor
        and the query time (the turn happens now; the rotation and quantization terms vanish at the camera). Returns
        dict(hit, nearest_m, radius_m, frame_revision, sigma_t_m); hit None without a fresh frame or body centre."""
        fresh = self.fresh_at(ctx.now_s)
        if not fresh or ctx.body_center_odo is None:
            return dict(hit=None, nearest_m=None, radius_m=None, frame_revision=None, sigma_t_m=None,
                        reason='unavailable')
        j, p = fresh[0], self.params
        sigma_v = max(j.sigma_v, float(ctx.anchor_sigma_v_m_s))
        dm = max(motion_offset_between(self.stack, j.tau, ctx.anchor_time_s),
                 motion_offset_between(self.stack, ctx.now_s, j.tau))
        s_t = float(frame_sigma_t(dm, sigma_v, j.sigma_a, p))
        radius = p.body_radius_m + p.confidence_k * s_t + p.v_dyn_m_s * max(0., float(turn_s))
        hit, nearest = self.occ_near_body(ctx.body_center_odo, radius, frame=j)
        return dict(hit=bool(hit), nearest_m=nearest, radius_m=float(radius), frame_revision=j.revision,
                    sigma_t_m=float(s_t), reason=None)

    def cell_ids(self, grid_origin, grid_size, grid_dim, T_grid_odo, *, frames=2, level=2, max_range_m=5.):
        """Sorted unique C-order cell ids of the planner grid holding surface evidence of the newest ``frames``
        frames (level ``level`` valid-min points within ``max_range_m``), mapped with ``T_grid_odo``
        (``odometry.planner_from_odo``). Cached per (grid, transform) for the bank's lifetime."""
        origin = np.asarray(grid_origin, np.float64)
        size = np.broadcast_to(np.asarray(grid_size, np.float64), (3,))
        dim = np.asarray(grid_dim, np.int64)
        T = np.asarray(T_grid_odo, np.float64)
        key = (origin.tobytes(), size.tobytes(), dim.tobytes(), T.tobytes(), frames, level, max_range_m)
        if key in self._cells:
            return self._cells[key]
        ids = []
        for frame in self.frames[-frames:]:
            d = frame.vmin[level]
            rows, cols = np.nonzero(np.isfinite(d) & (d <= max_range_m))
            pts = frame.to_odo(frame.back_project(level, rows, cols, d[rows, cols].astype(np.float64)))
            pts = pts @ T[:3, :3].T + T[:3, 3]
            ijk = np.floor((pts - origin) / size).astype(np.int64)
            ok = np.all((ijk >= 0) & (ijk < dim), axis=1)
            ids.append(np.ravel_multi_index(tuple(ijk[ok].T), tuple(dim)))
        out = np.unique(np.concatenate(ids)).astype('<i8') if ids else np.zeros(0, '<i8')
        out.flags.writeable = False
        self._cells[key] = out
        return out


# ---------------------------------------------------------------------------------------------
# 6.2 Certified prefix and speed
# ---------------------------------------------------------------------------------------------

def rule_speed(remaining_m, t_r, accel, dt=0.):
    """Largest v with v (t_r + dt) + v^2 / (2 a) <= remaining (the leg-end form of the 6.2 rule)."""
    remaining = max(0., float(remaining_m))
    b = float(t_r) + float(dt)
    a = float(accel)
    return a * (-b + math.sqrt(b * b + 2. * remaining / a))


@dataclasses.dataclass(frozen=True)
class Retimed:
    feasible: bool
    reason: object
    tau_orig: np.ndarray        # original time parameter of each new sample
    t: np.ndarray               # new times (s since command start)
    positions: np.ndarray
    rotations: np.ndarray
    speed: np.ndarray           # leg speed ending at each sample (0 for the first)
    s: np.ndarray
    s_end_m: float
    d_cert_m: float
    ends_at_rest: bool
    min_rule_slack_m: float
    max_decel_m_s2: float

    def timed_world(self):
        """routes.py ``timed_world`` samples (t, c2w) in the frame of the input poses."""
        return [dict(t=float(t), c2w=O.se3(R, p).tolist(), speed=float(v))
                for t, R, p, v in zip(self.t, self.rotations, self.positions, self.speed)]


def _interp_pose(taus, positions, rotations, tau):
    k = int(np.clip(np.searchsorted(taus, tau, side='right') - 1, 0, len(taus) - 1))
    if k >= len(taus) - 1:
        return positions[-1].copy(), rotations[-1].copy()
    span = taus[k + 1] - taus[k]
    f = 0. if span <= 0 else float(np.clip((tau - taus[k]) / span, 0., 1.))
    p = positions[k] + (positions[k + 1] - positions[k]) * f
    rel = rotations[k].T @ rotations[k + 1]
    angle = math.acos(max(-1., min(1., (np.trace(rel) - 1.) / 2.)))
    if angle < 1e-12:
        return p, rotations[k].copy()
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / (2. * math.sin(angle))
    return p, rotations[k] @ O.so3_exp(axis * angle * f)


def retime_certified_prefix(taus, positions, rotations, *, d_cert_m, t_r, accel, v_cap, v0=0., dt=.1,
                            horizon_s=None, floor_m=.2, stop_speed=.01):
    """6.2: re-time an executed timed route (original tau, positions, rotations) from the same start and v0 as a
    time warp of the original (never faster than it at the same progress, so yaw / pitch rates stay within the
    original's) such that it never translates beyond ``d_cert_m``, every leg's speed v satisfies
    v t_r + v^2/(2a) <= d_cert - s at the leg's end, and it ends at rest (the platform holds the last waypoint).
    Near d_cert the rule speed falls linearly with the remaining distance; the command ends once it falls below
    ``stop_speed``. With ``horizon_s`` the profile brakes at ``accel`` to end at rest within it. ``feasible`` is
    False below the admission floor (d_cert < floor_m)."""
    taus = np.asarray(taus, np.float64)
    positions = np.asarray(positions, np.float64)
    rotations = np.asarray(rotations, np.float64)
    s_orig = arc_length(positions)
    d = float(d_cert_m)
    accel = float(accel)
    p0, R0 = positions[0].copy(), rotations[0].copy()
    if d < floor_m - 1e-12:
        return Retimed(False, 'below_admission_floor', taus[:1], np.zeros(1), p0[None], R0[None], np.zeros(1),
                       np.zeros(1), 0., d, True, d, 0.)
    tau_cut = float(taus[-1]) if s_orig[-1] <= d + 1e-12 else float(np.interp(d, s_orig, taus))
    horizon = math.inf if horizon_s is None else float(horizon_s)
    out_tau, out_t, out_p, out_R, out_v, out_s = [float(taus[0])], [0.], [p0], [R0], [0.], [0.]
    tau, s, v_prev, t = float(taus[0]), 0., float(v0), 0.
    max_decel, min_slack = 0., d
    while tau < tau_cut - 1e-12:
        braking = t + dt + v_prev / accel > horizon + 1e-12
        v_rule = rule_speed(d - s, t_r, accel, dt)
        if braking:
            v_cmd = max(0., min(v_prev - accel * dt, v_rule, float(v_cap)))
        else:
            v_cmd = min(v_rule, v_prev + accel * dt, float(v_cap))
        rotating = float(np.interp(min(tau + dt, tau_cut), taus, s_orig)) <= s + 1e-12
        if (v_cmd <= stop_speed and not rotating) or (braking and t + dt > horizon + 1e-12):
            break                         # at rest within stop_speed (t_r + dt) of d_cert, or braked at the horizon
        tau_next = min(tau + dt, tau_cut)
        target = s + v_cmd * dt
        s_next = float(np.interp(tau_next, taus, s_orig))
        if s_next > target + 1e-12:       # slower than the original: the original time where s reaches target
            lo, hi = tau, tau_next
            for _ in range(60):
                mid = .5 * (lo + hi)
                lo, hi = (mid, hi) if float(np.interp(mid, taus, s_orig)) < target else (lo, mid)
            tau_next, s_next = hi, min(float(np.interp(hi, taus, s_orig)), target)
        v_leg = (s_next - s) / dt
        max_decel = max(max_decel, (v_prev - v_leg) / dt)
        min_slack = min(min_slack, d - s_next - (v_leg * t_r + v_leg * v_leg / (2. * accel)))
        t += dt
        tau, s, v_prev = tau_next, s_next, v_leg
        p, R = _interp_pose(taus, positions, rotations, tau)
        out_tau.append(tau)
        out_t.append(t)
        out_p.append(p)
        out_R.append(R)
        out_v.append(v_leg)
        out_s.append(s)
    return Retimed(True, None, np.asarray(out_tau), np.asarray(out_t), np.asarray(out_p), np.asarray(out_R),
                   np.asarray(out_v), np.asarray(out_s), float(out_s[-1]), d, True, float(min_slack), float(max_decel))


def speed_rule_slack(s, v, d_cert_m, t_r, accel):
    """d_cert - s - (v t_r + v^2/(2a)) per sample (>= 0 everywhere when the rule holds)."""
    s, v = np.asarray(s, np.float64), np.asarray(v, np.float64)
    return float(d_cert_m) - s - (v * float(t_r) + v * v / (2. * float(accel)))


# ---------------------------------------------------------------------------------------------
# 6.3 Turn first
# ---------------------------------------------------------------------------------------------

def view_contains_sphere(frame_like, T_odo_camera, centres_odo, radii, *, min_depth=.05):
    """Spheres entirely inside the image of a camera at ``T_odo_camera`` (intrinsics of ``frame_like``: a
    BankFrame or (K_prepared, size)). Returns a bool array."""
    if isinstance(frame_like, BankFrame):
        K0, size = frame_like.K[0], frame_like.size
    else:
        K0, size = np.asarray(frame_like[0], np.float64), tuple(frame_like[1])
    Tinv = O.se3_inv(T_odo_camera)
    p = np.asarray(centres_odo, np.float64) @ Tinv[:3, :3].T + Tinv[:3, 3]
    r = np.broadcast_to(np.asarray(radii, np.float64), (len(p),))
    front = p[:, 2] - r >= min_depth
    ok = np.zeros(len(p), bool)
    if front.any():
        w, h = size
        u_lo, u_hi, v_lo, v_hi = _sphere_bbox(K0, p[front, 0], p[front, 1], p[front, 2], r[front])
        ok[front] = (u_lo >= -.5) & (u_hi < w - .5) & (v_lo >= -.5) & (v_hi < h - .5)
    return ok


def view_contains_point(K0, size, T_odo_camera, points_odo, *, min_depth=.05):
    Tinv = O.se3_inv(T_odo_camera)
    p = np.asarray(points_odo, np.float64) @ Tinv[:3, :3].T + Tinv[:3, 3]
    fx, fy, cx, cy = K0
    w, h = size
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v = fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy
    return (p[:, 2] >= min_depth) & (u >= -.5) & (u < w - .5) & (v >= -.5) & (v < h - .5)


def turn_end_view_covers(K0, size, T_turn_end_odo, translation_odo, radius_m, *, view_m=.7, min_depth=.05,
                         near_m=0.):
    """6.3 coverage of the translation after a turn (declared reading, module docstring): spheres with arc length
    s in [s_near, view_m] inside the turn-end view, sample centres with s < s_near in view. No translation after the
    turn (empty or zero length) is covered vacuously: the command is the turn alone (review L4).
    ``near_m`` (the near-continuity radius): samples nearer than it need only their centre in view, because the next
    decision certifies them cell by cell (in view or by local continuity), not by whole spheres. In one flight the
    sphere just past r / sin(half) spans +-28 deg of the +-30 deg view, so 2 deg of route elevation refused it."""
    pts = np.asarray(translation_odo, np.float64).reshape(-1, 3)
    fx, fy, _, _ = K0
    w, h = size
    half = min(math.atan((w / 2.) / fx), math.atan((h / 2.) / fy))
    s_near = max(float(radius_m) / math.sin(half) + .01, float(near_m))  # +1 cm: the tangent sample is borderline
    s = arc_length(pts)
    if not len(pts) or s[-1] <= 1e-9:
        return dict(covers=True, vacuous=True, s_near_m=s_near, samples=int(len(pts)), failing=[],
                    view_m=float(view_m))
    keep = s <= view_m + 1e-9
    pts, s = pts[keep], s[keep]
    centre_ok = view_contains_point(K0, size, T_turn_end_odo, pts, min_depth=0.)
    centre_ok[0] = True                                  # the turn-end position itself (the body is there)
    sphere_ok = view_contains_sphere((K0, size), T_turn_end_odo, pts, radius_m, min_depth=min_depth)
    ok = np.where(s < s_near, centre_ok, sphere_ok)
    return dict(covers=bool(ok.all()) and len(pts) > 1, vacuous=False, s_near_m=s_near, samples=int(len(pts)),
                failing=np.flatnonzero(~ok).tolist(), view_m=float(view_m))


def cut_at_turn_end(timed_world, turn_end_s):
    """The turn alone: routes.py timed_world samples (t, c2w) cut at turn_end_s (inclusive)."""
    out = [dict(s) for s in timed_world if float(s['t']) <= float(turn_end_s) + 1e-9]
    if not out:
        raise C.ReactiveContractError('plan', 'turn_end_s precedes every timed sample')
    return out


def turn_first_decision(certification, *, floor_m=.2, turn_end_s=None, view=None, turn_samples_certified=True,
                        mover_at_body=False, turn_angle_deg=None, min_turn_deg=0.):
    """6.3: 'translate' when d_cert >= floor; else 'turn_first' when the row starts with an in-place turn whose
    turn-end view covers the translation (``view`` from ``turn_end_view_covers``), the turn's own translating
    samples (arc / take-over join) are certified (the strict reading: every such sample certified) and no mover is
    at the body (``FrameBank.turn_check``); otherwise a refusal with its reason ('mover_at_body',
    'uncertified_unobservable', 'turn_samples_uncertified', 'no_turn_uncertified')."""
    if certification.d_cert_m >= floor_m - 1e-12:
        return dict(kind='translate', reason=None, d_cert_m=certification.d_cert_m)
    if turn_end_s is None:
        return dict(kind='refuse', reason='no_turn_uncertified', d_cert_m=certification.d_cert_m)
    if turn_angle_deg is not None and turn_angle_deg < min_turn_deg - 1e-9:
        # a 2 deg start turn shows nothing new; turning it first would only repeat the decision
        return dict(kind='refuse', reason='turn_too_small', d_cert_m=certification.d_cert_m,
                    turn_angle_deg=float(turn_angle_deg))
    if mover_at_body:
        return dict(kind='refuse', reason='mover_at_body', d_cert_m=certification.d_cert_m)
    if view is None or not view.get('covers'):
        return dict(kind='refuse', reason='uncertified_unobservable', d_cert_m=certification.d_cert_m, view=view)
    if not turn_samples_certified:
        return dict(kind='refuse', reason='turn_samples_uncertified', d_cert_m=certification.d_cert_m)
    return dict(kind='turn_first', reason=None, d_cert_m=certification.d_cert_m, turn_end_s=float(turn_end_s),
                view=view)


# ---------------------------------------------------------------------------------------------
# 6.6 Monitor verdict and 6.2 online t_r
# ---------------------------------------------------------------------------------------------

class ReactionTime:
    """t_r = rolling p90 over the last 20 checks of (gap between consecutive checks) + (hover start latency) +
    (verdict age); bootstrap 1 / decision_hz + 0.2 s until 20 checks exist (declared)."""

    def __init__(self, *, decision_hz=2., window=20):
        self.bootstrap = 1. / float(decision_hz) + .2
        self.window = int(window)
        self.samples = []

    def add(self, gap_s, hover_latency_s, verdict_age_s):
        values = (float(gap_s), float(hover_latency_s), float(verdict_age_s))
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('reaction-time terms must be finite and >= 0')
        self.samples.append(sum(values))
        del self.samples[:-self.window]

    @property
    def t_r(self):
        if len(self.samples) < self.window:
            return self.bootstrap
        return float(np.percentile(self.samples, 90))


MONITOR_PLACEMENTS = ('anchor_v0', 'current_state_v1')


def monitor_verdict(bank, plan_positions_odo, plan_taus, *, started_s, now_s, end_s=None, t_r, accel, speed_m_s=None,
                    anchor_time_s, anchor_sigma_v_m_s=0., body_center_odo=None, a1_s=.25, stream_ok=True,
                    pose_ok=True, plan_id=None, placement='anchor_v0', new_since_s=None, body_time_s=None):
    """6.6 verdict on the remaining executed trajectory (from tau = now - started_s to the command end, or to
    ``end_s`` when a hover held the plan): brake when an OCC sample inside the stop envelope
    s <= s_now + v t_r + v^2/(2a) is approached (a single frame suffices); shorten when an OCC beyond the envelope is
    confirmed by the two newest covering frames; no_judgement when no fresh frame exists or the newest is older than
    A1 (or the stream / pose is degraded); ok otherwise. UNOBSERVED never brakes. An in-place turn brakes for OCC
    within R_j + v_dyn T_turn of the camera (``FrameBank.turn_check``). Returns a dict with the contract verdict
    fields."""
    started = time.perf_counter()
    taus = np.asarray(plan_taus, np.float64)
    P = np.asarray(plan_positions_odo, np.float64)
    tau_now = float(now_s) - float(started_s)
    stop = float(taus[-1]) if end_s is None else min(float(taus[-1]), float(end_s))
    fresh = bank.fresh_at(now_s)
    newest_age = None if not fresh else float(now_s - fresh[0].tau)
    base = dict(plan_id=plan_id, t_r_s=float(t_r), newest_age_s=newest_age, frames_used=0, s_obs_m=None,
                s_now_m=None, envelope_m=None)
    if not stream_ok or not fresh or newest_age > a1_s:
        return dict(base, verdict='no_judgement', reason='stream_stale', wall_s=time.perf_counter() - started)
    if not pose_ok:
        return dict(base, verdict='no_judgement', reason='pose', wall_s=time.perf_counter() - started)
    # remaining samples: the current position, the knots after it, densified
    now_pos = np.array([np.interp(min(max(tau_now, taus[0]), stop), taus, P[:, k]) for k in range(3)])
    if placement not in MONITOR_PLACEMENTS:
        raise ValueError('placement must be one of %s' % (MONITOR_PLACEMENTS,))
    shift = None
    if placement == 'current_state_v1' and body_center_odo is not None:
        # Rerun 1b (F1 shadow: 266 brakes, M10b replay: 22 of 22 brakes on GT-clear trajectories): the platform
        # executes the plan exactly from its true anchor, so the vehicle is at the plan's tau-now sample; placing
        # the remaining samples by the plan anchor charged the anchor's drift (anchor age p50 4.7 s at the
        # brakes) to every sphere. The remaining samples are translated so the tau-now sample is the chain's body
        # now, and sigma_t runs from each frame to now (both fresh); the command itself is unchanged.
        # the body estimate is the table state at ``body_time_s`` (about 0.1 s before now): the plan sample of that
        # time is the one that coincides with it (review: shifting the tau-now sample checked 6-10 cm behind)
        tau_b = tau_now if body_time_s is None else float(body_time_s) - float(started_s)
        at_body = np.array([np.interp(min(max(tau_b, taus[0]), stop), taus, P[:, k]) for k in range(3)])
        shift = np.asarray(body_center_odo, np.float64) - at_body
        P = P + shift
        now_pos = now_pos + shift
        anchor_time_s = now_s
    later = (taus > tau_now) & (taus <= stop)
    knots_p = np.vstack((now_pos[None], P[later]))
    knots_t = np.concatenate(([max(tau_now, taus[0])], taus[later]))
    if stop > knots_t[-1] + 1e-9:
        end_pos = np.array([np.interp(stop, taus, P[:, k]) for k in range(3)])
        knots_p, knots_t = np.vstack((knots_p, end_pos[None])), np.concatenate((knots_t, [stop]))
    samples, s_taus = densify(knots_p, knots_t, bank.params.sample_step_m)
    arc = arc_length(samples)
    s_all = arc_length(P)
    s_now = float(np.interp(max(tau_now, taus[0]), taus, s_all))
    if speed_m_s is None:
        h = .05
        a, b = max(taus[0], tau_now - h), min(stop, tau_now + h)
        speed_m_s = 0. if b <= a else float((np.interp(b, taus, s_all) - np.interp(a, taus, s_all)) / (b - a))
    v = float(speed_m_s)
    envelope = v * float(t_r) + v * v / (2. * float(accel))
    body = now_pos if body_center_odo is None else np.asarray(body_center_odo, np.float64)
    ctx = QueryContext(anchor_time_s=anchor_time_s, now_s=now_s, body_center_odo=body,
                       anchor_sigma_v_m_s=anchor_sigma_v_m_s)
    translating = arc[-1] > 1e-6
    if not translating:
        # an in-place turn: braked only for a hit within R_j (+ v_dyn T_turn) of the camera (5.5)
        turn = bank.turn_check(ctx, turn_s=max(0., stop - max(tau_now, taus[0])))
        hit = bool(turn['hit'])
        return dict(base, s_now_m=s_now, envelope_m=s_now, frames_used=1, verdict='brake' if hit else 'ok',
                    reason='occ' if hit else None, s_obs_m=turn['nearest_m'], turn_radius_m=turn['radius_m'],
                    wall_s=time.perf_counter() - started)
    # new_since_s (rerun 1b): the executing plan was certified at its decision with every frame then (newest wins)
    # and cut to end at rest inside d_cert; during execution only newer frames can change that (a mover, a
    # corrected surface). Old frames re-judging the samples at the body (which the newest views no longer
    # cover) with their age-inflated spheres caused every replayed brake (M10b: 22 of 22 on GT-clear paths,
    # hits on real surfaces 0.5-0.9 m from the sample). UNOBSERVED never brakes.
    cert = bank.certify(samples, float(started_s) + s_taus, ctx, confirm=bank.params.confirm_frames,
                        min_tau_s=new_since_s, continuity=False)    # the monitor brakes on OCC only
    out = dict(base, s_now_m=s_now, envelope_m=s_now + envelope, frames_used=cert.frames_used,
               certification=cert.receipt())
    brake_s = shorten_s = None
    for k in np.flatnonzero([s in BLOCKING for s in cert.states]):
        hit = cert.hits_odo[k]
        approached = (np.isfinite(hit).all()
                      and np.linalg.norm(hit - samples[k]) < np.linalg.norm(hit - body) - bank.params.approach_m)
        if not approached:
            continue
        if arc[k] <= envelope + 1e-9:
            brake_s = s_now + float(arc[k])
            break
        cov = cert.covering[k]
        if shorten_s is None and len(cov) >= 2 and all(s in BLOCKING for _, s in cov[:2]):
            shorten_s = s_now + float(arc[k])
    if brake_s is not None:
        return dict(out, verdict='brake', reason='occ', s_obs_m=brake_s, wall_s=time.perf_counter() - started)
    if shorten_s is not None:
        return dict(out, verdict='shorten', reason='occ', s_obs_m=shorten_s, wall_s=time.perf_counter() - started)
    return dict(out, verdict='ok', reason=None, wall_s=time.perf_counter() - started)


# ---------------------------------------------------------------------------------------------
# 18.1 Takeoff: overhead clearance and the climb-stop rule
# ---------------------------------------------------------------------------------------------

def _normals(points):
    """Per-pixel unit normals of an H x W x 3 point grid (central differences; NaN at borders / gaps)."""
    n = np.full(points.shape, np.nan)
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    c = np.cross(dx, dy)
    norm = np.linalg.norm(c, axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        n[1:-1, 1:-1] = c / norm
    return n


def _horizontal_basis(up):
    e1 = np.cross(up, [1., 0., 0.]) if abs(up[0]) < .9 else np.cross(up, [0., 1., 0.])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def _group_percentile(group, values, q):
    """Per group id the q-th percentile of its values (numpy's default linear interpolation), vectorised: (ids,
    counts, percentiles)."""
    order = np.lexsort((values, group))
    g, v = group[order], values[order]
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    count = np.diff(np.r_[start, len(g)])
    pos = start + (float(q) / 100.) * (count - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, start + count - 1)
    return g[start], count, v[lo] + (v[hi] - v[lo]) * (pos - lo)


_CELL_OFFSET, _CELL_STRIDE = 1 << 20, 1 << 21


def _cell_keys(cells):
    return (cells[:, 0] + _CELL_OFFSET) * _CELL_STRIDE + (cells[:, 1] + _CELL_OFFSET)


def overhead_clearance(frames, body_center_odo, up_odo, *, now_s, window_s=1., horizontal_radius_m=1.,
                       body_radius_m=.155, level=2, max_down_angle_deg=30., cell_m=.1, sectors=8, max_range_m=6.,
                       min_sector_rays=50, sector_quantile=95., cell_quantile=10.):
    """18.1: estimated clearance above the body centre (m, along ``up_odo`` = -gravity) from the frames of the last
    ``window_s`` (all in one frame of reference) under the declared local-continuity assumption (the unobserved column
    directly above the body continues what was observed within ``horizontal_radius_m``). Two kinds of evidence, both
    shrunk toward their camera by the frame's shape margin (1 + e):
    - surfaces: downward-facing near-horizontal surface points (normal within ``max_down_angle_deg`` of down) above
      the body top, and any surface point inside the body column (horizontal distance <= r_body) above the centre;
      per ``cell_m`` horizontal cell the ``cell_quantile`` (10th) percentile of the heights (the lowest part of a
      vertical structure, robust to single points), the clearance is the minimum over cells;
    - free rays (fallback lower bound when no overhead surface is observed): rays that cross the disc boundary
      before their surface give the height they reach there; per azimuth sector with at least ``min_sector_rays``
      such rays the ``sector_quantile`` percentile, the free height is the minimum over those sectors.
    clearance_m = the surface clearance when one is observed, else the free height, else None."""
    up = np.asarray(up_odo, np.float64)
    up = up / np.linalg.norm(up)
    e1, e2 = _horizontal_basis(up)
    c = np.asarray(body_center_odo, np.float64)
    used = [f for f in frames if f.tau <= now_s + 1e-9 and now_s - f.tau <= window_s + 1e-9]
    cos_down = math.cos(math.radians(max_down_angle_deg))
    surf_h, surf_xy, sector_h, sector_id = [], [], [], []
    for frame in used:
        d = frame.vmin[level].astype(np.float64)
        rows, cols = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        ok = np.isfinite(d) & (d <= max_range_m)
        depth = np.where(ok, d, np.nan) / (1. + frame.shape_margin)
        pts_cam = frame.back_project(level, rows, cols, depth)
        normals = _normals(pts_cam) @ frame.T_odo_camera[:3, :3].T
        pts = frame.to_odo(pts_cam.reshape(-1, 3)).reshape(pts_cam.shape)
        rel = pts - c
        h = rel @ up
        xy = np.stack((rel @ e1, rel @ e2), axis=-1)
        rho = np.linalg.norm(xy, axis=-1)
        to_cam = frame.center - pts
        normals = np.where((np.sum(normals * to_cam, axis=-1) < 0)[..., None], -normals, normals)
        with np.errstate(invalid='ignore'):
            facing_down = (normals @ -up) >= cos_down
        valid = ok & np.isfinite(h) & (h > 0) & (rho <= horizontal_radius_m)
        sel = valid & ((facing_down & (h > body_radius_m)) | (rho <= body_radius_m))
        surf_h.append(h[sel])
        surf_xy.append(xy[sel])
        # free rays: from the camera centre o toward each surface point, crossing rho = r_h before the surface
        o = frame.center - c
        o_xy, o_h = np.array([o @ e1, o @ e2]), float(o @ up)
        ray = pts - frame.center
        length = np.linalg.norm(ray, axis=-1)
        with np.errstate(invalid='ignore', divide='ignore'):
            unit = ray / length[..., None]
            u_xy = np.stack((unit @ e1, unit @ e2), axis=-1)
            a = np.sum(u_xy * u_xy, axis=-1)
            b = 2. * (u_xy @ o_xy)
            cc = float(o_xy @ o_xy) - horizontal_radius_m ** 2
            disc = b * b - 4. * a * cc
            t_exit = (-b + np.sqrt(np.maximum(disc, 0.))) / (2. * a)
            h_exit = o_h + t_exit * (unit @ up)
            crossing = ok & (disc >= 0) & (a > 1e-12) & (t_exit > 0) & (t_exit < length) & (h_exit > 0)
        if crossing.any():
            exit_xy = o_xy + t_exit[crossing][:, None] * u_xy[crossing]
            sector = (np.floor((np.arctan2(exit_xy[:, 1], exit_xy[:, 0]) + math.pi) / (2 * math.pi) * sectors)
                      .astype(int) % sectors)
            sector_h.append(h_exit[crossing])
            sector_id.append(sector)
    h = np.concatenate(surf_h) if surf_h else np.zeros(0)
    xy = np.concatenate(surf_xy) if surf_xy else np.zeros((0, 2))
    cells = np.floor(xy / cell_m).astype(np.int64)
    seen_keys = np.unique(_cell_keys(cells)) if len(cells) else np.zeros(0, np.int64)

    def unobserved_share(radius):
        n = int(math.ceil(radius / cell_m))
        ii, jj = np.meshgrid(np.arange(-n, n), np.arange(-n, n), indexing='ij')
        grid = np.column_stack((ii.ravel(), jj.ravel()))
        inside = np.linalg.norm((grid + .5) * cell_m, axis=1) <= radius + .5 * cell_m * math.sqrt(2.)
        seen = np.isin(_cell_keys(grid[inside]), seen_keys)
        return 1. - float(seen.sum()) / max(1, int(inside.sum()))

    surface = None
    if len(h):
        _, _, lows = _group_percentile(_cell_keys(cells), h, cell_quantile)
        surface = float(lows.min())
    free, observed = None, 0
    if sector_h:
        _, counts, per = _group_percentile(np.concatenate(sector_id), np.concatenate(sector_h), sector_quantile)
        per = per[counts >= min_sector_rays]
        observed = len(per)
        free = float(per.min()) if len(per) else None
    return dict(clearance_m=surface if surface is not None else free,
                source=('surface' if surface is not None else 'free_rays' if free is not None
                        else 'nothing_overhead_observed'),
                surface_clearance_m=surface, free_height_m=free, free_sectors_observed=int(observed),
                evidence_points=int(len(h)), nearest_horizontal_m=float(np.linalg.norm(xy, axis=1).min()) if len(h)
                else None, column_unobserved_share=unobserved_share(body_radius_m),
                disc_unobserved_share=unobserved_share(horizontal_radius_m), frames_used=len(used),
                horizontal_radius_m=float(horizontal_radius_m),
                assumption='local_continuity_v1: the unobserved column above the body continues the overhead '
                           'surfaces and free rays observed within the horizontal radius')


def climb_decision(clearance, *, climb_speed_m_s, t_r, accel, body_radius_m=.155, sigma_t_m=0., confidence_k=2.,
                   frame_age_s=0.):
    """18.1 climb-stop rule: continue only while clearance - (body top + margin) > stopping distance
    v t_r + v^2/(2a) + the climb since the frame (v frame_age_s); the margin is the declared body radius + contact
    plus k sigma_t. No observed overhead surface (clearance None) means no permission to climb."""
    v = float(climb_speed_m_s)
    stopping = v * float(t_r) + v * v / (2. * float(accel))
    climbed = v * max(0., float(frame_age_s))
    required = float(body_radius_m) + float(confidence_k) * float(sigma_t_m) + stopping + climbed
    value = clearance.get('clearance_m') if isinstance(clearance, dict) else clearance
    if value is None:
        return dict(climb=False, reason='ceiling_unobserved', required_m=required, stopping_m=stopping,
                    climbed_since_frame_m=climbed, clearance_m=None, slack_m=None)
    slack = float(value) - required
    return dict(climb=slack > 0, reason=None if slack > 0 else 'clearance', required_m=required, stopping_m=stopping,
                climbed_since_frame_m=climbed, clearance_m=float(value), slack_m=slack)


def takeoff_query(frame, *, climb_speed_m_s, t_r, accel, body_radius_m, now_s=None, up_camera=None,
                  horizontal_radius_m=1., level=2, **clearance_options):
    """18.1 before metric init (rerun 1): the newest pre-metric frame alone, camera-relative. The frame's depth is
    the published raw MoGe x 0.85 (``raw_conservative_v1``); 'up' is the accelerometer gravity direction of the frame
    (pose kind ``camera_relative_v1``, ``odometry.gravity_up_camera``) unless ``up_camera`` is given; the body centre
    is the camera centre (no translation exists). The clearance is ``overhead_clearance`` of that single frame under
    the declared local-continuity assumption (unobserved shares reported) and the decision ``climb_decision`` with
    sigma_t 0 (a single frame has no relative pose) and the climb since the frame (``now_s - tau``)."""
    up = frame.up_camera if up_camera is None else _unit(up_camera)
    base = dict(frame_revision=frame.revision, frame_tau_s=frame.tau, pose_kind=frame.pose_kind,
                scale_method=frame.scale_method, up_camera=None if up is None else up.tolist(),
                frame_age_s=None if now_s is None else max(0., float(now_s) - frame.tau))
    if up is None:
        return dict(base, climb=False, reason='gravity_unavailable', clearance=None)
    cam = frame.with_pose(T_odo_camera=np.eye(4), pose_revision=frame.pose_revision,
                          pose_kind=POSE_KIND_CAMERA_RELATIVE)
    clearance = overhead_clearance([cam], np.zeros(3), up, now_s=frame.tau, window_s=0.,
                                   horizontal_radius_m=horizontal_radius_m, body_radius_m=body_radius_m, level=level,
                                   **clearance_options)
    decision = climb_decision(clearance, climb_speed_m_s=climb_speed_m_s, t_r=t_r, accel=accel,
                              body_radius_m=body_radius_m, sigma_t_m=0., frame_age_s=base['frame_age_s'] or 0.)
    return dict(base, clearance=clearance, **decision)
