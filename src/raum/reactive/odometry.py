"""Reactive odometry chain and anchor-offset route placement (sections 4.1-4.3 of the reactive layer's design).

Pure Python + numpy, deterministic, no side effects at import. Inputs are causal only: the 100 Hz IMU rows
delivered with each sensor packet (rows only up to t - 0.01 s, joint.py:304), calibration noise densities, and
frontend commits that passed composite authentication (velocity, biases, gravity, keyframe pose). No GT.

Conventions (binding): camera axes OpenCV (x right, y down, z forward); ``T_ab`` maps b to a; the IMU is the camera
(``T_camera_body`` = identity, activebench/imu.py: "the virtual body is rigidly colocated with the camera"); IMU rows
are ``[t, gx, gy, gz, ax, ay, az]`` in camera axes on the 100 Hz grid (row k at k / 100 s, available at
(k + 1) / 100 s); ``*_time_s`` is episode time. Full SE(3) is kept (roll included).

Contents:
- ``OdometryChain`` (4.1): one immutable pose per packet, ``T_odo(k) = T_odo(k-1) . dT_k``; rotation from the gyro
  minus the latest commit's gyro bias, translation from p and v propagated with the accelerometer minus its bias plus
  the latest commit's gravity rotated into odo; the last 0.01 s before the frame are held (``hold_s``), holds longer
  than 0.02 s are refused. Each metric commit re-seeds the velocity at its keyframe time t_c
  (``v_odo = R_odo<-world v``, ``T_odo<-world = T_odo(k_c) T_world(k_c)^-1``) and re-propagates; entries at or after
  t_c get a new ``pose_revision``, older revisions stay immutable. Before the first metric commit there is no
  translation and no scale: packets stay ``unavailable``.
- sigma_v online (4.3): running p95 of the commit-velocity innovations over the last 30 commits (bootstrap until 10
  commits: the IMU bound plus 0.1 m/s, declared); the optional consistency check (gated ablation in G2) raises
  sigma_v for the frames of a base whose commit velocity disagrees with the commanded velocity by more than 3 sigma_v.
- ``sigma_t`` / ``sigma_R`` (4.3) and the anchor table (64 packets; outside it: ``anchor_unavailable``).
- Anchor-offset placement (4.2): every route is placed as ``T_odo(anchor) . samples_anchor_cv`` with
  ``samples_anchor_cv = inv(current) . route_world``; this equals the platform's ``resolve_action_frame`` resolution of
  camera-frame waypoints at the anchor pose (tested). ``planner_from_odo`` gives the odo -> planner transform that the
  same relation implies (used for cell ids in the planner grid).

Declared interpretations of the design text (reported, not hidden):
- odo = the estimator world of the first metric commit: ``T_odo(k_c1) = T_world_camera(c1)`` (float64). Later commits
  re-seed velocity, biases and gravity only; position and attitude continue on the chain.
- t_c is the commit's ``source_time_s`` (the keyframe whose ``T_world_camera`` the commit carries: a
  commit's state belongs to its source_index frame).
- Integration follows ``imu_prediction.predict_imu_pose``'s discretisation exactly (per-step averages of the
  bracketing rows with its first / interior / last / single-pair branches; R_prev for the accelerometer rotation;
  ``p += v dt + (R a + g) dt^2 / 2``). Beyond the last available row the chain holds that row's rates (the design's
  hold). The integrated core lives on the IMU grid; each packet pose is the core at its last row plus its own hold,
  so holds never accumulate. pose_latency.py's ``propagate`` picks the row nearest the step midpoint with Python's
  banker's rounding (parity dependent); the averaged rows are the deterministic equivalent.
- The seed state at t_c is the chain's current-revision state at t_c (all rows in the log); every entry at or after
  t_c is re-posed from the new seed with exactly the rows that were available at its own measurement time.
- A commit whose t_c is not newer than the current seed is ignored (``ignored_not_newer``), as are non-metric commits.
- sigma_a (declared): 0.005 m/s^2 since rerun 1 (a predeclared change: the development
  calibration from the first pass, where sigma_a = 0 already covered 98.6 % of the decision pairs and 0.005 kept
  99.06 %; G2 must still pass). The first-pass value 0.05 m/s^2 (gravity-direction error ~0.3 deg plus accelerometer
  bias, not measured) stays selectable as ``SIGMA_A_FIRST_PASS`` (``sigma_a=SIGMA_A_FIRST_PASS``).
  sigma_R(dt) = gyro noise density * sqrt(dt) (the design's model) + an optional declared rate term (default 0).
- ``sigma_R_rad`` in a pose record is sigma_R over the horizon since its base commit (informational); the layer
  recomputes sigma_R against each route anchor.
- Pre-metric frames (rerun 1, pose kind ``camera_relative_v1``): no translation and no odo frame exist before the
  first metric commit, so a pre-metric frame is posed only camera-relative: the camera frame at its measurement time
  plus the gravity direction from the accelerometer (``gravity_up_camera``): the mean specific force of the rows of
  the last ``window_s`` (default 0.5 s), each rotated into the camera frame at the frame time with the gyro (the
  last row's rates held to the frame time), normalised. Biases are unknown before the first commit and are not
  subtracted (declared: 0.02 m/s^2 of accelerometer bias tilts the direction by ~0.1 deg). The direction is exact
  for any acceleration along gravity (a vertical climb); horizontal accelerations tilt it by atan(a_h / g), which is
  reported as the specific-force norm and the spread of the rotated rows, never hidden.
- Table material for the child's anchor/state table (rerun 1): ``anchor_table_rows`` (the last ``anchor_table``
  packets, newest pose revision or unposed) and ``state_now`` (the current revision at the newest IMU row). The
  IMU log is a growable buffer (amortised O(1) append; the first pass re-concatenated it on every packet).
"""
from __future__ import annotations

import bisect
import dataclasses
import math
import time
from collections import OrderedDict

import numpy as np

from raum.reactive import contract as C

IMU_RATE_HZ = C.IMU_RATE_HZ
_REST_WINDOW_TICKS = 50          # REST_WINDOW_S x IMU_RATE_HZ (constants below)
IMU_PERIOD_S = C.IMU_PERIOD_S
MAX_HOLD_S = C.MAX_HOLD_S
ANCHOR_TABLE = 64                # 6.4 s of 10 Hz packets (4.2)
SIGMA_V_WINDOW = 30              # commits in the running p95 (4.3)
SIGMA_V_MIN_COMMITS = 10         # bootstrap until this many innovations (4.3)
SIGMA_V_BOOTSTRAP_EXTRA = 0.1    # declared bootstrap: IMU bound + 0.1 m/s (4.3)
# Motion time (ZUPT-style, 2026-11-06): the chain's translation error accumulates only while the vehicle translates.
# A step translates when the chain speed is >= REST_SPEED_M_S or the mean linear acceleration (odo, gravity removed)
# over the last REST_WINDOW_S is >= REST_ACC_M_S2 (the 1 deg attitude-error floor is 0.17 m/s^2; starts and stops of
# the 0.5 m/s^2 motion profile exceed it). Pure rotations keep the body centre (the camera origin) at rest. L1
# flights 8-11: at rest for 100-240 s the elapsed-time sigma_t inflated every retained frame to R 0.4-0.8 m.
REST_SPEED_M_S = .1
REST_ACC_M_S2 = .3
REST_WINDOW_S = .5
SIGMA_A_DECLARED = 0.005         # declared since rerun 1, see module docstring
SIGMA_A_FIRST_PASS = 0.05        # the first-pass declaration (selectable: sigma_a=SIGMA_A_FIRST_PASS)
POSE_KIND_ODO = 'odo_v1'                       # metric chain pose (contract pose kind)
POSE_KIND_CAMERA_RELATIVE = 'camera_relative_v1'   # pre-metric: camera frame + accelerometer gravity, no translation
GRAVITY_WINDOW_S = 0.5           # declared accelerometer window of the pre-metric gravity direction
CONSISTENCY_SIGMAS = 3.          # 4.3 consistency check
POSE_STATUS = ('posed', 'unavailable', 'before_seed', 'refused_hold')
COMMIT_STATUS = ('first', 'seeded', 'ignored_not_metric', 'ignored_not_newer', 'outside_history')
_EPS_T = 1e-9


def _tick_floor(t):
    return int(math.floor(t * IMU_RATE_HZ + 1e-7))


def _hat(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def so3_exp(v):
    """Rodrigues; the same series branch as imu_prediction._exp."""
    v = np.asarray(v, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    w = _hat(v)
    squared = theta * theta
    if theta < 1e-8:
        a = 1 - squared / 6 + squared * squared / 120
        b = .5 - squared / 24 + squared * squared / 720
    else:
        a = math.sin(theta) / theta
        b = 2 * (math.sin(theta / 2) / theta) ** 2
    return np.eye(3) + a * w + b * (w @ w)


def se3_inv(T):
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def se3(R, p):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, p
    return out


def _readonly(a):
    a = np.array(a, dtype=np.float64, copy=True)
    a.flags.writeable = False
    return a


def sigma_t(dt_s, sigma_v_m_s, sigma_a_m_s2):
    """4.3: sigma_t = sigma_v |dt| + sigma_a dt^2 / 2."""
    dt = abs(float(dt_s))
    return float(sigma_v_m_s) * dt + .5 * float(sigma_a_m_s2) * dt * dt


def sigma_t_walk(dt_s, sigma_v_m_s, sigma_a_m_s2, correlation_s):
    """Rerun 1b relative-translation model (vectorised): the chain's velocity is re-seeded from BA at every commit,
    so its velocity error is correlated only over ``correlation_s`` (T_c) and the relative error of two chain poses
    grows as dead reckoning up to T_c and as a random walk beyond it:
    sigma_v |dt| + sigma_a dt^2 / 2 for |dt| <= T_c, else sigma_v sqrt(T_c |dt|) + sigma_a T_c^2 / 2 (continuous at
    T_c). Measured on M10b (12 779 frame-anchor pairs, dt up to 172 s): the dead-reckoning 2 sigma reaches 104 m at
    128 s while the error stays below 0.24 m; with T_c = 3 s 99.3 % of the pairs lie within 2 sigma (fresh 98 %,
    retained 100 %; T_c 2 / 4 s: 99.2 / 99.4 %)."""
    dt = np.abs(np.asarray(dt_s, np.float64))
    sv, sa, tc = np.asarray(sigma_v_m_s, np.float64), np.asarray(sigma_a_m_s2, np.float64), float(correlation_s)
    near = dt <= tc
    return np.where(near, sv * dt + .5 * sa * dt * dt, sv * np.sqrt(tc * dt) + .5 * sa * tc * tc)


def sigma_R(dt_s, gyro_noise_density, rate_rad_s=0.):
    """4.3: gyro noise density * sqrt(dt) (+ declared rate term)."""
    dt = abs(float(dt_s))
    return float(gyro_noise_density) * math.sqrt(dt) + float(rate_rad_s) * dt


# ---------------------------------------------------------------------------------------------
# Integration (predict_imu_pose discretisation; zero-order hold beyond the last available row)
# ---------------------------------------------------------------------------------------------

def _step(R, p, v, dt, rates, bg, ba, g):
    acc_w = R @ (rates[3:] - ba)
    p = p + v * dt + .5 * (acc_w + g) * (dt * dt)
    v = v + (acc_w + g) * dt
    R = R @ so3_exp(dt * (rates[:3] - bg))
    return R, p, v


class _Core:
    """Integrated state on the IMU grid from a seed at t0: states[i] is the state at tick k1 + i."""

    def __init__(self, seed):
        self.seed = seed
        self.t0 = seed['t']
        self.k0 = _tick_floor(self.t0)                 # row at or before t0
        self.on_grid = abs(self.t0 - self.k0 / IMU_RATE_HZ) <= _EPS_T
        self.k1 = self.k0 if self.on_grid else self.k0 + 1   # first tick with a stored state
        self.states = []
        self.mtime = []          # cumulative motion time at each stored tick (seed['m'] at the seed)
        self.moving = []         # translating flag of the step ending at each stored tick
        self._acc_cum = []       # cumulative linear accelerations (odo, gravity removed) of the stored steps
        if self.on_grid:
            self.states.append((seed['R'], seed['p'], seed['v']))
            self.mtime.append(float(seed.get('m', 0.)))
            self.moving.append(bool(np.linalg.norm(seed['v']) >= REST_SPEED_M_S))
            self._acc_cum.append(np.zeros(3))

    def _append(self, state, acc, dt):
        """Store a step's state and its motion-time bookkeeping (module constants REST_*)."""
        self.states.append(state)
        cum = self._acc_cum
        cum.append(cum[-1] + acc if cum else np.array(acc, np.float64))
        n, w = len(cum), min(len(cum), _REST_WINDOW_TICKS)
        mean = (cum[-1] - (cum[n - 1 - w] if n > w else 0.)) / w
        moving = bool(np.linalg.norm(state[2]) >= REST_SPEED_M_S or np.linalg.norm(mean) >= REST_ACC_M_S2)
        self.moving.append(moving)
        prev = self.mtime[-1] if self.mtime else float(self.seed.get('m', 0.))
        self.mtime.append(prev + (dt if moving else 0.))

    def extend(self, rows, last_tick):
        """Integrate grid steps up to ``last_tick`` (both bracketing rows available)."""
        s = self.seed
        bg, ba, g = s['bg'], s['ba'], s['g']
        while True:
            tick = self.k1 + len(self.states)
            if tick > last_tick:
                return
            if not self.states:                       # first partial step t0 -> tick k0 + 1
                left, right = rows[self.k0], rows[self.k0 + 1]
                frac = (self.t0 - left[0]) / (right[0] - left[0])
                avg = .5 * (left[1:] + right[1:] + (right[1:] - left[1:]) * frac)
                R, p, v, dt = s['R'], s['p'], s['v'], right[0] - self.t0
            else:
                R, p, v = self.states[-1]
                avg = .5 * (rows[tick - 1][1:] + rows[tick][1:])
                dt = rows[tick][0] - rows[tick - 1][0]
            self._append(_step(R, p, v, dt, avg, bg, ba, g), R @ (avg[3:] - ba) + g, dt)

    def motion_time_at(self, t, rows, last_tick):
        """Cumulative motion time at t: the seed's value plus the translating time since (a partial step after a
        stored tick counts with that tick's flag; beyond the last row the flag holds)."""
        s = self.seed
        m0 = float(s.get('m', 0.))
        if t < self.t0 - _EPS_T:
            raise C.ReactiveContractError('odometry', 'motion time requested before the seed')
        k = min(_tick_floor(t), last_tick)
        if k < self.k1:
            moving = bool(np.linalg.norm(s['v']) >= REST_SPEED_M_S)
            return m0 + (max(0., t - self.t0) if moving else 0.)
        self.extend(rows, k)
        i = k - self.k1
        return self.mtime[i] + (max(0., t - k / IMU_RATE_HZ) if self.moving[i] else 0.)

    def state_at(self, t, rows, last_tick):
        """State at t >= t0 using rows up to ``last_tick``; beyond the last row the rates are held. Returns
        (R, p, v, imu_end_s, hold_s)."""
        s = self.seed
        bg, ba, g = s['bg'], s['ba'], s['g']
        if t < self.t0 - _EPS_T:
            raise C.ReactiveContractError('odometry', 'state requested before the seed')
        k = min(_tick_floor(t), last_tick)
        if k < self.k1:                               # t in the seed interval [t0, k0 + 1)
            R, p, v, base = s['R'], s['p'], s['v'], self.t0
            if t <= base + _EPS_T:
                return R, p, v, last_tick / IMU_RATE_HZ, t - last_tick / IMU_RATE_HZ
            left = rows[self.k0]
            if self.k0 + 1 <= last_tick:              # single pair bracketing [t0, t]
                right = rows[self.k0 + 1]
                tab = right[0] - left[0]
                a0, a1 = (base - left[0]) / tab, (t - left[0]) / tab
                avg = left[1:] + (right[1:] - left[1:]) * (.5 * (a0 + a1))
            else:                                     # hold of row k0
                avg = left[1:]
            R, p, v = _step(R, p, v, t - base, avg, bg, ba, g)
            return R, p, v, last_tick / IMU_RATE_HZ, t - last_tick / IMU_RATE_HZ
        self.extend(rows, k)
        R, p, v = self.states[k - self.k1]
        base = k / IMU_RATE_HZ
        dt = t - base
        if dt > _EPS_T:
            if k + 1 <= last_tick:                    # last branch: average of row k and the rate at t
                left, right = rows[k], rows[k + 1]
                frac = dt / (right[0] - left[0])
                avg = .5 * (left[1:] + left[1:] + (right[1:] - left[1:]) * frac)
            else:                                     # hold of the last available row
                avg = rows[k][1:]
            R, p, v = _step(R, p, v, dt, avg, bg, ba, g)
        return R, p, v, last_tick / IMU_RATE_HZ, t - last_tick / IMU_RATE_HZ


# ---------------------------------------------------------------------------------------------
# Pre-metric gravity direction (camera_relative_v1)
# ---------------------------------------------------------------------------------------------

def _so3_exp_batch(v):
    """Rodrigues for N x 3 rotation vectors (the series branch of ``so3_exp`` below 1e-8 rad)."""
    v = np.asarray(v, np.float64)
    theta = np.linalg.norm(v, axis=1)
    sq = theta * theta
    small = theta < 1e-8
    safe = np.where(small, 1., theta)
    a = np.where(small, 1 - sq / 6 + sq * sq / 120, np.sin(safe) / safe)
    b = np.where(small, .5 - sq / 24 + sq * sq / 720, 2 * (np.sin(safe / 2) / safe) ** 2)
    W = np.zeros((len(v), 3, 3))
    W[:, 0, 1], W[:, 0, 2], W[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    W[:, 1, 0], W[:, 2, 0], W[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    return np.eye(3) + a[:, None, None] * W + b[:, None, None] * (W @ W)


def gravity_up_camera(rows, t_s, *, window_s=GRAVITY_WINDOW_S, gyro_bias=None, acc_bias=None):
    """Pre-metric camera-relative gravity (module docstring): the unit 'up' vector (= -gravity direction) in the
    camera axes at time ``t_s`` from the IMU rows ``[t, gx, gy, gz, ax, ay, az]`` (camera axes, 100 Hz) with
    t <= t_s inside the last ``window_s``. Each row's specific force is rotated into the camera frame at t_s with the
    gyro (per-step average of the bracketing rows, the last row's rates held to t_s); biases are not subtracted
    unless given. Returns a dict (``up_camera`` None when no row is usable)."""
    rows = np.asarray(rows, np.float64).reshape(-1, 7)
    t = float(t_s)
    keep = (rows[:, 0] <= t + 1e-9) & (rows[:, 0] >= t - float(window_s) - 1e-9)
    sel = rows[keep]
    base = dict(kind=POSE_KIND_CAMERA_RELATIVE, up_camera=None, gravity_camera=None, rows_used=int(len(sel)),
                window_s=float(window_s), time_s=t, imu_end_s=None, hold_s=None, specific_force_m_s2=None,
                spread_rad=None, rotation_in_window_rad=None,
                biases_subtracted=bool(gyro_bias is not None or acc_bias is not None))
    if not len(sel):
        return base
    bg = np.zeros(3) if gyro_bias is None else np.asarray(gyro_bias, np.float64)
    ba = np.zeros(3) if acc_bias is None else np.asarray(acc_bias, np.float64)
    w = sel[:, 1:4] - bg
    f = sel[:, 4:7] - ba
    # M_k = R_k^T R_t maps camera-at-t_s vectors into row k's camera; the row's force in the t_s camera is M_k^T f_k
    steps = np.empty((len(sel), 3))
    steps[:-1] = .5 * (w[:-1] + w[1:]) * np.diff(sel[:, 0])[:, None]
    hold = t - sel[-1, 0]
    steps[-1] = w[-1] * hold
    E = _so3_exp_batch(steps)
    M = np.empty_like(E)
    acc = np.eye(3)
    for k in range(len(sel) - 1, -1, -1):           # <= 51 rows: M_k = exp(step_k) M_{k+1}
        acc = E[k] @ acc
        M[k] = acc
    f_t = np.einsum('kji,kj->ki', M, f)
    mean = f_t.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if not math.isfinite(norm) or norm <= 1e-6:
        return base
    up = mean / norm
    unit = f_t / np.maximum(np.linalg.norm(f_t, axis=1, keepdims=True), 1e-12)
    spread = float(np.arccos(np.clip(unit @ up, -1., 1.)).max())
    angle = float(np.linalg.norm(steps.sum(axis=0)))
    return dict(base, up_camera=up, gravity_camera=-up, imu_end_s=float(sel[-1, 0]), hold_s=float(hold),
                specific_force_m_s2=norm, spread_rad=spread, rotation_in_window_rad=angle)


# ---------------------------------------------------------------------------------------------
# Chain records
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ChainPose:
    """One immutable pose revision of one packet entry."""
    sequence: int
    source_id: object
    measurement_time_s: float
    controller_anchor_id: str
    motion_generation: int
    pose_revision: int
    base_commit_revision: int
    base_time_s: float
    T_odo_camera: np.ndarray
    velocity_odo_m_s: np.ndarray
    imu_end_s: float
    hold_s: float
    sigma_v_m_s: float
    sigma_a_m_s2: float
    sigma_R_rad: float
    motion_time_s: float = 0.    # cumulative translating time at the measurement (module constants REST_*)

    def contract_pose(self):
        """The section 3.4 pose group (contract POSE_FIELDS + the optional motion time)."""
        return dict(T_odo_camera=self.T_odo_camera.tolist(), sigma_v_m_s=float(self.sigma_v_m_s),
                    sigma_a_m_s2=float(self.sigma_a_m_s2), sigma_R_rad=float(self.sigma_R_rad),
                    pose_revision=int(self.pose_revision), base_commit_revision=int(self.base_commit_revision),
                    imu_end_s=float(self.imu_end_s), hold_s=float(self.hold_s), motion_time_s=float(self.motion_time_s))


@dataclasses.dataclass(frozen=True)
class PacketResult:
    status: str                 # POSE_STATUS
    pose: object                # ChainPose or None
    hold_s: object = None


@dataclasses.dataclass(frozen=True)
class CommitResult:
    status: str                 # COMMIT_STATUS
    commit_revision: int
    t_c: float
    innovation_m_s: object = None
    sigma_v_m_s: object = None
    consistency: object = None  # dict when the check ran
    reposed: tuple = ()         # ChainPose revisions created by the re-seed (oldest first)
    T_odo_world: object = None
    wall_s: float = 0.


@dataclasses.dataclass
class _Entry:
    sequence: int
    t: float
    anchor: str
    source_id: object
    motion_generation: int
    last_tick: int
    hold_s: float
    status: str
    revisions: list


def _commit_fields(commit):
    """(record mapping, T_world_camera, v, bg, ba, g) of a contract CommitRecord or a plain mapping."""
    if isinstance(commit, C.CommitRecord):
        record = commit.record
        return (record, np.asarray(commit.T_world_camera, np.float64), np.asarray(commit.velocity_world_body_m_s, np.float64),
                np.asarray(commit.gyro_bias_body_rad_s, np.float64), np.asarray(commit.acc_bias_body_m_s2, np.float64),
                np.asarray(commit.gravity_world_m_s2, np.float64))
    record = commit
    return (record, np.asarray(record['T_world_camera'], np.float64),
            np.asarray(record['velocity_world_body_m_s'], np.float64),
            np.asarray(record['gyro_bias_body_rad_s'], np.float64), np.asarray(record['acc_bias_body_m_s2'], np.float64),
            np.asarray(record['gravity_world_m_s2'], np.float64))


class OdometryChain:
    """The child's odometry chain (4.1-4.3). ``imu_noise`` holds the calibration noise densities
    (``gyroscope_noise_density``, ``accelerometer_noise_density``; activebench imu config).

    Options (explicit; defaults are the design's values): ``anchor_table`` 64 packets, ``history_packets``,
    ``sigma_v_window`` 30, ``sigma_v_min_commits`` 10, ``sigma_v_bootstrap_extra`` 0.1, ``sigma_a`` (declared 0.005;
    the first pass's 0.05 is ``SIGMA_A_FIRST_PASS``),
    ``sigma_R_rate`` 0 (declared extra rotation rate term), ``consistency_check`` False (G2 ablation arm)."""

    def __init__(self, *, imu_noise, anchor_table=ANCHOR_TABLE, history_packets=128, sigma_v_window=SIGMA_V_WINDOW,
                 sigma_v_min_commits=SIGMA_V_MIN_COMMITS, sigma_v_bootstrap_extra=SIGMA_V_BOOTSTRAP_EXTRA,
                 sigma_a=SIGMA_A_DECLARED, sigma_R_rate=0., consistency_check=False, max_hold_s=MAX_HOLD_S):
        self.gyro_noise = float(imu_noise['gyroscope_noise_density'])
        self.acc_noise = float(imu_noise['accelerometer_noise_density'])
        if not (math.isfinite(self.gyro_noise) and math.isfinite(self.acc_noise) and self.gyro_noise >= 0
                and self.acc_noise >= 0):
            raise C.ReactiveContractError('odometry', 'IMU noise densities must be finite and >= 0')
        self.anchor_table = int(anchor_table)
        self.history_packets = max(int(history_packets), self.anchor_table)
        self.sigma_v_window, self.sigma_v_min_commits = int(sigma_v_window), int(sigma_v_min_commits)
        self.sigma_v_bootstrap = self.acc_noise * 1.0 + float(sigma_v_bootstrap_extra)   # IMU bound over 1 s + extra
        self.sigma_a, self.sigma_R_rate = float(sigma_a), float(sigma_R_rate)
        self.consistency_check, self.max_hold_s = bool(consistency_check), float(max_hold_s)
        self._row_buffer = np.empty((1024, 7), dtype=np.float64)   # growable IMU log (amortised O(1) append)
        self._n_rows = 0
        self._entries = OrderedDict()       # sequence -> _Entry (most recent history_packets)
        self._anchors = OrderedDict()       # anchor id -> sequence (most recent anchor_table)
        self._by_source = {}                # source id -> sequence (retained entries only)
        self._core = None
        self._seed = None
        self._revision = 0                  # chain revision = pose_revision of everything it produced
        self._innovations = []
        self._base_sigma_v = None           # raised sigma_v for the current base (consistency check)
        self._commit_poses = {}             # commit revision -> T_odo at its t_c
        self.T_odo_world = None
        self.gravity_odo = None
        self.receipts = []                  # poses.jsonl material: one dict per commit

    # -------------------------------------------------------------- state
    @property
    def metric(self):
        return self._seed is not None

    @property
    def revision(self):
        return self._revision

    @property
    def seed_time_s(self):
        return None if self._seed is None else self._seed['t']

    @property
    def seed_commit_revision(self):
        return None if self._seed is None else self._seed['commit_revision']

    @property
    def sigma_v_m_s(self):
        """Current sigma_v: running p95 of the innovations (bootstrap until enough commits), or the raised value of
        the current base (consistency check)."""
        if len(self._innovations) < self.sigma_v_min_commits:
            base = self.sigma_v_bootstrap
        else:
            base = float(np.percentile(self._innovations[-self.sigma_v_window:], 95))
        if self._base_sigma_v is not None:
            base = max(base, self._base_sigma_v)
        return base

    def sigma_t(self, dt_s, sigma_v_m_s=None):
        return sigma_t(dt_s, self.sigma_v_m_s if sigma_v_m_s is None else sigma_v_m_s, self.sigma_a)

    def sigma_R(self, dt_s):
        return sigma_R(dt_s, self.gyro_noise, self.sigma_R_rate)

    @property
    def _rows(self):
        """The filled part of the IMU log (a view; rows are never modified once appended)."""
        return self._row_buffer[:self._n_rows]

    @property
    def imu_rows(self):
        view = self._rows.view()
        view.flags.writeable = False
        return view

    # -------------------------------------------------------------- packets
    def _append_rows(self, rows):
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
        if not len(rows):
            return
        n = self._n_rows
        ticks = np.rint(rows[:, 0] * IMU_RATE_HZ).astype(np.int64)
        expected = np.arange(n, n + len(rows))
        if not (np.array_equal(ticks, expected) and np.all(np.abs(rows[:, 0] - ticks / IMU_RATE_HZ) <= 1e-10)
                and np.isfinite(rows).all()):
            raise C.ReactiveContractError('imu', 'odometry IMU rows must continue the 100 Hz log from tick %d' % n)
        if n + len(rows) > len(self._row_buffer):
            grown = np.empty((max(2 * len(self._row_buffer), n + len(rows)), 7), dtype=np.float64)
            grown[:n] = self._row_buffer[:n]
            self._row_buffer = grown            # earlier views keep the old buffer (same filled rows)
        self._row_buffer[n:n + len(rows)] = rows
        self._n_rows = n + len(rows)

    def add_packet(self, offer):
        """One sensor packet (contract ``AcceptedOffer`` or anything with sequence, measurement_time_s, new_imu,
        controller_anchor_id, source_id, motion_generation). Returns a ``PacketResult``."""
        seq, t = int(offer.sequence), float(offer.measurement_time_s)
        self._append_rows(offer.new_imu)
        last_tick = len(self._rows) - 1
        if (last_tick + 1) / IMU_RATE_HZ > t + 1e-9:
            raise C.ReactiveContractError('imu_availability', 'IMU rows beyond the availability rule at %r' % t)
        hold = t - last_tick / IMU_RATE_HZ if last_tick >= 0 else math.inf     # no row yet: nothing to hold
        status = 'refused_hold' if hold > self.max_hold_s + 1e-9 and last_tick >= 0 else 'unavailable'
        entry = _Entry(sequence=seq, t=t, anchor=offer.controller_anchor_id, source_id=offer.source_id,
                       motion_generation=int(offer.motion_generation), last_tick=last_tick, hold_s=hold, status=status,
                       revisions=[])
        self._entries[seq] = entry
        if entry.source_id:
            self._by_source[entry.source_id] = seq
        self._anchors[entry.anchor] = seq
        while len(self._anchors) > self.anchor_table:
            self._anchors.popitem(last=False)
        while len(self._entries) > self.history_packets:
            old = self._entries.popitem(last=False)[1]
            if old.source_id and self._by_source.get(old.source_id) == old.sequence:
                del self._by_source[old.source_id]
        if status == 'refused_hold':
            return PacketResult('refused_hold', None, hold)
        if self._seed is None:
            return PacketResult('unavailable', None, hold)
        if t < self._seed['t'] - _EPS_T:
            entry.status = 'before_seed'
            return PacketResult('before_seed', None, hold)
        pose = self._pose_entry(entry)
        return PacketResult('posed', pose, hold)

    def _pose_entry(self, entry):
        R, p, v, end, hold = self._core.state_at(entry.t, self._rows, entry.last_tick)
        seed = self._seed
        pose = ChainPose(sequence=entry.sequence, source_id=entry.source_id, measurement_time_s=entry.t,
                         controller_anchor_id=entry.anchor, motion_generation=entry.motion_generation,
                         pose_revision=self._revision, base_commit_revision=seed['commit_revision'],
                         base_time_s=seed['t'], T_odo_camera=_readonly(se3(R, p)), velocity_odo_m_s=_readonly(v),
                         imu_end_s=end, hold_s=hold, sigma_v_m_s=self.sigma_v_m_s, sigma_a_m_s2=self.sigma_a,
                         sigma_R_rad=self.sigma_R(entry.t - seed['t']),
                         motion_time_s=self._core.motion_time_at(entry.t, self._rows, entry.last_tick))
        entry.status = 'posed'
        entry.revisions.append(pose)
        return pose

    def state_at(self, t_s):
        """(T_odo_camera, velocity_odo) of the current revision at t (all rows in the log; beyond the last row the
        rates are held). Raises before the first metric commit or before the seed."""
        if self._seed is None:
            raise C.ReactiveContractError('odometry', 'no metric commit: no translation')
        R, p, v, _, _ = self._core.state_at(float(t_s), self._rows, len(self._rows) - 1)
        return se3(R, p), v

    def motion_time_at(self, t_s):
        """Cumulative motion time (s) of the current revision at t (module constants REST_*)."""
        if self._seed is None:
            raise C.ReactiveContractError('odometry', 'no metric commit: no motion time')
        return float(self._core.motion_time_at(float(t_s), self._rows, len(self._rows) - 1))

    def camera_relative(self, sequence, *, window_s=GRAVITY_WINDOW_S):
        """Pre-metric pose of a packet (``camera_relative_v1``): the camera frame at its measurement time and the
        accelerometer gravity direction from the rows available at that time (``gravity_up_camera``; the latest
        commit's biases once one exists). None for an unknown sequence."""
        entry = self._entries.get(sequence)
        if entry is None:
            return None
        first = max(0, entry.last_tick - int(math.ceil(window_s * IMU_RATE_HZ)) - 1)
        rows = self._row_buffer[first:entry.last_tick + 1]
        seed = self._seed
        out = gravity_up_camera(rows, entry.t, window_s=window_s, gyro_bias=None if seed is None else seed['bg'],
                                acc_bias=None if seed is None else seed['ba'])
        return dict(out, sequence=int(entry.sequence), controller_anchor_id=entry.anchor, translation=None)

    def anchor_table_rows(self):
        """Material for the child's anchor/state table: one dict per packet of the anchor table (oldest first) with
        its newest pose revision (``T_odo_camera`` None while unposed)."""
        out = []
        for anchor, seq in self._anchors.items():
            entry = self._entries.get(seq)
            pose = entry.revisions[-1] if entry is not None and entry.revisions else None
            out.append(dict(anchor_id=anchor, sequence=int(seq),
                            measurement_time_s=None if entry is None else float(entry.t),
                            status='evicted' if entry is None else entry.status,
                            T_odo_camera=None if pose is None else pose.T_odo_camera,
                            pose_revision=None if pose is None else int(pose.pose_revision),
                            base_commit_revision=None if pose is None else int(pose.base_commit_revision),
                            base_time_s=None if pose is None else float(pose.base_time_s),
                            sigma_v_m_s=None if pose is None else float(pose.sigma_v_m_s),
                            sigma_a_m_s2=None if pose is None else float(pose.sigma_a_m_s2)))
        return out

    def state_now(self):
        """The current revision at the newest IMU row (no hold): time, T_odo_camera, velocity and the sigma terms;
        None before the first metric commit or before any row at or after the seed."""
        if self._seed is None or self._n_rows == 0:
            return None
        t = (self._n_rows - 1) / IMU_RATE_HZ
        if t < self._seed['t'] - _EPS_T:
            return None
        T, v = self.state_at(t)
        return dict(time_s=float(t), T_odo_camera=_readonly(T), velocity_odo_m_s=_readonly(v),
                    sigma_v_m_s=float(self.sigma_v_m_s), sigma_a_m_s2=float(self.sigma_a),
                    pose_revision=int(self._revision), base_commit_revision=int(self._seed['commit_revision']),
                    base_time_s=float(self._seed['t']), motion_time_s=self.motion_time_at(t))

    # -------------------------------------------------------------- lookups
    def pose(self, sequence):
        entry = self._entries.get(sequence)
        return entry.revisions[-1] if entry is not None and entry.revisions else None

    def pose_revisions(self, sequence):
        entry = self._entries.get(sequence)
        return tuple(entry.revisions) if entry is not None else ()

    def pose_by_source(self, source_id):
        seq = self._by_source.get(source_id)
        return None if seq is None else self.pose(seq)

    def anchor_pose(self, anchor_id):
        """Newest pose revision of the anchor packet; ``anchor_unavailable`` outside the 64-packet table or
        without a pose."""
        seq = self._anchors.get(anchor_id)
        pose = None if seq is None else self.pose(seq)
        if pose is None:
            raise C.ReactiveContractError('anchor_unavailable', 'anchor %r is outside the anchor table or unposed'
                                          % (anchor_id,))
        return pose

    def commit_camera_pose(self, commit_revision):
        """T_odo of the keyframe camera of an accepted commit (its t_c on the chain at re-seed)."""
        value = self._commit_poses.get(commit_revision)
        return None if value is None else value.copy()

    # -------------------------------------------------------------- commits
    def apply_commit(self, commit, *, commanded_velocity_odo=None, now_monotonic_s=None):
        """Re-seed at a validated metric commit (contract ``CommitRecord`` or a commit mapping). Returns a
        ``CommitResult`` with the re-posed entries."""
        started = time.perf_counter()
        record, T_wc, v_w, bg, ba, g_w = _commit_fields(commit)
        rev, t_c = int(record['commit_revision']), float(record['source_time_s'])
        if record.get('metric_initialized') is not True:
            return self._commit_receipt(CommitResult('ignored_not_metric', rev, t_c), started)
        if self._seed is not None and t_c <= self._seed['t'] + _EPS_T:
            return self._commit_receipt(CommitResult('ignored_not_newer', rev, t_c), started)
        last_tick = len(self._rows) - 1
        if last_tick < 0 or t_c - last_tick / IMU_RATE_HZ > self.max_hold_s + 1e-9:
            return self._commit_receipt(CommitResult('outside_history', rev, t_c), started)
        innovation = consistency = None
        if self._seed is None:
            R_c, p_c = T_wc[:3, :3].copy(), T_wc[:3, 3].copy()
            status = 'first'
            v_chain = None
            m_c = 0.
        else:
            T_chain, v_chain = self.state_at(t_c)
            R_c, p_c = T_chain[:3, :3], T_chain[:3, 3]
            status = 'seeded'
            m_c = self._core.motion_time_at(t_c, self._rows, last_tick)   # motion time is continuous across re-seeds
        R_ow = R_c @ T_wc[:3, :3].T
        v_odo, g_odo = R_ow @ v_w, R_ow @ g_w
        if v_chain is not None:
            innovation = float(np.linalg.norm(v_odo - v_chain))
            self._innovations.append(innovation)
        self._base_sigma_v = None
        if self.consistency_check and commanded_velocity_odo is not None:
            sigma_v = self.sigma_v_m_s
            difference = float(np.linalg.norm(v_odo - np.asarray(commanded_velocity_odo, np.float64)))
            raised = difference > CONSISTENCY_SIGMAS * sigma_v
            if raised:
                self._base_sigma_v = difference
            consistency = dict(difference_m_s=difference, sigma_v_m_s=sigma_v, raised=bool(raised))
        T_ow = np.eye(4)
        T_ow[:3, :3] = R_ow
        T_ow[:3, 3] = p_c - R_ow @ T_wc[:3, 3]
        self.T_odo_world, self.gravity_odo = T_ow, g_odo
        self._revision += 1
        self._seed = dict(t=t_c, R=np.array(R_c, np.float64), p=np.array(p_c, np.float64), v=v_odo, bg=bg.copy(),
                          ba=ba.copy(), g=g_odo, commit_revision=rev, m=float(m_c))
        self._core = _Core(self._seed)
        self._commit_poses[rev] = se3(R_c, p_c)
        while len(self._commit_poses) > 256:
            self._commit_poses.pop(next(iter(self._commit_poses)))
        reposed = []
        for entry in self._entries.values():
            if entry.status in ('refused_hold',) or entry.t < t_c - _EPS_T:
                continue
            reposed.append(self._pose_entry(entry))
        return self._commit_receipt(CommitResult(status, rev, t_c, innovation_m_s=innovation,
                                                 sigma_v_m_s=self.sigma_v_m_s, consistency=consistency,
                                                 reposed=tuple(reposed), T_odo_world=_readonly(T_ow)), started)

    def _commit_receipt(self, result, started):
        result = dataclasses.replace(result, wall_s=time.perf_counter() - started)
        self.receipts.append(dict(status=result.status, commit_revision=result.commit_revision, t_c=result.t_c,
                                  innovation_m_s=result.innovation_m_s, sigma_v_m_s=result.sigma_v_m_s,
                                  consistency=result.consistency, reposed=len(result.reposed),
                                  chain_revision=self._revision, wall_s=result.wall_s))
        return result


# ---------------------------------------------------------------------------------------------
# 4.2 Anchor-offset route placement
# ---------------------------------------------------------------------------------------------

def place_samples(T_odo_anchor, samples_anchor_cv):
    """Odo positions (K x 3) and tau (K,) of plan samples ``(x, y, z, tau)`` in the anchor's OpenCV camera frame:
    ``T_odo(anchor) . samples`` (the platform resolves camera-frame waypoints at the anchor's true pose,
    api.py resolve_action_frame)."""
    T = np.asarray(T_odo_anchor, dtype=np.float64)
    samples = np.asarray(samples_anchor_cv, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 4:
        raise C.ReactiveContractError('plan', 'samples_anchor_cv must be K x 4')
    return samples[:, :3] @ T[:3, :3].T + T[:3, 3], samples[:, 3].copy()


def place_poses(T_odo_anchor, poses_anchor_cv):
    """Odo camera poses of anchor-frame camera poses (K x 4 x 4): ``T_odo(anchor) . pose``."""
    return np.einsum('ij,kjl->kil', np.asarray(T_odo_anchor, np.float64), np.asarray(poses_anchor_cv, np.float64))


def anchor_poses_cv(current_c2w_cv, timed_world):
    """Anchor-frame camera poses ``inv(current) . c2w`` of routes.py ``timed_world`` samples (planner frame)."""
    current_inv = se3_inv(current_c2w_cv)
    return np.stack([current_inv @ np.asarray(s['c2w'], np.float64) for s in timed_world]), np.asarray(
        [float(s['t']) for s in timed_world])


def planner_from_odo(current_c2w_cv, T_odo_anchor):
    """T_planner<-odo implied by anchor-offset placement: a planner point x maps to odo as
    T_odo(anchor) inv(current) x, so T_planner<-odo = current inv(T_odo(anchor))."""
    return np.asarray(current_c2w_cv, np.float64) @ se3_inv(T_odo_anchor)


def commanded_velocity_odo(plan, T_odo_anchor, t_s, h=.05):
    """Commanded velocity (odo) of a plan reference at episode time t: central difference of the anchor-frame
    samples at tau = t - started_s (zero outside the command or for a held plan), rotated by R_odo(anchor)."""
    samples = np.asarray(plan.samples_anchor_cv, np.float64)
    tau = float(t_s) - float(plan.started_s)
    end = min(float(plan.end_s), float(samples[-1, 3]))
    if tau < samples[0, 3] or tau > end or len(samples) < 2:
        return np.zeros(3)
    lo, hi = max(samples[0, 3], tau - h), min(end, tau + h)
    if hi <= lo:
        return np.zeros(3)
    a = np.array([np.interp(lo, samples[:, 3], samples[:, k]) for k in range(3)])
    b = np.array([np.interp(hi, samples[:, 3], samples[:, k]) for k in range(3)])
    return np.asarray(T_odo_anchor, np.float64)[:3, :3] @ ((b - a) / (hi - lo))


def sample_index_at(taus, tau):
    """Index of the last sample with tau_k <= tau (0 before the first)."""
    return max(0, bisect.bisect_right(list(taus), float(tau)) - 1)
