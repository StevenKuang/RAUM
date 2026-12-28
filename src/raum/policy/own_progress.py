"""plan_terminal_policy own_progress_v1: the method ends an executing plan from its own
observations only. A plan that expects translation ends when the method's own pose estimates show the vehicle neither
moving by more than a declared fraction of the plan's expected displacement nor turning, over a declared window
(commanded motion, the vehicle at rest); a takeoff stroke is judged against its profile from the calibrated IMU
(takeoff ladder completion_imu_v1, below). No platform reason, verdict or stop location enters, and no timing is
evidence by itself: an event says only when to judge (the stroke's own completion); the method's own observations
before it say whether the vehicle was stopped.

Pure functions over method-visible data: the executing plan's timed samples (planner frame, its gravity transform and
gauge), the host's own published pose estimates, the takeoff profile, the causal IMU rows [t, gx, gy, gz, ax, ay, az]
and the recorded calibration's gravity magnitude."""
import math

import numpy as np

POLICY = 'own_progress_v1'
# Declared constants. The window of own estimates judged; the fraction of the plan's expected
# displacement over it that the estimate's own displacement must exceed; the smallest expected displacement that
# counts as "the plan expects translation" (in-place turns and the level arc turns' ~6.5 cm camera arc stay below it
# and are never judged); and the estimate's rotation over the window above which the vehicle is executing a turn (the
# platform stretches a leg whose turn exceeds the yaw-rate limit, so a plan's timing can lag its execution; in a replay
# of recorded flights such turns were the false positives of a translation-only rule). The window is 1.5 s, not
# 1.0 s: the same replay of this at-rest rule ended 1.3 unstopped plans per flight at 1.0 s (slow command starts) and
# 0.8 at 1.5 s.
WINDOW_S = 1.5
FRACTION = .25
MIN_EXPECTED_M = .1
TURNING_RAD = math.radians(5.)
# Takeoff ladder completion_imu_v1 (the ladder of own_progress_v1): two own-IMU checks against the stroke's profile.
# Neither reads an IMU row whose measurement reaches past the stroke's terminal, nor any feedback reason.
# - In-stroke (stroke_check): while the stroke's command runs, the profile's expected rotation over the newest
#   STROKE_WINDOW_S of gyro rows (the clockwise profiles yaw at 20 deg/s) against the integrated gyro; a window
#   expecting less than MIN_EXPECTED_RAD is not judged. A verdict measured past the terminal is dropped there.
# - At the completion (completion_check): triggered by the stroke's command_completed event, judged from the IMU rows
#   of the COMPLETION_WINDOW_S ending at the completion. An early stop is evidenced when the vehicle was braking or at
#   rest at its completion while the profile still moved there: in every channel in which the profile still moves at
#   the completion, the observed motion there is <= FRACTION of the profile's. Channels: the rotation rate of the last
#   gyro row measured by the completion (the platform's look-ahead brake slows the whole committed clock to rest, so a
#   braked stroke's rotation ends near zero), and, when the rows carry the accelerometer and the calibration gives
#   gravity, the vertical velocity there (the profile's at the window start plus the window's integrated vertical
#   specific force). Otherwise the completion settles the takeoff as completed. COMPLETION_RATE_SPAN_S: the span of one
#   calibrated 100 Hz row, over which the profile's rate decides whether anything is left to judge.
# Declared limitation: a brake shorter than ~4 row periods (0.04 s: a stop below ~0.1 m/s under the 2.5 m/s^2 brake) or
# an instantaneous hold leaves too little evidence before the completion; the completion then settles the takeoff (a
# missed step, never a step on post-completion rest). Profiles without yaw are judged by the vertical channel alone.
TAKEOFF_LADDER = 'completion_imu_v1'
STROKE_WINDOW_S = 1.
MIN_EXPECTED_RAD = math.radians(5.)
COMPLETION_WINDOW_S = .5
COMPLETION_RATE_SPAN_S = .02
MIN_EXPECTED_RATE_RAD_S = math.radians(5.)
MIN_EXPECTED_VERTICAL_M_S = .1
# The gyro rows must cover at least this share of a judged window.
MIN_IMU_COVERAGE = .9
# Pose estimates kept by the host (the ~10 Hz current-pose publications cover ~6 s) and IMU rows kept during the takeoff.
POSE_TRACK = 64
IMU_TRACK = 4000
# A completion waits for the IMU rows up to it (they arrive with the next sensor packets); without them after this
# long, the completion settles the takeoff.
TAKEOFF_VERDICT_MAX_WAIT_S = 3.
# plan_overdue_end own_v1 (stalls came from the commitment hold: one command of a D0 flight, nominal 4.36 s, was
# executed by the platform in 59.3 s; plan_check never judges past a plan's nominal end and the host held idle turns
# for its 15 s open-motion cap). The host ends the executing plan when, on its
# own clock, the plan's nominal end (command start + last sample time) is at least OVERDUE_W_S past, its command has had
# no terminal feedback (the host's check: the event, never a reason), and the newest own pose estimate taken at or after
# the nominal end is farther than own_ends.ARRIVE_M (0.25 m) from the plan's last sample. A plan expecting no
# translation (first-to-last chord < own_ends.OWN_END_MIN_EXPECTED_M, the in-place rule of the own ends) or held by a
# hover (end_s) is never ended this way.
OVERDUE_POLICY = 'own_v1'
OVERDUE_END_POLICIES = ('none', OVERDUE_POLICY)
OVERDUE_W_S = 2.

# unstarted_plan_end own_v1. Under own_progress_v1 a plan is judged
# only once its command has started; a command that ends before it starts (the whole-action platform rule, or an
# autopilot that does not take a setpoint) left no own end, so the same goal's plan was issued again from the same
# place (interior_0044 at D0: 140 such plans in 190 s). own_v1: the terminal event of a plan that never
# started says when to judge (its type only; no reason is read), and the judgement is the own end's (own_ends.judge_end:
# the method's own pose estimate at or after that time against the plan's last sample; a plan that expected translation
# and did not arrive becomes an own-end record). Nothing about where or why enters; the record withholds the goal
# through goal_set_aside own_end_v1 as any other own end. A deployed vehicle sees the same: it commanded a translation
# and its own estimate did not move.
UNSTARTED_END_POLICY = 'own_v1'
UNSTARTED_END_POLICIES = ('none', UNSTARTED_END_POLICY)


def overdue_declared():
    from raum.planning import own_ends
    return dict(policy=OVERDUE_POLICY, overdue_w_s=OVERDUE_W_S, arrive_m=own_ends.ARRIVE_M,
                min_expected_m=own_ends.OWN_END_MIN_EXPECTED_M)


def overdue_check(plan, track, now_s, *, overdue_w_s=OVERDUE_W_S, arrive_m=None, min_expected_m=None):
    """plan_overdue_end own_v1 verdict on an executing plan at episode time ``now_s``, or None when there is nothing to
    judge yet (no start, not yet OVERDUE_W_S past its nominal end, or held by a hover). ``plan`` and ``track`` as in
    plan_check (planner frame and gauge of the plan). The verdict: overdue True when the plan expects translation and
    the newest own estimate since the nominal end is farther than arrive_m from the last sample; judged False (why
    in_place / no_own_pose_since_nominal_end) otherwise. The command's terminal feedback is the caller's check."""
    from raum.planning import own_ends
    arrive_m = own_ends.ARRIVE_M if arrive_m is None else arrive_m
    min_expected_m = own_ends.OWN_END_MIN_EXPECTED_M if min_expected_m is None else min_expected_m
    started = plan.get('started_s')
    if started is None or not plan.get('world') or plan.get('end_s') is not None:
        return None
    times, points = _plan_samples(plan)
    nominal_end = float(started) + float(times[-1])
    if now_s < nominal_end + overdue_w_s:
        return None
    expected = float(np.linalg.norm(points[-1] - points[0]))
    receipt = dict(policy=OVERDUE_POLICY, nominal_end_s=nominal_end, overdue_s=float(now_s - nominal_end),
                   overdue_w_s=overdue_w_s, arrive_m=arrive_m, expected_m=expected, min_expected_m=min_expected_m)
    if expected < min_expected_m:
        return dict(receipt, judged=False, overdue=False, why='in_place', remaining_m=None, pose_time_s=None)
    since = [(float(t), np.asarray(p, dtype=float)) for t, p in track if float(t) >= nominal_end]
    if not since:
        return dict(receipt, judged=False, overdue=False, why='no_own_pose_since_nominal_end', remaining_m=None,
                    pose_time_s=None)
    t1, pose1 = since[-1]
    remaining = float(np.linalg.norm(pose1[:3, 3] - points[-1]))
    return dict(receipt, judged=True, overdue=bool(remaining > arrive_m), why=None, remaining_m=remaining,
                pose_time_s=t1)


def declared():
    return dict(policy=POLICY, window_s=WINDOW_S, fraction=FRACTION, min_expected_m=MIN_EXPECTED_M,
                turning_rad=TURNING_RAD, takeoff_ladder=TAKEOFF_LADDER, stroke_window_s=STROKE_WINDOW_S,
                min_expected_rad=MIN_EXPECTED_RAD, completion_window_s=COMPLETION_WINDOW_S,
                completion_rate_span_s=COMPLETION_RATE_SPAN_S, min_expected_rate_rad_s=MIN_EXPECTED_RATE_RAD_S,
                min_expected_vertical_m_s=MIN_EXPECTED_VERTICAL_M_S)


def _plan_samples(plan):
    times = np.asarray([float(sample['t']) for sample in plan['world']], dtype=float)
    points = np.asarray([np.asarray(sample['c2w'], dtype=float)[:3, 3] for sample in plan['world']], dtype=float)
    return times, points


def _plan_position(times, points, tau):
    return np.array([np.interp(tau, times, points[:, k]) for k in range(3)])


def rotation_angle(a, b):
    """Angle (rad) of the relative rotation between two rotation (or pose) matrices."""
    relative = np.asarray(a, dtype=float)[:3, :3].T @ np.asarray(b, dtype=float)[:3, :3]
    return float(math.acos(float(np.clip((np.trace(relative) - 1.) / 2., -1., 1.))))


def plan_check(plan, track, *, window_s=WINDOW_S, fraction=FRACTION, min_expected_m=MIN_EXPECTED_M,
               turning_rad=TURNING_RAD):
    """Own non-progress verdict on an executing plan, or None when there is nothing to judge yet.

    ``plan``: started_s (episode time of its command start), world (timed samples: t from the start, c2w in the plan's
    planner frame), optional end_s (a hover held it there). ``track``: (time_s, pose) own estimates (4x4 camera-to-world
    in the plan's planner frame and gauge), oldest first. The newest estimate t1 at least ``window_s`` after the start
    and the newest estimate t0 <= t1 - window_s (not before the start) are compared: the plan expects its displacement
    between those times (expected_m, the chord of its timed samples); observed_m is the estimate's displacement and
    observed_rad its rotation between them (along_m, the displacement along the chord, is a receipt). Not progressing:
    observed_m <= fraction * expected_m and observed_rad < turning_rad, i.e. the vehicle stayed in place without
    turning while the plan expected to move. The plan's own samples are not compared position by position: a take-over
    predicted past (or beside) the actual pose shifts them, and the platform executes the command from the actual pose
    (shown by a replay of recorded flights)."""
    started = plan.get('started_s')
    if started is None or not plan.get('world'):
        return None
    usable = [(float(t), np.asarray(p, dtype=float)) for t, p in track if float(t) >= started]
    if not usable:
        return None
    t1, pose1 = usable[-1]
    earlier = [(t, p) for t, p in usable if t <= t1 - window_s + 1e-9]
    if not earlier:
        return None
    t0, pose0 = earlier[-1]
    times, points = _plan_samples(plan)
    end = min(float(plan.get('end_s', np.inf)), float(times[-1]))
    tau0, tau1 = (float(np.clip(t - started, 0., end)) for t in (t0, t1))
    chord = _plan_position(times, points, tau1) - _plan_position(times, points, tau0)
    expected = float(np.linalg.norm(chord))
    receipt = dict(policy=POLICY, t0_s=t0, t1_s=t1, window_s=float(t1 - t0), expected_m=expected,
                   fraction=fraction, min_expected_m=min_expected_m, turning_rad=turning_rad)
    if expected < min_expected_m:
        return dict(receipt, non_progress=False, observed_m=None, observed_rad=None, judged=False)
    moved = pose1[:3, 3] - pose0[:3, 3]
    observed, turned = float(np.linalg.norm(moved)), rotation_angle(pose0, pose1)
    return dict(receipt, non_progress=bool(observed <= fraction * expected and turned < turning_rad),
                observed_m=observed, along_m=float(np.dot(moved, chord / expected)), observed_rad=turned, judged=True)


def _profile_rotation(profile, elapsed):
    state = profile.state(max(float(elapsed), 0.))
    return float(state['yaw_rad']), float(state.get('pitch_offset_rad', 0.))


def expected_rotation(profile, started_s, a_s, b_s):
    """Rotation (rad) the profile turns between episode times a_s and b_s of a stroke started at started_s."""
    ya, pa = _profile_rotation(profile, a_s - started_s)
    yb, pb = _profile_rotation(profile, b_s - started_s)
    return float(math.hypot(yb - ya, pb - pa))


def _rows(imu):
    imu = np.asarray(imu, dtype=float)
    return imu.reshape(len(imu), -1) if imu.size else np.zeros((0, 4))


def _period(rows):
    """The IMU row period (median stamp spacing): a calibrated row's measurement spans one period either side of it."""
    return float(np.median(np.diff(rows[:, 0]))) if len(rows) > 1 else 0.


def gyro_rotation(imu, a_s, b_s):
    """(integrated gyro rotation (rad), covered seconds) over [a_s, b_s]; imu rows are [t, gx, gy, gz, ...]."""
    imu = _rows(imu)
    rows = imu[(imu[:, 0] >= a_s - 1e-9) & (imu[:, 0] <= b_s + 1e-9)]
    if len(rows) < 2:
        return 0., 0.
    dt = np.diff(rows[:, 0])
    return float(np.linalg.norm((rows[1:, 1:4] * dt[:, None]).sum(axis=0))), float(rows[-1, 0] - rows[0, 0])


def stroke_check(profile, started_s, imu, end_s, *, window_s=STROKE_WINDOW_S, fraction=FRACTION,
                 min_expected_rad=MIN_EXPECTED_RAD):
    """Own non-progress verdict on a takeoff stroke for the window [end_s - window_s, end_s], or None when the gyro
    does not cover it (yet) or the window starts before the stroke."""
    a = float(end_s) - window_s
    if a < started_s - 1e-9:
        return None
    observed, covered = gyro_rotation(imu, a, end_s)
    if covered < MIN_IMU_COVERAGE * window_s:
        return None
    expected = expected_rotation(profile, started_s, a, end_s)
    rows = _rows(imu)
    rows = rows[(rows[:, 0] >= a - 1e-9) & (rows[:, 0] <= end_s + 1e-9)]
    receipt = dict(policy=POLICY, takeoff_ladder=TAKEOFF_LADDER, kind='takeoff_stroke', rule='in_stroke', t0_s=a,
                   t1_s=float(end_s), window_s=window_s, expected_rad=expected, observed_rad=observed,
                   fraction=fraction, min_expected_rad=min_expected_rad,
                   measured_until_s=float(rows[-1, 0]) + _period(rows))
    if expected < min_expected_rad:
        return dict(receipt, non_progress=False, judged=False)
    return dict(receipt, non_progress=bool(observed <= fraction * expected), judged=True)


def completion_check(profile, started_s, imu, completion_s, *, gravity_m_s2=None, window_s=COMPLETION_WINDOW_S,
                     fraction=FRACTION, min_rate=MIN_EXPECTED_RATE_RAD_S, min_vertical=MIN_EXPECTED_VERTICAL_M_S):
    """takeoff_ladder completion_imu_v1 at a stroke's command_completed (episode time ``completion_s``): was the
    vehicle braking or at rest at its completion while the profile still moved there? Judged only from the IMU rows of
    the window whose measurement ends by the completion: the calibrated synthesis centres a row on its stamp and
    differences the poses one row period either side, so rows stamped after completion_s - period are never read (an
    instantaneous hold at the completion shows in the row stamped at it, e.g. a 46 m/s^2 spike in an mp3d D3 flight).

    A completion where the profile no longer moves (its end, or its initial rest) has nothing to judge: the not-judged
    verdict at once, without IMU rows. Otherwise None while the rows up to the completion have not all arrived (no row
    at or after it yet) or do not cover the window; else the verdict, with the channels ``rotation`` (the last row's
    measured rotation rate against the profile's over that row's span) and ``vertical`` (observed / expected vertical
    velocity there; None without accelerometer columns or ``gravity_m_s2``), each {judged: the profile still moves
    there, at_rest: observed <= fraction of the profile's}. non_progress: at least one channel is judged and every
    judged channel is at rest. ``measured_until_s``: the end of the last row's measurement (<= completion_s)."""
    t_c, started_s = float(completion_s), float(started_s)
    a = max(t_c - window_s, started_s)
    receipt = dict(policy=POLICY, takeoff_ladder=TAKEOFF_LADDER, kind='takeoff_stroke', rule='completion', t0_s=a,
                   t1_s=t_c, window_s=t_c - a, fraction=fraction, min_expected_rate_rad_s=min_rate,
                   min_expected_vertical_m_s=min_vertical, expected_rad=expected_rotation(profile, started_s, a, t_c))
    span_from = max(t_c - COMPLETION_RATE_SPAN_S, started_s)
    expected_rate = (expected_rotation(profile, started_s, span_from, t_c) / (t_c - span_from)
                     if t_c - span_from > 1e-9 else 0.)
    expected_v = float(profile.state(max(t_c - started_s, 0.))['vertical_velocity_m_s'])
    if expected_rate < min_rate and (gravity_m_s2 is None or abs(expected_v) < min_vertical):
        return dict(receipt, rotation=dict(expected_rad_s=expected_rate, observed_rad_s=None, judged=False,
                                           at_rest=None),
                    vertical=None, judged=False, non_progress=False, observed_rad=None)
    rows = _rows(imu)
    if not len(rows) or rows[-1, 0] < t_c - 1e-9:
        return None
    rows = rows[rows[:, 0] >= a - 1e-9]
    period = _period(rows)
    rows = rows[rows[:, 0] <= t_c - period + 1e-9]
    if len(rows) < 2 or period <= 0. or rows[-1, 0] - rows[0, 0] < MIN_IMU_COVERAGE * (t_c - a - period):
        return None
    last = float(rows[-1, 0])
    span_from = max(last - period, started_s)
    expected_rate = expected_rotation(profile, started_s, span_from, last + period) / (last + period - span_from)
    observed_rate = float(np.linalg.norm(rows[-1, 1:4]))
    rotation = dict(expected_rad_s=expected_rate, observed_rad_s=observed_rate, judged=bool(expected_rate >= min_rate),
                    at_rest=bool(observed_rate <= fraction * expected_rate), row_time_s=last)
    vertical = None
    if gravity_m_s2 is not None and rows.shape[1] >= 7 and np.isfinite(rows[:, 4:7]).all():
        # The specific force along the window's median specific-force direction (up while the vehicle is level and
        # accelerates vertically, the profiles' motion) minus |g|: the vertical acceleration, integrated over the
        # window from the profile's vertical velocity at its first row.
        force = rows[:, 4:7]
        axis = np.median(force, axis=0)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        up = force @ axis - float(gravity_m_s2)
        start_v = float(profile.state(max(float(rows[0, 0]) - started_s, 0.))['vertical_velocity_m_s'])
        observed_v = start_v + float((up[1:] * np.diff(rows[:, 0])).sum())
        expected_v = float(profile.state(max(last - started_s, 0.))['vertical_velocity_m_s'])
        vertical = dict(expected_m_s=expected_v, observed_m_s=observed_v, window_start_expected_m_s=start_v,
                        judged=bool(abs(expected_v) >= min_vertical),
                        at_rest=bool(observed_v * math.copysign(1., expected_v) <= fraction * abs(expected_v)))
    judged = [channel for channel in (rotation, vertical) if channel is not None and channel['judged']]
    return dict(receipt, rotation=rotation, vertical=vertical, judged=bool(judged),
                non_progress=bool(judged) and all(channel['at_rest'] for channel in judged),
                observed_rad=gyro_rotation(rows, a, last)[0], measured_until_s=last + period)
