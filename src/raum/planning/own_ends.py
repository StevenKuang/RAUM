"""goal_set_aside own_end_v1: bounded memory of the method's own plan ends that did not arrive; never occupancy
evidence and never a platform verdict (it answers the own-progress plan-end loop on an
unseen obstacle).

A plan end is the host's own end of an executing motion plan under plan_terminal_policy own_progress_v1: its command's
completion event (whatever its reason, which is never read) or the method's own non-progress check. It is judged from
the host's own pose estimate at (or just after) the end, in the plan's own gravity-aligned planner frame and gauge,
against the plan's last timed sample: a plan that expected translation (in-place turns never) and ended farther than
ARRIVE_M from its last sample becomes a record (basis as goal_refusals.make_basis, start_pose = the own pose at the end,
target_pose = the target of the goal the plan was routing to). Goal production withholds a candidate goal (and the
committed goal) while at least K active records match it: recorded within TTL_S, recorded from within START_M of the
current own pose, aimed within TARGET_M of the goal's target. A deployed vehicle sees the same (its own brake, its own
avoidance, its own estimate not arriving); no platform reason, refusal, stop event or stop location enters.

Pure functions over method-visible data; the identity checks are goal_refusals' (an invalid record is never spatial
evidence)."""
import json

import numpy as np

from raum.planning.goal_refusals import _basis, _pose, _time, make_basis  # noqa: F401  (make_basis: the basis)

POLICY = 'own_end_v1'
GOAL_SET_ASIDE_POLICIES = ('none', POLICY)
# Declared constants (frozen with the round). A plan whose first and last timed samples are less than
# OWN_END_MIN_EXPECTED_M apart expects no translation (in-place turns, the level arc turns' ~6.5 cm camera arc; as
# own_progress.MIN_EXPECTED_M) and is never judged; an own pose within ARRIVE_M of the plan's last sample arrived; an end
# without an own pose at or after it in the plan's gauge within OWN_END_MAX_WAIT_S (episode time) is not judged.
OWN_END_MIN_EXPECTED_M = .1
ARRIVE_M = .25
OWN_END_MAX_WAIT_S = 2.
# Set-aside: K active matching records withhold a goal; a record is active for TTL_S and from within START_M of the
# current own pose, and matches a goal whose target is within TARGET_M of the record's target.
K = 2
TTL_S, START_M, TARGET_M, MAX_RECORDS = 30., .5, .4, 256


def declared():
    return dict(policy=POLICY, own_end_min_expected_m=OWN_END_MIN_EXPECTED_M, arrive_m=ARRIVE_M,
                own_end_max_wait_s=OWN_END_MAX_WAIT_S, k=K, ttl_s=TTL_S, start_m=START_M, target_m=TARGET_M,
                max_records=MAX_RECORDS)


def plan_goal(row):
    """The goal identity an admitted catalog row routes to (its goal_id and the goal's target pose, planner frame), or
    None when the row carries none."""
    if not isinstance(row, dict):
        return None
    goal_id, target = row.get('goal_id'), _pose(row.get('target_pose_c2w_cv'))
    if not isinstance(goal_id, str) or not goal_id or target is None:
        return None
    return dict(goal_id=goal_id, target_pose_c2w_cv=target.tolist())


def _sample_position(sample):
    pose = np.asarray(sample['c2w'], dtype=float)
    return pose[:3, 3] if pose.shape == (4, 4) and np.isfinite(pose).all() else None


def judge_end(world, own_pose):
    """(expected_m, remaining_m, why) of a plan end. ``world``: the plan's timed samples (planner frame); ``own_pose``:
    the own pose estimate at the end in the same frame, or None (not looked up yet). expected_m is the chord of the
    first and last sample; remaining_m the own pose's distance to the last sample. why: 'invalid_plan' (no usable
    samples), 'in_place' (expects no translation; never judged), None (own pose still needed), 'arrived' or
    'not_arrived' (a record)."""
    try:
        first, last = _sample_position(world[0]), _sample_position(world[-1])
    except (TypeError, KeyError, IndexError, ValueError):
        first = last = None
    if first is None or last is None:
        return None, None, 'invalid_plan'
    expected = float(np.linalg.norm(last - first))
    if expected < OWN_END_MIN_EXPECTED_M:
        return expected, None, 'in_place'
    if own_pose is None:
        return expected, None, None
    remaining = float(np.linalg.norm(np.asarray(own_pose, dtype=float)[:3, 3] - last))
    return expected, remaining, 'arrived' if remaining <= ARRIVE_M else 'not_arrived'


def make_own_end_record(basis, start_pose, target_pose, request_id, goal_id, time_s):
    start, target = _pose(start_pose), _pose(target_pose)
    basis = _basis(basis)
    if (basis is None or start is None or target is None or not _time(time_s) or not isinstance(request_id, str)
            or not request_id or not isinstance(goal_id, str) or not goal_id):
        return None
    try:
        return json.dumps(dict(basis=basis, start_pose=start.tolist(), target_pose=target.tolist(),
            request_id=request_id, goal_id=goal_id, time_s=time_s),
            sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError):
        return None


def live_records(records, now_s):
    """The records not yet expired at now_s (younger than TTL_S; the host prunes on append, and a record of a later end
    judged first is kept), the newest MAX_RECORDS."""
    kept = []
    for blob in tuple(records):
        try:
            if now_s - json.loads(blob)['time_s'] < TTL_S:
                kept.append(blob)
        except (TypeError, ValueError, KeyError):
            continue
    return tuple(kept[-MAX_RECORDS:])


def filter_set_aside_goals(candidates, committed, records, basis, current_pose, now_s, *, k=K):
    current = _pose(current_pose)
    basis = _basis(basis)
    active = []
    if basis is not None and current is not None and _time(now_s):
        for blob in tuple(records)[-MAX_RECORDS:]:
            try:
                row = json.loads(blob)
                start, target = _pose(row['start_pose']), _pose(row['target_pose'])
                if (_basis(row['basis']) == basis and start is not None and target is not None
                        and _time(row['time_s']) and 0 <= now_s-row['time_s'] < TTL_S
                        and np.linalg.norm(current[:3, 3]-start[:3, 3]) <= START_M):
                    active.append(target[:3, 3])
            except (TypeError, ValueError, KeyError, IndexError):
                continue  # Invalid identity is never spatial evidence.

    def matching(goal):
        target = _pose(goal.get('target_pose_c2w_cv'))
        return 0 if target is None else sum(1 for t in active if np.linalg.norm(target[:3, 3]-t) <= TARGET_M)
    counts = [matching(g) for g in candidates]
    kept = [g for g, n in zip(candidates, counts) if n < k]
    committed_count = None if committed is None else matching(committed)
    committed_withheld = committed_count is not None and committed_count >= k
    receipt = dict(policy=POLICY, k=k, active=len(active),
        matching={str(g.get('goal_id')): n for g, n in zip(candidates, counts) if n},
        committed_matching=committed_count, withheld=len(candidates)-len(kept),
        committed_withheld=bool(committed_withheld),
        reason='missing_basis_or_pose' if basis is None or current is None else
               'repeated_own_end_withheld' if len(kept) != len(candidates) or committed_withheld else
               'no_repeated_own_end')
    return kept, None if committed_withheld else committed, receipt
