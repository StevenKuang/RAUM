"""Bounded proposal handoff; goals never carry action authority.

Only the worker owns the slow planner. Completed proposals contain immutable
JSON, not mutable planner objects or executable actions. All clocks are actual
host monotonic timestamps; a reread never renews completion or expiry.
"""
from dataclasses import dataclass
import json
import math
import threading
import time


GOAL_MAP_POLICIES = ('exact_map_v1', 'historical_score_v1')


def goal_identity_compatible(goal_identity, current_identity, *, map_policy='exact_map_v1'):
    """A historical score may cross maps, never coordinate bases or time.

    The seven fields are episode, estimator, gauge, map revision, manifest SHA,
    geometry signature and gravity SHA. Source stores still authenticate every
    actual operand; this predicate grants no route or action authority.
    """
    if map_policy not in GOAL_MAP_POLICIES:
        raise ValueError('unknown goal map policy')
    if map_policy == 'exact_map_v1':
        return tuple(goal_identity) == tuple(current_identity)
    for identity in (goal_identity, current_identity):
        if not isinstance(identity, (list, tuple)) or len(identity) != 7:
            return False
        if (any(not isinstance(identity[i], str) or not identity[i] for i in (0, 1))
                or any(type(identity[i]) is not int or identity[i] < 0 for i in (2, 3))
                or any(not isinstance(identity[i], str) or len(identity[i]) != 64
                    or any(c not in '0123456789abcdef' for c in identity[i]) for i in (4, 5, 6))):
            return False
    return (all(goal_identity[i] == current_identity[i] for i in (0, 1, 2, 6))
            and (tuple(goal_identity) == tuple(current_identity)
                or goal_identity[3] < current_identity[3]))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class ProposalJob:
    job_id: str
    dependency_identity: tuple
    input_identity: tuple
    created_monotonic_s: float
    deadline_monotonic_s: float
    episode_deadline_monotonic_s: float
    payload: object

    def __post_init__(self):
        if (not self.job_id or not isinstance(self.dependency_identity, tuple)
                or not isinstance(self.input_identity, tuple)
                or not all(_finite(v) for v in (self.created_monotonic_s,
                    self.deadline_monotonic_s, self.episode_deadline_monotonic_s))
                or not self.created_monotonic_s < self.deadline_monotonic_s
                or self.deadline_monotonic_s > self.episode_deadline_monotonic_s
                # goal_job_deadline_s is at most 8 s (default 2 s).
                or self.deadline_monotonic_s - self.created_monotonic_s > 8.000000001):
            raise ValueError('invalid bounded goal proposal job')


# The goal result (catalog receipt with each topology region's reachable cell list, about 14 bytes per cell) is
# validated as one JSON blob before it is published. 2 MiB (the earlier bound) is reached at about 150 k
# reachable cells: in interior_0044 with a 10 m high canvas every goal job from 224 s on was computed and then
# refused (three flights: 76-107 s of 300 s without a goal). 16 MiB holds about 1.1 M cells (8800 m^3 of free space).
GOAL_RESULT_MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class GoalSet:
    job_id: str
    dependency_identity: tuple
    input_identity: tuple
    created_monotonic_s: float
    completed_monotonic_s: float
    expires_monotonic_s: float
    payload_json: bytes

    def read(self, dependency_identity, now, *, map_policy='exact_map_v1'):
        if (not _finite(now) or not goal_identity_compatible(self.dependency_identity,
                dependency_identity, map_policy=map_policy)
                or not self.completed_monotonic_s <= now < self.expires_monotonic_s):
            return None
        return json.loads(self.payload_json)


class GoalWorker:
    """One running job, one replacing pending input, one completed proposal.

    `compute` and `close_owner` run on this worker only. A failed job does not
    replace a prior still-valid result. Failures are recorded and surfaced via
    `last_failure`; callers must account for them rather than infer motion.
    """
    def __init__(self, compute, *, record=None, close_owner=None, finalize=None, clock=time.monotonic,
                 goal_score_lifetime_s=2.0):
        if (type(goal_score_lifetime_s) not in (int, float)
                or not 2. <= goal_score_lifetime_s <= 8. or not math.isfinite(goal_score_lifetime_s)):
            raise ValueError('goal_score_lifetime_s must be finite numeric in [2, 8] seconds')
        self.goal_score_lifetime_s = float(goal_score_lifetime_s)
        self.compute, self.record, self.close_owner, self.clock = compute, record, close_owner, clock
        self.finalize = finalize
        self.condition = threading.Condition()
        self.pending = self.running = self.completed = None
        self.thread = None
        self.stopped = False
        self.last_failure = None
        self.close_failure = None
        self.abstained = 0
        self.submitted = self.replaced = self.failed = self.published = 0
        self._last_identity = None

    def _emit(self, event, **fields):
        if event == 'goal_proposal_end' and self.goal_score_lifetime_s != 2.:
            fields['goal_score_lifetime_s'] = self.goal_score_lifetime_s
        if self.record is not None:
            self.record(dict(event=event, **fields))

    def submit(self, job):
        if not isinstance(job, ProposalJob):
            raise TypeError('goal worker requires a ProposalJob')
        with self.condition:
            if self.stopped or self.clock() >= job.deadline_monotonic_s:
                return False
            if job.input_identity == self._last_identity:
                return False
            self._last_identity = job.input_identity
            self.replaced += int(self.pending is not None)
            self.pending = job
            self.submitted += 1
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name='room-goal-owner', daemon=False)
                self.thread.start()
            self.condition.notify_all()
            return True

    def read(self, dependency_identity, *, map_policy='exact_map_v1'):
        with self.condition:
            value = self.completed
        return None if value is None else value.read(dependency_identity, self.clock(), map_policy=map_policy)

    def _run(self):
        try:
            while True:
                with self.condition:
                    while self.pending is None and not self.stopped:
                        self.condition.wait()
                    if self.stopped:
                        return
                    job, self.pending = self.pending, None
                    self.running = job
                self._emit('goal_proposal_begin', job_id=job.job_id,
                    dependency_identity=list(job.dependency_identity),
                    created_monotonic_s=job.created_monotonic_s,
                    deadline_monotonic_s=job.deadline_monotonic_s)
                finalized = False
                try:
                    if self.clock() >= job.deadline_monotonic_s:
                        raise TimeoutError('goal job expired before owner consumption')
                    result = self.compute(job)
                    # Validate the entire small result before atomically exposing it.
                    if not isinstance(result, dict) or not isinstance(result.get('goals'), list):
                        raise ValueError('goal producer returned no goal population')
                    if result.get('qualification', {}).get('admitted') is False:
                        self.abstained += 1
                        self._emit('goal_proposal_end', job_id=job.job_id, success=True,
                            admitted=False, qualification=result['qualification'])
                        continue
                    if len(result['goals']) > 48:
                        raise ValueError('goal population exceeds original capacity')
                    for goal in result['goals']:
                        if any(key in goal for key in ('action', 'feasible', 'full_execution_s')):
                            raise ValueError('proposal cannot contain execution authority')
                    result = dict(result, proposal_id=job.job_id,
                        dependency_identity=list(job.dependency_identity))
                    blob = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
                    if len(blob) > GOAL_RESULT_MAX_BYTES:
                        raise ValueError('goal result exceeds bounded handoff')
                    ended = self.clock()
                    if ended >= job.deadline_monotonic_s:
                        raise TimeoutError('goal proposal completed after its computation deadline')
                    expires = min(ended + self.goal_score_lifetime_s, job.episode_deadline_monotonic_s)
                    result = dict(result, completed_monotonic_s=ended, expires_monotonic_s=expires)
                    if self.goal_score_lifetime_s != 2.:
                        result['goal_score_lifetime_s'] = self.goal_score_lifetime_s
                    blob = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
                    batch = GoalSet(job.job_id, job.dependency_identity, job.input_identity,
                        job.created_monotonic_s, ended, expires, blob)
                    with self.condition:
                        if self.clock() >= job.deadline_monotonic_s:
                            raise TimeoutError('goal result expired before atomic publication')
                        if not self.stopped:
                            if self.finalize is not None:
                                self.finalize(job, True)
                            finalized = True
                            self.completed = batch
                            self.published += 1
                            admitted = True
                        else:
                            admitted = False
                    self._emit('goal_proposal_end', job_id=job.job_id, success=True,
                        admitted=admitted, completed_monotonic_s=ended,
                        expires_monotonic_s=expires, goal_count=len(result['goals']))
                except Exception as error:
                    with self.condition:
                        self.failed += 1
                        self.last_failure = dict(job_id=job.job_id,
                            type=type(error).__name__, message=str(error))
                    self._emit('goal_proposal_end', success=False, **self.last_failure)
                finally:
                    if not finalized and self.finalize is not None:
                        self.finalize(job, False)
                    with self.condition:
                        self.running = None
                        self.condition.notify_all()
        except Exception as error:
            self.close_failure = dict(type=type(error).__name__, message=str(error))
            self._emit('goal_owner_failed', error=self.close_failure)
        finally:
            if self.close_owner is not None:
                try:
                    self.close_owner()
                except Exception as error:
                    self.close_failure = dict(type=type(error).__name__, message=str(error))
                    self._emit('goal_owner_cleanup_failed', error=self.close_failure)

    def stop_admission(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify_all()

    def close(self, deadline_monotonic_s):
        self.stop_admission()
        if self.thread is not None:
            self.thread.join(max(0., deadline_monotonic_s - self.clock()))
        clean = self.thread is None or not self.thread.is_alive()
        receipt = dict(clean_exit=clean, submitted=self.submitted,
            replaced_pending=self.replaced, published=self.published, failed=self.failed,
            abstained=self.abstained, last_failure=self.last_failure,
            close_failure=self.close_failure)
        if not clean:
            raise TimeoutError('goal owner did not join before original cleanup deadline')
        if self.close_failure is not None:
            raise RuntimeError('goal owner cleanup failed: '+self.close_failure['message'])
        return receipt
