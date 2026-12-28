"""plan_overdue_end own_v1 (policy/own_progress.overdue_check; stalls came from the commitment hold: one command
of a flight on apartment_1 at D0, nominal 4.36 s, ran 59.3 s on the platform;
own_progress_v1 does not judge past a plan's nominal end and the host held idle turns for its 15 s open-motion cap).

The host ends the executing plan when its own clock is OVERDUE_W_S past the plan's nominal end, the command has had no
terminal feedback (the event; no reason is read) and its own pose estimate is farther than ARRIVE_M from the plan's last
sample. The end is an own-progress end (reactive cause own_non_progress, the goal_set_aside own_end_v1 hooks) and the
plan's command no longer holds idle turns as open motion; in-place turns are never ended this way. Built on the host
stand-ins of test_goal_set_aside.py / test_own_progress.py; the hooks run through their real entry points
(on_action_feedback, _published, plan)."""
import json

import numpy as np
import pytest

import test_goal_set_aside as sa
from test_continuous_handover import timed_world
from test_init_watchdog import control_request, make_host
from test_own_progress import at, turn_world

from raum.policy import goal_actions as ga
from raum.policy import own_progress as op

OVERDUE = dict(sa.SET_ASIDE, plan_overdue_end='own_v1')


@pytest.fixture(autouse=True)
def plain_feedback(monkeypatch):
    # As test_own_progress.py: the parent's feedback validation is the platform contract, tested elsewhere.
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'on_action_feedback', lambda self, feedback: None, raising=False)


def host(tmp_path, monkeypatch, **updates):
    agent = make_host(tmp_path, monkeypatch, **dict(OVERDUE, **updates))
    agent.ever_ready = True
    monkeypatch.setattr(ga, 'is_validated_composite', lambda pin: True)
    monkeypatch.setattr(agent, '_produce_ready_goal', lambda publication: None)
    return agent


def at_episode(agent, time_s):
    agent.clock['now'] = agent.context['epoch_monotonic_s'] + time_s


def overdue_plan(agent, x=1., started_s=25., world=None, request_id='route-1'):
    """A 6 s plan along +x (0 .. 3 m) started at 25 s (nominal end 31 s); own estimates at ``x`` from 30 to 33 s."""
    plan = sa.executing(agent, request_id, started_s, world=world)
    for t in np.arange(30., 33.01, .5):
        sa.publish(agent, [x, 0., 0.], float(t))
    return plan


# ---- the pure verdict ----

def test_declared_constants():
    from raum.planning import own_ends
    assert op.OVERDUE_W_S == 2. and op.OVERDUE_END_POLICIES == ('none', 'own_v1')
    assert op.overdue_declared() == dict(policy='own_v1', overdue_w_s=2., arrive_m=own_ends.ARRIVE_M,
                                         min_expected_m=own_ends.OWN_END_MIN_EXPECTED_M)
    assert ga.RaumGoalActionAgent.OPEN_MOTION_MAX_S == 15.


def test_the_pure_overdue_verdict():
    plan = dict(started_s=25., world=timed_world(6.))            # 0 .. 3 m along +x, nominal end 31 s
    still = [(float(t), at([1., 0., 0.])) for t in np.arange(30., 33.01, .1)]
    assert op.overdue_check(plan, still, 32.99) is None             # not yet OVERDUE_W_S past the nominal end
    verdict = op.overdue_check(plan, still, 33.)
    assert verdict['overdue'] and verdict['judged'] and verdict['why'] is None
    assert verdict['remaining_m'] == pytest.approx(2.) and verdict['pose_time_s'] == pytest.approx(33.)
    assert (verdict['nominal_end_s'], verdict['overdue_s'], verdict['expected_m']) == (31., pytest.approx(2.), 3.)
    for x, overdue in ((2.74, True), (2.75, False), (3., False), (3.3, True)):
        verdict = op.overdue_check(plan, [(32., at([x, 0., 0.]))], 33.5)
        assert verdict['overdue'] is overdue and verdict['remaining_m'] == pytest.approx(abs(3. - x))
    before = [(t, p) for t, p in still if t < 31.]                  # no own estimate since the nominal end
    verdict = op.overdue_check(plan, before, 40.)
    assert not verdict['judged'] and not verdict['overdue'] and verdict['why'] == 'no_own_pose_since_nominal_end'
    verdict = op.overdue_check(dict(started_s=25., world=turn_world()), still, 40.)
    assert not verdict['overdue'] and verdict['why'] == 'in_place' and verdict['expected_m'] == pytest.approx(0.)
    assert op.overdue_check(dict(plan, end_s=2.), still, 40.) is None          # held by a hover
    assert op.overdue_check(dict(world=timed_world(6.)), still, 40.) is None   # not started


# ---- the host ----


def test_an_overdue_plan_far_from_its_end_ends_once_with_the_own_progress_cause(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    causes = []

    class Child:
        def plan_open(self, request_id):
            return True

        def plan_ended(self, request_id, *, end_s, cause):
            causes.append((request_id, round(end_s, 6), cause))
            return True
    plan = overdue_plan(agent)
    agent._reactive = Child()                                          # the child of the started plan
    at_episode(agent, 32.9)
    assert agent._own_overdue_check(dict(request_id='decision-8')) is None and agent._motion_current is plan
    at_episode(agent, 33.1)
    receipt = agent._own_overdue_check(dict(request_id='decision-9'))
    assert agent._motion_current is None and agent.events('own_overdue_end') == [receipt]
    assert receipt['request_id'] == 'route-1' and receipt['decision_request_id'] == 'decision-9'
    assert receipt['policy'] == 'own_v1' and receipt['nominal_end_s'] == 31. and receipt['overdue_s'] == pytest.approx(2.1)
    assert receipt['remaining_m'] == pytest.approx(2.) and receipt['pose_time_s'] == 33. and receipt['time'] == pytest.approx(33.1)
    assert receipt['reactive_plan_end'] == dict(cause='own_non_progress', forwarded=True, open_before=True)
    assert causes == [('route-1', 8.1, 'own_non_progress')] and 'reason' not in receipt
    from raum.reactive import contract as C
    assert 'own_non_progress' in C.PLAN_END_CAUSES
    assert agent._own_overdue_check(dict(request_id='decision-10')) is None and len(agent.events('own_overdue_end')) == 1
    # goal_set_aside own_end_v1: the end is judged from the own pose after it and becomes a record of the plan's goal
    assert agent._own_end_pending and not agent.events('own_end_recorded')
    sa.publish(agent, [1., 0., 0.], 33.2)
    (row,) = agent.events('own_end_recorded')
    assert row['end_kind'] == 'own_overdue_end' and row['end_time_s'] == pytest.approx(33.1)
    assert row['remaining_m'] == pytest.approx(2.) and row['goal_id'] == sa.GOAL['goal_id']
    assert json.loads(agent._goal_own_ends[0])['goal_id'] == sa.GOAL['goal_id']
    sa.complete(agent, 'route-1', 40., 'lookahead_stop')               # the platform's much later completion
    (again,) = agent.events('own_end_not_judged')
    assert again['why'] == 'end_already_noted' and len(agent._goal_own_ends) == 1


@pytest.mark.parametrize('x', [2.8, 3., 3.2])
def test_a_plan_that_arrived_is_not_ended(tmp_path, monkeypatch, x):
    agent = host(tmp_path, monkeypatch)
    plan = overdue_plan(agent, x=x)
    at_episode(agent, 40.)
    assert agent._own_overdue_check(dict(request_id='d1')) is None and agent._motion_current is plan
    assert not agent.events('own_overdue_end')


def test_an_in_place_turn_follows_the_in_place_rules(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = overdue_plan(agent, world=turn_world())
    at_episode(agent, 45.)
    assert agent._own_overdue_check(dict(request_id='d1')) is None and agent._motion_current is plan
    assert agent._own_progress_check(dict(request_id='d1')) is None          # nor by own non-progress
    assert not agent.events('own_overdue_end') and not agent.events('own_progress_end')


@pytest.mark.parametrize('event,reason', [('command_expired', 'superseded'), ('command_expired', 'action_ttl'),
                                          ('command_rejected', 'collision_proposal_refused')])
def test_a_command_with_terminal_feedback_is_not_an_overdue_plan(tmp_path, monkeypatch, event, reason):
    """Under own_progress_v1 these events leave the plan executing; with its command terminated it is not overdue."""
    agent = host(tmp_path, monkeypatch)
    plan = overdue_plan(agent)
    agent.on_action_feedback(dict(request_id='route-1', event=event, reason=reason, episode_time_s=32.))
    at_episode(agent, 40.)
    assert agent._motion_current is plan and agent._own_overdue_check(dict(request_id='d1')) is None
    assert not agent.events('own_overdue_end')


def test_the_gauge_and_frame_are_the_plans(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = sa.executing(agent, 'route-1', 25.)
    for t in np.arange(30., 33.01, .5):        # far from the end, but in another gauge: no own pose of the plan
        sa.publish(agent, [1., 0., 0.], float(t), gauge=('episode', 'episode:native', 2))
    at_episode(agent, 34.)
    assert agent._own_overdue_check(dict(request_id='d1')) is None and agent._motion_current is plan
    gravity = np.eye(4)
    gravity[:3, 3] = [2., 0., 0.]                                       # planner frame = gravity @ estimator world
    plan['gravity'] = gravity
    sa.publish(agent, [1., 0., 0.], 34.1)                              # x = 3 in the plan's frame: arrived
    assert agent._own_overdue_check(dict(request_id='d2')) is None and agent._motion_current is plan


def test_a_decision_runs_the_overdue_check_before_it_plans(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    overdue_plan(agent)
    at_episode(agent, 33.1)
    sentinel, seen = ga.AgentAction.hover(.2), []

    def parent_plan(self, observation, *, state_ref, request):
        seen.append(self._motion_current)
        return sentinel
    monkeypatch.setattr(type(agent).__mro__[1], 'plan', parent_plan)
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    request = dict(control_request(agent, 'decision-7'), state_ref=dict(revision=7))
    assert agent.plan(None, state_ref=request['state_ref'], request=request) is sentinel
    (row,) = agent.events('own_overdue_end')
    assert row['decision_request_id'] == 'decision-7' and seen == [None]


def idle_turn():
    return ga.AgentAction.from_dict(dict(kind='trajectory', frame='camera', capture_mode='last', target=None,
                                         waypoints=[[0., 0., 0., .5, 0.]], times=[1.]))


@pytest.mark.parametrize('enabled', [False, True])
def test_the_overdue_end_releases_the_open_motion_idle_turn_hold(tmp_path, monkeypatch, enabled):
    """own_motion_v2 holds idle turns while a moving command is open, up to OPEN_MOTION_MAX_S after its start (d0 02:
    idle_turn_stale_anchor open_motion=[decision-409] for 15 s). The overdue end releases the plan's command."""
    agent = host(tmp_path, monkeypatch, turn_hold='own_motion_v2',
                 **({} if enabled else dict(plan_overdue_end='none')))
    agent._issued_motion = {'route-1': True}                           # plan(): the route's action moved the vehicle
    opened_at = agent.clock['now']
    overdue_plan(agent)
    assert list(agent._open_motion) == ['route-1']
    monkeypatch.setattr(type(agent).__mro__[1], 'plan', lambda self, observation, *, state_ref, request: idle_turn())
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    at_episode(agent, 33.1)
    request = dict(control_request(agent, 'decision-9'), state_ref=dict(revision=7))
    action = agent.plan(None, state_ref=request['state_ref'], request=request)
    if enabled:
        (row,) = agent.events('own_overdue_end')
        assert row['open_motion_released'] is True and agent._open_motion == {}
        assert action.kind == 'trajectory' and agent.events('turn_hold_set')        # the idle turn is issued
        assert not [r for r in agent.events('motion_continued') if r['reason'] == 'idle_turn_stale_anchor']
        return
    assert action.kind == 'continue' and agent.events('motion_continued')[-1]['reason'] == 'idle_turn_stale_anchor'
    assert agent.events('motion_continued')[-1]['open_motion'] == ['route-1'] and not agent.events('own_overdue_end')
    # the cap itself is unchanged: the entry holds until OPEN_MOTION_MAX_S after the command started
    request = dict(request, reference_time_s=40.)
    assert agent._idle_turn_anchor_stale(request, opened_at + agent.OPEN_MOTION_MAX_S - .1)['open_motion'] == ['route-1']
    assert agent._idle_turn_anchor_stale(request, opened_at + agent.OPEN_MOTION_MAX_S + .1) is None


@pytest.mark.parametrize('enabled', [False, True])
def test_an_own_non_progress_end_releases_the_open_motion_only_with_the_option(tmp_path, monkeypatch, enabled):
    agent = host(tmp_path, monkeypatch, turn_hold='own_motion_v2',
                 **({} if enabled else dict(plan_overdue_end='none')))
    agent._issued_motion = {'route-1': True}
    sa.executing(agent, 'route-1', 27.)
    for t in np.arange(27., 29.01, .1):
        sa.publish(agent, [0., 0., 0.], float(t))
    receipt = agent._own_progress_check(dict(request_id='decision-9'))
    assert receipt is not None and agent._motion_current is None
    assert receipt.get('open_motion_released', None) is (True if enabled else None)
    assert ('open_motion_released' in receipt) is enabled and (agent._open_motion == {}) is enabled


class Poisoned(sa.PoisonedReason):
    pass


def scenario(agent, reason, feedback=dict):
    """route-0 superseded by route-1 (started 25 s), stalled far from its end; overdue at 33.1 s; its command completes
    at 40 s. ``reason`` rides on every terminal feedback."""
    agent._motion_plans['route-0'] = sa.running_plan(agent, started_s=None)
    agent.on_action_feedback(feedback(request_id='route-0', event='command_started', episode_time_s=20.))
    sa.executing(agent, 'route-1', 25.)
    agent.on_action_feedback(feedback(request_id='route-0', event='command_expired', reason=reason, episode_time_s=25.))
    for t in np.arange(30., 33.01, .5):
        sa.publish(agent, [1., 0., 0.], float(t))
    at_episode(agent, 33.1)
    agent._own_overdue_check(dict(request_id='decision-9'))
    sa.publish(agent, [1., 0., 0.], 33.2)
    agent.on_action_feedback(feedback(request_id='route-1', event='command_completed', reason=reason,
                                      episode_time_s=40.))
    rows = [row for row in agent.records if str(row.get('event', '')).startswith(('own_end', 'own_overdue'))
            or row.get('event') == 'motion_plan_ended']
    return rows, tuple(agent._goal_own_ends)


@pytest.mark.parametrize('reason', ['lookahead_stop', 'partial_collision', 'superseded', 'goal_completed', ''])
def test_the_feedback_reason_is_never_read(tmp_path, monkeypatch, reason):
    """Mutation test: identical ends, records and receipts whatever reason the feedback carries."""
    baseline = scenario(host(tmp_path, monkeypatch), None)
    assert [row['event'] for row in baseline[0]] == ['own_overdue_end', 'own_end_recorded', 'motion_plan_ended',
                                                     'own_end_not_judged'] and len(baseline[1]) == 1
    assert scenario(host(tmp_path, monkeypatch), reason) == baseline
    assert scenario(host(tmp_path, monkeypatch), reason, Poisoned) == baseline     # any read of it fails


def test_default_none_keeps_the_plan_and_the_hold(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch, plan_overdue_end='none', turn_hold='own_motion_v2')
    agent._issued_motion = {'route-1': True}
    plan = overdue_plan(agent)
    checked = []
    monkeypatch.setattr(agent, '_own_overdue_check', checked.append)
    monkeypatch.setattr(type(agent).__mro__[1], 'plan', lambda self, observation, *, state_ref, request: idle_turn())
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    at_episode(agent, 40.)
    request = dict(control_request(agent, 'decision-9'), state_ref=dict(revision=7))
    agent.plan(None, state_ref=request['state_ref'], request=request)
    assert checked == [] and agent._motion_current is plan and list(agent._open_motion) == ['route-1']
    assert not agent.events('own_overdue_end')
