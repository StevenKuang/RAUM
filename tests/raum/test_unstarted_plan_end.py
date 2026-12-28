"""unstarted_plan_end own_v1 (policy/own_progress.UNSTARTED_END_POLICIES).

Under own_progress_v1 a plan is judged once its command has started. On the whole-action platform rule a command can end
before it starts; the plan then left no own end and the same goal's plan was issued again from the same place
(interior_0044 at D0: 140 such plans in 190 s). own_v1: the terminal event of a plan that never started says
when to judge, the own pose after it says whether the plan arrived; a plan that expected translation and did not arrive
becomes an own-end record like any other and withholds its goal through goal_set_aside own_end_v1. Built on the host
stand-ins of test_goal_set_aside.py; the hooks run through their real entry points (on_action_feedback, _published)."""
import copy
import json

import numpy as np
import pytest

import test_goal_set_aside as sa
from test_continuous_handover import running_plan
from test_init_watchdog import make_host
from test_own_progress import turn_world

from raum.planning import own_ends as oe
from raum.planning.goal_refusals import make_basis
from raum.policy import goal_actions as ga
from raum.policy import own_progress as op

UNSTARTED = dict(sa.SET_ASIDE, unstarted_plan_end='own_v1')


@pytest.fixture(autouse=True)
def plain_feedback(monkeypatch):
    # As test_own_progress.py: the parent's feedback validation is the platform contract, tested elsewhere.
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'on_action_feedback', lambda self, feedback: None, raising=False)


def host(tmp_path, monkeypatch, **updates):
    agent = make_host(tmp_path, monkeypatch, **dict(UNSTARTED, **updates))
    agent.ever_ready = True
    monkeypatch.setattr(ga, 'is_validated_composite', lambda pin: True)
    monkeypatch.setattr(agent, '_produce_ready_goal', lambda publication: None)
    return agent


def issued(agent, request_id, *, world=None, goal=sa.GOAL):
    """A plan the method issued (3 m along +x to goal-a) whose command has not started."""
    plan = running_plan(agent, started_s=None)
    plan.update(gauge=tuple(sa.GAUGE))
    if world is not None:
        plan['world'] = world
    if goal is not None:
        plan['goal'] = copy.deepcopy(goal)
    agent._motion_plans[request_id] = plan
    return plan


def ended_unstarted(agent, request_id, time_s, reason='collision_proposal_refused', event='command_rejected'):
    agent.on_action_feedback(dict(request_id=request_id, event=event, reason=reason, episode_time_s=time_s))


def test_two_plans_that_never_started_and_did_not_move_withhold_their_goal(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    for request_id, end_s, x in (('route-1', 28.7, .02), ('route-2', 29.7, .03)):
        issued(agent, request_id)
        ended_unstarted(agent, request_id, end_s)
        assert request_id not in agent._motion_plans and agent._motion_current is None
        sa.publish(agent, [x, 0., 0.], end_s + .1)             # the own estimate after the end: still at the start
    rows = agent.events('own_end_recorded')
    assert [r['request_id'] for r in rows] == ['route-1', 'route-2'] and [r['active_records'] for r in rows] == [1, 2]
    assert all(r['end_kind'] == 'command_unstarted' and r['goal_id'] == 'goal-a' for r in rows)
    assert rows[0]['end_time_s'] == 28.7 and rows[0]['expected_m'] == pytest.approx(3.)
    assert rows[0]['remaining_m'] == pytest.approx(2.98)
    saved = [json.loads(blob) for blob in agent._goal_own_ends]
    assert all('reason' not in r and 'event' not in r for r in saved)           # no platform reason or verdict kept
    assert not agent.events('motion_plan_ended')                                # nothing was executing
    kept, committed, receipt = oe.filter_set_aside_goals(
        [dict(sa.GOAL), sa.goal('elsewhere', 5.)], dict(sa.GOAL), agent._goal_own_ends,
        make_basis('episode', sa.GAUGE[1], sa.GAUGE[2], np.eye(4)), sa.pose(.04), 30.)
    assert [g['goal_id'] for g in kept] == ['elsewhere'] and committed is None and receipt['matching'] == {'goal-a': 2}


def test_the_reason_of_the_terminal_event_is_never_read(tmp_path, monkeypatch):
    records = []
    for index, reason in enumerate((None, 'collision_proposal_refused', 'anything else')):
        agent = host(tmp_path, monkeypatch)
        issued(agent, 'route-1')
        ended_unstarted(agent, 'route-1', 28.7, reason)
        sa.publish(agent, [.02, 0., 0.], 28.8)
        records.append(agent._goal_own_ends)
    assert len(records[0]) == 1 and records[0] == records[1] == records[2]


def test_only_a_translating_plan_that_never_started_is_judged(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    issued(agent, 'turn-1', world=turn_world())                 # an in-place turn expects no translation
    ended_unstarted(agent, 'turn-1', 28.7)
    (row,) = agent.events('own_end_not_judged')
    assert row['why'] == 'in_place' and row['end_kind'] == 'command_unstarted'
    issued(agent, 'route-2', goal=None)                         # a plan that routes to no goal
    ended_unstarted(agent, 'route-2', 29.)
    assert agent.events('own_end_not_judged')[-1]['why'] == 'no_goal_identity'
    issued(agent, 'route-4')                                    # superseded before its start: not judged
    ended_unstarted(agent, 'route-4', 31., reason='superseded', event='command_expired')
    sa.publish(agent, [.02, 0., 0.], 31.1)
    assert agent.events('own_end_recorded') == [] and agent._goal_own_ends == ()
    assert len(agent.events('own_end_not_judged')) == 2


def test_a_vehicle_that_did_arrive_records_nothing(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    issued(agent, 'route-1')
    ended_unstarted(agent, 'route-1', 28.7)
    sa.publish(agent, [2.9, 0., 0.], 28.8)                      # the own estimate is at the plan's end anyway
    (row,) = agent.events('own_end_not_judged')
    assert row['why'] == 'arrived' and agent._goal_own_ends == ()
