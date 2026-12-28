"""takeover_motion_policy.

hover_hold_v1 (default) treats every non-plan command start as a hover that holds the executing plan's pose. After an
idle turn, a lockup escape or a stall turn the next route spliced from a pose the vehicle had left (interior_0044:
every decision from 164.7 s). invalidate_nonplan_v1 drops the take-over state when a command that moves the vehicle but
is not a timed plan starts; a hover still holds the plan's pose."""
import pytest

import test_init_watchdog
from test_continuous_handover import CONT, running_plan
from test_init_watchdog import make_host

from raum.policy import goal_actions as ga
from raum.ports.api import AgentAction


@pytest.fixture(autouse=True)
def plain_feedback(monkeypatch):
    # The parent's seven-field feedback validation is the platform contract, tested elsewhere
    # (test_embodiment_limits.py stubs it the same way); only the motion-state branch is under test.
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'on_action_feedback', lambda self, feedback: None, raising=False)


def started(request_id, t):
    return dict(request_id=request_id, event='command_started', episode_time_s=t)


def decide(agent, monkeypatch, request_id, action):
    """plan() with the decision itself stubbed: the wrapper's bookkeeping is what is tested."""
    monkeypatch.setattr(type(agent), '_plan_decision', lambda self, observation, *, state_ref, request: action)
    return agent.plan(None, state_ref=None, request=dict(request_id=request_id))


def without_recipe_policy(monkeypatch):
    """The live recipe (configs/working.yaml) sets invalidate_nonplan_v1; the code default is
    what an omitted option gives."""
    monkeypatch.delitem(test_init_watchdog.RECIPE, 'takeover_motion_policy', raising=False)


def test_option_parses_and_names_the_variant(tmp_path, monkeypatch):
    without_recipe_policy(monkeypatch)
    default = make_host(tmp_path, monkeypatch, **CONT)
    assert default.takeover_motion_policy == 'hover_hold_v1' and '-takeover_' not in default.info().name
    agent = make_host(tmp_path, monkeypatch, takeover_motion_policy='invalidate_nonplan_v1', **CONT)
    assert '-takeover_invalidate_nonplan_v1' in agent.info().name
    with pytest.raises(ValueError, match='takeover_motion_policy'):
        make_host(tmp_path, monkeypatch, takeover_motion_policy='bogus', **CONT)


@pytest.mark.parametrize('action', [AgentAction.move_rel([0., 0., 0.], dyaw=.4),            # idle / stall turn
                                    AgentAction.move_rel([0., 0., -.4], dyaw=0.)])          # lockup escape
def test_a_non_plan_motion_start_invalidates_the_take_over_state(tmp_path, monkeypatch, action):
    agent = make_host(tmp_path, monkeypatch, takeover_motion_policy='invalidate_nonplan_v1', **CONT)
    agent._motion_current = running_plan(agent, started_s=25.)
    assert decide(agent, monkeypatch, 'escape-1', action) is action
    agent.on_action_feedback(started('escape-1', 27.))
    assert agent._motion_current is None
    (receipt,) = agent.events('motion_state_invalidated')
    assert receipt['request_id'] == 'escape-1' and receipt['command_kind'] == action.kind
    assert agent._motion_state_payload()['current'] is None  # the planner process predicts from the current pose


def test_a_hover_still_holds_the_plan_pose(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, takeover_motion_policy='invalidate_nonplan_v1', **CONT)
    agent._motion_current = running_plan(agent, started_s=25.)
    decide(agent, monkeypatch, 'brake-1', AgentAction.hover(.2))
    agent.on_action_feedback(started('brake-1', 27.))
    assert agent._motion_current is not None and agent._motion_current['end_s'] == pytest.approx(2.)
    assert not agent.events('motion_state_invalidated')


def test_a_registered_timed_plan_is_not_treated_as_non_plan_motion(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, takeover_motion_policy='invalidate_nonplan_v1', **CONT)
    route = AgentAction.move_rel([0., 0., -1.], dyaw=0.)
    agent._motion_plans['route-1'] = running_plan(agent, started_s=None)
    decide(agent, monkeypatch, 'route-1', route)
    assert 'route-1' not in agent._nonplan_motion_requests


def test_default_policy_keeps_the_historical_hover_hold(tmp_path, monkeypatch):
    without_recipe_policy(monkeypatch)
    agent = make_host(tmp_path, monkeypatch, **CONT)
    agent._motion_current = running_plan(agent, started_s=25.)
    decide(agent, monkeypatch, 'escape-1', AgentAction.move_rel([0., 0., -.4], dyaw=0.))
    agent.on_action_feedback(started('escape-1', 27.))
    assert agent._motion_current is not None and agent._motion_current['end_s'] == pytest.approx(2.)
    assert not agent._nonplan_motion_requests


def test_the_issued_record_is_bounded(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, takeover_motion_policy='invalidate_nonplan_v1', **CONT)
    turn = AgentAction.move_rel([0., 0., 0.], dyaw=.4)
    for k in range(agent.NONPLAN_MOTION_MEMORY + 10):
        decide(agent, monkeypatch, 'turn-%d' % k, turn)
    assert len(agent._nonplan_motion_requests) == agent.NONPLAN_MOTION_MEMORY
    assert 'turn-0' not in agent._nonplan_motion_requests


# plan_terminal_policy (2026-11-08, platform lookahead_stop_v1): a platform stop ends the executing plan.

def terminal(request_id, event, reason, t):
    return dict(request_id=request_id, event=event, reason=reason, episode_time_s=t)
