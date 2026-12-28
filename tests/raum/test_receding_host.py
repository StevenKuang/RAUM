"""command_policy receding_v1 on the goal-action host: a new admitted plan becomes the intent and only its first
executor_prefix_s is issued; later decisions continue the intent without a planner round trip; the planner decides
at the handover horizon, after an early end of a prefix (platform stop) or a gauge change. Built on the host
stand-ins of test_init_watchdog.py / test_continuous_handover.py."""
from types import SimpleNamespace

import numpy as np
import pytest

from test_continuous_handover import CONT, snapshot
from test_init_watchdog import make_host

from raum.planning.routes import WORLD_YUP_TO_ZUP, pose_to_c2w_cv, timed_route_components
from raum.policy import goal_actions as ga
from activebench.common.camera import CameraPose

RECEDING = dict(CONT, command_policy='receding_v1', executor_prefix_s=2.)


@pytest.fixture(autouse=True)
def plain_feedback(monkeypatch):
    # The parent's seven-field feedback validation is the platform contract, tested elsewhere (as in
    # test_takeover_motion.py); only the motion-state branch is under test.
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'on_action_feedback', lambda self, feedback: None, raising=False)


def c2w(x, z, yaw=0.):
    return WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(CameraPose.from_xyz_yaw_pitch(np.array([x, 0., z]), yaw=yaw, pitch=0.))


def planner_stand_in():
    from activebench.episode import AgentMotionModel
    return SimpleNamespace(motion=AgentMotionModel(.5, np.radians(30), np.radians(30)), speed=.5, last_catalog=None,
                           _guarded_selected_reply=None, _diagnostics={})


def host(tmp_path, monkeypatch, **updates):
    agent = make_host(tmp_path, monkeypatch, **dict(RECEDING, **updates))
    monkeypatch.setattr(ga, 'is_validated_composite', lambda pin: True)
    agent.ever_ready = True
    agent.planner = planner_stand_in()   # the real host builds its planner (with .motion) in prepare_planning
    return agent


def reply_plan(agent, request_id='d2', t=29.):
    """A completed planner-process reply whose selected row is a 6 s timed route straight ahead."""
    current = c2w(0., 0.)
    _, action, projection, _ = timed_route_components(current, [c2w(0., .25 * k) for k in range(1, 20)],
                                                      agent.planner.motion, horizon_s=6., accel=.5, forward_facing=False)
    row = dict(action=action.to_dict(), target_pose_c2w_cv=c2w(0., 4.75).tolist(), current_pose_c2w_cv=current.tolist(),
               projection=projection)
    planner = agent.planner
    agent._room_active_request = dict(request_id=request_id, reference_time_s=t)
    agent._planner_reply = dict(status='completed', action=row['action'], catalog=dict(rows=[row], room_choice=dict(selected_row=0)),
                                gravity_transform=np.eye(4).tolist(), goal_map=dict(gauge=['episode', 'episode:native', 1]))
    return agent._planner_decision_action(t), projection


def request(agent, request_id, revision, position_m):
    """A decision request whose pinned anchor pose is position_m ahead along the route (planner frame)."""
    pin = SimpleNamespace(pose_context=dict(T_world_camera=c2w(0., position_m).tolist(), time_s=0.),
                          geometry_snapshot=snapshot(), host_revision=revision)
    pub = dict(state_ref=dict(revision=revision), ready_for_planning=True,
               planning_anchor=dict(measurement_time_s=0., motion_generation=0))
    agent.publications[revision] = pub
    agent.snapshot_handoff.bind(pub, pin)
    return dict(request_id=request_id, state_ref=dict(revision=revision), reference_time_s=0.)


def started(request_id, t):
    return dict(request_id=request_id, event='command_started', episode_time_s=t)


def test_options_and_name(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    assert agent.command_policy == 'receding_v1' and '-receding_v1_2s' in agent.info().name
    default = make_host(tmp_path, monkeypatch, **CONT)
    assert default.command_policy == 'plan_horizon_v0' and '-receding_' not in default.info().name
    with pytest.raises(ValueError, match='command_policy'):
        make_host(tmp_path, monkeypatch, **dict(CONT, command_policy='bogus'))
    with pytest.raises(ValueError, match='handover'):
        make_host(tmp_path, monkeypatch, **dict(CONT, command_policy='receding_v1', handover_horizon_s=0.))
    with pytest.raises(ValueError, match='executor_prefix_s'):
        make_host(tmp_path, monkeypatch, **dict(RECEDING, executor_prefix_s=10.))


def test_a_new_plan_is_the_intent_and_only_its_first_prefix_is_issued(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    action, projection = reply_plan(agent)
    assert action.kind == 'trajectory' and action.times[-1] <= 2.3
    assert agent._intent['world'] is projection['timed_world'] and agent._intent['request_id'] == 'd2'
    issued = agent._motion_plans['d2']
    assert issued['intent_id'] == 'd2' and issued['world'][-1]['t'] <= 2.3 and issued['world'][-1]['speed'] == pytest.approx(0.)
    (receipt,) = agent.events('executor_prefix')
    assert receipt['reason'] == 'new_intent' and receipt['issued']


def test_later_decisions_continue_the_intent_without_the_planner(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    reply_plan(agent)
    agent.on_action_feedback(started('d2', 30.))          # episode time 30 s = clock now
    assert agent._intent['started_s'] == 30.
    agent.clock['now'] += .5
    first = agent._executor_prefix(request(agent, 'd3', 7, .2))
    assert first is not None and first.kind == 'trajectory' and first.times[-1] <= 2.3
    receipt = agent.events('executor_prefix')[-1]
    assert receipt['issued'] and receipt['reason'] == 'intent_continued' and receipt['join_index'] > 0
    assert agent._motion_plans['d3']['intent_id'] == 'd2'
    # the decision path returns the continuation (no keep, no planner call)
    monkeypatch.setattr(type(agent).__mro__[1], 'plan', lambda *a, **k: pytest.fail('planner called'))
    agent.on_action_feedback(started('d3', 30.5))
    agent.clock['now'] += .5
    action = agent.plan(None, state_ref=dict(revision=8), request=request(agent, 'd4', 8, .45))
    assert action.kind == 'trajectory' and agent.events('executor_prefix')[-1]['request_id'] == 'd4'


def test_the_planner_decides_at_the_handover_horizon(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    _, projection = reply_plan(agent)
    agent.on_action_feedback(started('d2', 30.))
    end = projection['timed_world'][-1]['t']
    agent.clock['now'] += end - 2.                        # 2 s of intent left (< handover 2.5 s)
    req = request(agent, 'd5', 9, float(np.linalg.norm(np.asarray(projection['timed_world'][-1]['c2w'])[:3, 3])) - .6)
    agent._motion_current = None                          # the vehicle at rest at the anchor
    assert agent._executor_prefix(req) is None            # handover: the planner's decision
    assert agent._executor_prefix(req, allow_short=True) is not None   # no new route: finish the intent


def test_a_prefix_completed_in_full_keeps_the_intent(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    reply_plan(agent)
    agent.on_action_feedback(started('d2', 30.))
    agent.on_action_feedback(dict(request_id='d2', event='command_completed', reason=None, episode_time_s=32.1))
    agent.clock['now'] += 2.5
    action = agent._executor_prefix(request(agent, 'd7', 11, .6))
    assert agent._intent is not None and action is not None
    assert agent.events('executor_prefix')[-1]['v0'] == 0.        # from rest at the prefix end


def test_a_gauge_change_drops_the_intent(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    reply_plan(agent)
    req = request(agent, 'd8', 12, .2)
    agent.snapshot_handoff.values[12].geometry_snapshot = snapshot(gauge_generation=2)
    assert agent._executor_prefix(req) is None and agent._intent is None
    assert agent.events('executor_prefix')[-1]['why'] == 'gauge_changed'


def test_the_default_policy_never_uses_the_executor(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, **CONT)
    monkeypatch.setattr(ga, 'is_validated_composite', lambda pin: True)
    agent.planner = planner_stand_in()
    action, projection = reply_plan(agent)
    assert agent._intent is None and agent._motion_plans['d2']['world'] is projection['timed_world']
    assert agent._executor_prefix(request(agent, 'd3', 7, .2)) is None


# reflex_policy prefix_check_v1: each continuation prefix is swept on the evidence grid before it is issued.

class MonitorStandIn:
    def __init__(self, reply):
        self.reply, self.messages = reply, []

    def decide(self, message, wait_until_monotonic_s):
        self.messages.append(message)
        return dict(outcome='completed' if self.reply is not None else 'timeout', reply=self.reply)


def reflex_host(tmp_path, monkeypatch, reply):
    agent = host(tmp_path, monkeypatch, execution_monitor='evidence_grid_v1', local_safety_source='body_sweep_v1', reflex_policy='prefix_check_v1')
    agent._goal_worker = MonitorStandIn(reply)
    reply_plan(agent)
    agent.on_action_feedback(started('d2', 30.))
    agent.clock['now'] += .5
    return agent


def test_a_clear_prefix_is_issued_after_the_check(tmp_path, monkeypatch):
    agent = reflex_host(tmp_path, monkeypatch, dict(status='monitor', brake=False, first_index=None, clear_m=1.))
    action = agent._executor_prefix(request(agent, 'd3', 7, .2))
    assert action.kind == 'trajectory' and agent._intent is not None
    (message,) = agent._goal_worker.messages
    assert message['kind'] == 'monitor' and len(message['samples']) > 3
    assert agent.events('executor_prefix')[-1]['reflex']['action'] == 'clear'


def test_a_far_conflict_cuts_the_prefix_and_ends_the_intent(tmp_path, monkeypatch):
    agent = reflex_host(tmp_path, monkeypatch, dict(status='monitor', brake=True, first_index=6, clear_m=.5))
    action = agent._executor_prefix(request(agent, 'd3', 7, .2))
    assert action.kind == 'trajectory' and agent._intent is None
    issued = agent._motion_plans['d3']['world']
    travelled = np.linalg.norm(np.asarray(issued[-1]['c2w'])[:3, 3] - np.asarray(issued[0]['c2w'])[:3, 3])
    assert travelled <= .5 - .1 + 1e-6 and issued[-1]['speed'] == pytest.approx(0.)
    assert agent.events('executor_prefix')[-1]['reflex']['action'] == 'cut'


def test_a_near_conflict_holds(tmp_path, monkeypatch):
    agent = reflex_host(tmp_path, monkeypatch, dict(status='monitor', brake=True, first_index=1, clear_m=.1))
    action = agent._executor_prefix(request(agent, 'd3', 7, .2))
    assert action.kind == 'hover' and agent._intent is None
    assert agent.events('executor_prefix')[-1]['why'] == 'reflex_hold'


def test_no_monitor_reply_issues_the_prefix_unchecked(tmp_path, monkeypatch):
    agent = reflex_host(tmp_path, monkeypatch, None)
    action = agent._executor_prefix(request(agent, 'd3', 7, .2))
    assert action.kind == 'trajectory' and agent._intent is not None
    assert agent.events('executor_prefix')[-1]['reflex']['action'] == 'unchecked'
