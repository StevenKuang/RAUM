"""Method-side rotation-rate cap (policy/rotation_cap.py; at most 30 deg/s)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.api import ActionKind, AgentAction
from raum.policy.goal_actions import RaumGoalActionAgent
from raum.policy.rotation_cap import cap_rotation_rate

CAP = math.radians(30.)


def traj(waypoints, times=None, frame='camera', capture_mode='all'):
    return AgentAction.from_dict(dict(kind='trajectory', frame=frame, capture_mode=capture_mode, target=None,
                                      waypoints=waypoints, **({} if times is None else dict(times=times))))


def test_untimed_idle_turn_is_timed_at_the_cap():
    """The level idle turn: 25 deg in three steps without times ran at the embodiment's 60 deg/s."""
    yaw = math.radians(25.)
    action = traj([[0., 0., 0., yaw * f, 0.] for f in (1 / 3, 2 / 3, 1.)])
    capped, receipt = cap_rotation_rate(action, cap_rad_s=CAP, speed_m_s=.5)
    assert capped.kind == ActionKind.TRAJECTORY and capped.frame == 'camera' and capped.capture_mode == 'all'
    np.testing.assert_allclose(capped.times, [25. / 90, 50. / 90, 25. / 30], rtol=1e-9)
    assert [w.yaw for w in capped.waypoints] == [w.yaw for w in action.waypoints]
    assert receipt['changed'] and not receipt['timed_before'] and receipt['duration_after_s'] == pytest.approx(25. / 30)


def test_a_timed_route_within_the_cap_is_returned_unchanged():
    """Planner routes are timed with the capped motion model: nothing to change, no receipt."""
    action = traj([[0., 0., .25, math.radians(10.), 0.], [0., 0., .5, math.radians(20.), 0.]], times=[.5, 1.],
                  capture_mode='last')
    capped, receipt = cap_rotation_rate(action, cap_rad_s=CAP, speed_m_s=.5)
    assert capped is action and receipt is None


def test_only_the_fast_leg_of_a_timed_trajectory_is_lengthened():
    action = traj([[0., 0., .25, 0., 0.], [0., 0., .25, math.radians(60.), 0.], [0., 0., .5, math.radians(60.), 0.]],
                  times=[.5, 1., 1.5])
    capped, receipt = cap_rotation_rate(action, cap_rad_s=CAP, speed_m_s=.5)
    np.testing.assert_allclose(np.diff([0.] + capped.times), [.5, 2., .5], rtol=1e-9)   # 60 deg at 30 deg/s
    assert receipt['max_leg_rate_before_deg_s'] == pytest.approx(120.)


def test_pitch_legs_and_yaw_wrap_are_capped():
    a = traj([[0., 0., 0., math.radians(170.), 0.], [0., 0., 0., math.radians(-170.), 0.]])
    capped, _ = cap_rotation_rate(a, cap_rad_s=CAP, speed_m_s=.5)
    np.testing.assert_allclose(np.diff([0.] + capped.times), [170. / 30, 20. / 30], rtol=1e-9)   # wrapped: 20 deg
    p = traj([[0., 0., 0., 0., math.radians(-45.)]])
    capped, _ = cap_rotation_rate(p, cap_rad_s=CAP, speed_m_s=.5)
    assert capped.times == pytest.approx([1.5])


def test_translation_only_world_frame_and_other_kinds_are_untouched():
    straight = traj([[0., 0., .5, 0., 0.], [0., 0., 1., 0., 0.]])
    assert cap_rotation_rate(straight, cap_rad_s=CAP, speed_m_s=.5) == (straight, None)
    world = traj([[1., 0., 1., 1.5, 0.]], frame='world')
    assert cap_rotation_rate(world, cap_rad_s=CAP, speed_m_s=.5) == (world, None)
    hover = AgentAction.hover(.2)
    assert cap_rotation_rate(hover, cap_rad_s=CAP, speed_m_s=.5) == (hover, None)
    assert cap_rotation_rate(straight, cap_rad_s=None, speed_m_s=.5) == (straight, None)
    turn = AgentAction.move_rel([0., 0., 0.], dyaw=math.pi / 4)
    same, receipt = cap_rotation_rate(turn, cap_rad_s=CAP, speed_m_s=.5)
    assert same is turn and receipt['uncapped_move_to'] and not receipt['changed']   # reported, callers time it


def test_untimed_arc_turn_keeps_its_translation_time_when_slower():
    """An untimed leg's duration is the larger of translation at the declared speed and rotation at the cap."""
    action = traj([[.5, 0., 0., math.radians(3.), 0.]])          # 0.5 m at 0.5 m/s = 1 s > 3 deg at 30 deg/s
    capped, _ = cap_rotation_rate(action, cap_rad_s=CAP, speed_m_s=.5)
    assert capped.times == pytest.approx([1.])


def test_agent_option_caps_the_planner_and_names_the_variant():
    base = dict(gaussian_surface=True, local_obstacle_safety=True)
    for bad in (0, -5., float('nan'), 'fast'):
        with pytest.raises(ValueError, match='rotation_rate_cap_deg_s'):
            RaumGoalActionAgent(rotation_rate_cap_deg_s=bad, **base)
    agent = object.__new__(RaumGoalActionAgent)
    agent.planner = SimpleNamespace()
    agent.rotation_rate_cap_rad_s = CAP
    agent._apply_motion_limits(dict(max_speed_m_s=.5, max_yaw_rate_rad_s=math.radians(60.),
                                    max_pitch_rate_rad_s=math.radians(60.)))
    assert agent.planner.yaw_rate == pytest.approx(CAP) and agent.planner.pitch_rate == pytest.approx(CAP)
    assert agent.planner.motion.yaw_rate == pytest.approx(CAP) and agent.planner.speed == .5
    agent.rotation_rate_cap_rad_s = None
    agent._apply_motion_limits(dict(max_speed_m_s=.5, max_yaw_rate_rad_s=math.radians(60.),
                                    max_pitch_rate_rad_s=math.radians(45.)))
    assert agent.planner.yaw_rate == pytest.approx(math.radians(60.))        # historical recipes unchanged
    assert agent.planner.pitch_rate == pytest.approx(math.radians(45.))


def test_idle_rest_keeps_the_vehicle_at_rest_between_idle_turns(monkeypatch):
    """Back-to-back idle turns left no decision at rest, so every turn first was refused while moving."""
    import raum.policy.goal_actions as GA
    agent = object.__new__(RaumGoalActionAgent)
    records = []
    agent.idle_policy, agent._record, agent.idle_rest_s, agent.rotation_rate_cap_rad_s = (
        'level_turn_v2', records.append, 1., CAP)
    evidence = SimpleNamespace(gravity_transform=np.eye(4))
    level = np.eye(4); level[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]   # optical axis horizontal
    pin = SimpleNamespace(pose_context=dict(T_world_camera=level))
    clock = [100.]
    monkeypatch.setattr(GA.time, 'monotonic', lambda: clock[0])
    first = agent._idle_action(evidence, pin, dict(request_id='a'))
    assert first.kind == 'trajectory' and records[-1]['event'] == 'idle_turn_issued'
    clock[0] += .5                                   # still turning (25 deg at 30 deg/s = 0.83 s) + 1 s rest
    assert agent._idle_action(evidence, pin, dict(request_id='b')).kind == 'hover'
    assert records[-1]['event'] == 'idle_rest' and records[-1]['remaining_s'] == pytest.approx(25. / 30 + 1. - .5)
    clock[0] += 1.4
    assert agent._idle_action(evidence, pin, dict(request_id='c')).kind == 'trajectory'
    with pytest.raises(ValueError, match='idle_rest_s'):
        RaumGoalActionAgent(idle_rest_s=-1., gaussian_surface=True, local_obstacle_safety=True)


def test_the_issuing_hook_reads_the_cap_from_the_agent():
    """An earlier version of the hook read the cap from the admission planner, which never carries it; untimed idle turns
    kept the embodiment's 60 deg/s in three stop-and-go steps."""
    agent = object.__new__(RaumGoalActionAgent)
    agent.planner, agent._diagnostics, agent.rotation_rate_cap_rad_s = SimpleNamespace(speed=.5), {}, CAP
    idle = traj([[0., 0., 0., math.radians(25.) * f, 0.] for f in (1 / 3, 2 / 3, 1.)])
    capped = agent._cap_issued_rotation(idle)
    assert capped.times == pytest.approx([25. / 90, 50. / 90, 25. / 30]) and agent._diagnostics['rotation_cap']['changed']
    agent.rotation_rate_cap_rad_s, agent._diagnostics = None, {}
    assert agent._cap_issued_rotation(idle) is idle and 'rotation_cap' not in agent._diagnostics


def test_the_planner_process_idle_turn_gets_the_rest_and_the_cap(monkeypatch):
    """The idle turn is built in the planner process, whose agent lacked idle_rest_s and the cap (no
    idle_rest event in the whole flight). The admission payload carries both; the child's idle turn rests."""
    import raum.policy.goal_actions as GA
    from raum.policy.goal_process import _DecisionAgent
    host = object.__new__(RaumGoalActionAgent)
    host.planner = SimpleNamespace(_constructor_options=dict(device='cpu'))
    for key, value in dict(goal_map_policy='historical_score_v1', goal_refusal_memory='none', attitude_guard='none',
                           idle_policy='level_turn_v2', continuous_motion=True, motion_accel=.5, motion_max_speed=None,
                           forward_heading='legacy_v1', turn_policy='sliced_v1', contact_recovery='none',
                           idle_rest_s=1., rotation_rate_cap_rad_s=CAP).items():
        setattr(host, key, value)
    options = host._planner_admission_init()['agent_options']
    assert options['idle_rest_s'] == 1. and options['rotation_rate_cap_rad_s'] == pytest.approx(CAP)
    records = []
    child = _DecisionAgent(SimpleNamespace(_decision_record=records.append), options, (-1.5, .4))
    assert child.idle_rest_s == 1. and child.rotation_rate_cap_rad_s == pytest.approx(CAP)
    evidence = SimpleNamespace(gravity_transform=np.eye(4))
    level = np.eye(4); level[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
    pin = SimpleNamespace(pose_context=dict(T_world_camera=level))
    clock = [100.]
    monkeypatch.setattr(GA.time, 'monotonic', lambda: clock[0])
    assert child._idle_action(evidence, pin, dict(request_id='a')).kind == 'trajectory'
    clock[0] += 1.
    assert child._idle_action(evidence, pin, dict(request_id='b')).kind == 'hover' and records[-1]['event'] == 'idle_rest'
    del options['idle_rest_s'], options['rotation_rate_cap_rad_s']        # older payloads: no rest, no cap
    old = _DecisionAgent(SimpleNamespace(_decision_record=records.append), options, (-1.5, .4))
    assert old.idle_rest_s == 0. and old.rotation_rate_cap_rad_s is None


def test_turn_hold_keeps_decisions_anchored_before_an_idle_turn_ended(monkeypatch):
    """In one flight 29 of 59 yaw reversals were back-turns: a decision anchored mid-turn and issued after it was
    resolved at its anchor's pose. nonplan_turns_v1 holds (keep) until the turn has finished and the anchor is
    later, before planning."""
    import raum.policy.goal_actions as GA
    agent = object.__new__(RaumGoalActionAgent)
    records = []
    agent.context, agent._record, agent.rotation_rate_cap_rad_s = dict(epoch_monotonic_s=1000.), records.append, CAP
    idle = traj([[0., 0., 0., math.radians(25.) * f, 0.] for f in (1 / 3, 2 / 3, 1.)])
    agent._hold_nonplan_turn(idle, dict(request_id='a'), 1010.)            # untimed: legs at the cap
    hold = 1010. + 25. / 30 + .3
    assert agent._recovery_turn_until == pytest.approx(hold) and records[-1]['event'] == 'turn_hold_set'
    clock = [1010.5]
    monkeypatch.setattr(GA.time, 'monotonic', lambda: clock[0])
    assert agent._turn_hold_active(dict(reference_time_s=9.))                 # the turn is running
    clock[0] = 1011.5
    assert agent._turn_hold_active(dict(reference_time_s=10.9))               # finished, but anchored mid-turn
    assert not agent._turn_hold_active(dict(reference_time_s=11.2))           # a view taken after the turn
    agent.ever_ready, agent.error, agent.execution_monitor, agent.turn_hold = True, None, 'none', 'nonplan_turns_v1'
    action = agent._plan_decision(None, state_ref=None, request=dict(request_id='b', reference_time_s=10.9))
    assert action.kind == 'continue' and records[-1]['reason'] == 'turn_hold' and records[-1]['hold'] == 'idle_turn'
    with pytest.raises(ValueError, match='turn_hold'):
        RaumGoalActionAgent(turn_hold='always', gaussian_surface=True, local_obstacle_safety=True)


def test_idle_turn_capture_last_is_one_smooth_command_built_in_the_planner_process():
    """capture_mode 'all' commits one waypoint at a time and waits for each waypoint's endpoint capture,
    so the three-step idle turn stopped twice (30 deg/s legs with ~0.1 s stops); 'last' is one command."""
    from raum.policy.goal_process import _DecisionAgent
    host = object.__new__(RaumGoalActionAgent)
    host.planner = SimpleNamespace(_constructor_options=dict(device='cpu'))
    for key, value in dict(goal_map_policy='historical_score_v1', goal_refusal_memory='none', attitude_guard='none',
                           idle_policy='level_turn_v2', continuous_motion=True, motion_accel=.5, motion_max_speed=None,
                           forward_heading='legacy_v1', turn_policy='sliced_v1', contact_recovery='none',
                           idle_turn_capture='last').items():
        setattr(host, key, value)
    options = host._planner_admission_init()['agent_options']
    assert options['idle_turn_capture'] == 'last'
    child = _DecisionAgent(SimpleNamespace(_decision_record=lambda row: None), options, (-1.5, .4))
    level = np.eye(4); level[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
    turn = child._idle_action(SimpleNamespace(gravity_transform=np.eye(4)),
                              SimpleNamespace(pose_context=dict(T_world_camera=level)), dict(request_id='a'))
    assert turn.kind == 'trajectory' and turn.capture_mode == 'last' and len(turn.waypoints) == 3
    del options['idle_turn_capture']                                        # older payloads: 'all'
    assert _DecisionAgent(SimpleNamespace(_decision_record=None), options, (-1.5, .4)).idle_turn_capture == 'all'
    with pytest.raises(ValueError, match='idle_turn_capture'):
        RaumGoalActionAgent(idle_turn_capture='none', gaussian_surface=True, local_obstacle_safety=True)


def test_own_motion_v2_holds_an_idle_turn_anchored_before_the_last_motion_ended(monkeypatch):
    """Seen in a flight: an idle turn anchored inside a planned turn that ended 0.05 s before it started 12-17 deg behind.
    own_motion_v2: open motion commands and the last motion end come from the platform feedback of moving requests."""
    import raum.policy.goal_actions as GA
    agent = object.__new__(RaumGoalActionAgent)
    agent.context = dict(epoch_monotonic_s=1000.)
    agent._issued_motion = {'turn': True, 'rest': False}
    clock = [1050.]
    monkeypatch.setattr(GA.time, 'monotonic', lambda: clock[0])
    agent._track_own_motion(dict(event='command_started', request_id='turn', episode_time_s=50.))
    agent._track_own_motion(dict(event='command_started', request_id='rest', episode_time_s=50.1))   # a hover
    stale = agent._idle_turn_anchor_stale(dict(reference_time_s=49.), 1053.)
    assert stale['open_motion'] == ['turn']                                   # the planned turn is still running
    agent._track_own_motion(dict(event='command_completed', request_id='turn', episode_time_s=54.99))
    stale = agent._idle_turn_anchor_stale(dict(reference_time_s=53.2), 1055.)
    assert stale['open_motion'] == [] and stale['anchor_before_motion_end_s'] == pytest.approx(1.79)
    assert agent._idle_turn_anchor_stale(dict(reference_time_s=55.1), 1056.) is None      # a view after the turn
    agent._track_own_motion(dict(event='command_started', request_id='turn2', episode_time_s=56.))  # not a mover
    assert agent._idle_turn_anchor_stale(dict(reference_time_s=55.1), 1056.2) is None
    agent._issued_motion['lost'] = True                                       # no terminal feedback ever
    agent._track_own_motion(dict(event='command_started', request_id='lost', episode_time_s=56.5))
    assert agent._idle_turn_anchor_stale(dict(reference_time_s=55.1), 1056.6)['open_motion'] == ['lost']
    assert agent._idle_turn_anchor_stale(dict(reference_time_s=55.1), 1050. + agent.OPEN_MOTION_MAX_S + .1) is None


# ---- rotation_rate_lag pose_age_v1 ----

def test_lag_scale_keeps_the_cap_for_a_fresh_estimate_and_slows_an_old_one_down_to_the_floor():
    from raum.policy import rotation_cap as rc
    assert rc.LAG_POLICIES == ('none', 'pose_age_v1') and (rc.LAG_REFERENCE_S, rc.LAG_FLOOR) == (1.2, .5)
    assert rc.lag_scale(None) == rc.lag_scale(float('nan')) == rc.lag_scale(-1.) == rc.lag_scale(.4) == rc.lag_scale(1.2) == 1.
    assert rc.lag_scale(1.8) == pytest.approx(2. / 3.) and rc.lag_scale(2.4) == pytest.approx(.5)
    assert rc.lag_scale(10.) == .5 and rc.lag_scale(3., reference_s=1.5, floor=.25) == pytest.approx(.5)


def test_the_lag_option_reaches_the_planner_process_only_when_set():
    host = object.__new__(RaumGoalActionAgent)
    host.planner = SimpleNamespace(_constructor_options=dict(device='cpu'))
    base = dict(goal_map_policy='historical_score_v1', goal_refusal_memory='none', attitude_guard='none',
                idle_policy='level_turn_v2', continuous_motion=True, motion_accel=.5, motion_max_speed=None,
                forward_heading='legacy_v1', turn_policy='sliced_v1', contact_recovery='none',
                idle_rest_s=1., rotation_rate_cap_rad_s=CAP)
    for key, value in base.items():
        setattr(host, key, value)
    assert 'rotation_rate_lag' not in host._planner_admission_init()['agent_options']
    host.rotation_rate_lag = 'pose_age_v1'
    assert host._planner_admission_init()['agent_options']['rotation_rate_lag'] == 'pose_age_v1'
