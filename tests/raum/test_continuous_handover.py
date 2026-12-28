"""CPU contracts of continuous motion on the planner process:
planner_process_v1 admission accepts continuous_motion; the host forwards its motion state with each decision
and registers the admitted timed route from the reply; the planner process's decision agent predicts the
take-over pose from the forwarded state exactly as the host path did; route-progress admission replies keep
while the running route has more than handover_horizon_s left.

Built on the goal-action host stand-ins of test_init_watchdog.py (same directory, no package)."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_init_watchdog import RECIPE, make_host, stationary_recipe
from test_route_headings import HFOV, MOTION, VFOV, VoxelView, empty_view, route

from raum.planning import goal_actions as planning_goal
from raum.planning.evidence import validate_se3
from raum.planning.gaussian_map import gauge_identity
from raum.policy.goal_process import _DecisionAgent
from raum.ports.api import AgentAction

CONT = dict(continuous_motion=True, handover_horizon_s=2.5, motion_horizon_s=6., forward_heading='view_v1',
            turn_policy='whole_turn_v1')  # route_heading / catalog_ranking stay the recipe's (gain_lookahead_v1 / joint_path_v1)


def timed_world(duration_s, speed=.5, dt=.5):
    samples = []
    for k in range(int(duration_s / dt) + 1):
        t = k * dt
        c2w = np.eye(4)
        c2w[0, 3] = speed * t
        samples.append(dict(t=t, c2w=c2w.tolist(), speed=speed))
    return samples


def running_plan(agent, started_s, duration_s=6.):
    gauge = ('episode', 'episode:native', 1)
    return dict(world=timed_world(duration_s), turn_end_s=None, started_s=started_s, created=agent.clock['now'] - 1.,
                gravity=np.eye(4), gauge=gauge)


def snapshot(gauge_generation=1):
    return SimpleNamespace(episode_id='episode', revision=7,
                           metadata=dict(estimator_instance_id='episode:native', estimator_gauge_generation=gauge_generation))


def test_options_accepted_by_planner_process_and_named(tmp_path, monkeypatch):
    # The recipe flies exactly these continuous-motion options; omitted, the code defaults apply.
    assert RECIPE['admission_owner'] == 'planner_process_v1' and {key: RECIPE[key] for key in CONT} == CONT
    stationary_recipe(monkeypatch)
    default = make_host(tmp_path, monkeypatch)
    assert default.handover_horizon_s == 0. and default.motion_horizon_s == 1.8 and not default.continuous_motion
    agent = make_host(tmp_path, monkeypatch, **CONT)
    assert agent.continuous_motion and agent.admission_owner == 'planner_process_v1'
    assert agent.route_heading == 'gain_lookahead_v1' and agent.catalog_ranking == 'joint_path_v1'
    name = agent.info().name
    assert '-horizon_6s-handover_2.5s' in name and '-heading_view_v1-turn_whole_turn_v1' in name
    agent.planner = SimpleNamespace(_constructor_options=dict(device='cpu'))
    context = agent._planner_admission_init()['agent_options']
    assert context['continuous_motion'] is True and context['motion_horizon_s'] == 6. and context['turn_policy'] == 'whole_turn_v1'
    for bad in (dict(motion_horizon_s=0.1), dict(handover_horizon_s=-1.), dict(motion_horizon_s=float('nan'))):
        with pytest.raises(ValueError):
            make_host(tmp_path, monkeypatch, **dict(CONT, **bad))


def test_route_progress_keeps_the_running_route_until_the_handover_horizon(tmp_path, monkeypatch):
    stationary_recipe(monkeypatch)  # `plain` below is the code default; the recipe sets CONT
    agent = make_host(tmp_path, monkeypatch, **CONT)
    agent.ever_ready = True
    request = dict(request_id='d1', state_ref=dict(revision=7), reference_time_s=29.)
    assert agent._route_in_progress(request) is None  # no plan running
    agent._motion_current = running_plan(agent, started_s=29.)  # now = episode 30 s: 1 s into a 6 s route
    remaining = agent._route_in_progress(request)
    assert remaining == pytest.approx(5.)
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    action = agent.plan(None, state_ref=request['state_ref'], request=request)
    assert action.kind == AgentAction.keep().kind
    rows = agent.events('motion_continued')
    assert len(rows) == 1 and rows[0]['reason'] == 'route_in_progress' and rows[0]['remaining_s'] == pytest.approx(5.)
    agent.clock['now'] += 3.  # 4 s in: 2 s left <= horizon -> admit (None)
    assert agent._route_in_progress(request) is None
    # A short route (1.5 s) runs at least HANDOVER_MIN_RUN_S before a handover may supersede it.
    agent.clock['now'] -= 3.
    agent._motion_current = running_plan(agent, started_s=29.5, duration_s=1.5)  # 0.5 s in, 1 s left
    assert agent._route_in_progress(request) == pytest.approx(1.)
    agent.clock['now'] += .6  # 1.1 s in, 0.4 s left: handover
    assert agent._route_in_progress(request) is None
    agent.clock['now'] += 1.  # past its end: never kept
    assert agent._route_in_progress(request) is None
    agent.clock['now'] -= 1.6
    agent.clock['now'] -= 3.
    monkeypatch.setattr(agent, '_safety_stop', lambda: True)  # obstacle qualification: admit now
    assert agent._route_in_progress(request) is None
    assert agent._route_in_progress(dict(request, state_ref=None)) is None  # bootstrap decisions never kept
    plain = make_host(tmp_path, monkeypatch)
    plain._motion_current = running_plan(plain, started_s=29.)
    assert plain._route_in_progress(request) is None  # no handover horizon: today's behaviour


def test_motion_state_payload_and_host_registration_from_reply(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, **CONT)
    payload = agent._motion_state_payload()
    assert payload['current'] is None and payload['latency'] == [] and payload['predicted_at_monotonic_s'] == agent.clock['now']
    agent._motion_current = running_plan(agent, started_s=29.)
    agent._motion_latency = [.3, .4]
    payload = agent._motion_state_payload()
    assert payload['current']['started_s'] == 29. and payload['current']['gauge'] == ['episode', 'episode:native', 1]
    assert payload['current']['gravity'] == np.eye(4).tolist() and payload['latency'] == [.3, .4]
    # A completed planner-process reply with a timed route registers the plan for the take-over bookkeeping.
    row = dict(action=dict(kind='trajectory', frame='camera', capture_mode='all', target=None, waypoints=[[.5, 0., 0., 0., 0.]]),
               target_pose_c2w_cv=np.eye(4).tolist(), current_pose_c2w_cv=np.eye(4).tolist(),
               projection=dict(timed_world=timed_world(6.), turn_end_s=None))
    agent.planner = SimpleNamespace(last_catalog=None, _guarded_selected_reply=None, _diagnostics={})
    agent._room_active_request = dict(request_id='d2', reference_time_s=29.)
    agent._planner_reply = dict(status='completed', action=row['action'], catalog=dict(rows=[row], room_choice=dict(selected_row=0)),
                                gravity_transform=np.eye(4).tolist(), goal_map=dict(gauge=['episode', 'episode:native', 1]))
    action = agent._planner_decision_action(29.)
    assert action.kind == 'trajectory'
    plan = agent._motion_plans['d2']
    assert plan['world'] is row['projection']['timed_world'] and plan['gauge'] == ('episode', 'episode:native', 1)
    assert plan['created'] == agent._motion_predicted_at and np.array_equal(plan['gravity'], np.eye(4))
    # Without a gravity transform in the reply (child without continuous motion) nothing is registered.
    agent._planner_reply['gravity_transform'] = None
    agent._room_active_request = dict(request_id='d3', reference_time_s=29.)
    agent._planner_decision_action(29.)
    assert 'd3' not in agent._motion_plans


def test_decision_agent_predicts_the_take_over_from_the_forwarded_state(tmp_path, monkeypatch):
    host = make_host(tmp_path, monkeypatch, **CONT)
    host._motion_current = running_plan(host, started_s=29.)
    host._motion_latency = [.5]
    evidence = SimpleNamespace(gravity_transform=np.eye(4))
    expected = host._motion_start(evidence, snapshot())
    owner = SimpleNamespace(condition=None, stop=False, error=None, context=host.context, config=host.config,
                            _latest_native_identity=None, _decision_record=lambda row: None)
    host.planner = SimpleNamespace(_constructor_options=dict(device='cpu'))
    options = host._planner_admission_init()['agent_options']
    child = _DecisionAgent(owner, options, (-1., 1.))
    assert child.continuous_motion and child.motion_horizon_s == 6. and child.forward_heading == 'view_v1'
    state = host._motion_state_payload()['current']
    child._motion_current = dict(state, started_s=float(state['started_s']), gravity=np.array(validate_se3(state['gravity'])),
                                 gauge=tuple(state['gauge']))
    child._motion_latency = [.5]
    predicted = child._motion_start(evidence, snapshot())
    assert predicted['horizon_s'] == expected['horizon_s'] == 6. and predicted['v0'] == expected['v0'] == .5
    assert predicted['forward_facing'] == 'view_v1' and predicted['whole_turn'] is True
    assert np.allclose(predicted['start'], expected['start'])
    assert predicted['start'][0, 3] == pytest.approx(.5 * (1. + .5))  # 1 s in + 0.5 s latency at 0.5 m/s
    # Another gauge: no take-over prediction (the plan's frame is gone), as on the host.
    assert 'start' not in child._motion_start(evidence, snapshot(gauge_generation=2))
    plain = _DecisionAgent(owner, dict(options, continuous_motion=False), (-1., 1.))
    assert not plain.continuous_motion and plain._motion_current is None


def test_timed_routes_keep_the_route_heading_policy(monkeypatch):
    """With a heading policy the continuous route's yaw comes from plan_route_headings over the timed horizon
    (receipt in the projection, as for exact routes); slerp_v1 is the plain timed route."""
    p = object.__new__(planning_goal.GoalActionPlanner)
    p.view_sweep, p.route_heading, p._heading_view = 'none', 'lookahead_v1', None
    p.motion, p.max_execution_prefix_s = MOTION, 6.
    p._evidence = type('E', (), dict(voxel_map=object(), intrinsics_px=np.array([[415.7, 0, 319.5], [0, 415.7, 239.5], [0, 0, 1]]),
                                     resolution=(480, 640)))()
    monkeypatch.setattr(VoxelView, 'from_voxel_map', classmethod(lambda cls, vm: empty_view()))
    current = route(0., np.pi)[0]
    backward = route(4., np.pi)  # the goal view faces backward: look-ahead turns the camera along the path
    timed = dict(horizon_s=6., accel=.5, forward_facing='view_v1', max_speed=None, whole_turn=True)
    _, action, projection, duration = p._timed_route(current, backward, timed)
    assert projection['route_heading']['policy'] == 'lookahead_v1' and projection['timed_world'][0]['t'] == 0.
    assert projection['max_execution_s'] == 6. and 'yaws_rad' in projection['route_heading']
    p.route_heading = 'slerp_v1'
    _, plain, plain_projection, _ = p._timed_route(current, backward, timed)
    assert 'route_heading' not in plain_projection and plain.to_dict() != action.to_dict()
    assert duration == pytest.approx(plain_projection['issued_execution_estimate_s'], abs=20.) or duration > 0.


def test_idle_turn_at_the_handover_is_deferred_while_the_route_runs(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, **CONT)
    agent.ever_ready = True
    idle = AgentAction.from_dict(dict(kind='trajectory', frame='camera', capture_mode='all', target=None,
                                      waypoints=[[0., 0., 0., .15, 0.], [0., 0., 0., .3, 0.]]))
    parent = type(agent).__mro__[1]
    monkeypatch.setattr(parent, 'plan', lambda self, observation, *, state_ref, request: idle)
    agent.planner = SimpleNamespace(last_catalog=dict(rows=[], room_choice=dict(selected_row=None)))
    monkeypatch.setattr(agent, '_observe_catalog_qualification', lambda catalog, request: None)
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    agent._room_issued = {}
    request = dict(request_id='d5', state_ref=dict(revision=7), reference_time_s=29.)
    agent._motion_current = running_plan(agent, started_s=25.)  # 5 s into a 6 s route: inside the handover horizon
    assert agent._route_in_progress(request) is None
    action = agent.plan(None, state_ref=request['state_ref'], request=request)
    assert action.kind == AgentAction.keep().kind
    assert agent.events('motion_continued')[-1]['reason'] == 'idle_turn_deferred'
    agent._motion_current = None  # stationary: the idle turn is issued as before
    assert agent.plan(None, state_ref=request['state_ref'], request=request) is idle
    route = AgentAction.from_dict(dict(idle.to_dict(), waypoints=[[.5, 0., 0., 0., 0.]]))
    assert not agent._rotation_only(route) and agent._rotation_only(idle)


def test_takeover_start_prior_matches_the_timed_route_start_and_recontact_of_the_anchor_cell():
    """The predicted take-over pose (timed_world[0]) builds a start-cell permission whose position bytes equal the
    first checked point, so segment_supercover accepts the executed samples from there; the old anchor chord
    (anchor, take-over, samples) re-entering the anchor cell is what the ledger rejected as recontact."""
    from raum.planning import navigation as NAV
    header = dict(origin=[-2., -2., -1.], size=[.2, .2, .2], dim=[40, 40, 20])
    world = []
    for k in range(8):
        c2w = np.eye(4)
        c2w[:3, 3] = [.37 + .1 * k, .11, .05]
        world.append(dict(t=.1 * k, c2w=c2w.tolist(), speed=.3))
    executed = np.asarray([w['c2w'] for w in world])[:, :3, 3]
    prior = NAV.make_current_start_prior(header, np.asarray(world[0]['c2w'], dtype=float), ('episode', 'native', 1))
    assert np.asarray(prior.position).tobytes() == executed[0].tobytes() and prior.cell == (11, 10, 5)
    origin, size, dim = NAV.LocalObstacleLedger._grid(header)
    cells = NAV.segment_supercover(executed, origin, size, dim, start_prior=prior)
    assert cells[0] == prior.cell_id and len(cells) >= 4
    anchor = np.eye(4)
    anchor[:3, 3] = [.0, .11, .05]  # cell 10: the vehicle's anchor 0.37 m behind the take-over point
    anchor_prior = NAV.make_current_start_prior(header, anchor, ('episode', 'native', 1))
    back = np.array([[.0, .11, .05], [.37, .11, .05], [.1, .11, .05], [.6, .11, .05]])
    with pytest.raises(ValueError, match='recontact'):
        NAV.segment_supercover(back, origin, size, dim, start_prior=anchor_prior)


def test_perception_pacing_holds_only_when_the_newest_ready_pose_is_stale(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch, **dict(CONT, perception_pacing_s=3.))
    assert agent.perception_pacing_s == 3. and '-pacing_3s' in agent.info().name
    agent.ever_ready = True
    request = dict(request_id='d9', state_ref=dict(revision=7), reference_time_s=29.)
    assert agent._perception_lag(request) is None
    agent.publications = {7: dict(state_ref=dict(revision=7), ready_for_planning=True,
                                  planning_anchor=dict(measurement_time_s=29.5, motion_generation=0))}
    assert agent._perception_lag(request) == pytest.approx(.5)  # episode time 30 s
    monkeypatch.setattr(type(agent).__mro__[1], 'plan', lambda self, observation, *, state_ref, request: AgentAction.hover(.2))
    agent.planner = SimpleNamespace(last_catalog=None)
    monkeypatch.setattr(agent, '_observe_catalog_qualification', lambda catalog, request: None)
    agent._room_issued = {}
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    assert not agent.events('perception_pacing_hold')
    agent.plan(None, state_ref=request['state_ref'], request=request)  # fresh: no hold (the parent plan runs)
    assert not agent.events('perception_pacing_hold')
    agent.publications[7]['planning_anchor']['measurement_time_s'] = 26.  # 4 s old
    agent._motion_current = running_plan(agent, started_s=28.)  # 2 s into a 6 s route: inside the keep window
    assert agent._route_in_progress(request) is not None  # the keep rule comes first while the route has time left
    agent.clock['now'] += 3.  # 5 s in, 1 s left: handover point
    action = agent.plan(None, state_ref=request['state_ref'], request=request)
    assert action.kind == 'hover' and agent.events('perception_pacing_hold')[-1]['lag_s'] == pytest.approx(7.)
    off = make_host(tmp_path, monkeypatch, **CONT)
    assert off.perception_pacing_s == 0.
    with pytest.raises(ValueError):
        make_host(tmp_path, monkeypatch, **dict(CONT, perception_pacing_s=-1.))
