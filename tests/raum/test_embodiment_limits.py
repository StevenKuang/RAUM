import numpy as np
import pytest

from activebench.common.camera import CameraPose
from activebench.episode import AgentMotionModel
from activebench.realtime_protocol import embodiment_limits, validate_embodiment
from raum.planning.routes import (TAKEOVER_POSITION_M, TAKEOVER_YAW_RAD, WORLD_YUP_TO_ZUP,
                                           pose_to_c2w_cv, timed_route_components)


def _c2w(x, z, yaw=0.):
    return WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(CameraPose.from_xyz_yaw_pitch(np.array([x, 0., z]), yaw=yaw, pitch=0.))


def test_platform_declares_the_episode_motion_limits():
    motion = AgentMotionModel(.35, np.radians(30), np.radians(25))
    limits = validate_embodiment(embodiment_limits(motion))
    assert (limits['max_speed_m_s'], limits['max_yaw_rate_rad_s'], limits['max_pitch_rate_rad_s']) == (
        motion.speed, motion.yaw_rate, motion.pitch_rate)
    for broken in (dict(limits, max_speed_m_s=0.), dict(limits, extra=1.), {k: v for k, v in limits.items() if k != 'schema'}):
        with pytest.raises(ValueError):
            validate_embodiment(broken)


@pytest.mark.parametrize('speed,yaw_rate', [(.35, np.radians(30)), (1., np.radians(90))])
def test_timed_routes_stay_within_the_declared_limits_including_takeover(speed, yaw_rate):
    motion = AgentMotionModel(speed, yaw_rate, yaw_rate)
    current, route = _c2w(0, 0), [_c2w(.05 * k, .2 * k, .02 * k) for k in range(1, 15)]
    _, action, projection, _ = timed_route_components(current, route, motion, start=_c2w(0, .01), v0=.2, margin=.95)
    times = np.array(action.times)
    world = projection['timed_world']
    # The first waypoint leaves time to absorb the declared take-over offsets at these limits
    # (with or without a predicted start: the platform always starts from its actual pose).
    assert times[0] == pytest.approx(max(.1, TAKEOVER_POSITION_M / (.95 * speed), TAKEOVER_YAW_RAD / (.95 * yaw_rate)))
    for a, b in zip(world[1:], world[2:]):  # every later leg respects speed and yaw rate
        dt = b['t'] - a['t']
        pa, pb = np.asarray(a['c2w']), np.asarray(b['c2w'])
        assert np.linalg.norm(pb[:3, 3] - pa[:3, 3]) <= speed * dt + 1e-6
        cos = np.clip((np.trace(pa[:3, :3].T @ pb[:3, :3]) - 1) / 2, -1, 1)
        assert np.arccos(cos) <= yaw_rate * dt + 1e-6


def test_takeover_prediction_holds_an_interrupted_plan_and_interpolates_heading(monkeypatch):
    import raum.policy.goal_actions as ga
    monkeypatch.setattr(ga, 'gauge_identity', lambda snapshot: 'g')
    agent = ga.RaumGoalActionAgent.__new__(ga.RaumGoalActionAgent)
    epoch = 1000.
    agent.context = dict(epoch_monotonic_s=epoch, deadline_monotonic_s=epoch + 300.)
    agent.motion_accel, agent.motion_max_speed, agent._motion_latency = .5, None, [0.]
    world = [dict(t=t, c2w=_c2w(t, 0., yaw=.4 * t).tolist(), speed=.2) for t in (0., 1., 2.)]
    agent._motion_current = dict(world=world, gauge='g', gravity=np.eye(4), started_s=10.)
    evidence = type('E', (), dict(gravity_transform=np.eye(4)))()
    monkeypatch.setattr(ga.time, 'monotonic', lambda: epoch + 10.5)
    start = agent._motion_start(evidence, None)
    assert np.allclose(start['start'], _c2w(.5, 0., yaw=.2)) and start['v0'] == pytest.approx(.2)
    # A hover started 0.5 s into the plan: the vehicle stays at that pose.
    agent.on_action_feedback = ga.RaumGoalActionAgent.on_action_feedback.__get__(agent)
    agent._motion_plans, agent.goal_production_policy = {}, 'rpc_v1'
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'on_action_feedback', lambda self, feedback: None, raising=False)
    agent.on_action_feedback(dict(request_id='hover', event='command_started', episode_time_s=10.5))
    monkeypatch.setattr(ga.time, 'monotonic', lambda: epoch + 11.7)
    held = agent._motion_start(evidence, None)
    assert np.allclose(held['start'], _c2w(.5, 0., yaw=.2)) and held['v0'] == 0. and not agent._motion_running()


def test_declared_body_radius_reaches_the_embodiment_context():
    motion = AgentMotionModel(.35, np.radians(30), np.radians(25), body_radius=.15)
    limits = validate_embodiment(embodiment_limits(motion))
    assert limits['body_radius_m'] == .15
    assert 'body_radius_m' not in embodiment_limits(AgentMotionModel(.35, np.radians(30), np.radians(25)))
    for broken in (dict(limits, body_radius_m=0.), dict(limits, body_height_m=.1)):
        with pytest.raises(ValueError):
            validate_embodiment(broken)
    with pytest.raises(ValueError):
        AgentMotionModel(.35, 1., 1., body_radius=-.1)


def test_declared_margin_is_a_constructor_option_of_every_planning_map():
    from raum.planning.evidence import R3ConEvidence
    from raum.planning.revisioned_map import RevisionedR3ConEvidenceMap
    maps = RevisionedR3ConEvidenceMap('.', [[-1, -1, -1], [1, 1, 1]], device='cpu', variant='neutral')
    maps.set_safety_margin(.15)
    assert R3ConEvidence(**maps._kwargs).safety_margin_m == .15 and maps._options['safety_margin_m'] == .15
    with pytest.raises(ValueError):
        maps.set_safety_margin(0.)
    assert R3ConEvidence('.', [[-1, -1, -1], [1, 1, 1]], device='cpu').safety_margin_m is None


def test_local_safety_scope_is_validated():
    from raum.planning.goal_actions import GoalActionPlanner
    with pytest.raises(ValueError, match='local_safety_scope'):
        GoalActionPlanner(local_safety_scope='nowhere')


def test_local_observation_age_bound_is_explicit_and_bounded():
    from raum.planning.navigation import LocalObstacleLedger
    assert LocalObstacleLedger().max_age_s == 2.
    assert LocalObstacleLedger(max_age_s=3.).max_age_s == 3.
    for invalid in (0., 8.5, float("nan")):
        with pytest.raises(ValueError):
            LocalObstacleLedger(max_age_s=invalid)


def test_whole_turn_runs_at_the_yaw_limit_in_one_command_despite_a_cruise_cap():
    """A goal behind the camera: the in-place turn is not sliced or slowed by the 0.2 m/s cap."""
    motion = AgentMotionModel(.5, np.radians(60), np.radians(60))
    current, route = _c2w(0, 0), [_c2w(0, .2 * k, np.pi) for k in range(1, 15)]  # behind: images along -z
    sliced = timed_route_components(current, route, motion, v0=0., margin=.95, forward_facing='view_v1',
                                    max_speed=.2)[2]
    _, action, whole, _ = timed_route_components(current, route, motion, v0=0., margin=.95,
                                                 forward_facing='view_v1', max_speed=.2, whole_turn=True)
    assert sliced['turn_end_s'] is None and whole['turn_end_s'] is not None
    world = whole['timed_world']
    heading = lambda sample: np.asarray(sample['c2w'])[:3, :3]
    turned = np.degrees(np.arccos(np.clip((np.trace(heading(world[0]).T @ heading(world[-1])) - 1) / 2, -1, 1)))
    assert turned > 170.  # the whole 180 deg turn is inside this command
    # ~ angle / (0.95 * 60 deg/s) plus the progress ramp, far below the capped 180/24 = 7.5 s
    assert whole['turn_end_s'] < 4.5
    for a, b in zip(world[1:], world[2:]):
        cos = np.clip((np.trace(heading(a).T @ heading(b)) - 1) / 2, -1, 1)
        assert np.arccos(cos) <= motion.yaw_rate * (b['t'] - a['t']) + 1e-6


def test_arc_turn_flies_the_start_turn_as_a_level_arc_and_never_stops():
    """turn_policy arc_v1: a goal 90 deg to the side is reached through a 0.4 m arc (the camera
    keeps looking along the motion); no in-place leg, so turn_end_s is None, the yaw at the arc's end is the path
    heading, every sample translates, and the yaw / speed stay within the limits."""
    from raum.planning.routes import ARC_TURN_RADIUS_M
    motion = AgentMotionModel(.5, np.radians(30), np.radians(30))
    current = _c2w(0, 0)
    route = [_c2w(-.2 * k - .5, 0., np.pi / 2) for k in range(1, 12)]            # to the left (-x), images along -x
    moving = dict(start=_c2w(0, .01), v0=.2, margin=.95, forward_facing='view_v1', whole_turn=True, horizon_s=6.)
    _, action, inplace, _ = timed_route_components(current, route, motion, **moving)
    _, action, arc, _ = timed_route_components(current, route, motion, arc_turn_radius_m=ARC_TURN_RADIUS_M, **moving)
    assert inplace['turn_end_s'] is not None and arc['turn_end_s'] is None
    assert arc['arc_turn_m'] > .5 and arc['arc_turn_deg'] > 80.
    # a take-over row at rest (the take-over point is the end of the running route): still an arc
    stopped = timed_route_components(current, route, motion, arc_turn_radius_m=ARC_TURN_RADIUS_M,
                                     **dict(moving, v0=0.))[2]
    assert stopped['turn_end_s'] is None and stopped['arc_turn_m'] > .5
    # from rest without a predicted start the in-place turn-first stays (the arc would face the crescent)
    rest = timed_route_components(current, route, motion, v0=0., margin=.95, forward_facing='view_v1',
                                  whole_turn=True, horizon_s=6., arc_turn_radius_m=ARC_TURN_RADIUS_M)[2]
    assert rest['turn_end_s'] is not None and rest['arc_turn_m'] == 0.
    # the certified cut of an arc row ends at rest at the given progress
    cut = timed_route_components(current, route, motion, arc_turn_radius_m=ARC_TURN_RADIUS_M, max_progress_m=.5,
                                 **moving)[2]
    assert cut['timed_world'][-1]['speed'] < 1e-6 and cut['issued_execution_estimate_s'] < arc['issued_execution_estimate_s']
    world = arc['timed_world']
    P = np.array([np.asarray(s['c2w'])[:3, 3] for s in world])
    steps = np.linalg.norm(np.diff(P, axis=0), axis=1)
    assert (steps[1:] > 1e-3).all()                                              # it never stands still
    R = [np.asarray(s['c2w'])[:3, :3] for s in world]
    yaw_steps = [np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)) for a, b in zip(R[:-1], R[1:])]
    for (a, b), dpsi, ds in zip(zip(world[:-1], world[1:]), yaw_steps, steps):
        dt = b['t'] - a['t']
        assert dpsi <= motion.yaw_rate * dt + 1e-6 and ds <= motion.speed * dt + 1e-6
    turning = np.flatnonzero(np.array(yaw_steps) > 1e-4)
    ratio = steps[turning[2:8]] / np.array(yaw_steps)[turning[2:8]]              # arc radius = ds / dpsi on the arc
    assert np.allclose(ratio, ARC_TURN_RADIUS_M, rtol=.15)                       # (later legs turn at speed / yaw_rate)
    total = sum(yaw_steps)
    assert np.degrees(total) > 80.                                               # the 90 deg turn happened on the arc
    assert action.frame == 'camera' and len(action.waypoints) == len(world) - 1


def test_start_turn_lag_forces_the_look_before_a_small_heading_error():
    """uncertified_start look_first_v1 (2026-11-07): a route 30 deg off the current heading (under the 45 deg lag
    limit) has no in-place turn by default; with start_turn_lag_rad 0 it begins with one (turn_end_s set, the first
    samples rotate without translating) and the projection records the override."""
    motion = AgentMotionModel(.5, np.radians(30), np.radians(30))
    current = _c2w(0, 0)
    yaw = np.radians(30.)
    route = [_c2w(-.3 * k * np.sin(yaw), -.3 * k * np.cos(yaw), yaw) for k in range(1, 8)]
    rest = dict(v0=0., margin=.95, forward_facing='view_v1', whole_turn=True, horizon_s=6.)
    plain = timed_route_components(current, route, motion, **rest)[2]
    look = timed_route_components(current, route, motion, start_turn_lag_rad=0., **rest)[2]
    assert plain['turn_end_s'] is None and plain['start_turn_lag_rad'] is None
    assert look['turn_end_s'] is not None and look['start_turn_lag_rad'] == 0.
    world = look['timed_world']
    P = np.array([np.asarray(s['c2w'])[:3, 3] for s in world])
    during = [s for s in world if s['t'] <= look['turn_end_s'] + 1e-9]
    assert len(during) >= 2 and np.linalg.norm(P[len(during) - 2] - P[0]) < 1e-6  # the turn translates nothing
    assert np.linalg.norm(P[len(during) - 1] - P[0]) < .05  # the turn-end stamp may start the first step
    assert np.linalg.norm(P[-1] - P[0]) > .2


def test_turn_only_command_at_a_take_over_point_at_rest():
    """takeover_turn rest_v1 (2026-11-07): the in-place turn at the predicted take-over pose is timed as the route
    [start, target] with start given and v0 0: it joins after the start itself, turns without translating, and the
    command is expressed relative to the anchor pose (the first waypoint carries the anchor-to-start offset)."""
    motion = AgentMotionModel(.5, np.radians(30), np.radians(30))
    current = _c2w(0, 0)
    start = _c2w(0, -.6)                                     # 0.6 m ahead, same heading
    target = _c2w(0, -.6, np.radians(60.))                   # the turn at the take-over point
    _, action, proj, _ = timed_route_components(current, [start, target], motion, start=start, v0=0., margin=.95,
                                                forward_facing='view_v1', whole_turn=True, horizon_s=6.)
    P = np.array([np.asarray(s['c2w'])[:3, 3] for s in proj['timed_world']])
    assert proj['predicted_start'] and proj['turn_end_s'] is not None
    assert np.linalg.norm(P - P[0], axis=1).max() < 1e-6                       # no translation at all
    assert np.linalg.norm(P[0] - start[:3, 3]) < 1e-6                           # at the take-over point
    assert proj['issued_execution_estimate_s'] >= np.radians(60.) / (.95 * motion.yaw_rate) - .2


def test_look_first_pitches_toward_a_descending_route_within_the_declared_range():
    """look_first_v1 pitch (2026-11-07): the forced start look aims at the elevation of the path point ahead,
    clipped to the declared pitch range; without the range the look stays level."""
    motion = AgentMotionModel(.5, np.radians(30), np.radians(30))
    current = _c2w(0, 0)
    route = [WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(CameraPose.from_xyz_yaw_pitch(np.array([0., -.3 * k, -.3 * k]), 0., 0.))
             for k in range(1, 8)]                       # descending at 45 deg straight ahead
    rest = dict(v0=0., margin=.95, forward_facing='view_v1', whole_turn=True, horizon_s=6.)
    level = timed_route_components(current, route, motion, start_turn_lag_rad=0., **rest)[2]
    pitched = timed_route_components(current, route, motion, start_turn_lag_rad=0.,
                                     start_turn_pitch_range_rad=(np.radians(-30.), np.radians(20.)), **rest)[2]
    from raum.planning.routes import c2w_cv_to_pose
    def pitch_at_turn_end(proj):   # the deepest pitch of the in-place leg (the turn-end stamp may start the first step)
        return min(c2w_cv_to_pose(WORLD_YUP_TO_ZUP.T @ np.asarray(s['c2w'])).pitch
                   for s in proj['timed_world'] if s['t'] <= proj['turn_end_s'] + 1e-9)
    assert level['turn_end_s'] is None                                             # no yaw error: no look
    assert pitched['turn_end_s'] is not None
    assert pitch_at_turn_end(pitched) == pytest.approx(np.radians(-30.), abs=.03)   # 45 deg down, clipped to -30
