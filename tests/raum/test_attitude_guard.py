"""Method-side attitude contract: no command leaves the pitch range or inverts the camera."""
from types import SimpleNamespace

import numpy as np
import pytest

from raum.policy.goal_actions import (ATTITUDE_MARGIN_RAD, DEFAULT_PITCH_RANGE_RAD, RaumGoalActionAgent,
                                               guard_attitude)
from raum.ports.api import AgentAction


def camera(elevation, inverted=False):
    """OpenCV camera-to-planner pose (z up) looking along +x at ``elevation`` (rad, > 0 up)."""
    forward = np.array([np.cos(elevation), 0., np.sin(elevation)])
    right = np.array([0., 1., 0.]) if inverted else np.array([0., -1., 0.])
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    return pose


def turn(deltas):
    return AgentAction.from_dict(dict(kind='trajectory', frame='camera', capture_mode='all', target=None,
        waypoints=[[0., 0., 0., .1 * (i + 1), d] for i, d in enumerate(deltas)]))


def test_camera_frame_deltas_are_clamped_to_the_predicted_range():
    low, high = DEFAULT_PITCH_RANGE_RAD
    action, receipt = guard_attitude(turn([-.2, -.4, -.6]), camera(-.6), DEFAULT_PITCH_RANGE_RAD)
    pitches = [w.pitch for w in action.waypoints]
    assert pitches[:2] == pytest.approx([-.2, -.4]) and pitches[2] == pytest.approx(low + ATTITUDE_MARGIN_RAD + .6)
    assert [c['index'] for c in receipt['clamped']] == [2] and not receipt['inverted_estimate']
    assert [w.yaw for w in action.waypoints] == pytest.approx([.1, .2, .3])  # yaw untouched
    # Already above the range: the only admissible deltas bring the camera back down.
    action, _ = guard_attitude(turn([0., .1]), camera(high + .2), DEFAULT_PITCH_RANGE_RAD)
    assert [w.pitch for w in action.waypoints] == pytest.approx([-.2 - ATTITUDE_MARGIN_RAD] * 2)


def test_in_range_actions_are_unchanged_and_inversion_is_reported():
    original = turn([.1, .2])
    action, receipt = guard_attitude(original, camera(0.), DEFAULT_PITCH_RANGE_RAD)
    assert action is original and receipt is None
    _, receipt = guard_attitude(original, camera(0., inverted=True), DEFAULT_PITCH_RANGE_RAD)
    assert receipt['inverted_estimate'] and receipt['clamped'] == []
    hover = AgentAction.hover(.2)
    assert guard_attitude(hover, camera(1.4), DEFAULT_PITCH_RANGE_RAD) == (hover, None)


def test_world_frame_pitch_is_clamped_directly():
    action = AgentAction.from_dict(dict(kind='trajectory', frame='world', capture_mode='last', target=None,
                                        waypoints=[[0., 0., 0., 0., -3.14]]))
    guarded, receipt = guard_attitude(action, camera(0.), (-.5, .3))
    assert guarded.waypoints[0].pitch == pytest.approx(-.5 + ATTITUDE_MARGIN_RAD) and receipt['anchor_elevation_rad'] == 0.


@pytest.mark.parametrize('policy, sign', [('level_turn_v1', 1.), ('level_turn_v2', -1.)])
def test_idle_turn_levels_with_platform_pitch_sign(policy, sign):
    """Platform pitch is positive looking up: v2 levels a downward view; v1 (historical) doubled it."""
    agent = object.__new__(RaumGoalActionAgent)
    records = []
    agent.idle_policy, agent._record = policy, records.append
    evidence = SimpleNamespace(gravity_transform=np.eye(4))
    pin = SimpleNamespace(pose_context=dict(T_world_camera=camera(-.6)))
    action = agent._idle_action(evidence, pin, dict(request_id='r'))
    assert action.waypoints[-1].pitch == pytest.approx(sign * -.6)
    assert records[-1]['pitch_delta_rad'] == pytest.approx(sign * -.6)


def test_level_turn_v2_requires_a_guard():
    base = dict(gaussian_surface=True, local_obstacle_safety=True)
    with pytest.raises(ValueError, match='attitude guard'):
        RaumGoalActionAgent(idle_policy='level_turn_v2', **base)
    with pytest.raises(ValueError, match='attitude_guard'):
        RaumGoalActionAgent(attitude_guard='clip', **base)


def test_pitch_range_v2_plans_goal_headings_inside_the_declared_range():
    agent = object.__new__(RaumGoalActionAgent)
    agent.attitude_guard, agent.max_camera_pitch_deg = 'pitch_range_v2', 35.
    agent.pitch_range_rad = (-np.pi / 2, np.radians(25.))  # SIYI A8 mini nose mode, conservative
    low, high = agent._planning_pitch_range_deg()
    assert (low, high) == pytest.approx((-35., 25. - np.degrees(ATTITUDE_MARGIN_RAD)))
    agent.attitude_guard = 'pitch_range_v1'  # clamp only: headings keep the symmetric band
    assert agent._planning_pitch_range_deg() is None
    agent.attitude_guard, agent.pitch_range_rad = 'pitch_range_v2', (np.radians(40.), np.radians(60.))
    with pytest.raises(ValueError, match='no goal heading band'):
        agent._planning_pitch_range_deg()


@pytest.mark.parametrize('view, sign', [(True, 1.), (False, -1.)])
def test_forward_facing_images_along_the_path_only_with_view_heading(view, sign):
    """CameraPose images along -Z: view_v1 looks where it flies; the historical heading looked back."""
    from raum.planning.routes import _face_forward
    from raum.ports.camera import CameraPose
    from raum.ports.motion import AgentMotionModel
    poses = [CameraPose.from_xyz_yaw_pitch([.1 * i, 0., 0.]) for i in range(30)]
    faced = _face_forward(poses, AgentMotionModel(), view=view)
    imaging = -faced[10].rotation_matrix()[:, 2]
    assert imaging @ np.array([1., 0., 0.]) == pytest.approx(sign, abs=1e-6)
