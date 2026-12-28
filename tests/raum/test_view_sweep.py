"""view_sweep: stop pans and travel sweeps add views without changing positions or goal ranking."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.planning import goal_actions as ga
from raum.planning.routes import (
    _project_validated, exact_route_components, route_duration, stop_pan_components, travel_sweep,
)
from raum.ports.motion import AgentMotionModel

from test_init_watchdog import stationary
from recipes import WORKING_RECIPE

MOTION = AgentMotionModel(speed=.5, yaw_rate=np.radians(60.), pitch_rate=np.radians(60.))
# Planner frame (z up), OpenCV camera looking along +x: right = -y, down = -z.
LEVEL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def pose(x, rotation=LEVEL):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, (x, 0., 1.)
    return matrix


def straight(length_m, rotation=LEVEL):
    """A wp2path-like route: one pose every 5 cm."""
    return [pose(x, rotation) for x in np.linspace(.05, length_m, int(round(length_m / .05)))]


def yaw(matrix):
    return _project_validated(matrix)[0].yaw


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def test_stop_pan_ends_the_issued_prefix_with_an_in_place_pan():
    amplitude = np.radians(30.)  # pan 120 deg = 2 s at 60 deg/s
    route = straight(4.)  # 8 s at 0.5 m/s, beyond the 6 s prefix
    _, plain, _, full = exact_route_components(pose(0.), route, MOTION, 6.)
    _, action, projection, duration = stop_pan_components(pose(0.), route, MOTION, 6., amplitude)
    assert duration == pytest.approx(full) == pytest.approx(8.)  # ranking cost unchanged
    stop, pan = action.waypoints[-4], action.waypoints[-3:]
    assert stop.position[2] == pytest.approx(2.)  # 4 s of route left for translation (OpenCV camera frame: +z ahead)
    assert all(np.allclose(p.position, stop.position) and p.pitch == stop.pitch for p in pan)
    assert [wrap(p.yaw - stop.yaw) for p in pan] == pytest.approx([amplitude, -amplitude, 0.])
    assert projection['issued_execution_estimate_s'] == pytest.approx(6.)
    assert projection['view_sweep'] == dict(policy='stop_pan_v1', amplitude_rad=pytest.approx(amplitude),
                                            pan_s=pytest.approx(2.), route_prefix_s=pytest.approx(4.))
    assert len(action.waypoints) == len([w for w in plain.waypoints if w.position[2] <= 2. + 1e-9]) + 3

    # A route reached within the budget is flown whole, then panned.
    _, action, projection, _ = stop_pan_components(pose(0.), straight(1.), MOTION, 6., amplitude)
    assert action.waypoints[-4].position[2] == pytest.approx(1.)
    assert projection['issued_execution_estimate_s'] == pytest.approx(4.)
    # Without 0.5 s left for the route, the plain route is issued.
    _, action, projection, _ = stop_pan_components(pose(0.), route, MOTION, 2.4, amplitude)
    assert 'view_sweep' not in projection and action.to_dict() == exact_route_components(
        pose(0.), route, MOTION, 2.4)[1].to_dict()


@pytest.mark.parametrize('pitch_deg', [0., -20.])
def test_travel_sweep_swings_the_view_about_gravity_only(pitch_deg):
    tilt = np.radians(pitch_deg)  # rotate the optical axis toward -z about the camera x axis
    about_x = np.array([[1., 0., 0.], [0., np.cos(tilt), np.sin(tilt)], [0., -np.sin(tilt), np.cos(tilt)]])
    rotation = LEVEL @ about_x
    amplitude = np.radians(20.)
    route = straight(6., rotation)
    swept = travel_sweep(route, amplitude)
    assert np.allclose([m[:3, 3] for m in swept], [m[:3, 3] for m in route])
    offsets = np.array([wrap(yaw(s) - yaw(r)) for s, r in zip(swept, route)])
    assert abs(offsets[0]) < .05 and abs(offsets[-1]) < 1e-9  # starts near and ends at the planned view
    assert np.abs(offsets).max() == pytest.approx(amplitude, abs=.01)
    assert offsets.min() < -.9 * amplitude  # swings to both sides
    assert np.allclose([s[2, 2] for s in swept], [r[2, 2] for r in route])  # elevation unchanged
    # At +-20 deg over 3 m the sweep stays within the yaw-rate limit: no slower route.
    assert route_duration(pose(0.), swept, MOTION) == pytest.approx(route_duration(pose(0.), route, MOTION))


def planner(view_sweep, degrees=30.):
    p = object.__new__(ga.GoalAdmissionPlanner if hasattr(ga, 'GoalAdmissionPlanner') else ga.GoalActionPlanner)
    p.view_sweep, p.view_sweep_rad = view_sweep, np.radians(degrees)
    p.motion, p.max_execution_prefix_s = MOTION, 6.
    return p


def test_planner_dispatch_keeps_the_plain_route_cost():
    route = straight(5.)
    _, plain, _, full = planner('none')._exact_route(pose(0.), route)
    _, panned, projection, duration = planner('stop_pan_v1')._exact_route(pose(0.), route)
    assert duration == pytest.approx(full) and projection['view_sweep']['policy'] == 'stop_pan_v1'
    _, swept, projection, duration = planner('travel_sweep_v1', 20.)._exact_route(pose(0.), route)
    assert duration == pytest.approx(full) and projection['view_sweep']['policy'] == 'travel_sweep_v1'
    assert plain.to_dict() != panned.to_dict() and plain.to_dict() != swept.to_dict()
    with pytest.raises(ValueError, match='view_sweep must be one of'):
        ga.GoalActionPlanner(view_sweep='spin')
    with pytest.raises(ValueError, match='view_sweep_deg'):
        ga.GoalActionPlanner(view_sweep='stop_pan_v1', view_sweep_deg=90.)


# view_sweep shapes exact stationary-runtime routes; the live recipe (configs/working.yaml) runs
# continuous motion, so these tests use it without the continuous-motion options (stationary()).
@pytest.fixture
def recipe_options(tmp_path):
    from test_goal_score_lifetime_options import GOAL_PROCESS_DEFAULTS
    options = stationary(yaml.safe_load((Path(__file__).resolve().parents[2] / WORKING_RECIPE).read_text())['method_options'])
    for key in GOAL_PROCESS_DEFAULTS:
        options.pop(key, None)
    options.pop('route_heading', None)  # the default route headings shape routes alone; view_sweep replaces them
    options.update(output_dir=str(tmp_path / 'agent'), episode_id='episode', goal_action_policy='goal_action_split_v1')
    return options


def test_agent_passes_the_option_only_when_set(recipe_options, monkeypatch):
    from raum.agent import build
    from raum.policy import goal_actions as module
    captured = []
    monkeypatch.setattr(module.RaumUnifiedAgent, 'planner_class',
                        lambda self, **options: captured.append(options) or SimpleNamespace())
    for i, options in enumerate((dict(), dict(view_sweep='stop_pan_v1', view_sweep_deg=20.))):
        agent = build(dict(recipe_options, output_dir=recipe_options['output_dir'] + str(i), **options))
        try:
            agent.planner_class()
            assert ('-sweep_stop_pan_v1_20deg' in agent.info().name) == bool(options)
        finally:
            agent.close_streaming()
            agent.close_planning()
    assert 'view_sweep' not in captured[0]
    assert {k: captured[1][k] for k in ('view_sweep', 'view_sweep_deg')} == dict(view_sweep='stop_pan_v1', view_sweep_deg=20.)
    for bad, match in ((dict(view_sweep='spin'), 'view_sweep must be one of'),
                       (dict(view_sweep='stop_pan_v1', view_sweep_deg=1.), 'view_sweep_deg'),
                       (dict(view_sweep='stop_pan_v1', continuous_motion=True), 'not continuous_motion')):
        with pytest.raises(ValueError, match=match):
            build(dict(recipe_options, **bad))


def test_planner_process_admission_receives_the_option(tmp_path):
    """The default admits in the planner process, which rebuilds the host's exact admission planner."""
    from raum.agent import build
    from test_planner_admission import prepared_planner, recipe
    agent = build(stationary(recipe(tmp_path, view_sweep='travel_sweep_v1', view_sweep_deg=20.,
                                    route_heading='slerp_v1', catalog_ranking='gain_v1')))  # view_sweep excludes the default route headings
    try:
        assert agent.admission_owner == 'planner_process_v1'
        prepared_planner(agent)
        options = agent._planner_admission_init()['planner_options']
        assert (options['view_sweep'], options['view_sweep_deg']) == ('travel_sweep_v1', 20.)
        assert agent.planner.view_sweep == 'travel_sweep_v1'
    finally:
        agent.planner = agent.maps = None
        agent.close_streaming()
        agent.close_planning()
