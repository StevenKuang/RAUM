"""Receding executor (planning/receding.py): commands are the intent's next executor_prefix_s, re-timed from the
predicted start with a braking tail; joins never move backwards along the intent."""
import numpy as np
import pytest

from activebench.common.camera import CameraPose
from activebench.episode import AgentMotionModel
from raum.planning import receding
from raum.planning.routes import WORLD_YUP_TO_ZUP, pose_to_c2w_cv, timed_route_components

MOTION = AgentMotionModel(.5, np.radians(30), np.radians(30))


def c2w(x, z, yaw=0.):
    return WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(CameraPose.from_xyz_yaw_pitch(np.array([x, 0., z]), yaw=yaw, pitch=0.))


def intent(route=None, horizon_s=6.):
    current = c2w(0., 0.)
    route = route or [c2w(0., .25 * k) for k in range(1, 20)]          # 4.75 m straight ahead (+z)
    _, action, projection, _ = timed_route_components(current, route, MOTION, horizon_s=horizon_s, accel=.5,
                                                      forward_facing=False)
    return projection['timed_world']


def positions(world):
    return np.array([np.asarray(s['c2w'])[:3, 3] for s in world])


def test_prediction_interpolates_and_rests_at_the_end():
    world = intent()
    pose, speed, stopped = receding.predict_on(world, 3.)
    assert not stopped and 0. < speed <= .5
    assert np.linalg.norm(pose[:3, 3] - positions(world)[0]) > .5
    end, speed, stopped = receding.predict_on(world, 99.)
    assert stopped and speed == 0. and np.allclose(end, np.asarray(world[-1]['c2w']))


def test_a_prefix_follows_the_intent_and_brakes_to_rest_within_the_horizon():
    world = intent()
    start, v0, _ = receding.predict_on(world, 2.)
    index, gap = receding.join_index(world, start)
    assert gap < .05
    _, action, projection, _ = receding.prefix(c2w(0., 0.), world, index, MOTION, start=start, v0=v0,
                                               horizon_s=2., accel=.5)
    assert action.times[-1] <= 2. + projection['takeover_join_s'] + 1e-6   # horizon plus the take-over join
    assert projection['timed_world'][-1]['speed'] == pytest.approx(0., abs=1e-6)   # ends at rest
    # every prefix sample lies on the intent's line (x = 0) ahead of the start
    p = positions(projection['timed_world'])
    assert np.allclose(p[:, 0], 0., atol=1e-6) and np.all(np.diff(np.linalg.norm(p - p[0], axis=1)) >= -1e-9)
    # cruise speed carried over from the intent: the first second covers about v0 * 1 s
    first = next(s for s in projection['timed_world'] if s['t'] >= 1.)
    assert np.linalg.norm(np.asarray(first['c2w'])[:3, 3] - start[:3, 3]) == pytest.approx(v0, rel=.25)


def test_successive_prefixes_cover_the_intent_without_going_back():
    world = intent()
    index, tau, travelled = 0, 0., []
    for _ in range(6):                     # a decision every 0.5 s, each command superseded after 0.5 s
        start, v0, _ = receding.predict_on(world, tau)
        index, _ = receding.join_index(world, start, after=index)
        built = receding.prefix(c2w(0., 0.), world, index, MOTION, start=start, v0=v0, horizon_s=2., accel=.5)
        travelled.append(float(np.linalg.norm(positions(built[2]['timed_world'])[-1])))
        tau += .5
    assert np.all(np.diff(travelled) > 0)


def test_the_join_keeps_progress_through_an_in_place_turn():
    turn = [c2w(0., 0., yaw=np.radians(15 * k)) for k in range(1, 7)] + [c2w(0., .25 * k, yaw=np.radians(90))
                                                                        for k in range(1, 8)]
    world = intent(turn)
    mid, _, _ = receding.predict_on(world, 1.5)               # half way through the 90 deg turn
    index, _ = receding.join_index(world, mid)
    assert index > 0
    yaw_at = lambda m: Rotation_yaw(np.asarray(m))
    assert abs(yaw_at(world[index]['c2w']) - yaw_at(mid)) < np.radians(10)


def Rotation_yaw(m):
    from scipy.spatial.transform import Rotation
    return float(Rotation.from_matrix(m[:3, :3]).as_euler('yxz')[0])


def test_no_prefix_past_the_intent_end():
    world = intent()
    assert receding.prefix(c2w(0., 0.), world, len(world) - 1, MOTION, start=None, v0=0., horizon_s=2.,
                           accel=.5) is None
    assert receding.remaining_s(world, 0) == pytest.approx(world[-1]['t'])


def test_a_finished_intent_gives_no_prefix_instead_of_raising():
    """A flight on apartment_1 at D3: the predicted start at the intent's end left no motion after it."""
    world = intent()
    end = np.asarray(world[-1]['c2w'], float)
    index, _ = receding.join_index(world, end)
    assert receding.prefix(c2w(0., 0.), world, max(index - 1, 0), MOTION, start=end, v0=0., horizon_s=2.,
                           accel=.5) is None
