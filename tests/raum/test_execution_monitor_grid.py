"""execution_monitor evidence_grid_v1 (2026-11-08): the executing route is re-swept on the evidence grid at every
decision; a fast frame that reveals an obstacle on the route brakes the vehicle; a busy planner process (no reply)
does not; the feed's rebuild swaps a fresh grid in so readers never see a half-built one."""
from types import SimpleNamespace
import numpy as np

from raum.planning.evidence_feed import EvidenceFeed
from raum.policy.goal_process import monitor_sweep

H, W = 48, 64
K = (50., 50., 32., 24.)


def _frame(sid, t, depth, T_odo):
    header = dict(identity=dict(source_id=sid, measurement_time_s=t),
                  scale=dict(method='s3_ba_reprojection_v1', lower=1., value=1.))
    return SimpleNamespace(header=header, T_odo_camera=np.asarray(T_odo, float),
                           depth=lambda level, d=depth: d, intrinsics=lambda level: K)


def _c2w(position, look=(0., 0., 1.)):
    z = np.asarray(look, float); z /= np.linalg.norm(z)
    up = np.array([0., -1., 0.])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, position
    return T


def test_monitor_sweep_brakes_when_a_fast_frame_reveals_an_obstacle_on_the_route():
    feed = EvidenceFeed([[-4, -4, -4], [4, 4, 4]], device='cpu', min_hits=1)
    feed.align(np.eye(4), np.eye(4))
    route = [[0., 0., 0.1 * k] for k in range(25)]                      # straight ahead, 2.4 m
    far = np.full((H, W), 5.0, np.float32)
    feed.harvest_fast([_frame('a', 1., far, _c2w([0, 0, 0]))])
    clear = monitor_sweep(feed, route, .205)
    assert clear['brake'] is False and clear['first_index'] is None and clear['aligned']
    person = far.copy(); person[12:36, 20:44] = 1.5                      # something 1.5 m ahead on the route
    feed.harvest_fast([_frame('b', 1.2, person, _c2w([0, 0, 0]))])
    hit = monitor_sweep(feed, route, .205)
    assert hit['brake'] is True and 1.0 <= route[hit['first_index']][2] <= 1.5 and hit['clear_m'] < 1.5


def test_host_monitor_asks_the_planner_process_and_brakes_only_on_a_grid_conflict():
    from raum.policy.goal_actions import RaumGoalActionAgent
    import time
    agent = object.__new__(RaumGoalActionAgent)
    agent.context = dict(epoch_monotonic_s=time.monotonic() - 10.)
    world = [dict(t=float(k) * .5, c2w=np.eye(4).tolist()) for k in range(13)]   # a 6 s plan
    for k, sample in enumerate(world):
        sample['c2w'][2][3] = .25 * k
    agent._motion_current = dict(request_id='decision-3', started_s=9.0, world=world)   # no end_s while executing
    agent._declared_body_radius_m, agent._declared_contact_margin_m = .15, .005
    records = []
    agent._record = records.append
    sent = []

    class Worker:
        def __init__(self, reply):
            self.reply = reply

        def decide(self, message, *, wait_until_monotonic_s):
            sent.append(message)
            return dict(outcome='reply' if self.reply else 'timeout', decision_seq=1, reply=self.reply)

    agent._goal_worker = Worker(dict(status='monitor', brake=True, first_index=3, clear_m=.5, grid={}))
    assert agent._evidence_grid_monitor(dict(request_id='decision-4')) is True
    assert sent[-1]['kind'] == 'monitor' and abs(sent[-1]['radius_m'] - .205) < 1e-9
    assert 1.0 <= len(sent[-1]['samples']) * .5 <= 3.5                   # the next 2.5 s of the route, not all 6 s
    assert records[-1]['reason'] == 'grid_conflict' and records[-1]['brake'] is True
    agent._goal_worker = Worker(dict(status='monitor', brake=False, first_index=None, clear_m=1.25, grid={}))
    assert agent._evidence_grid_monitor(dict(request_id='decision-5')) is False
    agent._goal_worker = Worker(None)                                     # the planner process is busy: no brake
    assert agent._evidence_grid_monitor(dict(request_id='decision-6')) is False
    assert records[-1]['reason'] == 'no_reply_timeout'


def test_rebuild_swaps_a_fresh_grid_with_a_monotone_revision():
    feed = EvidenceFeed([[-4, -4, -4], [4, 4, 4]], device='cpu', min_hits=1)
    feed.align(np.eye(4), np.eye(4))
    feed.harvest_fast([_frame('a', 1., np.full((H, W), 2.0, np.float32), np.eye(4))])
    before, revision = feed.grid, feed.grid.revision
    frame = SimpleNamespace(depth=np.full((H, W), 3.0, np.float32), depth_valid=None, pose_c2w_cv=np.eye(4), time_s=2.)
    receipt = feed.rebuild_slow([frame], K)
    assert feed.grid is not before and feed.grid.revision > revision and receipt['keyframes'] == 1
    assert feed.grid.counts()['occupied'] > 0
