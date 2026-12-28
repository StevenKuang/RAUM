"""Incremental renderability: reuse decisions, view selection and accepted support merge."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from raum.planning.evidence import EvidenceFrame, R3ConEvidence
from raum.planning.metrics import OBSERVATION_ALIASES, merge_accepted

K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])


def pose(x=0., yaw_deg=0.):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[0, 3] = x
    return T


def frame(sid, time_s, T, weight=.9, observed=True):
    depth = np.full((48, 64), 2., dtype=np.float32)
    return EvidenceFrame(sid, time_s, T, np.full((48, 64, 3), 128, np.uint8), depth,
                         np.full((48, 64), weight, np.float32), observed, 0)


class Surface(SimpleNamespace):
    def __len__(self):
        return len(self.points)


def evidence(points, birth):
    ev = R3ConEvidence.__new__(R3ConEvidence)
    ev.hash_map = Surface(points=torch.tensor(points, dtype=torch.float32),
                          birth_source_indices=torch.tensor(birth))
    n = len(points)
    ev.metric_map = SimpleNamespace(counts=torch.zeros(n), color_mean=torch.zeros(n, 3),
        color_M2=torch.zeros(n, 3, 3), keys_exist=torch.full((n, 4), -1, dtype=torch.long),
        write_ptr=torch.zeros(n, dtype=torch.long), min_dists=torch.full((n,), float('inf')))
    ev.resolution, ev.intrinsics_px, ev.depth_range = (48, 64), K, (.1, 5.)
    ev._local_obstacle_frame = None
    ev.render_gauge = ('episode', 'native', 3)
    return ev


def prior_state(ev, views, count):
    metric = {name: getattr(ev.metric_map, name)[:count].clone() + (1 if name == 'counts' else 0)
              for name in R3ConEvidence.RENDER_STATE}
    return dict(gauge=ev.render_gauge, count=count, birth=ev.hash_map.birth_source_indices[:count].clone(),
                points=ev.hash_map.points[:count].clone(), metric=metric, views=views)


def surface(n_old=6, n_new=3):
    old = np.column_stack([np.linspace(-.5, .5, n_old), np.zeros(n_old), np.full(n_old, 2.)])
    new = np.column_stack([np.linspace(-.2, .2, n_new), np.zeros(n_new), np.full(n_new, 2.)])
    return np.vstack([old, new]), np.array([0] * n_old + [1] * n_new)


def test_full_rebuild_without_prior_processes_dedup_views():
    points, birth = surface()
    ev = evidence(points, birth)
    frames = [frame('a', 0., pose()), frame('b', 1., pose(1.))]
    plan = ev._render_prefix_plan(frames, None, {'b'}, None)
    assert not plan['reuse'] and plan['reason'] == 'no_prior_state'
    assert plan['metric_ids'] == {'b'} and set(plan['_views']) == {'b'}


@pytest.mark.parametrize('change,reason', [
    ('gauge', 'gauge_changed'), ('birth', 'surface_not_append_only'),
    ('move', 'surface_prefix_moved'), ('view', 'processed_view_pose_changed')])
def test_fallback_conditions(change, reason):
    points, birth = surface()
    ev = evidence(points, birth)
    frames = [frame('a', 0., pose()), frame('b', 1., pose(1.))]
    prior = prior_state(ev, {'a': pose()}, 6)
    if change == 'gauge':
        prior['gauge'] = ('episode', 'native', 4)
    elif change == 'birth':
        prior['birth'] = prior['birth'] + 1
    elif change == 'move':
        prior['points'] = prior['points'] + torch.tensor([.1, 0., 0.])
    else:
        prior['views'] = {'a': pose(.05)}
    plan = ev._render_prefix_plan(frames, prior, None, None)
    assert not plan['reuse'] and plan['reason'] == reason


def test_reuse_restores_state_and_selects_new_views_and_backfill():
    points, birth = surface()
    ev = evidence(points, birth)
    frames = [frame('a', 0., pose()), frame('a2', .5, pose(.05)), frame('b', 1., pose(1.)),
              frame('away', 2., pose(0., 180.))]
    prior = prior_state(ev, {'a': pose(), 'away': pose(0., 180.)}, 6)
    plan = ev._render_prefix_plan(frames, prior, None, '0.15,15')
    assert plan['reuse'] and plan['floor'] == 6 and plan['appended'] == 3
    # a2 duplicates the processed view a; b is new.
    assert plan['metric_ids'] == {'b'} and plan['new_view_count'] == 1
    # Retained views not rendered in full that face the appended Gaussians are backfilled.
    assert {f.source_id for f in plan['backfill']} == {'a', 'a2'}
    assert torch.equal(ev.metric_map.counts, torch.tensor([1.] * 6 + [0.] * 3))
    assert ev.metric_map.keys_exist.shape == (9, 4)
    committed = ev._render_prefix_commit(plan)
    assert set(committed['views']) == {'a', 'away', 'b'} and committed['count'] == 9


def test_millimetre_ba_refinement_keeps_reuse():
    points, birth = surface()
    ev = evidence(points, birth)
    prior = prior_state(ev, {'a': pose(.005)}, 6)
    plan = ev._render_prefix_plan([frame('a', 0., pose())], prior, None, None)
    assert plan['reuse'] and plan['view_pose_change_max_m'] == pytest.approx(.005)


def accepted_rows(source_ids, source_index, times, xy, weights, points):
    n = len(points)
    arrays = dict(accepted_point_index=np.array(points, np.int64), accepted_source_index=np.array(source_index, np.int64),
        accepted_source_id=np.array(source_ids), accepted_time_s=np.array(times, np.float64),
        accepted_pixel_xy=np.array(xy, np.int64), accepted_observed=np.ones(n, bool),
        accepted_static_weight=np.array(weights, np.float32), accepted_ray_direction=np.zeros((n, 3), np.float32),
        accepted_distance=np.ones(n, np.float32), accepted_camera_xyz=np.zeros((n, 3)))
    arrays.update({'observation_' + k: arrays['accepted_' + v] for k, v in OBSERVATION_ALIASES.items()})
    return arrays


def test_merge_accepted_keeps_retained_sources_with_current_weights():
    a = frame('a', 0., pose(), weight=.3)
    depth = a.depth.copy()
    depth[5, 7] = np.nan  # pixel no longer valid depth
    a = EvidenceFrame('a', 0., a.pose_c2w_cv, a.rgb, depth, a.static_weight, True, 0)
    previous = accepted_rows(['a', 'a', 'gone'], [0, 0, 1], [0., 0., 1.], [[1, 1], [7, 5], [2, 2]], [.9, .9, .9], [0, 1, 2])
    current = accepted_rows(['b'], [2], [2.], [[3, 3]], [.8], [6])
    merged = merge_accepted(previous, current, {'a': a, 'b': frame('b', 2., pose(1.))})
    assert merged['accepted_point_index'].tolist() == [0, 6]
    assert merged['accepted_static_weight'].tolist() == pytest.approx([.3, .8])
    assert merged['observation_weight'] is merged['accepted_static_weight']
    assert merge_accepted(None, current, {}) is current


def test_merge_accepted_keeps_full_source_ids_when_nothing_new_was_accepted():
    previous = accepted_rows(['stream:000010'], [10], [1.], [[1, 1]], [.9], [0])
    empty = accepted_rows([], [], [], np.empty((0, 2)), [], [])
    empty['accepted_source_id'] = np.empty(0, dtype=str)
    merged = merge_accepted(previous, empty, {'stream:000010': frame('stream:000010', 1., pose())})
    assert merged['accepted_source_id'].tolist() == ['stream:000010']


def test_backfilled_near_duplicate_never_becomes_a_full_view():
    points, birth = surface()
    ev = evidence(points, birth)
    frames = [frame('a', 0., pose()), frame('a2', .5, pose(.05))]
    prior = prior_state(ev, {'a': pose()}, 6)
    plan = ev._render_prefix_plan(frames, prior, None, '0.15,15')
    committed = ev._render_prefix_commit(plan)
    assert 'a2' in committed['partial'] and 'a2' not in committed['views']
    # Even if a2 no longer duplicates a processed view, it is not rendered in full.
    later = evidence(*surface(6, 3))
    committed.update(views={'a': pose(.01)})
    plan = later._render_prefix_plan([frame('a', 0., pose(.01)), frame('a2', .5, pose(.5))], committed, None, '0.15,15')
    assert plan['reuse'] and plan['metric_ids'] == set()


def test_level_turn_idle_action_levels_an_upward_view():
    from raum.policy.goal_actions import RaumGoalActionAgent
    agent = RaumGoalActionAgent.__new__(RaumGoalActionAgent)
    agent.idle_policy, agent._record = 'level_turn_v1', lambda row: None
    up = np.radians(30.)
    T = np.eye(4)  # gravity-aligned planner frame, z up; OpenCV camera looking 30 deg up
    forward, right = np.array([0., np.cos(up), np.sin(up)]), np.array([1., 0., 0.])
    T[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    action = agent._idle_action(SimpleNamespace(gravity_transform=np.eye(4)),
                                SimpleNamespace(pose_context={'T_world_camera': T}), {'request_id': 'r'})
    last = action.waypoints[-1]
    assert action.frame == 'camera' and np.allclose(last.position, 0.)
    assert last.yaw == pytest.approx(np.radians(25.)) and last.pitch == pytest.approx(up)
    agent.idle_policy = 'hover'
    assert agent._idle_action(None, None, {'request_id': 'r'}).kind == 'hover'


def test_contact_recovery_backs_away_after_two_contact_stops():
    from raum.policy.goal_actions import RaumGoalActionAgent
    agent = RaumGoalActionAgent.__new__(RaumGoalActionAgent)
    agent.contact_recovery, agent._record, agent.planner = 'reverse_v1', lambda row: None, None
    agent._issued_direction, agent._contact_streak, agent._contact_direction = {}, 0, None
    agent.goal_production_policy = 'rpc_v1'
    up = np.array([0., 0., 1.])  # planner frame: the last route went straight up
    for rid in ('r1', 'r2'):
        agent._issued_direction[rid] = up
        agent._contact_streak, agent._contact_direction = agent._contact_streak + 1, up  # contact-stopped
        agent._issued_direction.pop(rid)
    evidence = SimpleNamespace(gravity_transform=np.eye(4))
    pin = SimpleNamespace(pose_context={'T_world_camera': np.eye(4)})
    action = agent._contact_backoff(evidence, pin, {'request_id': 'r3'})
    assert action is not None and action.frame == 'camera'
    assert np.allclose(action.waypoints[-1].position, [0., 0., -.3])
    assert agent._contact_streak == 0 and agent._contact_backoff(evidence, pin, {'request_id': 'r4'}) is None
