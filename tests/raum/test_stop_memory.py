"""stop_memory ahead_v1: a platform look-ahead stop of an own timed plan is
remembered for 15 s as the issued path's cells from the estimated rest pose forward D = 0.2 m (rest cell exempt), held
outside LocalObstacleLedger, and the route check refuses routes through them. CPU fixtures: 1 m cells of
test_local_obstacle_safety for the ledger and room route; a 0.2 m grid for the recording geometry."""
import copy
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from activebench.episode import AgentMotionModel, EpisodeSpec
from raum.planning import navigation as nav
from raum.planning import stop_memory as sm
from test_local_obstacle_safety import cell, header, mask, observation, policy

GAUGE = ['episode', 'estimator', 1]
ORIGIN, SIZE, DIM = np.array([-2.05, -2.05, .05]), np.full(3, .2), np.array([20, 20, 10], np.int64)   # no point on a face


def pose(x=0., y=0., z=.5):
    value = np.eye(4)
    value[:3, 3] = [x, y, z]
    return value


def timed(x0=0., x1=2., speed=.5, n=11):
    """Issued samples along +x at constant speed from t = 0 (planner frame)."""
    xs = np.linspace(x0, x1, n)
    return [dict(c2w=pose(x).tolist(), t=float((x - x0) / speed), speed=speed) for x in xs]


def record(**updates):
    kwargs = dict(request_id='decision-7', command_id='command-7', time_s=11., gauge=GAUGE, gravity_transform=np.eye(4),
                  timed_world=timed(), command_start_s=10., start_pose=pose(), start_pose_time_s=10.,
                  pose=pose(.5), pose_time_s=11.)
    kwargs.update(updates)
    return sm.make_stop_record(**kwargs)


def key(position):
    return sm.cell_of(position, ORIGIN, SIZE, DIM)


def test_declared_stop_distance_is_the_published_contingency_rule_at_the_speed_cap():
    defaults = {field.name: field.default for field in dataclasses.fields(EpisodeSpec)}
    v, t0, a = sm.EMBODIMENT_MAX_SPEED_M_S, defaults['collision_reaction_s'], defaults['collision_brake_decel_m_s2']
    assert (t0, a) == (sm.CONTINGENCY_REACTION_S, sm.CONTINGENCY_BRAKE_DECEL_M_S2)
    assert sm.STOP_DISTANCE_M == pytest.approx(v * t0 + v ** 2 / (2 * a), abs=1e-12) == .2
    from raum.planning.goal_refusals import TTL_S
    assert sm.TTL_S == TTL_S == 15.


def test_recording_keeps_d_ahead_along_the_issued_path_from_the_rest_pose_minus_the_rest_cell():
    blob, receipt = record()                         # the estimate is at the feedback time: no clock advance
    row = json.loads(blob)
    window = np.asarray(row['window'])
    assert receipt['clock_advance_m'] == 0. and np.allclose(row['rest_position'], [.5, 0., .5])
    assert np.allclose(window[0], [.5, 0, .5]) and np.allclose(window[-1], [.7, 0, .5])
    assert receipt['covered_m'] == pytest.approx(.2) and receipt['distance_m'] == .2
    cells, rest = sm.stop_cells(window, row['rest_position'], ORIGIN, SIZE, DIM)
    assert rest == key([.5, 0, .5]) and rest not in cells.tolist()
    assert key([.65, 0, .5]) in cells.tolist() and key([.85, 0, .5]) not in cells.tolist()
    assert cells.tolist() == [key([.65, 0, .5])] and key([.25, 0, .5]) not in cells.tolist()   # nothing behind


def test_the_rest_is_the_newest_estimate_carried_along_the_path_to_the_feedback_time():
    # estimated at x 0.5 when 1.0 s into the command; the feedback 0.4 s later: the plan clock adds 0.2 m
    blob, receipt = record(pose=pose(.5, .03), pose_time_s=11., time_s=11.4)
    row = json.loads(blob)
    assert receipt['clock_advance_m'] == pytest.approx(.2) and receipt['estimate_off_path_m'] == pytest.approx(.03)
    assert np.allclose(row['rest_position'], [.7, 0, .5]) and np.allclose(row['window'][-1], [.9, 0, .5])
    assert np.allclose(np.asarray(receipt['rest_pose'])[:3, 3], [.7, 0, .5])
    # the advance stops at the end of the issued path
    blob, receipt = record(pose=pose(1.9), pose_time_s=13.8, time_s=20.)
    assert np.allclose(json.loads(blob)['rest_position'], [2., 0, .5]) and receipt['covered_m'] == pytest.approx(0.)


def test_the_first_leg_is_rebuilt_from_the_estimated_start_pose():
    """The platform flies from the vehicle's pose at the command start to the first issued waypoint, timed_world[1]
    (timed_world[0] is the predicted take-over pose, never issued; planning/routes.py timed_route_components): the
    first leg runs from the start estimate (0, -0.6) to the sample at x 0.2, and the rest lies on it."""
    blob, _ = record(start_pose=pose(0., -.6), pose=pose(0., -.4), time_s=11., pose_time_s=11.)
    window = np.asarray(json.loads(blob)['window'])
    leg = np.array([.2, .6, 0.]) / np.linalg.norm([.2, .6])
    assert np.allclose(window[0], [.06, -.42, .5]) and np.allclose(window[-1], np.array([.06, -.42, .5]) + .2 * leg)
    # near the corner the window turns onto the samples at the first issued waypoint
    blob, _ = record(start_pose=pose(0., -.6), pose=pose(0., -.1), time_s=11., pose_time_s=11.)
    window = np.asarray(json.loads(blob)['window'])
    rest = np.array([.15, -.15, .5])
    turn = .2 - np.linalg.norm([.05, .15])
    assert np.allclose(window[0], rest) and np.allclose(window[1], [.2, 0, .5])
    assert np.allclose(window[-1], [.2 + turn, 0, .5])


def test_the_unissued_take_over_sample_is_never_walked_backward():
    """Review finding: with the newest estimate = the start estimate lying past timed_world[0] on a moving take-over,
    the rest estimate must not walk back toward the unissued t = 0 sample."""
    blob, receipt = record(start_pose=pose(.15), pose=pose(.15), start_pose_time_s=10.3, pose_time_s=10.3, time_s=10.8)
    window = np.asarray(json.loads(blob)['window'])
    assert window[0][0] >= .15 - 1e-9 and np.all(np.diff(window[:, 0]) >= -1e-9)


def test_invalid_inputs_make_no_record():
    for bad in (dict(gauge=['episode', 'estimator', -1]), dict(pose=np.full((4, 4), np.nan)), dict(timed_world=[]),
                dict(time_s=-1.), dict(request_id=''), dict(timed_world=[dict(c2w=pose().tolist())])):
        blob, receipt = record(**bad)
        assert blob is None and receipt['reason'] == 'invalid_stop_record_inputs'


def test_ttl_expiry_gauge_and_frame():
    blob, _ = record()
    for now, active in ((11., 1), (25.9, 1), (26., 0), (10.9, 0)):
        cells, receipt = sm.active_stop_cells((blob,), GAUGE, np.eye(4), now, ORIGIN, SIZE, DIM)
        assert receipt['active_records'] == active and bool(len(cells)) == bool(active)
    kept, expired = sm.split_records((blob,), 25.9)
    assert kept == [blob] and expired == []
    kept, expired = sm.split_records((blob,), 26.)
    assert kept == [] and [row['request_id'] for row in expired] == ['decision-7']
    _, receipt = sm.active_stop_cells((blob,), ['episode', 'estimator', 2], np.eye(4), 12., ORIGIN, SIZE, DIM)
    assert receipt['active_records'] == 0 and receipt['skipped_other_gauge'] == 1
    # a re-estimated planner frame carries the record with it (as the take-over prediction does)
    shift = np.eye(4)
    shift[:3, 3] = [.4, 0, 0]
    moved, _ = sm.active_stop_cells((blob,), GAUGE, shift, 12., ORIGIN, SIZE, DIM)
    plain, _ = sm.active_stop_cells((blob,), GAUGE, np.eye(4), 12., ORIGIN, SIZE, DIM)
    assert sorted(moved.tolist()) == sorted(c + 2 * DIM[1] * DIM[2] for c in plain.tolist())
    garbage = (b'{"schema":"stop_memory_ahead_v1","time_s":11,"request_id":"x"}', b'not json', blob)
    cells, receipt = sm.active_stop_cells(garbage, GAUGE, np.eye(4), 12., ORIGIN, SIZE, DIM)
    assert receipt['active_records'] == 1 and receipt['skipped_other_gauge'] == 1 and len(cells)


def ledger(retirement, hits):
    result = nav.LocalObstacleLedger(max_age_s=8., retirement=retirement)
    assert result.update(observation(stamp=1., hits=hits), header(), 1.01)['admitted']
    return result


ROUTE = [[-.5, .5, 2.5], [1.5, .5, 2.5]]   # cells (2,3,2) -> (4,3,2) of the 1 m fixture grid


def test_route_check_refuses_a_stop_cell_with_its_own_reason_and_start_cell_semantics():
    clear = ledger('footprint_v1', [])
    refused = clear.check_route(ROUTE, mask(), header(), 1.02, stop_cells=np.array([cell((3, 3, 2))]))
    assert not refused['admitted'] and refused['reason'] == 'recent_stop_route_supercover'
    assert refused['stop_conflict_count'] == 1 and refused['stop_conflict_cell_ids'] == [cell((3, 3, 2))]
    assert refused['local_hit_conflict_count'] == 0 and refused['conflict_cell_ids'] == []
    beside = clear.check_route(ROUTE, mask(), header(), 1.02, stop_cells=np.array([cell((3, 4, 2))]))
    assert beside['admitted'] and beside['stop_conflict_count'] == 0
    # the route's start cell is exempt, as for native and local hits
    start = nav.make_current_start_prior(header(), pose(-.5, .5, 2.5), ('identity',))
    exempt = clear.check_route(ROUTE, mask(), header(), 1.02, start_prior=start, stop_cells=np.array([cell((2, 3, 2))]))
    assert exempt['admitted'] and exempt['stop_conflict_count'] == 0 and exempt['current_start_prior']['applied']
    # native and local-hit reasons keep precedence
    hit = ledger('footprint_v1', [cell((3, 3, 2))])
    both = hit.check_route(ROUTE, mask(), header(), 1.02, stop_cells=np.array([cell((3, 3, 2))]))
    assert both['reason'] == 'recent_local_hit_route_supercover' and both['stop_conflict_count'] == 1


def test_without_stop_cells_receipts_and_ledger_state_are_unchanged():
    timing = ('wall_s', 'consumption_time_s')
    strip = lambda r: {k: v for k, v in r.items() if k not in timing}
    for hits in ([], [cell((3, 3, 2))]):
        plain, stopped = ledger('footprint_v1', hits), ledger('footprint_v1', hits)
        before = [copy.deepcopy(value._commit_metadata) for value in (plain, stopped)]
        result = plain.check_route(ROUTE, mask(), header(), 1.02)
        assert 'stop_conflict_count' not in result and 'stop_conflict_cell_ids' not in result
        other = stopped.check_route(ROUTE, mask(), header(), 1.02, stop_cells=np.array([cell((3, 3, 2))]))
        assert [value._commit_metadata for value in (plain, stopped)] == before   # a check never commits
        assert plain._commit_metadata['state_sha256'] == stopped._commit_metadata['state_sha256']
        assert plain._state[0].tolist() == stopped._state[0].tolist()
        common = {k: v for k, v in strip(other).items() if not k.startswith('stop_')}
        if not hits:
            common.update(admitted=True, reason=None)
        assert strip(result) == common


@pytest.mark.parametrize('retirement', ['footprint_v1', 'ray_v1'])
def test_ledger_updates_that_retire_the_hit_keep_the_stop_cells(retirement):
    phantom = cell((3, 3, 2))
    result = ledger(retirement, [phantom])
    stops = np.array([phantom])
    assert result.check_route(ROUTE, mask(), header(), 1.02, stop_cells=stops)['reason'] == 'recent_local_hit_route_supercover'
    retired = result.update(observation(stamp=2., depth=10., revision=171), header(), 2.01)
    assert retired['admitted'] and phantom not in result.cell_ids.tolist()   # the newer frame sees through it
    after = result.check_route(ROUTE, mask(), header(), 2.02, stop_cells=stops)
    assert not after['admitted'] and after['reason'] == 'recent_stop_route_supercover'
    assert result.check_route(ROUTE, mask(), header(), 2.02)['admitted']


def test_room_route_refuses_through_an_active_stop_record_and_reports_per_row_counts():
    owner = policy()
    owner.motion = AgentMotionModel()
    current = pose(-.5, .5, 2.5)
    target = pose(1.5, .5, 2.5)
    owner._evidence.current_pose = current
    owner._evidence.raw_obstacles = observation(hits=[])
    owner._prepare_local_obstacles(header(), current, mask(cell((2, 3, 2))), mask())
    owner._native_route = lambda *_: [target]
    owner._route_is_free = lambda _: True
    assert owner.route(target, [[2, 3, 2], [4, 3, 2]], 0, 0)['feasible']   # stop_memory absent: today's check
    stop = [dict(c2w=pose(x, .5, 2.5).tolist(), t=float(x + .5) * 2, speed=.5) for x in (-.5, .5, 1.5)]
    blob, _ = record(timed_world=stop, start_pose=current, pose=pose(.9, .5, 2.5), gauge=GAUGE)   # stop cell (4,3,2)
    owner.stop_memory = 'ahead_v1'
    owner._stop_memory_context = dict(records=(blob,), gauge=GAUGE, gravity=np.eye(4), now_s=12.)
    owner._stop_memory_cache = None
    row = owner.route(target, [[2, 3, 2], [4, 3, 2]], 0, 0)
    assert not row['feasible'] and row['rejection'] == 'recent_stop_route_supercover'
    assert row['local_obstacle_safety']['stop_conflict_count'] >= 1
    assert owner._stop_memory_cache[3]['active_records'] == 1
    owner._stop_memory_context = dict(records=(blob,), gauge=GAUGE, gravity=np.eye(4), now_s=40.)   # expired
    row = owner.route(target, [[2, 3, 2], [4, 3, 2]], 0, 0)
    assert row['feasible'] and row['local_obstacle_safety']['stop_conflict_count'] == 0
    with pytest.raises(ValueError, match='stop_memory'):
        type(owner)(stop_memory='ahead_v2')


# ---- the method agent: options, name, plumbing, recording on feedback ----

def _agent(tmp_path, **updates):
    from test_room_scheduler import _agent_options
    from raum.agent import build
    return build(_agent_options(tmp_path, **updates))


@pytest.fixture
def agent(tmp_path, request):
    value = _agent(tmp_path / 'agent', **({} if getattr(request, 'param', 'ahead_v1') is None
                                           else dict(stop_memory=getattr(request, 'param', 'ahead_v1'))))
    try:
        yield value
    finally:
        value.close_streaming()
        value.close_planning()


def _begin(agent):
    agent.context = dict(epoch_monotonic_s=0., deadline_monotonic_s=1e12)


def _plan(agent, rid='decision-7', started=10.):
    agent._motion_plans[rid] = dict(world=timed(), turn_end_s=None, created=0., gravity=np.eye(4),
                                    gauge=tuple(GAUGE), started_s=started)
    with agent.condition:
        agent._stop_pose_track.extend([(9.9, pose(-.05), tuple(GAUGE)), (10.1, pose(.05), tuple(GAUGE)),
                                       (10.6, pose(.3), tuple(GAUGE)), (11., pose(.5), tuple(GAUGE)),
                                       (11.2, pose(5.), ('episode', 'estimator', 0))])   # another gauge: ignored


def feedback(agent, event='command_completed', reason='lookahead_stop', rid='decision-7', time_s=11.):
    return dict(feedback_id=agent.last_feedback_id + 1, event=event, request_id=rid,
                command_id=None if event == 'command_rejected' else 'command-7',
                source_ref=dict(anchor_id='sensor-1', reference_time_s=9., state_ref=None),
                episode_time_s=time_s, reason=reason)


def events(agent):
    rows = []
    agent._record = rows.append
    return rows


@pytest.mark.parametrize('agent', [None], indirect=True)
def test_default_none_records_nothing_and_tracks_no_pose(agent, monkeypatch):
    _begin(agent)
    _plan(agent)
    with agent.condition:
        agent._stop_pose_track.clear()
    rows = events(agent)
    agent.on_action_feedback(feedback(agent))
    assert agent.stop_memory == 'none' and agent._stop_records == ()
    assert not any(str(r.get('event', '')).startswith('stop_memory') for r in rows)
    from raum.policy.goal_actions import RaumGoalActionAgent
    mro = type(agent).__mro__
    monkeypatch.setattr(mro[mro.index(RaumGoalActionAgent) + 1], '_published', lambda self, p: None)
    agent._track_stop_pose = lambda *_: pytest.fail('none must not track poses')
    agent.goal_production_policy = 'none'
    agent._published(dict(state_ref=dict(revision=1)))
    assert len(agent._stop_pose_track) == 0


# ---- the planner-process boundary: records travel with the decision as the refusal records do ----


def test_the_goal_process_hands_the_forwarded_records_to_its_admission(tmp_path, monkeypatch):
    import test_planner_admission as pa
    from raum.policy import goal_actions as policy_module
    monkeypatch.setattr(policy_module, 'cpu_admission_evidence', lambda evidence: evidence)
    pa.install_fake_admission(monkeypatch)
    fake, seen = pa.planning_goal.GoalActionPlanner.admit_goals, []
    def admit(self, *args):
        seen.append(dict(self._stop_memory_context))
        return fake(self, *args)
    monkeypatch.setattr(pa.planning_goal.GoalActionPlanner, 'admit_goals', admit)
    owner, pins, _, _ = pa.child_owner(tmp_path, basis_revision=7, newest_revision=7)
    owner.init['admission']['planner_options']['stop_memory'] = 'ahead_v1'   # the host's planner_class option
    owner._decision_agent.stop_memory = 'ahead_v1'                          # the host's agent_options entry
    pin = pins[12] = pa.make_pin()
    request = pa.request_for(pin)
    blob, _ = record()
    reply = owner._decide(dict(pa.message_for(pin, request), stop_records=[blob.decode()]))
    assert seen[0]['records'] == (blob,) and seen[0]['gauge'] == ['episode', 'estimator', 1]
    assert owner._decision_owner_planner._stop_memory_context is None       # released after the admission
    # the fake admission checks no route: the receipt says so, and is journaled
    assert reply['catalog']['stop_memory'] == dict(policy='ahead_v1', active_records=0, reason='no_local_route_check',
                                                   refused_rows=[])
    assert [row for row in owner.events if row['event'] == 'stop_memory_admission']
