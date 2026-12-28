"""goal_set_aside own_end_v1 (planning/own_ends.py; measured in one flight: 129 platform look-ahead
stops at one place, every new plan routed into an obstacle the map does not hold and ended by its completion).

The host judges each own end of an executing plan under own_progress_v1 (the command's completion, whose reason is
never read, or the own non-progress check) from its own pose estimate at or after the end, in the plan's frame and
gauge, against the plan's last timed sample; a plan that expected translation and did not arrive becomes a record of the
goal it routed to. Goal production withholds a goal (and the committed goal) while K = 2 active records match it. No
platform reason, refusal, stop event or stop location enters: the records and decisions are identical whatever reason
the feedback carries. Built on the goal-action host stand-ins of test_init_watchdog.py; the hooks are driven through
their real entry points (on_action_feedback, _published, _own_progress_check) and the records reach the real
admission routine (planning/goal_actions.admit_goals) through the planner-process boundary."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

import test_init_watchdog
from test_continuous_handover import CONT, running_plan, timed_world
from test_init_watchdog import make_host

from raum.planning import own_ends as oe
from raum.planning.goal_refusals import make_basis
from raum.policy import goal_actions as ga

OWN = dict(CONT, plan_terminal_policy='own_progress_v1', goal_refusal_memory='none')
SET_ASIDE = dict(OWN, goal_set_aside='own_end_v1')
GAUGE = ('episode', 'episode:native', 1)


def pose(x=0., y=0., z=0.):
    value = np.eye(4)
    value[:3, 3] = [x, y, z]
    return value


# ---- the pure record / filter ----

def basis(episode='episode', estimator='estimator', generation=1, gravity=None):
    return make_basis(episode, estimator, generation, np.eye(4) if gravity is None else gravity)


def goal(name, x):
    return dict(goal_id=name, target_pose_c2w_cv=pose(x).tolist())


def record(start=0., target=2., time_s=1., request_id='route-1', goal_id='goal-a', **kwargs):
    return oe.make_own_end_record(basis(**kwargs), pose(start), pose(target), request_id, goal_id, time_s)


def records(n, **kwargs):
    return tuple(record(request_id='route-%d' % k, **kwargs) for k in range(n))


def test_declared_constants():
    assert (oe.K, oe.TTL_S, oe.START_M, oe.TARGET_M) == (2, 30., .5, .4)
    assert (oe.ARRIVE_M, oe.OWN_END_MIN_EXPECTED_M, oe.OWN_END_MAX_WAIT_S) == (.25, .1, 2.)
    assert oe.declared()['policy'] == 'own_end_v1' and oe.GOAL_SET_ASIDE_POLICIES == ('none', 'own_end_v1')


def test_one_record_does_not_withhold_two_do_without_mutation():
    candidates, committed = [goal('blocked', 2.1), goal('fresh', 4.)], goal('committed', 2.2)
    before = copy.deepcopy((candidates, committed))
    kept, kept_committed, receipt = oe.filter_set_aside_goals(candidates, committed, records(1), basis(), pose(), 2.)
    assert kept == candidates and kept_committed == committed
    assert receipt['active'] == 1 and receipt['matching'] == {'blocked': 1} and receipt['committed_matching'] == 1
    assert receipt['withheld'] == 0 and not receipt['committed_withheld'] and receipt['reason'] == 'no_repeated_own_end'
    kept, kept_committed, receipt = oe.filter_set_aside_goals(candidates, committed, records(2), basis(), pose(), 2.)
    assert [g['goal_id'] for g in kept] == ['fresh'] and kept_committed is None
    assert receipt == dict(policy='own_end_v1', k=2, active=2, matching={'blocked': 2}, committed_matching=2,
                           withheld=1, committed_withheld=True, reason='repeated_own_end_withheld')
    assert (candidates, committed) == before
    # the threshold is K: with k=1 a single record withholds
    kept, _, _ = oe.filter_set_aside_goals(candidates, None, records(1), basis(), pose(), 2., k=1)
    assert [g['goal_id'] for g in kept] == ['fresh']


def test_a_committed_goal_alone_is_withheld_and_nothing_is_restored():
    kept, committed, receipt = oe.filter_set_aside_goals([goal('a', 2.1)], goal('b', 2.2), records(2), basis(),
                                                         pose(), 2.)
    assert kept == [] and committed is None and receipt['committed_withheld'] and receipt['withheld'] == 1
    kept, committed, receipt = oe.filter_set_aside_goals([goal('a', 5.)], goal('b', 2.2), records(2), basis(), pose(), 2.)
    assert [g['goal_id'] for g in kept] == ['a'] and committed is None and receipt['committed_withheld']


@pytest.mark.parametrize('what,value,withheld', [
    ('now', 30.9, True), ('now', 31.0, False), ('now', 31.1, False), ('now', .9, False),   # TTL_S 30 (record at 1 s)
    ('current', .499, True), ('current', .501, False),                                     # START_M 0.5
    ('target', 2.399, True), ('target', 2.401, False), ('target', 1.601, True), ('target', 1.599, False)])  # TARGET_M
def test_ttl_start_and_target_boundaries(what, value, withheld):
    now, current, target = 2., 0., 2.
    if what == 'now':
        now = value
    elif what == 'current':
        current = value
    else:
        target = value
    kept, _, _ = oe.filter_set_aside_goals([goal('g', target)], None, records(2), basis(), pose(current), now)
    assert (kept == []) is withheld


@pytest.mark.parametrize('change', ['episode', 'estimator', 'gauge', 'gravity'])
def test_another_basis_never_matches(change):
    kwargs = {}
    if change == 'episode':
        kwargs['episode'] = 'another'
    elif change == 'estimator':
        kwargs['estimator'] = 'another'
    elif change == 'gauge':
        kwargs['generation'] = 2
    else:
        gravity = np.eye(4)
        gravity[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        kwargs['gravity'] = gravity
    kept, _, receipt = oe.filter_set_aside_goals([goal('g', 2.)], None, records(2), basis(**kwargs), pose(), 2.)
    assert len(kept) == 1 and receipt['active'] == 0


def test_invalid_identity_is_never_spatial_evidence():
    bad = np.eye(4)
    bad[0, 0] = np.nan
    assert oe.make_own_end_record(None, pose(), pose(2.), 'r', 'g', 1.) is None
    assert oe.make_own_end_record(basis(), bad, pose(2.), 'r', 'g', 1.) is None
    assert oe.make_own_end_record(basis(), pose(), [[0]], 'r', 'g', 1.) is None
    for request_id, goal_id, time_s in (('', 'g', 1.), ('r', None, 1.), ('r', 'g', -1.), ('r', 'g', float('nan')),
                                        (None, 'g', 1.), ('r', '', 1.)):
        assert oe.make_own_end_record(basis(), pose(), pose(2.), request_id, goal_id, time_s) is None
    valid = json.loads(record())
    assert set(valid) == {'basis', 'start_pose', 'target_pose', 'request_id', 'goal_id', 'time_s'}
    malformed = copy.deepcopy(valid)
    malformed['target_pose'] = [[0]]
    forged = copy.deepcopy(valid)
    forged['basis'][3] = '[]'
    blobs = (b'not JSON', json.dumps(malformed).encode(), json.dumps(forged).encode(), record())
    kept, committed, receipt = oe.filter_set_aside_goals([goal('g', 2.)], goal('c', 2.1), blobs, basis(), pose(), 2.)
    assert len(kept) == 1 and committed is not None and receipt['active'] == 1
    kept, _, receipt = oe.filter_set_aside_goals([goal('g', 2.)], None, records(2), None, pose(), 2.)
    assert len(kept) == 1 and receipt['reason'] == 'missing_basis_or_pose'


def test_the_end_judgement():
    world = timed_world(6.)                                   # 0 .. 3 m along +x
    assert oe.judge_end(world, None) == (pytest.approx(3.), None, None)
    for x, why in ((3., 'arrived'), (2.75, 'arrived'), (2.74, 'not_arrived'), (0., 'not_arrived')):
        expected, remaining, verdict = oe.judge_end(world, pose(x))
        assert verdict == why and remaining == pytest.approx(3. - x)
    turn = [dict(t=0., c2w=np.eye(4).tolist()), dict(t=1., c2w=pose(.06).tolist())]   # an arc turn's camera arc
    assert oe.judge_end(turn, pose(5.))[2] == 'in_place'
    assert oe.judge_end([], None)[2] == 'invalid_plan' and oe.judge_end(None, None)[2] == 'invalid_plan'
    assert oe.plan_goal(dict(goal_id='g', target_pose_c2w_cv=pose(1.).tolist())) == goal('g', 1.)
    assert oe.plan_goal(dict(target_pose_c2w_cv=pose(1.).tolist())) is None and oe.plan_goal(None) is None


def test_live_records_keep_the_ttl_and_the_bound():
    blobs = tuple(record(time_s=float(t), request_id='r%d' % t) for t in range(300))
    live = oe.live_records(blobs, 299.)
    assert len(live) == 30 and json.loads(live[0])['time_s'] == 270.
    assert len(oe.live_records(tuple(record(time_s=1., request_id='r%d' % k) for k in range(300)), 2.)) == 256
    assert len(oe.live_records(blobs, 100.)) == 300 - 71           # a later end's record judged first stays


# ---- the real admission routine (test_goal_actions.py's injected native graph) ----

@pytest.fixture
def helpers():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).with_name('test_goal_actions.py')
    spec = importlib.util.spec_from_file_location('set_aside_admission_helpers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIXTURE_GAUGE = ('episode', 'estimator', 3)


def admission(monkeypatch, h, own_end_records, enabled=True, now_s=1.1):
    # the fixture's clock reads 101.1; its local depth is 0.1 s old at the decision
    value, calls, request = h.admission_fixture(monkeypatch, epoch=101.1 - now_s, stamp=now_s - .1)
    if enabled:
        value.goal_set_aside = 'own_end_v1'
    value.goal_candidates = 'global'
    value._goal_own_end_records = tuple(own_end_records)
    request['episode_id'] = 'episode'
    snapshot = SimpleNamespace(metadata=dict(estimator_instance_id='estimator', estimator_gauge_generation=3))
    raw = [h.proposal(gain=10. - i, index=i) for i in range(3)]
    raw[-1]['target_pose_c2w_cv'] = h.target(2.5).tolist()           # another place: never withheld
    return value, calls, request, snapshot, h.batch(raw)


def fixture_records(h, n):
    b = make_basis(*FIXTURE_GAUGE, np.eye(4))
    return tuple(oe.make_own_end_record(b, h.target(.92), h.target(), 'route-%d' % k, 'goal-a', 1.) for k in range(n))


def test_actual_admission_withholds_a_goal_after_two_own_ends_and_the_committed_goal(monkeypatch, helpers):
    h = helpers
    value, calls, request, snapshot, batch = admission(monkeypatch, h, fixture_records(h, 2))
    value._committed_goal = copy.deepcopy(batch['goals'][0])
    before = copy.deepcopy(batch)
    receipt, _, _ = value.admit_goals(snapshot, value._evidence, {}, None, 1.1, request, batch)
    lineage = receipt['goal_set_aside']
    assert lineage['withheld'] == 2 and lineage['committed_withheld'] and lineage['active'] == 2
    assert lineage['reason'] == 'repeated_own_end_withheld'
    selected = receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['target_pose_c2w_cv'] == h.target(2.5).tolist()
    assert value._committed_goal['target_pose_c2w_cv'] == h.target(2.5).tolist()   # the withheld commitment was dropped
    assert batch == before


@pytest.mark.parametrize('n,enabled', [(1, True), (2, False), (0, True)])
def test_actual_admission_keeps_the_goal_with_one_record_or_disabled(monkeypatch, helpers, n, enabled):
    h = helpers
    value, calls, request, snapshot, batch = admission(monkeypatch, h, fixture_records(h, n), enabled)
    receipt, _, _ = value.admit_goals(snapshot, value._evidence, {}, None, 1.1, request, batch)
    selected = receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['target_pose_c2w_cv'] == h.target().tolist()
    assert ('goal_set_aside' in receipt) is enabled
    if enabled:
        assert receipt['goal_set_aside']['withheld'] == 0 and receipt['goal_set_aside']['active'] == n


# ---- the host: option, name, payloads ----

@pytest.fixture(autouse=True)
def plain_feedback(monkeypatch):
    # As test_own_progress.py: the parent's feedback validation is the platform contract, tested elsewhere.
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'on_action_feedback', lambda self, feedback: None, raising=False)


def host(tmp_path, monkeypatch, **updates):
    agent = make_host(tmp_path, monkeypatch, **dict(SET_ASIDE, **updates))
    agent.ever_ready = True
    monkeypatch.setattr(ga, 'is_validated_composite', lambda pin: True)
    monkeypatch.setattr(agent, '_produce_ready_goal', lambda publication: None)
    return agent


def test_the_goal_process_hands_the_forwarded_records_to_its_admission(tmp_path, monkeypatch):
    import test_planner_admission as pa
    from raum.policy import goal_actions as policy_module
    monkeypatch.setattr(policy_module, 'cpu_admission_evidence', lambda evidence: evidence)
    pa.install_fake_admission(monkeypatch)
    fake, seen = pa.planning_goal.GoalActionPlanner.admit_goals, []

    def admit(self, *args):
        seen.append((getattr(self, 'goal_set_aside', None), getattr(self, '_goal_own_end_records', None)))
        catalog, arrays, anchors = fake(self, *args)
        catalog['goal_set_aside'] = dict(policy='own_end_v1', active=1, withheld=0)
        return catalog, arrays, anchors
    monkeypatch.setattr(pa.planning_goal.GoalActionPlanner, 'admit_goals', admit)
    owner, pins, _, _ = pa.child_owner(tmp_path, basis_revision=7, newest_revision=7)
    owner._decision_agent.goal_set_aside = 'own_end_v1'                      # the host's agent_options entry
    pin = pins[12] = pa.make_pin()
    request = pa.request_for(pin)
    blob = record()
    reply = owner._decide(dict(pa.message_for(pin, request), own_end_records=[blob.decode()]))
    assert reply['status'] == 'completed' and seen == [('own_end_v1', (blob,))]
    (row,) = [row for row in owner.events if row['event'] == 'goal_set_aside_admission']
    assert row['request_id'] == request['request_id'] and row['active'] == 1


# ---- the host hooks through their real entry points ----

GOAL = dict(goal_id='goal-a', target_pose_c2w_cv=pose(3.).tolist())


def executing(agent, request_id, started_s, *, world=None, goal=GOAL, gauge=GAUGE):
    plan = running_plan(agent, started_s=None)
    plan.update(gauge=tuple(gauge))
    if world is not None:
        plan['world'] = world
    if goal is not None:
        plan['goal'] = copy.deepcopy(goal)
    agent._motion_plans[request_id] = plan
    agent.on_action_feedback(dict(request_id=request_id, event='command_started', episode_time_s=started_s))
    assert agent._motion_current is plan
    return plan


def publish(agent, position, time_s, gauge=GAUGE):
    revision = max(agent.publications, default=0) + 1
    pub, pin = test_init_watchdog.publication(revision, position, anchor_time=time_s, ready=True)
    pin.geometry_snapshot.episode_id = gauge[0]
    pin.geometry_snapshot.metadata.update(estimator_instance_id=gauge[1], estimator_gauge_generation=gauge[2])
    agent.pending_snapshot_handoff.bind(pub, pin)
    agent._published(pub)


def complete(agent, request_id, time_s, reason=None):
    agent.on_action_feedback(dict(request_id=request_id, event='command_completed', reason=reason,
                                  episode_time_s=time_s))


def blocked_twice(agent, reason=None, gauge=GAUGE):
    """Two plans to one goal, each braked just after its start: the vehicle stays at ~2 cm (the loop seen in a D0 flight)."""
    executing(agent, 'route-1', 28.6, gauge=gauge)
    complete(agent, 'route-1', 28.7, reason)
    publish(agent, [.02, 0., 0.], 28.8, gauge)
    executing(agent, 'route-2', 29.2, gauge=gauge)
    complete(agent, 'route-2', 29.3, reason)
    publish(agent, [.03, 0., 0.], 29.4, gauge)


def test_two_non_arriving_ends_of_one_goal_withhold_it_at_the_next_decision(tmp_path, monkeypatch, helpers):
    agent = host(tmp_path, monkeypatch)
    blocked_twice(agent)
    rows = agent.events('own_end_recorded')
    assert [r['request_id'] for r in rows] == ['route-1', 'route-2'] and [r['active_records'] for r in rows] == [1, 2]
    assert rows[0]['end_kind'] == 'command_completed' and rows[0]['end_time_s'] == 28.7
    assert rows[0]['pose_time_s'] == 28.8 and rows[0]['remaining_m'] == pytest.approx(2.98)
    assert rows[0]['expected_m'] == pytest.approx(3.) and rows[0]['goal_id'] == 'goal-a'
    assert not agent.events('own_end_not_judged') and agent._own_end_pending == []
    saved = [json.loads(blob) for blob in agent._goal_own_ends]
    assert [r['time_s'] for r in saved] == [28.7, 29.3] and [r['goal_id'] for r in saved] == ['goal-a'] * 2
    assert saved[0]['target_pose'] == GOAL['target_pose_c2w_cv'] and saved[1]['start_pose'] == pose(.03).tolist()
    assert all('reason' not in r for r in saved)
    # the next decision (the planner process admission on the forwarded records) withholds the goal from here
    current, now = pose(.04), 30.
    host_basis = make_basis('episode', GAUGE[1], GAUGE[2], np.eye(4))
    kept, committed, receipt = oe.filter_set_aside_goals([dict(GOAL), goal('elsewhere', 5.)], dict(GOAL),
                                                         agent._goal_own_ends, host_basis, current, now)
    assert [g['goal_id'] for g in kept] == ['elsewhere'] and committed is None and receipt['matching'] == {'goal-a': 2}
    # ...through the real admission routine: the same host hooks in the fixture's frame and gauge
    h = helpers
    other = host(tmp_path, monkeypatch)
    for rid, (start, end) in zip(('route-1', 'route-2'), ((28.6, 28.7), (29.2, 29.3))):
        world = [dict(t=float(t), c2w=h.target(.9 + .1 * t).tolist(), speed=.1) for t in range(7)]
        executing(other, rid, start, world=world, goal=dict(goal_id='goal-a', target_pose_c2w_cv=h.target().tolist()),
                  gauge=FIXTURE_GAUGE)
        complete(other, rid, end)
        publish(other, h.target(.92)[:3, 3], end + .1, FIXTURE_GAUGE)
    forwarded = [blob.decode() for blob in other._goal_own_ends]                 # the decision message's strings
    value, _, request, snapshot, batch = admission(monkeypatch, h, tuple(text.encode() for text in forwarded),
                                                   now_s=30.)          # the next decision, 0.7 s after the second end
    admitted, _, _ = value.admit_goals(snapshot, value._evidence, {}, None, 1.1, request, batch)
    assert len(forwarded) == 2 and admitted['goal_set_aside']['withheld'] == 2
    selected = admitted['rows'][admitted['room_choice']['selected_row']]
    assert selected['target_pose_c2w_cv'] == h.target(2.5).tolist()


def test_an_arriving_end_records_nothing(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    executing(agent, 'route-1', 28.6)
    complete(agent, 'route-1', 29.)
    assert agent.events('own_end_recorded') == agent.events('own_end_not_judged') == []    # waits for its pose
    publish(agent, [2.8, 0., 0.], 29.1)                                    # 0.2 m short of the last sample
    (row,) = agent.events('own_end_not_judged')
    assert row['why'] == 'arrived' and row['remaining_m'] == pytest.approx(.2) and row['request_id'] == 'route-1'
    assert agent._goal_own_ends == () and agent._own_end_pending == []


def test_an_in_place_turn_is_never_judged(tmp_path, monkeypatch):
    from test_own_progress import turn_world
    agent = host(tmp_path, monkeypatch)
    executing(agent, 'route-1', 28.6, world=turn_world())
    complete(agent, 'route-1', 29.)
    (row,) = agent.events('own_end_not_judged')
    assert row['why'] == 'in_place' and row['expected_m'] == pytest.approx(0.) and agent._own_end_pending == []
    publish(agent, [2., 0., 0.], 29.1)
    assert agent._goal_own_ends == () and not agent.events('own_end_recorded')


def test_a_plan_without_a_goal_is_counted_not_recorded(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    executing(agent, 'route-1', 28.6, goal=None)
    complete(agent, 'route-1', 29.)
    (row,) = agent.events('own_end_not_judged')
    assert row['why'] == 'no_goal_identity' and row['goal_id'] is None
    publish(agent, [0., 0., 0.], 29.1)
    assert agent._goal_own_ends == ()


def test_an_own_non_progress_end_is_judged_once(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    executing(agent, 'route-1', 27.)
    for t in np.arange(27., 29.01, .1):
        publish(agent, [0., 0., 0.], float(t))
    receipt = agent._own_progress_check(dict(request_id='decision-9'))
    assert receipt is not None and agent._motion_current is None
    assert agent._own_end_pending and not agent.events('own_end_recorded')      # needs a pose after the end (30 s)
    publish(agent, [0., 0., 0.], 30.1)
    (row,) = agent.events('own_end_recorded')
    assert row['end_kind'] == 'own_progress_end' and row['end_time_s'] == pytest.approx(30.)
    assert row['pose_time_s'] == 30.1 and row['remaining_m'] == pytest.approx(3.)
    complete(agent, 'route-1', 30.2, 'lookahead_stop')                   # the platform's later completion of it
    (again,) = agent.events('own_end_not_judged')
    assert again['why'] == 'end_already_noted' and len(agent._goal_own_ends) == 1


def test_an_end_without_an_own_pose_in_time_is_dropped(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    executing(agent, 'route-1', 28.6)
    complete(agent, 'route-1', 29.5)
    agent.clock['now'] += 1.4                                              # 1.9 s after the end: still waiting
    publish(agent, [0., 0., 0.], 29.9, gauge=('episode', 'episode:native', 2))   # another gauge: not the plan's frame
    assert agent._own_end_pending and not agent.events('own_end_not_judged')
    agent.clock['now'] += .2
    publish(agent, [0., 0., 0.], 30.1, gauge=('episode', 'episode:native', 2))
    (row,) = agent.events('own_end_not_judged')
    assert row['why'] == 'no_own_pose_in_time' and row['waited_s'] == pytest.approx(2.1)
    assert agent._own_end_pending == [] and agent._goal_own_ends == ()


def test_a_pose_in_the_plans_frame_is_its_gravity_transform(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = executing(agent, 'route-1', 28.6)
    gravity = np.eye(4)
    gravity[:3, 3] = [3., 0., 0.]                                          # planner frame = gravity @ estimator world
    plan['gravity'] = gravity
    complete(agent, 'route-1', 29.)
    publish(agent, [-.1, 0., 0.], 29.1)                                    # x = 2.9 in the plan's frame: arrived
    (row,) = agent.events('own_end_not_judged')
    assert row['why'] == 'arrived' and row['remaining_m'] == pytest.approx(.1)


class PoisonedReason(dict):
    """Feedback whose reason may not be read: any read fails the test."""
    def __getitem__(self, key):
        if key == 'reason':
            raise AssertionError('the feedback reason was read')
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == 'reason':
            raise AssertionError('the feedback reason was read')
        return super().get(key, default)


def trace(agent):
    receipts = [{k: v for k, v in row.items()} for row in agent.records
                if str(row.get('event', '')).startswith('own_end') or row.get('event') == 'motion_plan_ended']
    return receipts, tuple(agent._goal_own_ends)


@pytest.mark.parametrize('reason', ['lookahead_stop', 'partial_collision', 'superseded', 'goal_completed',
                                    'collision_proposal_refused', 'any string at all', ''])
def test_the_feedback_reason_is_never_read(tmp_path, monkeypatch, reason):
    """Mutation test: identical records, receipts and decisions whatever reason the completions carry."""
    baseline = host(tmp_path, monkeypatch)
    blocked_twice(baseline, reason=None)
    mutated = host(tmp_path, monkeypatch)
    blocked_twice(mutated, reason=reason)
    assert trace(mutated) == trace(baseline) and len(baseline._goal_own_ends) == 2
    decide = lambda agent: oe.filter_set_aside_goals([dict(GOAL)], dict(GOAL), agent._goal_own_ends,
                                                     make_basis('episode', GAUGE[1], GAUGE[2], np.eye(4)), pose(), 30.)
    assert decide(mutated) == decide(baseline)
    # and the host never touches the field on the plan-ending path
    poisoned = host(tmp_path, monkeypatch)
    executing(poisoned, 'route-1', 28.6)
    poisoned.on_action_feedback(PoisonedReason(request_id='route-1', event='command_completed', reason=reason,
                                               episode_time_s=28.7))
    publish(poisoned, [.02, 0., 0.], 28.8)
    assert len(poisoned.events('own_end_recorded')) == 1
