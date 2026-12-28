"""goal_build_pacing (goal_first_v1 child): event_v1 starts a map build only on a trigger (new keyframes,
camera move/turn since the last build's source, a missing or expiring published goal set, a changed
coordinate generation) and at least goal_build_min_interval_s after the previous build start;
interval_v1 (default) is unchanged. CPU contracts on the real ChildGoalOwner.produce/run with
synthetic offers, pins and builder state."""
from collections import OrderedDict
import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.agent import build
from raum.policy.goal_process import (ChildGoalOwner, GOAL_BUILD_PACING_DEFAULTS,
    build_pacing_triggers, validate_build_pacing)
from recipes import WORKING_RECIPE


ROOT = Path(__file__).resolve().parents[2]
EVENT = validate_build_pacing('event_v1', {}, goal_score_lifetime_s=8.)
GAUGE = 1


# Validation -------------------------------------------------------------------------------------

def test_defaults_and_rejections():
    assert validate_build_pacing('interval_v1', {}) == {}
    assert EVENT == GOAL_BUILD_PACING_DEFAULTS == dict(goal_build_min_interval_s=2., goal_build_min_new_keyframes=3,
        goal_build_min_move_m=.5, goal_build_min_turn_deg=30., goal_build_expiry_margin_s=3., goal_build_pacing_eval_s=.5)
    assert validate_build_pacing('event_v1', dict(goal_build_pacing_eval_s=0), goal_score_lifetime_s=8.)[
        'goal_build_pacing_eval_s'] == 0.  # every offer
    assert validate_build_pacing('event_v1', dict(goal_build_min_interval_s=4), goal_score_lifetime_s=8.)[
        'goal_build_min_interval_s'] == 4. and type(validate_build_pacing('event_v1', dict(goal_build_min_interval_s=4),
            goal_score_lifetime_s=8.)['goal_build_min_interval_s']) is float
    for pacing, parameters, match in (
            ('event_v2', {}, 'goal_build_pacing must be one of'),
            ('none', {}, 'goal_build_pacing must be one of'),
            ('interval_v1', dict(goal_build_min_interval_s=2.), 'require goal_build_pacing event_v1'),
            ('event_v1', dict(goal_build_min_keyframes=3), 'unknown goal build pacing'),
            ('event_v1', dict(goal_build_min_new_keyframes=True), 'goal_build_min_new_keyframes'),
            ('event_v1', dict(goal_build_min_new_keyframes=3.), 'goal_build_min_new_keyframes'),
            ('event_v1', dict(goal_build_min_new_keyframes=0), 'goal_build_min_new_keyframes'),
            ('event_v1', dict(goal_build_min_interval_s=-1.), 'goal_build_min_interval_s'),
            ('event_v1', dict(goal_build_min_interval_s=float('nan')), 'goal_build_min_interval_s'),
            ('event_v1', dict(goal_build_min_move_m=0.), 'goal_build_min_move_m'),
            ('event_v1', dict(goal_build_min_turn_deg='30'), 'goal_build_min_turn_deg'),
            ('event_v1', dict(goal_build_expiry_margin_s=True), 'goal_build_expiry_margin_s'),
            ('event_v1', dict(goal_build_expiry_margin_s=8.), 'goal_build_expiry_margin_s'),
            ('event_v1', dict(goal_build_pacing_eval_s=-.1), 'goal_build_pacing_eval_s'),
            ('event_v1', dict(goal_build_pacing_eval_s=False), 'goal_build_pacing_eval_s'),
            ('event_v1', dict(goal_build_pacing_eval_s=float('inf')), 'goal_build_pacing_eval_s'),
            ('event_v1', dict(goal_build_pacing_eval_s=10.5), 'goal_build_pacing_eval_s')):
        with pytest.raises(ValueError, match=match):
            validate_build_pacing(pacing, parameters, goal_score_lifetime_s=8.)
    # The default margin (3 s) with the default 2 s goal lifetime would trigger on every goal set.
    with pytest.raises(ValueError, match='below goal_score_lifetime_s'):
        validate_build_pacing('event_v1', {})


def recipe(tmp_path, name, **updates):
    value = yaml.safe_load((ROOT / WORKING_RECIPE).read_text())['method_options']
    value.update(output_dir=str(tmp_path / name), episode_id='episode', **updates)
    return value


def captured_init(agent, tmp_path):
    captured = {}
    worker, record = agent._goal_worker, agent._record
    agent._goal_worker = SimpleNamespace(start=lambda init, stderr_path: captured.update(init) or 1)
    agent._record = lambda row: None
    agent._planner_admission_init = lambda: dict(schema='captured')  # needs the prepared host planner
    agent.config['output_dir'] = str(tmp_path / 'agent')
    try:
        agent._start_goal_process()
    finally:
        agent._goal_worker, agent._record = worker, record
        del agent._planner_admission_init
    return captured


def test_recipe_accepts_event_v1_and_threads_it_to_the_child(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    default = build(recipe(tmp_path, 'default'))
    explicit = build(recipe(tmp_path, 'explicit', goal_build_pacing='interval_v1'))
    event = build(recipe(tmp_path, 'event', goal_build_pacing='event_v1'))
    tuned = build(recipe(tmp_path, 'tuned', goal_build_pacing='event_v1', goal_build_min_interval_s=3,
                         goal_build_min_new_keyframes=5))
    try:
        assert default.goal_build_pacing == 'interval_v1' and default.goal_build_pacing_options == {}
        assert default.info().name == explicit.info().name and '-build_' not in default.info().name
        assert event.info().name == default.info().name.replace('-goal_every_3s', '-goal_every_3s-build_event_v1')
        assert '-build_event_v1_min_interval_s3_min_new_keyframes5-' in tuned.info().name
        # interval_v1: the child's init goal options are as before (no pacing keys at all).
        assert not any(key.startswith('goal_build') for key in captured_init(default, tmp_path)['goal_options'])
        options = captured_init(event, tmp_path)['goal_options']
        assert {key: value for key, value in options.items() if key.startswith('goal_build')} == dict(
            GOAL_BUILD_PACING_DEFAULTS, goal_build_pacing='event_v1')
        assert json.loads(json.dumps(options))['goal_build_min_new_keyframes'] == 3  # stays an integer
        assert captured_init(tuned, tmp_path)['goal_options']['goal_build_min_interval_s'] == 3.
    finally:
        for agent in (default, explicit, event, tuned):
            agent.close_streaming()
            agent.close_planning()
    with pytest.raises(ValueError, match='goal_build_pacing must be one of'):
        build(recipe(tmp_path, 'bad1', goal_build_pacing='event'))
    with pytest.raises(ValueError, match='require goal_build_pacing event_v1'):
        build(recipe(tmp_path, 'bad2', goal_build_min_move_m=1.))
    with pytest.raises(ValueError, match='goal_build_min_turn_deg'):
        build(recipe(tmp_path, 'bad3', goal_build_pacing='event_v1', goal_build_min_turn_deg=0))
    with pytest.raises(ValueError, match='goal_first_v1'):
        build(recipe(tmp_path, 'bad4', goal_build_pacing='event_v1', goal_map_sync='host_first_v1',
                     admission_owner='host_v1'))


def test_child_setup_validates_before_any_resource(tmp_path):
    base = dict(config=dict(repo_root=str(ROOT)), goal_options=dict(goal_score_lifetime_s=8., goal_map_sync='goal_first_v1'))
    for options, match in ((dict(goal_build_pacing='event_v9'), 'goal_build_pacing must be one of'),
                           (dict(goal_build_min_interval_s=2.), 'require goal_build_pacing event_v1'),
                           (dict(goal_build_pacing='event_v1', goal_build_min_new_keyframes=2.5), 'keyframes'),
                           (dict(goal_build_pacing='event_v1', goal_map_sync='host_first_v1'), 'goal_first_v1')):
        init = dict(base, goal_options=dict(base['goal_options'], **options))
        with pytest.raises(ValueError, match=match):
            ChildGoalOwner(out=io.StringIO()).setup(init)


# Trigger measurements ---------------------------------------------------------------------------

def pose(x=0., yaw_deg=0.):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    value = np.eye(4)
    value[:3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]  # about camera y (OpenCV down axis)
    value[0, 3] = x
    return value


def test_trigger_measurements():
    last = dict(started_monotonic_s=10., native_revision=4, keyframe_ids=frozenset({'a', 'b'}),
                gauge=('episode', 'estimator', 1), T_world_camera=pose())
    triggers, measured = build_pacing_triggers(EVENT, last, keyframe_ids=['a', 'b', 'c', 'd'],
        gauge=('episode', 'estimator', 1), T_world_camera=pose(.3, 20.), goal_set_expires_monotonic_s=20., now=12.)
    assert triggers == [] and measured['new_keyframes'] == 2 and measured['since_last_build_s'] == 2.
    assert measured['move_m'] == pytest.approx(.3) and measured['turn_deg'] == pytest.approx(20.)
    assert measured['goal_set_expires_in_s'] == 8. and measured['last_build_native_revision'] == 4
    triggers, measured = build_pacing_triggers(EVENT, last, keyframe_ids=['c', 'd', 'e'],  # a, b left the window
        gauge=('episode', 'estimator', 2), T_world_camera=pose(9.), goal_set_expires_monotonic_s=None, now=12.)
    assert triggers == ['new_keyframes', 'no_goal_set', 'gauge_changed']
    assert measured['move_m'] is None and measured['turn_deg'] is None  # poses of two generations never compare
    # State-only evaluation (no pin): the keyframe and motion triggers are unmeasured, never fired.
    triggers, measured = build_pacing_triggers(EVENT, last, gauge=('episode', 'estimator', 1),
                                               goal_set_expires_monotonic_s=14.5, now=12.)
    assert triggers == ['goal_set_expiring'] and measured['new_keyframes'] is None
    assert measured['move_m'] is None and measured['goal_set_expires_in_s'] == 2.5
    assert build_pacing_triggers(EVENT, last, gauge=('episode', 'estimator', 1), goal_set_expires_monotonic_s=20.,
                                 now=12.)[0] == []
    assert build_pacing_triggers(EVENT, last, gauge=('episode', 'estimator', 2), goal_set_expires_monotonic_s=20.,
                                 now=12.)[0] == ['gauge_changed']


# Producer scenarios on the real produce/run ----------------------------------------------------

def snapshot(revision, keyframes, gauge=GAUGE):
    return SimpleNamespace(revision=revision, episode_id='episode', geometry_signature='g%d' % revision,
        keyframes=[dict(source_id='stream:%06d' % index) for index in range(keyframes)],
        metadata=dict(estimator_instance_id='estimator', estimator_gauge_generation=gauge))


class Maps:
    """The builder mailbox fields produce reads, and an _offer_locked that queues newer revisions."""
    def __init__(self):
        self._condition = threading.Condition()
        self._building = self._pending = self._complete = self._failure = None
        self.offered, self.submitted = [], 0

    def _offer_locked(self, source):
        queued = source.revision > self.submitted
        self.submitted = max(self.submitted, source.revision)
        if queued:
            self._pending = source
            self.offered.append((source.revision, time.monotonic()))
        return dict(queued=queued, reason='queued' if queued else 'deduplicated')

    def complete(self, owner):
        """The queued build completed and its catalog was submitted (the next state is a build)."""
        with self._condition:
            source, self._pending = self._pending, None
            self._complete = (source, 'evidence', 'accepted', dict(completed_monotonic_s=time.monotonic()))
        owner._catalog_map_revision = source.revision


class World:
    """Offers whose pins carry a geometry snapshot and an estimated camera pose."""
    def __init__(self, pacing='event_v1', **parameters):
        owner = self.owner = ChildGoalOwner(out=io.StringIO())
        owner.context = dict(epoch_monotonic_s=0., deadline_monotonic_s=time.monotonic() + 1e6)
        owner.goal_map_sync, owner.goal_min_interval_s, owner.goal_job_deadline_s = 'goal_first_v1', 0., 5.
        owner.goal_build_pacing = pacing
        owner._build_pacing = validate_build_pacing(pacing, parameters, goal_score_lifetime_s=8.)
        owner._offered_states, owner._catalog_map_revision = OrderedDict(), None
        owner.maps = self.maps = Maps()
        owner.worker = SimpleNamespace(condition=threading.Condition(), running=None, pending=None, completed=None)
        self.snapshots, self.poses, self.pin_loads = {}, {}, []
        world = self
        class Reader:
            def load(self, publication):
                revision = publication['state_ref']['revision']
                world.pin_loads.append(revision)
                return SimpleNamespace(geometry_snapshot=world.snapshots[revision], host_revision=revision,
                    pose_context=dict(T_world_camera=world.poses[revision].tolist()))
        class Store:
            def load(self, path, expected_sha256=None):
                return world.snapshots[int(path)]
        owner.reader, owner.native_store = Reader(), Store()

    def offer(self, revision, keyframes, T=None, gauge=GAUGE):
        self.snapshots[revision] = snapshot(revision, keyframes, gauge)
        self.poses[revision] = pose() if T is None else T
        return dict(publication=dict(state_ref=dict(revision=revision), payload_sha256='%064d' % revision),
            offered_monotonic_s=time.monotonic(), latest_native_identity=[revision, ['episode', 'estimator', gauge]],
            cache_source=dict(manifest_path=str(revision), manifest_sha256='s', revision=revision),
            local_candidates=[], feedback=[], feedback_generation=0)

    def goal_set(self, expires_in_s):
        self.owner.worker.completed = SimpleNamespace(expires_monotonic_s=time.monotonic() + expires_in_s)

    def eval_due(self):
        """The pin evaluation interval has elapsed since the last evaluation."""
        if self.owner._build_pacing_eval is not None:
            self.owner._build_pacing_eval['monotonic_s'] -= self.owner._build_pacing['goal_build_pacing_eval_s']

    def burst(self, first_revision, count, over_s, keyframes=2, T=None):
        """`count` offers over `over_s` seconds, as the idle host produces them."""
        for index in range(count):
            self.owner.receive_offer(self.offer(first_revision + index, keyframes, T))
            time.sleep(over_s / count)

    def built_once(self, *, ago_s=5., goal_set_expires_in_s=8.):
        """Build revision 1 (2 keyframes, origin), complete it, publish a goal set; age the build start."""
        assert self.owner.produce(self.offer(1, 2)) is False
        assert self.maps.offered[-1][0] == 1
        self.maps.complete(self.owner)
        self.owner._build_pacing_last['started_monotonic_s'] -= ago_s
        self.goal_set(goal_set_expires_in_s)

    def rows(self):
        rows = [json.loads(line)['row'] for line in self.owner._out.getvalue().splitlines()
                if json.loads(line)['type'] == 'record']
        return [row for row in rows if row['event'] == 'goal_producer_trigger']


def test_first_build_and_no_trigger_means_no_build():
    world = World()
    world.built_once()
    first = world.rows()[0]
    assert first['result_reason'] == 'sequential_build_started' and first['pacing_trigger'] == 'no_goal_set'
    assert first['pacing']['triggers'] == ['no_goal_set'] and first['pacing']['new_keyframes'] == 2
    # Two new keyframes, 0.3 m, 20 deg, goal set valid for 8 s: no build, nothing journaled.
    assert world.owner.produce(world.offer(2, 4, pose(.3, 20.))) is False
    assert world.maps.offered == [(1, world.maps.offered[0][1])] and world.maps._pending is None
    assert len(world.rows()) == 1
    state = world.owner._retry_state
    assert state['reason'] == 'pacing_wait' and state['waiting_for'] == 'trigger' and state['pin_evaluated']
    assert state['remaining_s'] == pytest.approx(8. - 3., abs=.1)  # woken when the goal set enters the margin
    assert world.owner._skipped_attempts['pacing_wait'] == 1 and world.pin_loads == [1, 2]


@pytest.mark.parametrize('trigger, keyframes, T, gauge, expires_in_s', [
    ('new_keyframes', 5, pose(), GAUGE, 8.),
    ('camera_move', 2, pose(.6), GAUGE, 8.),
    ('camera_turn', 2, pose(0., 35.), GAUGE, 8.),
    ('goal_set_expiring', 2, pose(), GAUGE, 2.5),
    ('no_goal_set', 2, pose(), GAUGE, None),
    ('gauge_changed', 2, pose(), GAUGE + 1, 8.)])
def test_each_trigger_alone_starts_a_build_and_its_receipt_carries_it(trigger, keyframes, T, gauge, expires_in_s):
    world = World()
    world.built_once()
    assert world.owner.produce(world.offer(2, 2, pose(.3, 20.))) is False  # below every threshold
    if expires_in_s is None:
        world.owner.worker.completed = None
    else:
        world.goal_set(expires_in_s)
    world.eval_due()
    assert world.owner.produce(world.offer(3, keyframes, T, gauge)) is False
    assert [revision for revision, _ in world.maps.offered] == [1, 3]
    row = world.rows()[-1]
    assert row['result_reason'] == 'sequential_build_started' and row['map_offer_reason'] == 'queued'
    assert row['pacing_trigger'] == trigger and row['pacing']['triggers'] == [trigger]
    assert row['pacing']['evaluations_since_last_build'] == dict(state=2, pin=2)
    assert row['pacing']['since_last_build_s'] >= 5. and row['pacing']['last_build_native_revision'] == 1
    if expires_in_s is not None:
        assert row['pacing']['goal_set_expires_in_s'] == pytest.approx(expires_in_s, abs=.1)
    if trigger == 'new_keyframes':
        assert row['pacing']['new_keyframes'] == 3
    if trigger in ('camera_move', 'camera_turn'):
        assert row['pacing']['move_m'] == pytest.approx(T[0, 3]) and row['pacing']['turn_deg'] == pytest.approx(
            35. if trigger == 'camera_turn' else 0., abs=1e-6)
    assert row['skipped_attempts']['pacing_wait'] == 1
    # The reference moved to the new build's source: the same state no longer triggers.
    world.maps.complete(world.owner)
    world.owner._build_pacing_last['started_monotonic_s'] -= 5.
    world.goal_set(8.)
    assert world.owner.produce(world.offer(4, keyframes, T, gauge)) is False
    assert [revision for revision, _ in world.maps.offered] == [1, 3]


def test_minimum_build_interval_holds_without_a_pin_load():
    world = World()
    world.built_once(ago_s=1.)
    loads = list(world.pin_loads)
    assert world.owner.produce(world.offer(2, 9, pose(2.))) is False  # every motion trigger holds
    assert [revision for revision, _ in world.maps.offered] == [1] and world.pin_loads == loads
    state = world.owner._retry_state
    assert state['waiting_for'] == 'min_interval' and state['remaining_s'] == pytest.approx(1., abs=.1)
    world.owner._build_pacing_last['started_monotonic_s'] -= 1.
    assert world.owner.produce(world.offer(3, 9, pose(2.))) is False
    assert [revision for revision, _ in world.maps.offered] == [1, 3]
    assert world.rows()[-1]['pacing']['since_last_build_s'] >= 2.


def run_producer(world):
    thread = threading.Thread(target=world.owner.run, daemon=True)
    thread.start()
    return thread


def stop(world, thread):
    with world.owner.condition:
        world.owner.stop = True
        world.owner.condition.notify_all()
    thread.join(2.)
    assert not thread.is_alive()


def test_expiry_trigger_starts_the_build_before_the_goal_set_expires():
    world = World()
    world.built_once()
    expires = time.monotonic() + EVENT['goal_build_expiry_margin_s'] + .3
    world.owner.worker.completed = SimpleNamespace(expires_monotonic_s=expires)
    world.owner.receive_offer(world.offer(2, 2))  # nothing else changes
    thread = run_producer(world)
    deadline = time.monotonic() + 3.
    while len(world.maps.offered) < 2 and time.monotonic() < deadline:
        time.sleep(.01)
    stop(world, thread)
    revision, offered_at = world.maps.offered[-1]
    assert revision == 2 and expires - EVENT['goal_build_expiry_margin_s'] <= offered_at < expires
    row = world.rows()[-1]
    assert row['pacing_trigger'] == 'goal_set_expiring' and 0. < row['pacing']['goal_set_expires_in_s'] <= 3.
    assert 1 <= row['skipped_attempts']['pacing_wait'] <= 3  # woken at the margin time, not polled
    assert world.pin_loads == [1, 2]  # the first evaluation of offer 2; the build reused that pin


def test_offer_burst_during_a_wait_loads_at_most_one_pin_per_evaluation_interval():
    world = World()
    world.built_once()
    thread = run_producer(world)
    world.burst(2, 20, 1.)  # 20 offers in 1 s, none a trigger (two keyframes, the build's pose)
    time.sleep(.05)
    stop(world, thread)
    loads = [revision for revision in world.pin_loads if revision != 1]
    assert 1 <= len(loads) <= 3, loads  # evaluations at 0, ~0.5 and ~1.0 s; one pin each, never per offer
    assert loads == sorted(loads) and len(set(loads)) == len(loads)  # the newest offer at each evaluation
    assert [revision for revision, _ in world.maps.offered] == [1] and world.rows()[-1]['host_revision'] == 1
    counts = world.owner._pacing_counts
    assert counts['state'] >= 20 and counts['pin'] == len(loads)  # every offer was gated without a pin
    assert world.owner._skipped_attempts['pacing_wait'] == counts['state']


def test_expiry_trigger_fires_with_no_pin_load_during_the_wait():
    world = World(goal_build_pacing_eval_s=5.)  # no evaluation falls due before the margin point
    world.built_once()
    assert world.owner.produce(world.offer(2, 2)) is False  # one evaluation (loads offer 2's pin)
    assert world.pin_loads == [1, 2]
    expires = time.monotonic() + EVENT['goal_build_expiry_margin_s'] + .6
    world.owner.worker.completed = SimpleNamespace(expires_monotonic_s=expires)
    thread = run_producer(world)
    world.burst(3, 6, .3)  # offers during the wait (0.3 s before the margin point): gated on the expiry alone
    assert world.pin_loads == [1, 2] and [revision for revision, _ in world.maps.offered] == [1]
    deadline = time.monotonic() + 2.
    while len(world.maps.offered) < 2 and time.monotonic() < deadline:
        time.sleep(.01)
    stop(world, thread)
    revision, offered_at = world.maps.offered[-1]
    assert revision == 8 and expires - EVENT['goal_build_expiry_margin_s'] <= offered_at < expires
    assert world.pin_loads == [1, 2, 8]  # the build's own pin only, loaded once the trigger held
    row = world.rows()[-1]
    assert row['pacing_trigger'] == 'goal_set_expiring' and row['pacing']['new_keyframes'] == 0  # measured on the pin
    assert row['pacing']['evaluations_since_last_build']['pin'] == 2


def test_a_goal_set_publication_permits_an_evaluation_and_a_repeated_offer_loads_nothing():
    world = World(goal_build_pacing_eval_s=5.)
    world.built_once()
    assert world.owner.produce(world.offer(2, 2)) is False and world.pin_loads == [1, 2]
    assert world.owner.produce(world.offer(3, 9, pose(2.))) is False  # every pin trigger would hold: not due
    assert world.pin_loads == [1, 2] and world.owner._retry_state['pin_evaluated'] is False
    assert world.owner._retry_state['remaining_s'] == pytest.approx(5., abs=.1)  # the evaluation falls due
    with world.owner.condition:
        world.owner._goal_set_publications += 1  # as a goal-set publication (goal_proposal_end)
    world.goal_set(8.)
    assert world.owner.produce(world.offer(3, 9, pose(2.))) is False
    assert [revision for revision, _ in world.maps.offered] == [1, 3] and world.pin_loads == [1, 2, 3]
    assert world.rows()[-1]['pacing']['triggers'] == ['new_keyframes', 'camera_move']
    # Re-evaluating an offer already pinned (the timed wake without a newer offer) loads nothing.
    world.maps.complete(world.owner)
    world.owner._build_pacing_last['started_monotonic_s'] -= 5.
    for _ in range(3):
        assert world.owner.produce(world.offer(3, 9, pose(2.))) is False
        world.eval_due()
    assert world.pin_loads == [1, 2, 3] and [revision for revision, _ in world.maps.offered] == [1, 3]


def test_pacing_wait_wakes_on_a_new_offer_and_on_goal_set_publication():
    world = World()
    world.built_once()
    owner = world.owner
    for wake in ('offer', 'goal_set'):
        assert owner.produce(world.offer(2, 2)) is False and owner._retry_state['reason'] == 'pacing_wait'
        owner.worker.completed = SimpleNamespace(job_id='goal-000001', dependency_identity=('a',), input_identity=('b',),
            created_monotonic_s=1., completed_monotonic_s=2., expires_monotonic_s=time.monotonic() + 8.,
            payload_json=b'{}')
        def later():
            time.sleep(.05)
            if wake == 'offer':
                owner.receive_offer(world.offer(5, 2))
            else:
                owner._record(dict(event='goal_proposal_end', success=True, admitted=True))
        threading.Thread(target=later, daemon=True).start()
        started = time.monotonic()
        owner._wait_unsettled(owner._offer_sequence)
        assert .04 < time.monotonic() - started < .4  # below the 0.5 s fallback and the 5 s margin wait
    assert owner._goal_set_publications == 1
    # interval_v1 never counts goal sets (its waits are exactly as before).
    other = World(pacing='interval_v1').owner
    other.worker.completed = owner.worker.completed
    other._record(dict(event='goal_proposal_end', success=True, admitted=True))
    assert other._goal_set_publications == 0


def test_interval_v1_builds_at_once_with_the_previous_receipt():
    world = World(pacing='interval_v1')
    assert world.owner.produce(world.offer(1, 2)) is False
    world.maps.complete(world.owner)
    world.goal_set(8.)
    assert world.owner.produce(world.offer(2, 2)) is False  # no trigger would hold under event_v1
    assert [revision for revision, _ in world.maps.offered] == [1, 2]
    assert world.owner._build_pacing_last is None and world.owner._pacing_counts == dict(state=0, pin=0)
    keys = {'child_started_monotonic_s', 'child_wall_s', 'event', 'host_cache_native_revision',
            'host_offered_monotonic_s', 'host_revision', 'job_id', 'map_offer_reason', 'monotonic_s',
            'production_policy', 'result_reason', 'submitted', 'trigger_kind'}
    assert [set(row) for row in world.rows()] == [keys, keys]  # as journaled by the abc runs
