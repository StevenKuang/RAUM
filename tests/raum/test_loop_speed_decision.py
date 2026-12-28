"""Loop-speed pass, decision path.

Every change here must leave the admitted rows, the selected goal, the action and the refusal
behaviour identical to the previous code on identical inputs; the old path is kept in each test
as the reference (a private flag, or the previous construction run side by side).
"""
import copy
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning import goal_actions as goal
from raum.planning.grid_paths import GridShortestPaths
from test_goal_actions import admission_fixture, batch, proposal


# B2: final JIT revalidation ------------------------------------------------------------------

TIMING_KEYS = {'wall_s', 'runtime_phases', 'source_age_s', 'commit_episode_time_s', 'commit_monotonic_s',
               'consumption_time_s', 'began_monotonic_s', 'ended_monotonic_s',
               'preparation_started_monotonic_s', 'preparation_completed_monotonic_s'}
PROVENANCE_KEYS = {'final_jit_prepare_reused', 'final_jit_prepare_check'}


def scrub(value, extra=()):
    """The receipt without its timing fields (and the named provenance fields)."""
    drop = TIMING_KEYS | set(extra)
    if isinstance(value, dict):
        return {k: scrub(v, extra) for k, v in value.items() if k not in drop and not k.endswith('_wall_s')}
    if isinstance(value, list):
        return [scrub(v, extra) for v in value]
    return value


def stable_fixture(monkeypatch, **options):
    """admission_fixture whose local observation is the same measurement on every call (the real
    provider re-materializes the pinned observation: the ledger's duplicate no-op path), with the
    native prepare and path search counted."""
    value, calls, request = admission_fixture(monkeypatch, **options)
    original = value.local_observation_provider
    seen = []
    def provider(evidence):
        raw = original(evidence)
        if not seen:
            seen.append(raw)
        return dict(seen[0])  # a new dict each call, identical immutable operands (as the real provider)
    value.local_observation_provider = provider
    prepare = value._native.prepare
    value._native = SimpleNamespace(prepare=lambda *args: calls.append('prepare') or prepare(*args),
                                    paths=value._native.paths, query=value._native.query)
    return value, calls, request


def admit(value, request, goals):
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, goals)
    return receipt


@pytest.mark.parametrize('policy', ['compare3_v1', 'first_feasible_v1'])
def test_final_jit_reuses_the_unchanged_preparation_with_identical_rows(monkeypatch, policy):
    rows = [proposal(gain=.9 - i * .1, index=i) for i in range(4)]
    # Reference: the previous code path (the private flag forces the full re-preparation).
    old, old_calls, request = stable_fixture(monkeypatch)
    old.goal_admission_policy = policy
    old._final_jit_reuse = False
    reference = admit(old, request, batch(rows))
    new, new_calls, request = stable_fixture(monkeypatch)
    new.goal_admission_policy = policy
    receipt = admit(new, request, batch(rows))
    assert reference['final_jit_prepare_reused'] is False and reference['final_jit_prepare_check']['reason'] == 'disabled'
    assert receipt['final_jit_prepare_reused'] is True
    check = receipt['final_jit_prepare_check']
    assert check['context'] and check['current_pose'] and check['start_prior_identity']
    assert check['local_obstacle_commit_sequence'][0] == check['local_obstacle_commit_sequence'][1]
    assert check['local_hit_ids_unchanged'] and check['allowance_unchanged'] and check['native_prepare_rerun'] is False
    # Same rows, selection, ownership and local-obstacle receipts (timing aside).
    assert scrub(receipt, PROVENANCE_KEYS) == scrub(reference, PROVENANCE_KEYS)
    selected = receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['feasible'] and selected['final_jit_revalidation'] and selected['action']
    assert receipt['local_obstacle_safety']['update']['reason'] == 'duplicate_noop'
    # The reference prepared twice and searched the selected path again; the new path prepared
    # once, re-ran only the local-obstacle prepare, and served the final path from the batch.
    assert old_calls.count('prepare') == 2 and new_calls.count('prepare') == 1
    assert old_calls.count('local') == 2 and new_calls.count('local') == 2
    searches = 3 if policy == 'compare3_v1' else 1
    assert old_calls.count('path') == searches + 1 and new_calls.count('path') == searches
    phases = receipt['runtime_phases']['phases']
    assert phases['admission_native_prepare']['call_count'] == 1
    assert phases['admission_local_obstacle_prepare']['call_count'] == 2
    assert phases['admission_route']['call_count'] == searches + 1
    assert reference['runtime_phases']['phases']['admission_native_prepare']['call_count'] == 2


def test_a_new_local_hit_at_the_final_check_forces_the_full_preparation(monkeypatch):
    hit = int(np.ravel_multi_index((1, 1, 1), (4, 3, 3)))
    old, old_calls, request = admission_fixture(monkeypatch, final_hits=[hit])
    old._final_jit_reuse = False
    reference = admit(old, request, batch())
    new, new_calls, request = admission_fixture(monkeypatch, final_hits=[hit])
    receipt = admit(new, request, batch())
    assert receipt['final_jit_prepare_reused'] is False
    check = receipt['final_jit_prepare_check']
    assert check['reason'] == 'local_obstacles_changed' and check['local_hit_ids_unchanged'] is False
    assert check['local_obstacle_commit_sequence'][1] == check['local_obstacle_commit_sequence'][0] + 1
    assert check['local_obstacle_replayed'] is True  # one real commit of the new observation, as before
    assert scrub(receipt, PROVENANCE_KEYS) == scrub(reference, PROVENANCE_KEYS)
    assert receipt['room_choice']['selected_row'] is None
    assert receipt['rows'][0]['rejection'] == 'recent_local_hit_route_supercover'
    assert receipt['local_obstacle_safety']['update']['reason'] == 'updated'
    assert receipt['local_obstacle_safety']['update']['commit_sequence'] == 2
    assert new.local_obstacle_safety and new._local_obstacle_ledger.cell_ids.tolist() == [hit]
    assert new_calls.count('local') == 2 and new_calls.count('path') == 2  # the path is searched again


def test_a_changed_pose_or_start_prior_identity_forces_the_full_preparation(monkeypatch):
    value, calls, request = stable_fixture(monkeypatch)
    route = value._admission_route
    def moved(candidate, *args, **kwargs):
        row = route(candidate, *args, **kwargs)
        pose = np.array(value._evidence.current_pose)
        pose[0, 3] += .01  # the evidence pose read by the final preparation differs
        value._evidence.current_pose = pose
        return row
    value._admission_route = moved
    receipt = admit(value, request, batch())
    assert receipt['final_jit_prepare_reused'] is False
    assert receipt['final_jit_prepare_check']['reason'] == 'identity_changed'
    assert receipt['final_jit_prepare_check']['current_pose'] is False
    assert calls.count('prepare') == 2 and receipt['rows'][0]['final_jit_revalidation']


def test_unselected_admissions_carry_no_final_jit_fields(monkeypatch):
    value, calls, request = stable_fixture(monkeypatch, unknown_target=True)
    receipt = admit(value, request, batch())
    assert receipt['room_choice']['selected_row'] is None
    assert receipt['final_jit_prepare_reused'] is None and receipt['final_jit_prepare_check'] is None
    assert calls.count('prepare') == 1


def test_a_stale_observation_at_the_final_check_is_still_the_same_refusal(monkeypatch):
    """The time-dependent ledger checks run again at the final check (stage 1), so a refusal that
    the previous code raised from its second preparation is raised from the same ledger code."""
    # epoch 99.2: the observation (stamp 1.0) is 0.9 s old at the first preparation (local now 1.9)
    # and 2.1 s old (beyond the 2 s local observation age) at the final check, inside the 102.9
    # deadline and goal expiry.
    receipts = {}
    for reuse in (False, True):
        value, calls, request = stable_fixture(monkeypatch, epoch=99.2)
        value._final_jit_reuse = reuse
        original = value.local_observation_provider
        clock = [101.1]
        monkeypatch.setattr(goal.time, 'monotonic', lambda: clock[0])
        def provider(evidence, original=original, calls=calls, clock=clock):
            raw = original(evidence)
            if calls.count('local') == 2:
                clock[0] = 102.3
            return raw
        value.local_observation_provider = provider
        receipts[reuse] = admit(value, request, batch())
        assert not receipts[reuse]['qualification']['admitted']
        assert 'stale_or_future_local_observation' in receipts[reuse]['qualification']['reason']
        assert calls.count('prepare') == (1 if reuse else 2) and calls.count('local') == 2
    assert scrub(receipts[True], PROVENANCE_KEYS) == scrub(receipts[False], PROVENANCE_KEYS)


# Goal process stores defer the Gaussian surface like the host (RAUM_DEFER_SURFACE) ------------

def test_host_forwards_its_surface_deferral_to_the_goal_process_only_when_set(tmp_path, monkeypatch):
    from raum.agent import build
    from test_goal_score_lifetime_options import options
    from test_planner_admission import started_init
    for flag, expected in (('0', False), ('1', True)):
        monkeypatch.setenv('RAUM_DEFER_SURFACE', flag)
        agent = build(options(tmp_path / flag, goal_process=True, goal_production_policy='ready_state_v1',
                              goal_candidates='global', goal_map_sync='goal_first_v1'))
        original = agent._goal_worker
        try:
            init = started_init(agent)
            assert ('defer_surface' in init['goal_options']) is expected  # absent: the payload as before
            if expected:
                assert init['goal_options']['defer_surface'] is True
        finally:
            agent._goal_worker = original
            agent.close_streaming()
            agent.close_planning()


def child_owner(monkeypatch, root, *, defer):
    """A ChildGoalOwner after setup's option binding and begin(), on a real publication root; the
    composite reader is a stand-in that holds the native store it was given."""
    import io
    from raum.perception import current_pose
    from raum.policy.goal_process import ChildGoalOwner
    readers = []
    class Reader:
        def __init__(self, root, episode_id, native_store, calibration, native_pid, *, frontend_phase_policy='final_only_v1'):
            self.native_store = native_store
            readers.append(self)
    monkeypatch.setattr(current_pose, 'CompositePoseStore', Reader)
    owner = ChildGoalOwner(out=io.StringIO())
    owner.config = dict(episode_id='episode', depth_validity_policy='strict_positive_v1', gaussian_surface=True,
                        content_audit_policy='full', initial_calibration={})
    owner.maps = SimpleNamespace(bind_episode_deadline=lambda deadline: None, _kwargs={})
    owner.admission_owner = 'planner_process_v1'
    owner.init = dict(admission=dict(agent_options=dict(goal_map_policy='historical_score_v1', goal_refusal_memory='none',
                                                        attitude_guard='none', idle_policy='level_turn_v2',
                                                        start_allowance_policy='native_v1')))
    if defer:
        owner.defer_surface = True  # setup() binds init goal_options as attributes
    owner.begin(dict(epoch_monotonic_s=0., deadline_monotonic_s=1e9, planner_rates=dict(speed=.5, yaw_rate=.5, pitch_rate=.5),
                     joint_state_root=str(root), composite_root=str(root), native_pid=1, safety_margin_m=None,
                     host_map_kwargs={}, pitch_range_rad=[-.5, .5]))
    assert [reader.native_store for reader in readers] == [owner.native_store, owner._decision_native_store]
    return owner


@pytest.mark.parametrize('defer', [False, True])
def test_child_stores_defer_the_surface_and_only_the_builder_path_materializes_it(tmp_path, monkeypatch, defer):
    from raum.perception import current_pose
    from raum.perception.joint_state import LazyGaussianSurface, surface_gaussian_count
    from raum.planning.gaussian_map import compatible_completed, gauge_identity
    from raum.policy.goal_actions import dependency_identity
    from test_gaussian_publication import PublicationFixture
    fixture = PublicationFixture(tmp_path)
    receipt, arrays, meta = fixture.emit()
    owner = child_owner(monkeypatch, fixture.publisher.root, defer=defer)
    assert owner.native_store.defer_surface is defer and owner._decision_native_store.defer_surface is defer
    # The producer's store (map sources) and the decision thread's store load the same publication.
    source = owner.native_store.load(receipt['manifest_path'], receipt['manifest_sha256'])
    decision = owner._decision_native_store.load(receipt['manifest_path'], receipt['manifest_sha256'])
    for snapshot in (source, decision):
        assert isinstance(snapshot.gaussian_surface, LazyGaussianSurface) is defer
        if defer:
            assert snapshot.gaussian_surface.materialized() is None and snapshot.diagnostics['surface_deferred'] is True
        assert surface_gaussian_count(snapshot) == 2
    # The decision pin path: the pin cache, the map compatibility rule, the dependency identity and the
    # local-observation selection read ids, metadata and components only.
    pin = SimpleNamespace(geometry_snapshot=decision, host_revision=3, manifest_sha256='f' * 64, episode_id='episode',
                          local_observation=None,
                          pose_context=dict(T_world_camera=np.eye(4).tolist(), time_s=2., received_input_watermark_s=2.5))
    monkeypatch.setattr(current_pose, 'is_validated_composite', lambda candidate: candidate is pin)
    owner._decision_reader = SimpleNamespace(load=lambda publication: pin)
    publication = dict(state_ref=dict(revision=3), payload_sha256=pin.manifest_sha256)
    assert owner._decision_pin(publication) is pin and owner._decision_pin(publication) is pin
    gauge = gauge_identity(decision)
    completed = (decision, SimpleNamespace(gravity_transform=np.eye(4)), {}, dict(completed_monotonic_s=1.))
    assert compatible_completed(completed, pin, gauge) is completed
    dependency_identity(decision, completed[1])
    assert owner._select_local_observation((pin,), gauge)[0] == 'native'
    if defer:
        assert decision.gaussian_surface.materialized() is None  # never materialized by the decision thread
    # The map builder reads the surface through the snapshot's legacy view (evidence rebuild): the
    # same arrays as an eager load, authenticated on that first access.
    legacy = source.to_legacy_snapshot()
    for name, value in arrays.items():
        assert np.array_equal(legacy['gaussian_surface'][name], value)
    if defer:
        assert source.gaussian_surface.materialized() is not None
    # A tampered payload fails exactly where the builder would read it.
    from pathlib import Path
    path = Path(meta['gaussian_surface']['path'])
    data = bytearray(path.read_bytes()); data[-1] ^= 1; path.write_bytes(bytes(data))
    # (A fresh store: one that authenticated this manifest already reuses its validated arrays.)
    from raum.perception.joint_state import JointStateStore
    fresh = JointStateStore(fixture.publisher.root, 'episode', gaussian_surface=True, defer_surface=defer)
    if defer:
        tampered = fresh.load(receipt['manifest_path'], receipt['manifest_sha256'])
        with pytest.raises(ValueError, match='Gaussian surface authentication failed'):
            tampered.to_legacy_snapshot()
    else:
        with pytest.raises(ValueError, match='SHA256 mismatch'):
            fresh.load(receipt['manifest_path'], receipt['manifest_sha256'])


# B3: compiled graph per margin, robot cells inserted per request ---------------------------------

SIZE = np.array([.2, .2, .2])
DIRECTIONS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
LENGTHS = np.linalg.norm(DIRECTIONS * SIZE, axis=1)


def same_matrix(a, b):
    return (np.array_equal(a.indptr.astype(np.int64), b.indptr.astype(np.int64))
            and np.array_equal(a.indices.astype(np.int64), b.indices.astype(np.int64))
            and np.array_equal(a.data, b.data) and a.shape == b.shape)


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('asymmetric', [False, True])
def test_robot_cells_inserted_into_the_margin_graph_equal_the_full_compile(seed, asymmetric):
    rng = np.random.default_rng(seed)
    directions, lengths = DIRECTIONS, LENGTHS
    if asymmetric:  # the rule must hold for any direction set, not only R3CON's symmetric 26
        keep = rng.random(len(DIRECTIONS)) < .6
        directions, lengths = DIRECTIONS[keep], LENGTHS[keep]
    shape = (14, 12, 6)
    margin = rng.random(shape) < .55
    robot = np.zeros(shape, bool)
    cells = np.argwhere(np.ones(shape, bool))
    for cell in cells[rng.choice(len(cells), rng.integers(1, 4), replace=False)]:
        robot[tuple(cell)] = True  # 1..3 robot cells, inside or outside the margin
    if seed % 2:  # plus a small allowance blob around one of them, as the native robot space
        c = np.argwhere(robot)[0]
        robot[max(0, c[0] - 1):c[0] + 2, max(0, c[1] - 1):c[1] + 2, max(0, c[2] - 1):c[2] + 2] = True
    full = GridShortestPaths(margin | robot, directions, lengths)
    base = GridShortestPaths(margin, directions, lengths)
    extra = np.flatnonzero(robot.ravel() & ~margin.ravel())
    assembled = base.with_cells(extra)
    assert np.array_equal(assembled.node_cell, full.node_cell) and np.array_equal(assembled.node_of, full.node_of)
    assert same_matrix(assembled.matrix, full.matrix) and assembled.matrix.has_sorted_indices
    assert same_matrix(base.with_cells(np.flatnonzero(margin.ravel())[:3]).matrix, base.matrix)  # cells in the mask: no change
    # Identical searches (lengths and the chosen paths) from random starts, robot cells included.
    nodes = np.argwhere(margin | robot)
    starts = [tuple(c) for c in np.argwhere(robot)] + [tuple(c) for c in nodes[rng.choice(len(nodes), 3)]] + [(0, 0, 0)]
    goals = [tuple(c) for c in nodes[rng.choice(len(nodes), 8)]] + [(0, 0, 0), tuple(np.argwhere(robot)[-1])]
    for start in starts:
        assert assembled.search(start, goals) == full.search(start, goals)


def test_planner_compiles_the_margin_once_and_inserts_each_requests_robot_cells(monkeypatch):
    from collections import defaultdict
    from raum.planning.navigation import initial_native_edges
    rng = np.random.default_rng(5)
    shape = (16, 16, 5)
    margin = rng.random(shape) < .6
    compiles = []
    original = GridShortestPaths.__init__
    def counted(self, mask, *args):
        compiles.append(np.asarray(mask).sum())
        original(self, mask, *args)
    monkeypatch.setattr(GridShortestPaths, '__init__', counted)
    p = object.__new__(goal.GoalActionPlanner)
    p.path_search, p._compiled_graph, p._path_batch = 'compiled_dijkstra_v1', None, None
    p._catalog_phases = SimpleNamespace(annotations={})
    p._native = SimpleNamespace(paths=lambda *_: pytest.fail('compiled search expected'))
    cells, outside = np.argwhere(margin), np.argwhere(~margin)
    results = []
    for step in range(3):
        robot = np.zeros(shape, bool)
        robot[tuple(outside[step * 7])] = True  # the vehicle (outside the margin) moves between requests
        robot[tuple(cells[step * 7])] = True
        graph = SimpleNamespace(directions=DIRECTIONS, direction_distances=LENGTHS, dim=np.array(shape),
                                previous_traversable_mask=None, dense_graph=defaultdict(list))
        initial_native_edges(graph, np.argwhere(margin | robot), margin | robot)
        p._evidence = SimpleNamespace(voxel_map=SimpleNamespace(graph=graph, dim=np.array(shape), size=SIZE.astype(np.float32),
                                      bbox=np.array([[0., 0., 0.], np.array(shape) * SIZE], np.float32)))
        p._note_traversable(dict(margin=margin.ravel(), robot_space=robot.ravel()))
        current = np.eye(4); current[:3, 3] = (outside[step * 7] + .5) * SIZE
        targets = [(cells[i] + .5) * SIZE for i in (10, 40, 90)]
        results.append(p._compiled_paths(current, targets))
        reference = GridShortestPaths(margin | robot, DIRECTIONS, LENGTHS)
        assert results[-1] == reference.search(tuple(outside[step * 7]), [tuple(cells[i]) for i in (10, 40, 90)])
    assert compiles.count(int(margin.sum())) == 1  # the margin graph, once; every other compile is a test reference
    assert len([c for c in compiles if c != int(margin.sum())]) == 3


# A4: the child offer producer retries on build/catalog completion; waits are counted ---------------

def producer_owner():
    import io
    from raum.policy.goal_process import ChildGoalOwner
    owner = ChildGoalOwner(out=io.StringIO())
    owner.context = dict(epoch_monotonic_s=0., deadline_monotonic_s=1e9)
    owner.maps = SimpleNamespace(_condition=threading.Condition(), _building=None, _pending=None, _complete=None)
    owner.worker = SimpleNamespace(condition=threading.Condition(), running=None, pending=None)
    return owner


def forwarded(owner):
    """Producer receipts forwarded to the host (goal_producer_trigger is a FORWARDED_EVENTS row)."""
    import json
    rows = [json.loads(line)['row'] for line in owner._out.getvalue().splitlines()]
    return [row for row in rows if row['event'] == 'goal_producer_trigger']


def test_waiting_outcomes_are_counted_into_the_next_journaled_producer_receipt():
    owner = producer_owner()
    for reason, retry in (('sequential_wait', dict(catalog_busy=True, building=False)),
                          ('sequential_wait', dict(catalog_busy=False, building=True)),
                          ('throttled_min_interval', dict(remaining_s=1.5))):
        owner._record_producer_receipt(dict(event='goal_producer_trigger', result_reason=reason, _retry=retry,
                                            child_started_monotonic_s=10.))
        assert owner._retry_state == dict(retry, reason=reason)
    assert forwarded(owner) == []  # nothing journaled or forwarded one row each
    owner._record_producer_receipt(dict(event='goal_producer_trigger', result_reason='sequential_build_started',
                                        _retry=None, child_started_monotonic_s=11.))
    rows = forwarded(owner)
    assert len(rows) == 1 and rows[0]['result_reason'] == 'sequential_build_started'
    assert rows[0]['skipped_attempts'] == dict(sequential_wait=2, throttled_min_interval=1,
        first_child_started_monotonic_s=10., last_child_started_monotonic_s=10.)
    assert owner._retry_state is None and owner._skipped_attempts == {}
    owner._record_producer_receipt(dict(event='goal_producer_trigger', result_reason='queued', submitted=True))
    assert 'skipped_attempts' not in forwarded(owner)[-1]
    # A failed attempt is never counted away, whatever its reason field says.
    owner._record_producer_receipt(dict(event='goal_producer_trigger', result_reason='sequential_wait', error=dict(type='X')))
    assert forwarded(owner)[-1]['error'] == dict(type='X')
    # Counts left at close are reported in the closed receipt.
    owner._record_producer_receipt(dict(event='goal_producer_trigger', result_reason='sequential_wait',
                                        _retry=dict(catalog_busy=True, building=False)))
    owner.worker.close = lambda deadline: dict(clean_exit=True)
    owner.worker.stop_admission = lambda: None
    owner.maps.close = lambda deadline: {}
    owner.maps.stop_admission = lambda: None
    receipt = owner.close(time.monotonic() + 1.)
    assert receipt['producer_skipped_attempts']['sequential_wait'] == 1


class Scenario:
    """A catalog in progress, then a build, then the offer is produced. `produce` is the owner's
    sequential gate on the fake builder/worker state, recording through the real receipt path."""
    def __init__(self, owner, catalog_s=.3, build_s=.3):
        self.owner, self.catalog_s, self.build_s = owner, catalog_s, build_s
        self.attempts, self.settled = [], []
        owner.worker.running = 'job'
        owner.produce = self.produce

    def produce(self, offer):
        owner = self.owner
        self.attempts.append(offer['index'])
        receipt = dict(event='goal_producer_trigger', result_reason='not_submitted', child_started_monotonic_s=time.monotonic())
        try:
            with owner.worker.condition:
                busy = owner.worker.running is not None or owner.worker.pending is not None
            with owner.maps._condition:
                building = owner.maps._building is not None or owner.maps._pending is not None
            if busy or building:
                receipt['result_reason'] = 'sequential_wait'
                receipt['_retry'] = dict(catalog_busy=busy, building=building)
                return False
            receipt['result_reason'] = 'queued'
            self.settled.append(offer['index'])
            return True
        finally:
            owner._record_producer_receipt(receipt)

    def background(self):
        owner = self.owner
        time.sleep(self.catalog_s)
        owner._record(dict(event='goal_proposal_end', job_id='job', success=True))  # as the worker: before running clears
        with owner.worker.condition:
            owner.worker.running = None
            owner.worker.condition.notify_all()
        with owner.maps._condition:
            owner.maps._building = 7
        time.sleep(self.build_s)
        with owner.maps._condition:
            owner.maps._building = None
        owner._record(dict(event='gaussian_cache_completed', admitted=True))


def run_until_settled(owner, scenario, loop, timeout=5.):
    thread = threading.Thread(target=loop, daemon=True)
    background = threading.Thread(target=scenario.background, daemon=True)
    thread.start(); background.start()
    deadline = time.monotonic() + timeout
    while not scenario.settled and time.monotonic() < deadline:
        time.sleep(.01)
    with owner.condition:
        owner.stop = True
        owner.condition.notify_all()
    with owner.worker.condition:
        owner.worker.condition.notify_all()
    thread.join(2.); background.join(2.)
    assert not thread.is_alive() and scenario.settled


def old_run(owner):
    """The previous producer loop (0.05 s polling), the reference."""
    while True:
        with owner.condition:
            owner.condition.wait_for(lambda: owner.stop or owner.error is not None
                or (owner._offer is not None and owner._attempted != owner._offer_sequence), timeout=.1)
            if owner.stop or owner.error is not None:
                return
            offer, sequence = owner._offer, owner._offer_sequence
        if offer is None or owner.context is None:
            continue
        settled = owner.produce(offer)
        with owner.condition:
            if settled is not False:
                owner._attempted = sequence
            elif not owner.stop and owner.error is None and owner._offer_sequence == sequence:
                owner.condition.wait(timeout=.05)


def test_unsettled_offers_retry_on_catalog_and_build_completion_with_fewer_attempts():
    results = {}
    for name, loop in (('old', old_run), ('new', None)):
        owner = producer_owner()
        scenario = Scenario(owner)
        owner.receive_offer(dict(index=1))
        started = time.monotonic()
        run_until_settled(owner, scenario, (lambda: old_run(owner)) if loop is old_run else owner.run)
        results[name] = dict(attempts=len(scenario.attempts), settled=scenario.settled, wall=time.monotonic() - started,
                             rows=forwarded(owner))
    assert results['old']['settled'] == results['new']['settled'] == [1]  # the same build/catalog sequence settles
    assert results['old']['attempts'] >= 8 and results['new']['attempts'] <= 4
    assert results['new']['wall'] < .6 + .3  # retried at the completions, not after the fallback
    assert [r['result_reason'] for r in results['new']['rows']] == ['queued']
    assert results['new']['rows'][0]['skipped_attempts']['sequential_wait'] == results['new']['attempts'] - 1
    # The polling reference made one attempt per 0.05 s (each a journal row before this change).
    assert results['old']['rows'][0]['skipped_attempts']['sequential_wait'] == results['old']['attempts'] - 1


def test_the_newest_offer_is_acted_on_after_the_wait_and_stop_wakes_a_parked_producer():
    owner = producer_owner()
    scenario = Scenario(owner, catalog_s=.2, build_s=.2)
    owner.receive_offer(dict(index=1))
    def newer():
        time.sleep(.1)
        owner.receive_offer(dict(index=2))
    threading.Thread(target=newer, daemon=True).start()
    run_until_settled(owner, scenario, owner.run)
    assert scenario.settled == [2] and scenario.attempts[0] == 1
    # A producer parked on a running catalog returns promptly on stop.
    owner = producer_owner()
    owner.worker.running = 'job'
    owner._retry_state = dict(reason='sequential_wait', catalog_busy=True, building=False)
    started = time.monotonic()
    thread = threading.Thread(target=owner._wait_unsettled, args=(1,), daemon=True)
    thread.start()
    time.sleep(.05)
    with owner.condition:
        owner.stop = True
    with owner.worker.condition:
        owner.worker.condition.notify_all()
    thread.join(1.)
    assert not thread.is_alive() and time.monotonic() - started < .4


# B4: the goal_catalog_result journal row carries region cell counts, the receipt keeps the cells -----

def test_journal_catalog_replaces_region_cells_with_counts_and_bounds_only_in_the_journal_row():
    from raum.policy.goal_actions import journal_catalog
    receipt = dict(goals=[dict(goal_id='a')], qualification=dict(admitted=True),
                   topology=dict(frozen=False, current_region_id='r1', regions=[
                       dict(region_id='r1', cells=[[0, 1, 2], [3, 1, 0], [1, 5, 2]], parent_ids=[], identity_reset=False, source_ids=['s']),
                       dict(region_id='r2', cells=[], parent_ids=['r1'], identity_reset=True, source_ids=[])]))
    witness = copy.deepcopy(receipt)
    row = journal_catalog(receipt)
    assert receipt == witness and row['goals'] is receipt['goals']  # the receipt (goal-set payload source) is untouched
    assert row['topology']['current_region_id'] == 'r1' and row['topology']['frozen'] is False
    r1, r2 = row['topology']['regions']
    assert 'cells' not in r1 and r1['cell_count'] == 3 and r1['cell_bounds'] == [[0, 1, 0], [3, 5, 2]]
    assert r1['cells_omitted_from_journal'] and r1['parent_ids'] == [] and r1['source_ids'] == ['s']
    assert r2['cell_count'] == 0 and r2['cell_bounds'] is None and r2['identity_reset'] is True
    assert journal_catalog(dict(qualification=dict(admitted=False), goals=[])) == dict(qualification=dict(admitted=False), goals=[])
