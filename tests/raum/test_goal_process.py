"""Host/child goal-process protocol: goal-set reads, failures, clean close."""
import json
from pathlib import Path
import sys
import textwrap
import threading
import time

import numpy as np
import pytest
import yaml

from raum.agent import build
from raum.planning.goal_protocol import GoalWorker
from raum.policy.goal_process import ChildGoalOwner, RemoteGoalSets, map_kwargs_digest
from recipes import WORKING_RECIPE


ROOT = Path(__file__).resolve().parents[2]
IDENTITY = ['episode', 'native:1', 0, 7, 'a' * 64, 'b' * 64, 'c' * 64]


def child(tmp_path, body):
    """A scripted child speaking the protocol: read init, then run `body`."""
    script = tmp_path / 'child.py'
    script.write_text(textwrap.dedent('''
        import json, sys, time
        def send(m):
            sys.stdout.write(json.dumps(m) + "\\n"); sys.stdout.flush()
        init = json.loads(sys.stdin.readline())
        assert init["type"] == "init" and init["schema"] == "raum_goal_process_v1"
    ''') + textwrap.dedent(body))
    return [sys.executable, str(script)]


class Host:
    def __init__(self):
        self.rows, self.failures = [], []
        self.failed = threading.Event()

    def record(self, row):
        # Same composition as the agent journal: a duplicate stamp is an error.
        self.rows.append(dict(monotonic_s=time.monotonic(), **row))

    def fail(self, reason):
        self.failures.append(reason)
        self.failed.set()


def goal_set(completed, expires):
    return dict(type='goal_set', job_id='goal-000001', dependency_identity=IDENTITY,
        input_identity=IDENTITY + [3], created_monotonic_s=completed - 1., completed_monotonic_s=completed,
        expires_monotonic_s=expires, payload_json=json.dumps(dict(goals=[], proposal_id='goal-000001')))


def test_goal_set_is_read_until_expiry_then_closes_cleanly(tmp_path):
    host = Host()
    now = time.monotonic()
    remote = RemoteGoalSets(record=host.record, fail=host.fail)
    body = '''
        send(%r)
        send(dict(type="record", row=dict(event="goal_proposal_end", job_id="goal-000001", monotonic_s=1.)))
        for line in sys.stdin:
            m = json.loads(line)
            if m["type"] == "close":
                send(dict(type="closed", receipt=dict(goal_owner=dict(clean_exit=True))))
                break
    ''' % goal_set(now, now + 2.)
    remote.start(dict(config={}), stderr_path=str(tmp_path / 'err.log'), command=child(tmp_path, body))
    deadline = time.monotonic() + 5.
    while remote.received == 0 and time.monotonic() < deadline:
        time.sleep(.01)
    assert remote.read(tuple(IDENTITY), map_policy='exact_map_v1')['proposal_id'] == 'goal-000001'
    assert remote.read(tuple(IDENTITY[:3] + [6] + IDENTITY[4:]), map_policy='exact_map_v1') is None
    remote.clock = lambda: now + 2.5  # expired goal sets are never read
    assert remote.read(tuple(IDENTITY), map_policy='exact_map_v1') is None
    remote.clock = time.monotonic
    receipt = remote.close(time.monotonic() + 5.)
    assert receipt['clean_exit'] and receipt['goal_sets_received'] == 1
    assert not host.failures
    assert any(row['event'] == 'goal_set_received' for row in host.rows)
    forwarded = next(row for row in host.rows if row['event'] == 'goal_proposal_end')
    assert forwarded['goal_process'] and forwarded['child_monotonic_s'] == 1.


def test_unexpected_child_exit_is_a_method_failure(tmp_path):
    host = Host()
    remote = RemoteGoalSets(record=host.record, fail=host.fail)
    remote.start(dict(config={}), stderr_path=str(tmp_path / 'err.log'), command=child(tmp_path, 'sys.exit(3)\n'))
    assert host.failed.wait(5.)
    assert 'exited unexpectedly' in host.failures[0]
    with pytest.raises(RuntimeError, match='did not close cleanly'):
        remote.close(time.monotonic() + 2.)


def test_child_failure_message_fails_the_method(tmp_path):
    host = Host()
    remote = RemoteGoalSets(record=host.record, fail=host.fail)
    body = 'send(dict(type="failure", failure=dict(type="ValueError", message="operand mismatch")))\n'
    remote.start(dict(config={}), stderr_path=str(tmp_path / 'err.log'), command=child(tmp_path, body))
    assert host.failed.wait(5.)
    assert host.failures[0] == 'goal process failure: operand mismatch'


def test_stopped_host_ignores_late_goal_sets_and_offers(tmp_path):
    host = Host()
    remote = RemoteGoalSets(record=host.record, fail=host.fail)
    remote.stop_admission()
    assert remote.offer(dict(publication={})) is False
    with pytest.raises(RuntimeError):
        remote.submit(object())


def test_map_kwargs_digest_compares_arrays_by_value():
    a = dict(volume=np.array([[-1., -1.], [1., 1.]]), device='cuda', occupancy_resolution_m=.2)
    b = dict(volume=np.array([[-1., -1.], [1., 1.]]), device='cuda', occupancy_resolution_m=.2)
    assert map_kwargs_digest(a) == map_kwargs_digest(b)
    assert map_kwargs_digest(a) != map_kwargs_digest(dict(b, occupancy_resolution_m=.1))


def test_child_owner_binds_the_agents_own_goal_functions():
    from raum.policy.goal_actions import RaumGoalActionAgent
    owner = ChildGoalOwner(out=None)
    assert owner._compute_goal_job.__func__ is RaumGoalActionAgent._compute_goal_job
    assert owner._check_goal_context.__func__ is RaumGoalActionAgent._check_goal_context


def options(tmp_path, name, **extra):
    """Recipe options without its goal-process planning defaults; tests opt in explicitly."""
    from test_goal_score_lifetime_options import GOAL_PROCESS_DEFAULTS
    value = yaml.safe_load((ROOT / WORKING_RECIPE).read_text())['method_options']
    for key in GOAL_PROCESS_DEFAULTS:
        value.pop(key, None)
    value.update(output_dir=str(tmp_path / name), episode_id='episode', **extra)
    return value


def test_goal_process_option_is_explicit_and_opt_in(tmp_path):
    default = build(options(tmp_path, 'default'))
    candidate = build(options(tmp_path, 'candidate', goal_process=True))
    try:
        assert type(default._goal_worker) is GoalWorker
        assert type(candidate._goal_worker) is RemoteGoalSets
        assert candidate._goal_worker.process is None  # started at planner preparation
        assert '-goal_process' in candidate.info().name  # later variant suffixes may follow
        assert '-goal_process' not in default.info().name
        assert 'goal_process' not in candidate.config
    finally:
        for agent in (default, candidate):
            agent.close_streaming()
            agent.close_planning()
    with pytest.raises(ValueError, match='explicit boolean'):
        build(options(tmp_path, 'bad1', goal_process='yes'))
    with pytest.raises(ValueError, match='ready_state_v1'):
        build(options(tmp_path, 'bad2', goal_process=True, goal_production_policy='rpc_v1'))


def test_host_offer_and_context_messages_are_json_encodable():
    from types import SimpleNamespace
    from raum.policy.goal_actions import RaumGoalActionAgent
    from raum.policy.goal_process import encode
    sent = []

    class Capture:
        def send(self, message):
            sent.append(encode(message))
            return True

        def offer(self, message):
            return self.send(dict(message, type='offer'))

    publication = dict(state_ref=dict(revision=4), payload_sha256='d' * 64, ready_for_planning=True)
    agent = SimpleNamespace(condition=threading.Condition(), stop=False, error=None,
        publications={4: publication}, snapshot_handoff=SimpleNamespace(lookup=lambda p: object()),
        _goal_feedback=(b'{"action_id":"command-1"}',), _goal_feedback_generation=1,
        _latest_native_identity=(9, ('episode', 'native:1', 0)), _goal_process_context_sent=False,
        planner=SimpleNamespace(speed=np.float64(.35), yaw_rate=.5, pitch_rate=.5),
        context=dict(epoch_monotonic_s=1., deadline_monotonic_s=301.), _composite_root='/tmp/composite',
        planner_store=SimpleNamespace(root=Path('/tmp/joint')), _composite_native_pid=7,
        maps=SimpleNamespace(_kwargs=dict(volume=np.zeros((2, 3)), safety_margin_m=.3)), _goal_worker=Capture())
    source = SimpleNamespace(manifest_path=Path('/tmp/joint/manifest.json'), manifest_sha256='e' * 64, revision=9)
    reason = RaumGoalActionAgent._forward_goal_offer(agent, publication, source, 2.)
    assert reason == 'forwarded_to_goal_process'
    context, offer = (json.loads(line) for line in sent)
    assert context['type'] == 'context' and context['joint_state_root'] == '/tmp/joint'
    assert offer['feedback'] == ['{"action_id":"command-1"}']
    assert offer['cache_source']['manifest_path'] == '/tmp/joint/manifest.json'
    assert offer['latest_native_identity'] == [9, ['episode', 'native:1', 0]]


def test_goal_class_order_option_is_explicit(tmp_path):
    agent = build(options(tmp_path, 'explore', goal_class_order='explore_first_v1'))
    try:
        assert agent.goal_class_order == 'explore_first_v1'
        assert '-explore_first_v1' in agent.info().name
        assert 'goal_class_order' not in agent.config
    finally:
        agent.close_streaming()
        agent.close_planning()
    with pytest.raises(ValueError, match='goal_class_order'):
        build(options(tmp_path, 'bad3', goal_class_order='frontier_only'))


def test_lockup_escape_moves_away_from_nearby_local_hits():
    from types import SimpleNamespace
    from raum.policy.goal_actions import RaumGoalActionAgent
    rows = []
    agent = SimpleNamespace(contact_recovery='lockup_escape_v1', _record=rows.append, _lockup_streak=0,
        LOCKUP_STREAK=2, LOCKUP_ESCAPE_M=.4, LOCKUP_NEAR_M=1.)
    locked = dict(room_choice=dict(selected_row=None), rows=[dict(rejection='recent_local_hit_route_supercover')] * 3)
    for _ in range(2):
        RaumGoalActionAgent._note_lockup(agent, locked)
    assert agent._lockup_streak == 2
    RaumGoalActionAgent._note_lockup(agent, dict(room_choice=dict(selected_row=0), rows=[{}]))
    assert agent._lockup_streak == 0
    agent._lockup_streak = 2
    # 0.2 m grid; camera at the centre of cell (5, 5, 5); a wall of hits at x = 6 (+x side).
    dim = (12, 12, 12)
    wall = [np.ravel_multi_index((6, y, z), dim) for y in range(3, 8) for z in range(3, 8)]
    pose = np.eye(4); pose[:3, 3] = [1.1, 1.1, 1.1]
    evidence = SimpleNamespace(gravity_transform=np.eye(4),
        occupancy_grid=dict(bounds=[[0., 0., 0.], [2.4, 2.4, 2.4]], effective_size_m=[.2, .2, .2], dimensions=list(dim)))
    planner = SimpleNamespace(_local_obstacle_ledger=SimpleNamespace(cell_ids=np.array(sorted(wall))), _committed_goal=None)
    pin = SimpleNamespace(pose_context=dict(T_world_camera=pose))
    action = RaumGoalActionAgent._lockup_escape(agent, evidence, pin, dict(request_id='r1'), planner)
    assert action is not None and action.kind == 'trajectory'
    offset = np.asarray(action.to_dict()['waypoints'][0][:3])
    assert offset[0] < -.35 and abs(offset[2]) < 1e-9  # away from the +x wall, level
    assert rows[-1]['issued'] and agent._lockup_streak == 0
    # Not in lockup_escape mode: no escape.
    agent.contact_recovery, agent._lockup_streak = 'reverse_v1', 5
    assert RaumGoalActionAgent._lockup_escape(agent, evidence, pin, dict(request_id='r2'), planner) is None


def test_graph_reentry_steps_toward_nearest_margin_free_cell(monkeypatch):
    from types import SimpleNamespace
    import raum.policy.goal_actions as policy
    from raum.policy.goal_actions import RaumGoalActionAgent as Agent
    rows = []
    agent = SimpleNamespace(graph_reentry='nearest_margin_v1', _graph_absent_streak=3, _record=rows.append,
        REENTRY_STREAK=3, REENTRY_STEP_M=.5, REENTRY_RADIUS_M=2., REENTRY_BAND_M=.3)
    # 0.2 m grid 12^3; margin-free cells only at x index 9 (x = 1.9 m); camera at x = 1.1 m.
    dim = (12, 12, 12)
    idx = np.stack(np.unravel_index(np.arange(np.prod(dim)), dim), axis=1)
    centers = (idx + .5) * .2
    margin = (idx[:, 0] == 9) & (idx[:, 1] == 5) & (idx[:, 2] == 5)
    monkeypatch.setattr(policy, 'cpu_admission_evidence',
        lambda evidence: SimpleNamespace(voxel_map=SimpleNamespace(free_mask_w_margin=margin, voxel_centers=centers)))
    pose = np.eye(4); pose[:3, 3] = [1.1, 1.1, 1.1]
    evidence = SimpleNamespace(gravity_transform=np.eye(4),
        occupancy_grid=dict(bounds=[[0., 0., 0.], [2.4, 2.4, 2.4]], effective_size_m=[.2] * 3, dimensions=list(dim)))
    planner = SimpleNamespace(_local_obstacle_ledger=SimpleNamespace(cell_ids=np.array([], dtype=np.int64)))
    pin = SimpleNamespace(pose_context=dict(T_world_camera=pose))
    action = Agent._graph_reentry(agent, evidence, pin, dict(request_id='r1'), planner)
    offset = np.asarray(action.to_dict()['waypoints'][0][:3])
    assert np.allclose(offset, [.5, 0., 0.]) and rows[-1]['issued'] and agent._graph_absent_streak == 0
    # A local hit on the segment blocks the step; below the streak nothing happens.
    agent._graph_absent_streak = 3
    planner._local_obstacle_ledger.cell_ids = np.array([np.ravel_multi_index((6, 5, 5), dim)])
    assert Agent._graph_reentry(agent, evidence, pin, dict(request_id='r2'), planner) is None
    assert rows[-1]['reason'] == 'every_reentry_crosses_local_hits'
    agent._graph_absent_streak = 2
    assert Agent._graph_reentry(agent, evidence, pin, dict(request_id='r3'), planner) is None


def test_host_receives_the_childs_camera_outside_graph_streak():
    """graph_reentry's trigger is counted where catalogs run (the child) and forwarded."""
    import io
    import json
    from types import SimpleNamespace
    from raum.policy.goal_process import RemoteGoalSets
    seen, rows = [], []
    host = RemoteGoalSets(record=rows.append, fail=lambda reason: rows.append(('fail', reason)),
                          on_graph_absent=seen.append)
    lines = [json.dumps(dict(type='graph_absent_streak', value=v)) + '\n' for v in (1, 2, 3)]
    host.process = SimpleNamespace(stdout=io.StringIO(''.join(lines)), poll=lambda: 0)
    host.stopped = True  # the stream ends after a normal stop
    host._read()
    assert seen == [1, 2, 3] and not any(isinstance(r, tuple) for r in rows)


def test_host_follows_committed_goal_map_revisions():
    """goal_first_v1: the child's committed revisions reach the host, which builds that same snapshot."""
    import io
    from types import SimpleNamespace
    from raum.policy.goal_actions import RaumGoalActionAgent
    seen, rows = [], []
    host = RemoteGoalSets(record=rows.append, fail=lambda reason: rows.append(('fail', reason)),
                          on_map_committed=lambda state_ref, revision: seen.append((state_ref, revision)))
    started = []
    host.on_map_build_started = started.append
    lines = (json.dumps(dict(type='map_build_started', state_ref=dict(revision=12))) + '\n'
             + json.dumps(dict(type='map_committed', state_ref=dict(revision=12), native_revision=40)) + '\n')
    host.process = SimpleNamespace(stdout=io.StringIO(lines), poll=lambda: 0)
    host.stopped = True
    host._read()
    assert started == [dict(revision=12)] and seen == [(dict(revision=12), 40)]
    # The host offers exactly the registered publication's pin, and only on a matching state.
    offers, records = [], []
    pin = SimpleNamespace(geometry_snapshot=SimpleNamespace(revision=40))
    registered = dict(state_ref=dict(revision=12))
    agent = SimpleNamespace(condition=threading.Condition(), stop=False, error=None,
        context=dict(deadline_monotonic_s=1e9), publications={12: registered},
        snapshot_handoff=SimpleNamespace(lookup=lambda value: pin if value is registered else None),
        maps=SimpleNamespace(offer_composite=lambda p, **kw: offers.append(p) or dict(reason='queued')),
        _record=records.append)
    # Only the pin of a started build is held (the handoff budget counts held pins), then released.
    RaumGoalActionAgent._goal_map_build_started(agent, dict(revision=12))
    RaumGoalActionAgent._goal_map_build_started(agent, dict(revision=13))
    assert list(agent._goal_map_pins) == [12] and records[-1]['event'] == 'host_map_follow_pin_missing'
    RaumGoalActionAgent._goal_map_committed(agent, dict(revision=12), 40)
    RaumGoalActionAgent._goal_map_committed(agent, dict(revision=13), 41)
    assert offers == [pin] and agent._goal_map_pins == {}
    assert [r['pin_available'] for r in records if r['event'] == 'host_map_follows_goal_map'] == [True, False]
    RaumGoalActionAgent._goal_map_build_started(agent, dict(revision=12))
    with pytest.raises(ValueError, match='differs'):
        RaumGoalActionAgent._goal_map_committed(agent, dict(revision=12), 39)


def test_goal_first_sync_requires_the_goal_process_and_reaches_the_child(tmp_path):
    from test_goal_score_lifetime_options import options
    with pytest.raises(ValueError, match='goal_first_v1'):
        build(options(tmp_path, goal_map_sync='goal_first_v1'))
    with pytest.raises(ValueError, match='goal_first_v1'):
        build(options(tmp_path, goal_process=True, goal_production_policy='ready_state_v1', goal_candidates='global',
                      goal_map_sync='goal_first_v1', host_map_refresh_s=2.))
    agent = build(options(tmp_path, goal_process=True, goal_production_policy='ready_state_v1', goal_candidates='global',
                          goal_map_sync='goal_first_v1'))
    assert agent._goal_worker.on_map_committed == agent._goal_map_committed
    from types import SimpleNamespace
    captured = {}
    agent._goal_worker = SimpleNamespace(start=lambda init, stderr_path: captured.update(init) or 1)
    agent._record = lambda row: None
    agent.config['output_dir'] = str(tmp_path / 'agent')
    agent._start_goal_process()
    assert captured['goal_options']['goal_map_sync'] == 'goal_first_v1'


def test_offers_never_block_the_caller_and_only_the_newest_is_sent(tmp_path):
    """A child that stops reading must not stall the offering (native owner) thread."""
    host = Host()
    goal = RemoteGoalSets(record=host.record, fail=host.fail)
    # The child reads init, then sleeps without reading: the pipe fills up.
    goal.start(dict(config={}), stderr_path=str(tmp_path / 'err.log'), command=child(tmp_path, '''
        time.sleep(3)
        lines = [json.loads(line) for line in sys.stdin]
        send(dict(type="record", row=dict(event="offers_seen", count=sum(m["type"] == "offer" for m in lines))))
        send(dict(type="closed", receipt={}))
    '''))
    payload = 'x' * 200000  # larger than a pipe buffer
    started = time.monotonic()
    for index in range(20):
        assert goal.offer(dict(index=index, payload=payload))
    assert time.monotonic() - started < .5
    assert goal.offers == 20 and goal.offers_replaced >= 1
    receipt = goal.close(time.monotonic() + 15.)
    seen = [r for r in host.rows if r.get('event') == 'offers_seen']
    assert receipt['clean_exit'] and seen and 1 <= seen[0]['count'] < 20
