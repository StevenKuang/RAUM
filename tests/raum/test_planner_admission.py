"""admission_owner planner_process_v1: the goal process admits each forwarded decision request.

CPU contracts only: scripted children speak the decision protocol; fake operands stand in for the
native map; the real GoalAdmissionPlanner._plan/_plan_action run on both sides.
"""
import copy
import io
import json
import os
from pathlib import Path
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.agent import build
from raum.planning import base_planner
from raum.planning import goal_actions as planning_goal
from raum.planning.gaussian_map import GaussianCachePending, compatible_completed, gauge_identity
from raum.planning.goal_protocol import GoalSet
from raum.planning.goal_refusals import make_basis
from raum.planning.navigation import GridCache
from raum.policy import goal_actions as policy
from raum.policy import goal_process as child_module
from raum.policy.goal_process import ChildGoalOwner, RemoteGoalSets, _DecisionAgent
from raum.policy.joint import RaumJointAgent
from raum.ports.api import AgentAction
from raum.ports.camera import CameraPose
from raum.ports.convention import WORLD_YUP_TO_ZUP, pose_to_c2w_cv
from raum.ports.realtime_protocol import StateRef

from test_init_watchdog import stationary
from recipes import WORKING_RECIPE


ROOT = Path(__file__).resolve().parents[2]
VARIANT = dict(admission_owner='planner_process_v1')


def recipe(tmp_path, name='agent', **updates):
    options = yaml.safe_load((ROOT / WORKING_RECIPE).read_text())['method_options']
    options.update(output_dir=str(tmp_path / name), episode_id='episode', **updates)
    return options


def built(options):
    agent = build(options)
    original = agent._goal_worker
    try:
        yield agent
    finally:
        agent._goal_worker = original
        agent.planner = agent.maps = None  # tests install fakes; nothing was prepared
        agent.close_streaming()
        agent.close_planning()


@pytest.fixture
def variant(tmp_path):
    yield from built(recipe(tmp_path, **VARIANT))


@pytest.fixture
def stationary_variant(tmp_path):
    """The variant without the recipe's continuous-motion options: the host side of the child's
    admission_init() on the stationary-runtime fake rows below."""
    yield from built(stationary(recipe(tmp_path, **VARIANT)))


# Option validation --------------------------------------------------------------------------

def test_default_recipe_admits_in_the_planner_process(tmp_path):
    agent = build(recipe(tmp_path))
    try:
        assert agent.admission_owner == 'planner_process_v1'
        assert '-admission_owner_planner_process_v1' in agent.info().name
        assert agent._goal_worker.decisions is True
    finally:
        agent.close_streaming()
        agent.close_planning()


def test_explicit_host_admission_keeps_its_follow_up_hooks(tmp_path):
    agent = build(recipe(tmp_path, admission_owner='host_v1'))
    try:
        assert agent.admission_owner == 'host_v1' and 'admission_owner' not in agent.info().name
        assert agent._goal_worker.decisions is False
        assert agent._goal_worker.on_map_committed == agent._goal_map_committed
        assert agent._goal_worker.on_map_build_started == agent._goal_map_build_started
    finally:
        agent.close_streaming()
        agent.close_planning()


def test_variant_is_named_and_registers_no_host_map_follow_up(variant):
    assert '-goal_process-admission_owner_planner_process_v1' in variant.info().name
    assert variant._goal_worker.decisions is True
    assert variant._goal_worker.on_map_committed is None and variant._goal_worker.on_map_build_started is None


@pytest.mark.parametrize('updates, match', [
    (dict(admission_owner='unknown'), 'admission_owner must be one of'),
    (dict(admission_owner='planner_process_v1', goal_map_sync='host_first_v1'), 'requires goal_process'),
    (dict(admission_owner='planner_process_v1', contact_recovery='reverse_v1'), 'contact_recovery'),
    (dict(admission_owner='planner_process_v1', graph_reentry='nearest_margin_v1'), 'graph_reentry'),
    (dict(admission_owner='planner_process_v1', observer_map_export=True), 'observer_map_export'),
    (dict(admission_owner='planner_process_v1', native_pose_publication_policy='none'), 'native_pose_publication_policy'),
])
def test_variant_rejects_unsupported_combinations_before_construction(tmp_path, updates, match):
    with pytest.raises(ValueError, match=match):
        build(recipe(tmp_path, **updates))


def test_variant_requires_the_goal_process(tmp_path):
    options = recipe(tmp_path, admission_owner='planner_process_v1', goal_process=False,
                     goal_map_sync='host_first_v1', host_planning_cache='full_v1',
                     catalog_ranking='gain_v1')  # the default joint catalog needs goal_process too; test the admission check
    with pytest.raises(ValueError, match='requires goal_process'):
        build(options)


def prepared_planner(agent):
    agent.prepared_grid_cache, agent.prepared_graph_key_table = GridCache(), None
    agent.planner = agent.planner_class(variant='neutral', repo_root=agent.config['repo_root'], device='cuda',
        seed=0, speed=.5, preset='activebench_frontend_only_v1', output_dir=None)
    return agent.planner


def started_init(agent):
    captured = {}
    agent._goal_worker = SimpleNamespace(start=lambda init, **kwargs: captured.update(init) or 1)
    agent._record = lambda row: None
    agent._start_goal_process()
    return captured


def test_child_rejects_unknown_or_incomplete_variant_before_resources(tmp_path):
    base = dict(config={}, goal_options={}, planner_timing_policy='roi_timing_graph_keys_v1',
                output_dir=str(tmp_path / 'must-not-exist'))
    for goal_options, match in (({'admission_owner': 'unknown'}, 'unsupported child admission_owner'),
            ({'admission_owner': 'planner_process_v1'}, 'requires goal_first_v1'),
            ({'admission_owner': 'planner_process_v1', 'goal_map_sync': 'goal_first_v1'}, 'decision channel')):
        with pytest.raises(ValueError, match=match):
            ChildGoalOwner(out=None).setup(dict(base, goal_options=goal_options))
    assert not (tmp_path / 'must-not-exist').exists()


@pytest.mark.parametrize('variant_on', [False, True])
def test_child_map_prepares_cpu_admission_operands_only_under_the_variant(tmp_path, monkeypatch, variant_on):
    from raum.planning import gaussian_map
    seen = {}
    class Map:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self._kwargs = {}
    monkeypatch.setattr(gaussian_map, 'GaussianRoomMap', Map)
    owner = ChildGoalOwner(out=io.StringIO())
    monkeypatch.setattr(owner, '_prepare_declared_grid', lambda root: setattr(owner, 'prepared_graph_key_table', None))
    goal_options = dict(goal_map_sync='goal_first_v1')
    init = dict(config=dict(repo_root=str(tmp_path), device='cpu', variant='neutral'), goal_options=goal_options,
                map_options={}, planner_timing_policy='roi_timing_graph_keys_v1', cwd=os.getcwd(),
                output_dir=str(tmp_path / 'child'))
    fds = os.pipe() + os.pipe()
    child_ends = (fds[0], fds[3]) if variant_on else ()
    if variant_on:
        goal_options['admission_owner'] = 'planner_process_v1'
        init.update(admission=dict(schema='raum_planner_admission_v1', planner_options=dict(device='cpu'),
            agent_options={}), decision_fds=list(child_ends))
    before = list(sys.path)
    try:
        owner.setup(init)
    finally:
        sys.path[:] = before
        owner._journal.close()
        for stream in (owner._decision_in, owner._decision_out):
            if stream is not None:
                stream.close()  # owns its descriptor
        for fd in fds:
            if fd not in child_ends:
                os.close(fd)
    assert seen['cpu_admission_operands'] is variant_on
    assert (owner._decision_in is not None) is variant_on


# Protocol -----------------------------------------------------------------------------------

class Host:
    def __init__(self):
        self.rows, self.failures = [], []

    def record(self, row):
        self.rows.append(dict(monotonic_s=time.monotonic(), **row))

    def fail(self, reason):
        self.failures.append(reason)


CHILD_HEADER = '''
    import json, os, sys, threading, time
    def send(m):
        sys.stdout.write(json.dumps(m) + "\\n"); sys.stdout.flush()
    init = json.loads(sys.stdin.readline())
    assert init["type"] == "init" and init["decision_schema"] == "raum_planner_decision_v1"
    requests = os.fdopen(init["decision_fds"][0], "rb")
    replies = os.fdopen(init["decision_fds"][1], "wb")
    def reply(m, **extra):
        replies.write((json.dumps(dict(type="decision_reply", decision_seq=m["decision_seq"],
            request_id=m["request"]["request_id"], child_received_monotonic_s=time.monotonic(),
            host_sent_monotonic_s=m["host_sent_monotonic_s"], **extra)) + "\\n").encode()); replies.flush()
    def finish():
        for line in sys.stdin:
            pass
        send(dict(type="closed", receipt={}))
'''


def scripted(tmp_path, body):
    script = tmp_path / 'child.py'
    script.write_text(textwrap.dedent(CHILD_HEADER) + textwrap.dedent(body))
    return [sys.executable, str(script)]


def remote(tmp_path, body):
    host = Host()
    goal = RemoteGoalSets(record=host.record, fail=host.fail, decisions=True)
    goal.start(dict(config={}), stderr_path=str(tmp_path / 'err.log'), command=scripted(tmp_path, body))
    return host, goal


def decision(request_id='decision-1'):
    return dict(request=dict(request_id=request_id), publication={}, local=None, refusal_records=[])


def test_decision_reply_travels_on_its_own_channel_with_timestamps(tmp_path):
    host, goal = remote(tmp_path, '''
        for line in requests:
            m = json.loads(line)
            reply(m, status="completed", echo=m)
        finish()
    ''')
    result = goal.decide(decision(), wait_until_monotonic_s=time.monotonic() + 10.)
    assert result['outcome'] == 'reply' and result['decision_seq'] == 1
    reply = result['reply']
    assert reply['status'] == 'completed' and reply['echo']['request']['request_id'] == 'decision-1'
    assert reply['echo']['type'] == 'decision' and reply['echo']['schema'] == 'raum_planner_decision_v1'
    assert result['queued_monotonic_s'] <= result['sent_monotonic_s'] == reply['host_sent_monotonic_s']
    assert reply['host_sent_monotonic_s'] <= reply['child_received_monotonic_s'] <= reply['host_received_monotonic_s']
    receipt = goal.close(time.monotonic() + 10.)
    assert receipt['clean_exit'] and receipt['decisions']['replied'] == 1 and not host.failures


def test_unanswered_decision_times_out_and_its_late_reply_is_never_returned(tmp_path):
    host, goal = remote(tmp_path, '''
        first = True
        for line in requests:
            m = json.loads(line)
            if first:
                time.sleep(.6)
                first = False
            reply(m, status="completed", answer=m["request"]["request_id"])
        finish()
    ''')
    started = time.monotonic()
    late = goal.decide(decision('decision-1'), wait_until_monotonic_s=started + .2)
    assert late['outcome'] == 'timeout' and late['reply'] is None and time.monotonic() - started < .5
    result = goal.decide(decision('decision-2'), wait_until_monotonic_s=time.monotonic() + 10.)
    assert result['outcome'] == 'reply' and result['reply']['answer'] == 'decision-2'
    assert [r['decision_seq'] for r in host.rows if r['event'] == 'planner_decision_late_reply'] == [1]
    receipt = goal.close(time.monotonic() + 10.)
    assert receipt['decisions']['timeouts'] == 1 and receipt['decisions']['late'] == 1


def test_child_exit_during_a_decision_is_a_failure_not_a_timeout(tmp_path):
    host, goal = remote(tmp_path, '''
        for line in requests:
            os._exit(3)
    ''')
    result = goal.decide(decision(), wait_until_monotonic_s=time.monotonic() + 10.)
    assert result['outcome'] == 'child_exited' and result['returned_monotonic_s'] - result['queued_monotonic_s'] < 5.
    deadline = time.monotonic() + 5.
    while not host.failures and time.monotonic() < deadline:
        time.sleep(.01)
    assert any('exited unexpectedly' in reason for reason in host.failures)
    with pytest.raises(RuntimeError, match='did not close cleanly'):
        goal.close(time.monotonic() + 5.)


def test_decisions_are_answered_while_the_child_does_not_read_stdin(tmp_path):
    """Offers that fill the stdin pipe (the py-spy finding) never delay a decision."""
    host, goal = remote(tmp_path, '''
        def answer():
            for line in requests:
                m = json.loads(line)
                reply(m, status="completed")
        thread = threading.Thread(target=answer); thread.start()
        time.sleep(2.)
        finish()
        thread.join()
    ''')
    for index in range(10):
        assert goal.offer(dict(index=index, payload='x' * 200000))
    started = time.monotonic()
    result = goal.decide(decision(), wait_until_monotonic_s=started + 1.5)
    assert result['outcome'] == 'reply' and time.monotonic() - started < 1.
    receipt = goal.close(time.monotonic() + 15.)
    assert receipt['clean_exit']


def test_stop_ends_a_pending_decision_without_a_reply(tmp_path):
    host, goal = remote(tmp_path, '''
        for line in requests:
            time.sleep(.5)
        finish()
    ''')
    threading.Timer(.1, goal.stop_admission).start()
    result = goal.decide(decision(), wait_until_monotonic_s=time.monotonic() + 5.)
    assert result['outcome'] == 'stopped'
    goal.close(time.monotonic() + 10.)


# Fake operands ------------------------------------------------------------------------------

def snapshot(revision, *, generation=1, watermark=1.):
    return SimpleNamespace(episode_id='episode', revision=revision, manifest_sha256='%064x' % revision,
        geometry_signature='%064x' % (1000 + revision),
        metadata=dict(episode_id='episode', estimator_instance_id='estimator', estimator_gauge_generation=generation,
                      input_watermark_s=watermark))


def level_pose():
    return WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(CameraPose.from_xyz_yaw_pitch([0., 0., 0.]))


def completed(revision, *, built_ago=1.):
    evidence = SimpleNamespace(gravity_transform=np.eye(4), diagnostics=dict(source='fake'))
    now = time.monotonic()
    return (snapshot(revision), evidence, {'accepted_point_index': np.arange(3)},
            dict(began_monotonic_s=now - built_ago - 1., completed_monotonic_s=now - built_ago,
                 map_source_time_s=1., surface_revision=revision, gauge_identity=['episode', 'estimator', 1]))


def make_pin(host_revision=12, native_revision=9):
    return SimpleNamespace(host_revision=host_revision, manifest_sha256='d' * 64, episode_id='episode',
        geometry_snapshot=snapshot(native_revision),
        pose_context=dict(received_input_watermark_s=5., T_world_camera=level_pose(), time_s=1.,
                          anchor=dict(controller_anchor_id='sensor-10', motion_generation=0)))


def goal_set_for(tuple_, job_id='goal-000003'):
    identity = policy.dependency_identity(tuple_[0], tuple_[1])
    now = time.monotonic()
    payload = dict(proposal_id=job_id, dependency_identity=list(identity), completed_monotonic_s=now - .5,
                   expires_monotonic_s=now + 30., goals=[], qualification=dict(admitted=True))
    return GoalSet(job_id, identity, identity, now - 1., now - .5, now + 30., json.dumps(payload).encode())


def request_for(pin, request_id='decision-7'):
    return dict(request_id=request_id, submitted_monotonic_s=time.monotonic() - .1,
        deadline_monotonic_s=time.monotonic() + 100., anchor_id='sensor-10', motion_generation=0,
        reference_time_s=1., state_ref=StateRef(pin.host_revision, 1., 2., 2., '/composite/12.json').to_dict())


def install_fake_admission(monkeypatch, *, steep=True, on_call=None):
    """Deterministic stand-in for the native admission routine; everything around it is real."""
    calls = []
    def admit(self, snapshot_, evidence, accepted, pin, now, request, goals):
        calls.append(dict(revision=snapshot_.revision, evidence=evidence, accepted=accepted, pin=pin,
            request={key: value for key, value in request.items() if key != 'cancel_check'},
            refusals=tuple(getattr(self, '_goal_refusal_records', ())), goals=goals['proposal_id']))
        if on_call is not None:
            on_call()
        target = np.eye(4)
        target[:3, 3] = [1., 0., 0.]
        source = {key: request.get(key) for key in ('anchor_id', 'reference_time_s', 'state_ref')}
        action = AgentAction.trajectory([CameraPose.from_xyz_yaw_pitch([.3, 0, .2], yaw=.1,
            pitch=1.2 if steep else 0.)], capture_mode='last', frame='camera')
        row = dict(row_id='0', action=action.to_dict(), feasible=True, region_id='A', priority_class='static',
            target_pose_c2w_cv=target.tolist(), current_pose_c2w_cv=np.eye(4).tolist(), policy_credit_eligible=True,
            refusal_memory_basis=dict(basis=list(make_basis('episode', 'estimator', 1, np.eye(4))),
                start_pose=np.eye(4).tolist(), target_pose=target.tolist(),
                dependency_identity=list(request['dependency_identity']), source_ref=source))
        catalog = dict(schema='goal_action_split_admission_v1', rows=[row], qualification=dict(admitted=True),
            room_choice=dict(selected_row=0, selected_class='static', requested_phase='static'),
            proposal_id=goals['proposal_id'], goal_dependency_identity=list(goals['dependency_identity']),
            admission_dependency_identity=list(request['dependency_identity']), policy_credit_eligible=True)
        return catalog, {}, {}
    monkeypatch.setattr(planning_goal.GoalActionPlanner, 'admit_goals', admit)
    monkeypatch.setattr(base_planner.RaumAgent, '_ensure_planner', lambda self: None)
    return calls


def admission_init(tmp_path):
    # The fake rows carry no timed projection: the child admits as before continuous motion, stationary.
    agent = build(stationary(recipe(tmp_path, 'source', **VARIANT)))
    try:
        prepared_planner(agent)
        return agent._planner_admission_init()
    finally:
        agent.close_streaming()
        agent.close_planning()


def child_owner(tmp_path, *, basis_revision=7, newest_revision=9):
    owner = ChildGoalOwner(out=io.StringIO())
    owner.config = dict(episode_id='episode', gaussian_surface=True)
    now = time.monotonic()
    owner.context = dict(epoch_monotonic_s=now - 10., deadline_monotonic_s=now + 100.)
    owner.init = dict(admission=admission_init(tmp_path))
    owner.planner_timing_policy = 'roi_timing_graph_keys_v1'
    owner.prepared_grid_cache, owner.prepared_graph_key_table = GridCache(), None
    retained = None if basis_revision is None else completed(basis_revision)
    newest = None if newest_revision is None else completed(newest_revision, built_ago=.1)
    owner.maps = SimpleNamespace(_condition=threading.Condition(), _failure=None,
                                 _wanted_gauge=('episode', 'estimator', 1), _complete=newest)
    goal_set = None if retained is None else goal_set_for(retained)
    owner.worker = SimpleNamespace(last_failure=None, completed=goal_set)
    owner._decision_basis = None if retained is None else (goal_set, retained)
    owner._decision_rates = dict(speed=.35, yaw_rate=.5, pitch_rate=.5)
    owner._decision_agent = _DecisionAgent(owner, owner.init['admission']['agent_options'],
                                           np.radians([-90., 25.]).tolist())
    owner._decision_ready = True
    owner._latest_native_identity = (9, ('episode', 'estimator', 1))
    pins = {}
    owner._decision_pin = lambda publication: pins[publication['state_ref']['revision']]
    owner.events = []
    original = owner._decision_record
    owner._decision_record = lambda row: (owner.events.append(row), original(row))
    owner._decision_agent._record = owner._decision_record
    return owner, pins, retained, newest


def message_for(pin, request, refusals=()):
    publication = dict(state_ref=request['state_ref'], payload_sha256=pin.manifest_sha256, ready_for_planning=True)
    return dict(type='decision', schema='raum_planner_decision_v1', decision_seq=1, request=request,
        publication=publication, local=None, action_deadline_monotonic_s=request['submitted_monotonic_s'] + 1.9,
        decision_context=None, latest_native_identity=[9, ['episode', 'estimator', 1]],
        refusal_records=list(refusals), host_queued_monotonic_s=time.monotonic(), host_sent_monotonic_s=time.monotonic())


# Child handler ------------------------------------------------------------------------------


def test_revision_switch_during_admission_does_not_change_the_admitted_map(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, 'cpu_admission_evidence', lambda evidence: evidence)
    owner = None
    def switch():
        newer = completed(11)
        owner.maps._complete = newer
        owner._decision_basis = (goal_set_for(newer, 'goal-000004'), newer)
    calls = install_fake_admission(monkeypatch, on_call=switch)
    owner, pins, retained, _ = child_owner(tmp_path)
    pin = pins[12] = make_pin(native_revision=12)
    reply = owner._decide(message_for(pin, request_for(pin)))
    assert reply['status'] == 'completed' and calls[0]['revision'] == 7 and reply['goal_map']['native_revision'] == 7
    assert reply['same_revision'] is True


@pytest.mark.parametrize('basis_revision, newest_revision, pin_revision, reason', [
    (7, 9, 5, 'goal_map_incompatible_with_request_pin'),  # goal map newer than the request pin
    (None, None, 9, 'no_goal_set_and_no_compatible_map'),
])
def test_incompatible_or_missing_map_is_cache_pending(tmp_path, monkeypatch, basis_revision, newest_revision,
                                                      pin_revision, reason):
    calls = install_fake_admission(monkeypatch)
    owner, pins, _, _ = child_owner(tmp_path, basis_revision=basis_revision, newest_revision=newest_revision)
    pin = pins[12] = make_pin(native_revision=pin_revision)
    reply = owner._decide(message_for(pin, request_for(pin)))
    assert reply['status'] == 'cache_pending' and reply['reason'] == reason and calls == []


def test_without_a_goal_set_the_idle_action_uses_the_newest_compatible_map(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, 'cpu_admission_evidence', lambda evidence: evidence)
    calls = install_fake_admission(monkeypatch)
    owner, pins, _, _ = child_owner(tmp_path, basis_revision=None, newest_revision=9)
    pin = pins[12] = make_pin()
    reply = owner._decide(message_for(pin, request_for(pin)))
    assert reply['status'] == 'completed' and calls == [] and reply['catalog'] is None
    assert reply['action']['kind'] == 'trajectory'  # level_turn_v2 idle turn
    assert [row['event'] for row in owner.events][:2] == ['goal_admission_unavailable', 'idle_turn_issued']


def test_handle_decision_replies_every_outcome_including_exceptions(tmp_path, monkeypatch):
    install_fake_admission(monkeypatch)
    owner, pins, _, _ = child_owner(tmp_path)
    owner._decision_out = io.BytesIO()
    pin = pins[12] = make_pin()
    request = request_for(pin)
    message = message_for(pin, request)
    message['publication']['payload_sha256'] = 'e' * 64  # a changed pin identity is an integrity error
    owner.handle_decision(message)
    reply = json.loads(owner._decision_out.getvalue().decode().splitlines()[-1])
    assert reply['status'] == 'error' and reply['error']['type'] == 'ValueError'
    assert reply['child_received_monotonic_s'] <= reply['child_completed_monotonic_s']
    owner.stop = True
    owner.handle_decision(message_for(pin, request))
    reply = json.loads(owner._decision_out.getvalue().decode().splitlines()[-1])
    assert reply['status'] == 'stopped' and owner.decision_counts['handled'] == 2


def test_local_observation_is_chosen_among_the_forwarded_pins_only(tmp_path, monkeypatch):
    owner, pins, retained, _ = child_owner(tmp_path)
    pin, local = make_pin(), make_pin(host_revision=11)
    owner._decision_state = dict(snapshot=retained[0], pin=pin, local_pins=(pin, local))
    seen = {}
    owner._select_local_observation = lambda candidates, gauge: seen.update(candidates=candidates, gauge=gauge) or 'chosen'
    owner._materialize_local_observation = lambda evidence, committed, selected, **kwargs: (committed, selected)
    assert owner._decision_local_observation('evidence') == (retained[0], 'chosen')
    assert seen['candidates'] == (pin, local) and seen['gauge'] == gauge_identity(retained[0])


def test_compatibility_rule_is_the_host_cache_rule():
    pin = make_pin(native_revision=9)
    for revision, wanted, expected in ((9, ('episode', 'estimator', 1), True), (10, ('episode', 'estimator', 1), False),
                                       (9, ('episode', 'estimator', 2), False)):
        tuple_ = completed(revision)
        host = SimpleNamespace(_complete=tuple_, _wanted_gauge=wanted)
        from raum.planning.gaussian_map import GaussianRoomMap
        assert (GaussianRoomMap._completed_context_locked(host, pin) is tuple_) is expected
        assert (compatible_completed(tuple_, pin, wanted) is tuple_) is expected


def test_child_decision_path_touches_no_cuda(tmp_path, monkeypatch):
    import torch
    def forbidden(*args, **kwargs):
        raise AssertionError('planner decision touched CUDA')
    for name in ('synchronize', '_lazy_init', 'current_device'):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    calls = install_fake_admission(monkeypatch)
    owner, pins, retained, _ = child_owner(tmp_path)
    matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
    operands = dict(source_identity=('native', 7), voxel={'voxel_centers': matrix},
                    graph={'indices': np.array([[0, 0, 0]])}, points=matrix)
    evidence = retained[1]
    evidence.voxel_map = SimpleNamespace(voxel_centers=torch.zeros(2, 3), device='cuda',
                                         graph=SimpleNamespace(indices=torch.zeros(1, 3)))
    evidence.hash_map = SimpleNamespace(points='original device points')
    evidence.navigation_cache = SimpleNamespace(source_identity=('native', 7))
    evidence._cpu_admission_operands = operands
    pin = pins[12] = make_pin()
    reply = owner._decide(message_for(pin, request_for(pin)))
    assert reply['status'] == 'completed'
    fast = calls[0]['evidence']
    assert fast.voxel_map.device.type == 'cpu' and np.array_equal(fast.voxel_map.voxel_centers.numpy(), matrix)
    assert owner._decision_owner_planner.device == 'cpu'


# Host <-> child equivalence ------------------------------------------------------------------

def host_plan(agent, planner_options, operands, pin, request, goal_set, refusals):
    """The default host admission: the same planner class on the same operands."""
    source, evidence, accepted, _ = operands
    from raum.planning.gaussian_map import request_evidence
    view = request_evidence(evidence)
    view.current_pose = evidence.gravity_transform @ pin.pose_context['T_world_camera']
    view.current_pose_time_s = 1.
    view.diagnostics = copy.deepcopy(evidence.diagnostics)
    events = []
    planner = policy.GoalAdmissionPlanner(context_provider=lambda: (source, view, accepted,
        time.monotonic() - agent.context['epoch_monotonic_s'], [], copy.deepcopy(request)),
        trace_sink=events.append, **planner_options)
    planner.current_pose_pin_provider = lambda: pin
    planner.goal_agent = agent
    planner._evidence = view
    planner._act_deadline_monotonic_s = request['submitted_monotonic_s'] + 1.9
    planner._act_deadline_context = None
    planner._deadline_last_check_s = None
    planner._diagnostics = {}
    agent._goal_worker = SimpleNamespace(last_failure=None, read=lambda identity, map_policy:
        None if goal_set is None else goal_set.read(identity, time.monotonic(), map_policy=map_policy))
    agent._goal_refusals = tuple(record.encode() for record in refusals)
    agent._room_active_request = copy.deepcopy(request)
    agent._latest_native_identity = (9, ('episode', 'estimator', 1))
    agent.context = dict(epoch_monotonic_s=time.monotonic() - 10., deadline_monotonic_s=time.monotonic() + 100.)
    agent.pitch_range_rad = tuple(np.radians([-90., 25.]))
    agent._record = events.append
    action = planner._plan(request['reference_time_s'])
    return action, planner, events


@pytest.mark.parametrize('with_goals', [True, False])
def test_host_and_planner_process_admission_agree_on_identical_operands(tmp_path, monkeypatch, stationary_variant,
                                                                      with_goals):
    monkeypatch.setattr(policy, 'cpu_admission_evidence', lambda evidence: evidence)
    calls = install_fake_admission(monkeypatch)
    owner, pins, retained, _ = child_owner(tmp_path, basis_revision=7 if with_goals else None, newest_revision=7)
    pin = pins[12] = make_pin()
    request = request_for(pin)
    refusals = ['{"refusal":1}']
    reply = owner._decide(message_for(pin, request, refusals))
    goal_set = owner._decision_basis[0] if with_goals else None
    operands = retained if with_goals else owner.maps._complete
    action, planner, events = host_plan(stationary_variant, owner.init['admission']['planner_options'], operands, pin,
                                        request, goal_set, refusals)
    assert reply['action'] == action.to_dict()
    assert reply['catalog'] == (None if planner.last_catalog is None else json.loads(json.dumps(planner.last_catalog)))
    guarded = planner._guarded_selected_reply
    assert reply['guarded_selected_reply'] == (None if guarded is None else guarded.decode())
    assert [row['event'] for row in owner.events] == [row['event'] for row in events]
    if with_goals:
        child_call, host_call = calls
        for key in ('revision', 'refusals', 'goals'):
            assert child_call[key] == host_call[key]
        assert {k: v for k, v in child_call['request'].items() if k != 'epoch_monotonic_s'} == \
            {k: v for k, v in host_call['request'].items() if k != 'epoch_monotonic_s'}


# Host decision path ---------------------------------------------------------------------------

class Decider:
    def __init__(self, result):
        self.result, self.messages = result, []

    def decide(self, message, *, wait_until_monotonic_s):
        self.messages.append((copy.deepcopy(message), wait_until_monotonic_s))
        return copy.deepcopy(self.result)


def host_ready(agent, monkeypatch, result):
    monkeypatch.setattr(policy, 'is_validated_composite', lambda pin: True)
    pin, local = make_pin(), make_pin(host_revision=11)
    request = request_for(pin)
    publication = dict(state_ref=request['state_ref'], payload_sha256=pin.manifest_sha256, ready_for_planning=True)
    other = dict(state_ref=dict(revision=11), payload_sha256=local.manifest_sha256, ready_for_planning=True)
    agent.publications = {12: publication, 11: other}
    agent.snapshot_handoff = SimpleNamespace(lookup=lambda p: pin if p is publication else local if p is other else None)
    agent._select_local_observation = lambda pins, gauge: ('frontend_local', local, dict(source_id='stream:5', time_s=.9))
    agent._active_pose_pin, agent._room_active_request = pin, copy.deepcopy(request)
    agent.takeoff_goal, agent.bootstrap_only = dict(terminal='command_completed'), False
    agent._latest_native_identity = (9, ('episode', 'estimator', 1))
    agent._goal_refusals = (b'{"refusal":1}',)
    agent._diagnostics = dict(decision_deadline=dict(scope='planning_decision'))
    def no_map_work(*args, **kwargs):
        raise AssertionError('host planning map work under planner_process_v1')
    agent.maps = SimpleNamespace(diagnostics={}, offer_composite=no_map_work, update_composite=no_map_work,
                                 completed_context=no_map_work, evidence=None)
    agent.planner = SimpleNamespace(last_catalog=None, _diagnostics={})
    rows = []
    agent._record = rows.append
    agent._goal_worker = Decider(result)
    return pin, request, rows


def test_host_forwards_references_and_builds_no_map(variant, monkeypatch):
    reply = dict(status='completed', action=AgentAction.hover(.2).to_dict(), catalog=None, guarded_selected_reply=None,
                 planner_diagnostics=dict(state='goal_pending_or_invalid'), map_diagnostics=dict(map_native_revision=7),
                 goal_map=dict(native_revision=7, gauge=['episode', 'estimator', 1]), same_revision=None,
                 host_received_monotonic_s=1., child_received_monotonic_s=.5, child_started_monotonic_s=.6,
                 child_completed_monotonic_s=.9, records=[dict(event='goal_admission_unavailable', monotonic_s=.7)])
    pin, request, rows = host_ready(variant, monkeypatch, dict(outcome='reply', decision_seq=1, reply=reply,
                                                                queued_monotonic_s=.1, sent_monotonic_s=.2))
    deadline = request['submitted_monotonic_s'] + 1.9
    diagnostics = variant._update_planning_map(pin.geometry_snapshot, deadline)
    message, wait_until = variant._goal_worker.messages[0]
    assert wait_until == pytest.approx(deadline - policy.PLANNER_REPLY_RESERVE_S)
    assert message['request'] == request and message['publication'] == variant.publications[12]
    assert message['local']['publication'] == variant.publications[11] and message['local']['source_id'] == 'stream:5'
    assert message['refusal_records'] == ['{"refusal":1}'] and message['action_deadline_monotonic_s'] == deadline
    assert diagnostics['host_map_work'] is False and diagnostics['map_native_revision'] == 7
    forwarded = next(row for row in rows if row['event'] == 'goal_admission_unavailable')
    assert forwarded['planner_process'] and forwarded['child_monotonic_s'] == .7 and 'monotonic_s' not in forwarded
    receipt = next(row for row in rows if row['event'] == 'planner_decision')
    assert receipt['child_started_monotonic_s'] == .6 and receipt['host_sent_monotonic_s'] == .2
    assert variant._planner_decision_action(request['reference_time_s']).to_dict() == AgentAction.hover(.2).to_dict()
    assert variant.planner._diagnostics == dict(state='goal_pending_or_invalid')
    assert variant._map_action_qualified()
    variant._latest_native_identity = (10, ('episode', 'estimator', 2))
    assert not variant._map_action_qualified()


def test_timeout_returns_a_recorded_hover(variant, monkeypatch):
    pin, request, rows = host_ready(variant, monkeypatch, dict(outcome='timeout', decision_seq=4, reply=None))
    diagnostics = variant._update_planning_map(pin.geometry_snapshot, request['submitted_monotonic_s'] + 1.9)
    assert diagnostics['status'] == 'timeout' and diagnostics['host_map_work'] is False
    action = variant._planner_decision_action(request['reference_time_s'])
    assert action.to_dict() == AgentAction.hover(.2).to_dict()
    events = [row['event'] for row in rows]
    assert 'planner_decision_timeout' in events and 'hover_issued' in events
    assert next(row for row in rows if row['event'] == 'hover_issued')['reason'] == 'planner decision reply missed its deadline'
    assert variant._map_action_qualified()


@pytest.mark.parametrize('kind, expected', [('TimeoutError', TimeoutError), ('ValueError', ValueError),
                                            ('RuntimeError', RuntimeError), ('GoalUnavailable', RuntimeError)])
def test_child_errors_are_reraised_with_their_class(variant, monkeypatch, kind, expected):
    reply = dict(status='error', error=dict(type=kind, message='goal estimator coordinate generation changed'))
    pin, request, _ = host_ready(variant, monkeypatch, dict(outcome='reply', decision_seq=2, reply=reply))
    with pytest.raises(expected, match='coordinate generation changed') as caught:
        variant._update_planning_map(pin.geometry_snapshot, request['submitted_monotonic_s'] + 1.9)
    assert caught.value.planner_process_error['type'] == kind


def test_cache_pending_and_child_exit_keep_their_host_meanings(variant, monkeypatch):
    reply = dict(status='cache_pending', reason='goal_map_incompatible_with_request_pin')
    pin, request, _ = host_ready(variant, monkeypatch, dict(outcome='reply', decision_seq=3, reply=reply))
    with pytest.raises(GaussianCachePending):
        variant._update_planning_map(pin.geometry_snapshot, request['submitted_monotonic_s'] + 1.9)
    assert variant.maps.diagnostics['reason'] == 'goal_map_incompatible_with_request_pin'
    variant._goal_worker = Decider(dict(outcome='child_exited', decision_seq=4, reply=None))
    with pytest.raises(RuntimeError, match='exited during a planner decision'):
        variant._update_planning_map(pin.geometry_snapshot, request['submitted_monotonic_s'] + 1.9)


# The real child process (CPU only) ---------------------------------------------------------

def test_real_child_answers_on_its_decision_thread_and_closes_cleanly(tmp_path, monkeypatch, variant):
    """The actual goal_process main(): setup, decision thread, a decision before any context
    (cache_pending), clean close with its decision receipt. No GPU, native estimator or map build."""
    monkeypatch.setenv('PYTHONPATH', str(ROOT / 'src'))  # the child imports this checkout
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    variant.config.update(repo_root=str(ROOT / 'third_party/r3con'), device='cpu')
    prepared_planner(variant)
    init = started_init(variant)
    host = Host()
    goal = RemoteGoalSets(record=host.record, fail=host.fail, decisions=True)
    goal.start(init, stderr_path=str(tmp_path / 'child-stderr.log'))
    try:
        deadline = time.monotonic() + 120.
        while goal.ready_monotonic_s is None and not host.failures and time.monotonic() < deadline:
            time.sleep(.05)
        assert goal.ready_monotonic_s is not None, (host.failures, (tmp_path / 'child-stderr.log').read_text()[-2000:])
        pin = make_pin()
        request = request_for(pin)
        message = dict(request=request, publication=dict(state_ref=request['state_ref'], payload_sha256=pin.manifest_sha256,
            ready_for_planning=True), local=None, action_deadline_monotonic_s=time.monotonic() + .3,
            decision_context=None, latest_native_identity=None, refusal_records=[])
        result = goal.decide(message, wait_until_monotonic_s=time.monotonic() + 5.)
        assert result['outcome'] == 'reply', host.failures
        reply = result['reply']
        assert reply['status'] == 'cache_pending' and reply['reason'] == 'goal_process_context_not_received'
        assert reply['host_sent_monotonic_s'] <= reply['child_received_monotonic_s'] <= reply['child_completed_monotonic_s']
    finally:
        receipt = goal.close(time.monotonic() + 30.)
    assert receipt['clean_exit'] and not host.failures
    assert receipt['decisions']['replied'] == 1
    decisions = receipt['child_receipt']['decisions']
    assert decisions['handled'] == decisions['cache_pending'] == 1 and decisions['thread_joined'] is True
    journal = [json.loads(line) for line in (tmp_path / 'agent' / 'goal_process' / 'events.jsonl').open()]
    handled = next(row for row in journal if row['event'] == 'planner_decision_handled')
    assert handled['status'] == 'cache_pending' and handled['child_received_monotonic_s'] >= handled['host_sent_monotonic_s']
