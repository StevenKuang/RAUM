"""CPU goal/action authority, transactional evidence and real local-route gates.

Injected native boundaries supply small logical graphs, never an estimator or
GPU renderer. These tests establish contracts, not online performance/quality.
"""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.episode import AgentMotionModel
from raum.planning import goal_actions as goal
from raum.planning import room_planner as room


def target(x=1.5):
    result = np.eye(4)
    result[:3, 3] = [x, 1.5, 1.5]
    return result


def proposal(kind='static', gain=.5, index=0):
    return dict(position_id=index, heading_id=0, row_id=str(index),
        target_pose_c2w_cv=target().tolist(), region_id='A', priority_class=kind,
        gain=gain, E=.7, G=.6, QG=.5, proposal_provenance='native fixture',
        gain_semantics='observed_remaining_native_deficit')


def batch(rows=None):
    return dict(proposal_id='proposal-1', completed_monotonic_s=100.9,
        expires_monotonic_s=102.9, dependency_identity=['episode', 'map-sha', 3],
        qualification=dict(admitted=True), proposal_grants_action_authority=False,
        gravity_transform=np.eye(4).tolist(), goals=goal.ranked_goals([proposal()] if rows is None else rows),
        topology=dict(frozen=False, regions=[dict(region_id='A',
            cells=[[x, 1, 1] for x in range(4)])]))


def owner():
    value = object.__new__(goal.GoalActionPlanner)
    value._room_init(room_runtime_policy='causal_room_runtime_v1',
        max_execution_prefix_s=.5, local_obstacle_safety=True)
    value._goal_stage_context = None
    value._act_deadline_monotonic_s = None
    value._deadline_last_check_s = None
    value._diagnostics = {}
    return value


def test_pure_ranking_preserves_gains_and_never_invents_route_cost():
    rows = [proposal('discovery', 9., 1), proposal('frontier', 2., 2), proposal('static', .3)]
    ranked = goal.ranked_goals(rows)
    assert [r['priority_class'] for r in ranked] == ['static', 'frontier', 'discovery']
    assert ranked[-1]['gain'] == 9.
    assert not any(set(r) & {'action', 'feasible', 'full_execution_s'} for r in ranked)
    assert [r['priority_class'] for r in goal.ranked_goals(rows, static_status='static_deferred')] == ['discovery']
    debt = proposal('debt'); debt.update(anchor_id='anchor', visited=True)
    assert goal.ranked_goals([debt]) == []
    assert goal.ranked_goals([debt], eligible_debts=['anchor'])


def test_explore_first_order_ranks_unseen_goals_before_reviews():
    debt = proposal('debt', 5., 3); debt.update(anchor_id='anchor', visited=True)
    rows = [proposal('static', 9., 0), proposal('discovery', .4, 1), proposal('frontier', .2, 2), debt]
    order = goal.CLASS_ORDERS['explore_first_v1']
    ranked = goal.ranked_goals(rows, eligible_debts=['anchor'], class_order=order)
    assert [r['priority_class'] for r in ranked] == ['frontier', 'discovery', 'static', 'debt']
    default = goal.ranked_goals(rows, eligible_debts=['anchor'])
    assert [r['priority_class'] for r in default] == ['static', 'frontier', 'debt', 'discovery']
    with pytest.raises(ValueError, match='goal_class_order'):
        goal.GoalActionPlanner(goal_class_order='frontier_only')


@pytest.mark.parametrize('bad', [dict(action={}), dict(feasible=True), dict(full_execution_s=0.), dict(gain=float('nan'))])
def test_goal_rejects_old_action_or_fake_execution_and_nonfinite_gain(bad):
    with pytest.raises(ValueError):
        goal.ranked_goals([dict(proposal(), **bad)])


@pytest.mark.parametrize('change, match', [
    ('expired', 'expired'), ('future', 'future'), ('extended', 'extended'),
    ('identity', 'identity'), ('gravity', 'gravity'), ('old_action', 'old_action')])
def test_immutable_goal_expiry_dependency_gauge_and_old_action_refusals(change, match):
    value = batch()
    if change == 'expired': value['expires_monotonic_s'] = 101.
    elif change == 'future': value['completed_monotonic_s'] = 101.2
    elif change == 'extended': value['expires_monotonic_s'] = 103.
    elif change == 'identity': value['dependency_identity'][-1] += 1
    elif change == 'gravity': value['gravity_transform'][0][3] = .1
    else: value['goals'][0]['action'] = dict(kind='translate')
    with pytest.raises(ValueError, match=match):
        goal.validate_goal_batch(value, ['episode', 'map-sha', 3], np.eye(4), 101.1)
    # Rereading an expired batch cannot renew its original timestamps.
    if change == 'expired':
        with pytest.raises(ValueError, match='expired'):
            goal.validate_goal_batch(value, ['episode', 'map-sha', 3], np.eye(4), 101.2)


def test_job_clock_and_caps_are_explicit_and_pose_is_not_retimestamped(monkeypatch):
    monkeypatch.setattr(goal.time, 'monotonic', lambda: 101.1)
    value = owner()
    snapshot = SimpleNamespace(metadata=dict(episode_id='episode'))
    context = dict(episode_id='episode', dependency_identity=['map'], epoch_monotonic_s=100.,
        deadline_monotonic_s=102., started_monotonic_s=101.)
    with pytest.raises(ValueError, match='explicit goal_proposal'):
        value._bind_stage(snapshot, None, {}, None, 1.1, context, slow=True)
    context.update(context_kind='goal_proposal', deadline_monotonic_s=109.01)
    with pytest.raises(ValueError, match='independent computation cap'):
        value._bind_stage(snapshot, None, {}, None, 1.1, context, slow=True)
    value._goal_stage_context = dict(context, _effective_deadline_monotonic_s=103.)
    assert value._local_now() == pytest.approx(1.1)
    assert value._local_safety_clock_scope == 'actual_runtime_monotonic_epoch'


def test_unauthed_composite_and_rebased_anchor_cannot_reach_native(monkeypatch):
    monkeypatch.setattr(goal.time, 'monotonic', lambda: 101.1)
    value = owner()
    snapshot = SimpleNamespace(metadata=dict(episode_id='episode'))
    pin = SimpleNamespace(pose_context=dict(time_s=1., anchor=dict(
        controller_anchor_id='sensor-1', motion_generation=4)))
    request = dict(episode_id='episode', dependency_identity=['map'], epoch_monotonic_s=100.,
        deadline_monotonic_s=110., reference_time_s=1., submitted_monotonic_s=101.,
        action_deadline_monotonic_s=102.9, anchor_id='different', motion_generation=4)
    with pytest.raises(ValueError, match='original authenticated pose anchor'):
        value._bind_stage(snapshot, None, {}, pin, 1.1, request, slow=False)
    request['anchor_id'] = 'sensor-1'
    with pytest.raises(ValueError, match='independently validated composite'):
        value._bind_stage(snapshot, None, {}, pin, 1.1, request, slow=False)
    request['action_deadline_monotonic_s'] += .1
    with pytest.raises(ValueError, match='original request authority'):
        value._bind_stage(snapshot, None, {}, pin, 1.1, request, slow=False)


def test_cancelled_goal_job_rolls_back_policy_and_feedback_but_keeps_safety_commit(monkeypatch):
    value = owner()
    def bind(*args, **kwargs):
        value._goal_stage_context = dict(_effective_deadline_monotonic_s=999999999.)
    monkeypatch.setattr(value, '_bind_stage', bind)
    def failed(*, goal_proposal=False):
        assert goal_proposal
        value._aliases['partial'] = True
        value._consumed_commands.add('command-1')
        value._local_safety_receipt = {'independent_commit': True}
        raise TimeoutError('cancelled slow job')
    monkeypatch.setattr(value, '_catalog_impl', failed)
    with pytest.raises(TimeoutError, match='cancelled'):
        value.goal_catalog(None, None, {}, None, 1., {})
    assert not value._aliases and not value._consumed_commands
    assert value._local_safety_receipt == {'independent_commit': True}
    assert value._goal_stage_context is None


def frozen(value, dtype=None):
    value = np.asarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def admission_fixture(monkeypatch, *, final_hits=(), stamp=1., epoch=100., unknown_target=False, no_motion=False):
    monkeypatch.setattr(goal.time, 'monotonic', lambda: 101.1)
    value = owner()
    value.neighbor_policy = 'original_v1'
    value.motion = AgentMotionModel(.35, np.pi / 6, np.pi / 6)
    current = target(.9)
    value._evidence = SimpleNamespace(current_pose=current, gravity_transform=np.eye(4))
    keys = np.indices((4, 3, 3)).reshape(3, -1).T
    dim = (4, 3, 3)
    free = np.zeros(len(keys), bool)
    for x in range(4): free[np.ravel_multi_index((x, 1, 1), dim)] = True
    graph = {(x, 1, 1): [((y, 1, 1), 1.) for y in (x - 1, x + 1) if 0 <= y < 4] for x in range(4)}
    if unknown_target: free[np.ravel_multi_index((1, 1, 1), dim)] = False
    data = dict(keys=keys, centers=keys + .5, origin=np.zeros(3), size=np.ones(3),
        free=free, margin=free.copy(), occupied=np.zeros(len(keys), bool), unexplored=~free,
        frontier=np.zeros(len(keys), bool), robot_space=np.zeros(len(keys), bool), graph=graph)
    calls = []
    def provider(_):
        calls.append('local')
        hits = final_hits if len(calls) >= 2 else ()
        depth = frozen(np.full((4, 4), -2, np.float32))
        return dict(source_id='depth-' + str(len(calls)), payload_revision=len(calls), time_s=stamp,
            episode_id='episode', gravity_transform=frozen(np.eye(4)), pose_c2w_cv=frozen(current),
            intrinsics_px=frozen([2., 2., 2., 2.]), coded_depth=depth, depth=depth,
            depth_encoding='native_surface_positive_free_-1_unknown_-2', hit_cell_ids=frozen(hits, np.int64),
            grid_origin=frozen(np.zeros(3)), grid_size=frozen(np.ones(3)), grid_dim=frozen(dim))
    value.local_observation_provider = provider
    def bind(snapshot, evidence, accepted, pin, now, context, *, slow):
        assert not slow
        value._goal_stage_context = dict(context, _effective_deadline_monotonic_s=102.9)
        value._context = dict(now=1.1, revision=1, manifest_sha256='map', commands=[],
            metadata=dict(episode_id='episode', estimator_instance_id='estimator', estimator_gauge_generation=3))
    value._bind_stage = bind  # Explicit CPU boundary fixture; authentication tested separately above.
    def paths(*_):
        calls.append('path')
        return [np.empty((0, 3)) if unknown_target else np.array([[0, 1, 1], [1, 1, 1]])], np.array([np.inf if unknown_target else 1.])
    value._native = SimpleNamespace(prepare=lambda *_: dict(data), paths=paths,
        query=lambda *_: pytest.fail('fast admission cannot query/support/associate'))
    value._native_route = lambda *_: [current.copy()] if no_motion else [target()]
    value._route_is_free = lambda _: True
    return value, calls, dict(request_id='request-new', anchor_id='sensor-new', reference_time_s=1.,
        epoch_monotonic_s=epoch, deadline_monotonic_s=110., dependency_identity=['episode', 'map-sha', 3],
        action_deadline_monotonic_s=102.9)


def test_fresh_admission_builds_new_short_action_and_jit_revalidates(monkeypatch):
    value, calls, request = admission_fixture(monkeypatch)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, batch())
    assert receipt['qualification']['admitted']
    assert receipt['room_choice']['selected_row'] == 0
    selected = receipt['rows'][0]
    assert selected['feasible'] and selected['final_jit_revalidation']
    assert selected['projection']['issued_execution_estimate_s'] <= .5
    assert calls.count('local') == 2 and calls.count('path') == 2
    assert receipt['native_query_count'] == 0
    assert value._choice_history == {} and value._consumed_commands == set()
    assert receipt['original_anchor_id'] == 'sensor-new'


@pytest.mark.parametrize('policy,expected_calls', [('compare3_v1',4),('first_feasible_v1',2)])
def test_admission_policy_actual_route_calls_and_final_jit(monkeypatch,policy,expected_calls):
    value,calls,request=admission_fixture(monkeypatch)
    value.goal_admission_policy=policy
    original=batch([proposal(gain=.9-index*.1,index=index)for index in range(4)])
    witness=copy.deepcopy(original)
    receipt,_,_=value.admit_goals(None,value._evidence,{},None,1.1,request,original)
    assert calls.count('path')==expected_calls and calls.count('local')==2
    row=receipt['rows'][receipt['room_choice']['selected_row']]
    assert row['final_jit_revalidation'] and row['feasible']
    assert original==witness and all('action'not in g for g in original['goals'])
    if policy=='compare3_v1':
        assert 'goal_admission_policy'not in receipt
        assert receipt['selection_policy']=='top3_class_then_gain_over_1_plus_actual_duration_v1'
    else:
        assert receipt['goal_admission_policy']=='first_feasible_v1'
        assert receipt['candidate_attempt_count']==receipt['comparison_feasible_count']==1
        assert receipt['final_jit_attempted']


def test_first_feasible_continues_infeasible_prefix_but_skips_later_comparison(monkeypatch):
    value,_,request=admission_fixture(monkeypatch);value.goal_admission_policy='first_feasible_v1'
    original=value._admission_route;seen=[]
    def route(candidate,*args,**kwargs):
        seen.append(candidate['position_id']);row=original(candidate,*args,**kwargs)
        if candidate['position_id']<2:row.update(feasible=False,rejection='injected_native_route_unavailable')
        return row
    value._admission_route=route
    receipt,_,_=value.admit_goals(None,value._evidence,{},None,1.1,request,
        batch([proposal(gain=1-index*.1,index=index)for index in range(5)]))
    assert seen==[0,1,2,2]
    assert receipt['candidate_attempt_count']==3 and receipt['comparison_feasible_count']==1
    assert receipt['rows'][2]['final_jit_revalidation']


@pytest.mark.parametrize('appended',[False,True])
@pytest.mark.parametrize('first_gain,keep_committed',[(1.,True),(2.,False)])
def test_first_feasible_checks_committed_by_id_and_preserves_switch_ratio(monkeypatch,appended,first_gain,keep_committed):
    value,_,request=admission_fixture(monkeypatch)
    value.goal_admission_policy='first_feasible_v1';value.goal_candidates='global'
    original=batch([proposal(gain=first_gain,index=0),proposal(gain=.9,index=1),proposal(gain=.8,index=2)])
    committed=goal.ranked_goals([proposal(gain=.8,index=2)])[0]
    value._committed_goal=copy.deepcopy(committed)
    if appended:original['goals']=[g for g in original['goals']if g['position_id']!=2]
    route=value._admission_route;seen=[]
    def traced(candidate,*args,**kwargs):
        seen.append(candidate['position_id']);return route(candidate,*args,**kwargs)
    value._admission_route=traced
    receipt,_,_=value.admit_goals(None,value._evidence,{},None,1.1,request,original)
    expected=2 if keep_committed else 0
    assert seen==[0,2,expected]
    selected=receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['position_id']==expected and selected['final_jit_revalidation']
    assert receipt['comparison_feasible_count']==2


def test_first_feasible_final_jit_failure_and_expiry_never_grant_action(monkeypatch):
    value,calls,request=admission_fixture(monkeypatch,final_hits=[np.ravel_multi_index((1,1,1),(4,3,3))])
    value.goal_admission_policy='first_feasible_v1'
    receipt,_,_=value.admit_goals(None,value._evidence,{},None,1.1,request,batch())
    assert receipt['room_choice']['selected_row']is None
    assert receipt['rows'][0]['final_jit_revalidation']and not receipt['rows'][0]['feasible']
    assert calls.count('local')==2
    value,calls,request=admission_fixture(monkeypatch);value.goal_admission_policy='first_feasible_v1'
    expired=batch();expired['expires_monotonic_s']=101.
    receipt,_,_=value.admit_goals(None,value._evidence,{},None,1.1,request,expired)
    assert receipt['room_choice']['selected_row']is None and 'path'not in calls
    assert receipt['goal_admission_policy']=='first_feasible_v1'
    with pytest.raises(ValueError,match='goal_admission_policy'):
        goal.GoalActionPlanner(goal_admission_policy='unsupported')


def test_new_local_hit_after_initial_route_vetoes_final_prefix(monkeypatch):
    hit = int(np.ravel_multi_index((1, 1, 1), (4, 3, 3)))
    value, calls, request = admission_fixture(monkeypatch, final_hits=[hit])
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, batch())
    assert receipt['room_choice']['selected_row'] is None
    assert receipt['rows'][0]['rejection'] == 'recent_local_hit_route_supercover'
    assert calls.count('local') == 2
    assert value._local_obstacle_ledger.cell_ids.tolist() == [hit]


@pytest.mark.parametrize('options', [dict(stamp=0., epoch=98.), dict(stamp=1.2), dict(unknown_target=True), dict(no_motion=True)])
def test_stale_future_unknown_and_no_motion_are_refused(monkeypatch, options):
    value, _, request = admission_fixture(monkeypatch, **options)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, batch())
    assert receipt['room_choice']['selected_row'] is None


def test_actual_deadline_cancellation_does_not_turn_old_goal_into_action(monkeypatch):
    value, _, request = admission_fixture(monkeypatch)
    request['cancel_check'] = lambda: (_ for _ in ()).throw(TimeoutError('original request expired'))
    with pytest.raises(TimeoutError, match='original request expired'):
        value.admit_goals(None, value._evidence, {}, None, 1.1, request, batch())
    assert value._goal_stage_context is None and value._choice_history == {}


def test_expected_goal_supply_rejection_is_a_pure_empty_receipt(monkeypatch):
    value = owner()
    def reject(*args, **kwargs):
        raise room._LocalObstacleRejected('native_original_pose_time_unqualified')
    monkeypatch.setattr(value, '_bind_stage', reject)
    receipt, _, _ = value.goal_catalog(None, SimpleNamespace(gravity_transform=np.eye(4)), {}, None, 1.1,
        dict(dependency_identity=['map']))
    assert not receipt['qualification']['admitted'] and receipt['goals'] == []
    assert receipt['proposal_grants_action_authority'] is False
    assert value._goal_stage_context is None


def test_prefix_is_bounded_by_remaining_episode_and_original_owner_setting_restored(monkeypatch):
    value, _, request = admission_fixture(monkeypatch)
    request['deadline_monotonic_s'] = 101.4
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, batch())
    assert receipt['room_choice']['selected_row'] == 0
    assert receipt['rows'][0]['projection']['max_execution_s'] == pytest.approx(.2)
    assert receipt['rows'][0]['projection']['issued_execution_estimate_s'] <= .2 + 1e-8
    assert value.max_execution_prefix_s == .5


def test_serialization_or_publication_refusal_rolls_back_provisional_goal_policy(monkeypatch):
    value = owner()
    def bind(*args, **kwargs):
        value._goal_stage_context = dict(_effective_deadline_monotonic_s=999999999.)
    monkeypatch.setattr(value, '_bind_stage', bind)
    def completed(*, goal_proposal=False):
        value._aliases['provisional'] = True
        value._consumed_commands.add('command-1')
        value._local_safety_receipt = {'independent_commit': True}
        return dict(qualification=dict(admitted=True), goals=[],
            room_choice=dict(receipt={})), {}, {}
    monkeypatch.setattr(value, '_catalog_impl', completed)
    context = dict(dependency_identity=['map'], defer_policy_commit=True)
    args = (None, SimpleNamespace(gravity_transform=np.eye(4)), {}, None, 1.1, context)
    value.goal_catalog(*args)
    with pytest.raises(RuntimeError, match='not finalized'):
        value.goal_catalog(*args)
    value.finish_goal_catalog(commit=False)
    assert not value._aliases and not value._consumed_commands
    assert value._local_safety_receipt == {'independent_commit': True}
    value.goal_catalog(*args)
    value.finish_goal_catalog(commit=True)
    assert value._aliases['provisional'] and value._consumed_commands == {'command-1'}


def test_integrity_error_during_admission_is_not_a_quiet_hover(monkeypatch):
    value, _, request = admission_fixture(monkeypatch)
    def broken(*args, **kwargs):
        raise ValueError('nonfinite pose / source binding integrity failure')
    value._bind_stage = broken
    with pytest.raises(ValueError, match='integrity'):
        value.admit_goals(None, value._evidence, {}, None, 1.1, request, batch())


def historical_fixture(monkeypatch, **options):
    value, calls, request = admission_fixture(monkeypatch, **options)
    value.goal_map_policy = 'historical_score_v1'
    old = batch()
    old['dependency_identity'] = ['episode', 'estimator', 3, 10, 'a'*64, 'b'*64, 'c'*64]
    request['dependency_identity'] = ['episode', 'estimator', 3, 11, 'd'*64, 'e'*64, 'c'*64]
    return value, calls, request, old


def test_cross_map_uses_current_component_not_old_topology_or_utility(monkeypatch):
    value, calls, request, old = historical_fixture(monkeypatch)
    old['topology'] = dict(frozen=True, regions=[])
    before = copy.deepcopy(old)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] == 0
    row = receipt['rows'][0]
    assert row['current_target_membership']['admitted'] and row['final_jit_revalidation']
    assert row['current_target_membership']['grants_historical_region_identity'] is False
    for item in (receipt, row):
        assert item['policy_credit_eligible'] is False
        assert item['goal_dependency_identity'] == before['dependency_identity']
        assert item['admission_dependency_identity'] == request['dependency_identity']
        assert item['gain_scope'] == 'historical_native_gain'
    assert row['gain'] == before['goals'][0]['gain'] and row['QG'] == before['goals'][0]['QG']
    assert receipt['native_query_count'] == 0 and calls.count('path') == calls.count('local') == 2
    assert old == before and value._goal_current_navigation is None


def test_default_exact_mode_still_rejects_cross_map_before_navigation(monkeypatch):
    value, calls, request, old = historical_fixture(monkeypatch)
    value.goal_map_policy = 'exact_map_v1'
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None
    assert 'goal_dependency_identity_changed' in receipt['qualification']['reason'] and not calls


def test_historical_same_map_preserves_original_topology_class_gate(monkeypatch):
    value, calls, request, old = historical_fixture(monkeypatch)
    request['dependency_identity'] = old['dependency_identity'].copy()
    old['topology'] = dict(frozen=True, regions=[])
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None
    assert 'current_place_ownership_unqualified' in receipt['qualification']['reason']
    assert calls == ['local']


@pytest.mark.parametrize('state', ['unknown', 'occupied', 'disconnected'])
def test_historical_target_must_be_current_observed_margin_in_entry_component(monkeypatch, state):
    value, calls, request, old = historical_fixture(monkeypatch, unknown_target=state=='unknown')
    original = value._native.prepare
    def prepare(*args):
        data = original(*args)
        if state == 'occupied':
            data['free'] = data['free'].copy(); data['margin'] = data['margin'].copy()
            data['occupied'] = data['occupied'].copy(); data['unexplored'] = data['unexplored'].copy()
            i = np.ravel_multi_index((1,1,1), (4,3,3))
            data['free'][i] = data['margin'][i] = data['unexplored'][i] = False
            data['occupied'][i] = True
        if state == 'disconnected':
            data['graph'] = {key:[edge for edge in edges if (key[0]==0)==(edge[0][0]==0)]
                for key,edges in data['graph'].items()}
        return data
    value._native.prepare = prepare
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None and 'path' not in calls
    assert receipt['rows'][0]['current_target_membership']['admitted'] is False
    assert receipt['rows'][0]['rejection'] == ('historical_goal_target_not_current_component' if state=='disconnected'
        else 'historical_goal_target_not_current_observed_margin')


def test_historical_current_membership_does_not_bypass_smoothed_route_failure(monkeypatch):
    value, calls, request, old = historical_fixture(monkeypatch)
    value._route_is_free = lambda _: False
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None and calls.count('path') == 1
    assert receipt['rows'][0]['current_target_membership']['admitted']
    assert receipt['rows'][0]['rejection'] == 'native smoothed route leaves free graph'


def test_historical_final_new_hit_still_vetoes_selected_route(monkeypatch):
    hit = int(np.ravel_multi_index((1,1,1), (4,3,3)))
    value, calls, request, old = historical_fixture(monkeypatch, final_hits=[hit])
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None and calls.count('local') == 2
    assert receipt['rows'][0]['rejection'] == 'recent_local_hit_route_supercover'
    assert receipt['rows'][0]['policy_credit_eligible'] is False


@pytest.mark.parametrize('options', [dict(stamp=0., epoch=98.), dict(stamp=1.2)])
def test_historical_mode_keeps_actual_stale_and_future_local_refusals(monkeypatch, options):
    value, calls, request, old = historical_fixture(monkeypatch, **options)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None and 'path' not in calls
    assert 'stale_or_future_local_observation' in receipt['qualification']['reason']


def test_historical_expiry_during_final_prepare_cannot_issue_old_goal(monkeypatch):
    value, calls, request, old = historical_fixture(monkeypatch)
    clock = [101.1]; monkeypatch.setattr(goal.time, 'monotonic', lambda: clock[0])
    old['expires_monotonic_s'] = 101.14
    original = value.local_observation_provider
    def provider(evidence):
        local = original(evidence)
        if calls.count('local') == 2: clock[0] = 101.15
        return local
    value.local_observation_provider = provider
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None
    assert 'expired_goal_batch_during_' in receipt['qualification']['reason']
    assert clock[0] < request['action_deadline_monotonic_s']
    assert value._goal_stage_context is None and old['expires_monotonic_s'] == 101.14


def test_historical_mode_does_not_swallow_unrelated_action_or_cancel_timeout(monkeypatch):
    value, _, request, old = historical_fixture(monkeypatch)
    request['cancel_check'] = lambda: (_ for _ in ()).throw(TimeoutError('original request cancelled'))
    with pytest.raises(TimeoutError, match='original request cancelled'):
        value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert value._goal_stage_context is None


def test_historical_target_membership_is_rechecked_after_final_refresh(monkeypatch):
    value, calls, request, old = historical_fixture(monkeypatch)
    original = value._native.prepare
    prepared = []
    def prepare(*args):
        data = original(*args); prepared.append(True)
        if len(prepared) == 2:
            data['margin'] = data['margin'].copy()
            data['margin'][np.ravel_multi_index((1,1,1),(4,3,3))] = False
        return data
    value._native.prepare = prepare
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, old)
    assert receipt['room_choice']['selected_row'] is None
    assert calls.count('path') == 1 and calls.count('local') == 2
    assert receipt['rows'][0]['final_jit_revalidation']
    assert receipt['rows'][0]['rejection'] == 'historical_goal_target_not_current_observed_margin'


@pytest.mark.parametrize('flag_owner', ['command', 'choice'])
def test_slow_catalog_never_imports_credit_suppressed_choice(monkeypatch, flag_owner):
    value = owner()
    monkeypatch.setattr(value, '_bind_stage', lambda *args, **kwargs: None)
    def catalog(*, goal_proposal=False):
        assert goal_proposal and .5 not in value._choice_history
        return dict(qualification=dict(admitted=True),goals=[],room_choice=dict(receipt={})), {}, {}
    monkeypatch.setattr(value, '_catalog_impl', catalog)
    command = dict(completed=True, action_id='verified-command', source_ref={'revision':1},
        source_start_s=.5, terminal_boundary_s=1., _goal_choice=proposal())
    (command if flag_owner=='command' else command['_goal_choice'])['policy_credit_eligible'] = False
    value.goal_catalog(None, SimpleNamespace(gravity_transform=np.eye(4)), {}, None, 1.1,
        dict(dependency_identity=['map'], completed_policy_commands=[command]))
    assert value._choice_history == {}


def test_unknown_map_policy_fails_at_planner_construction():
    with pytest.raises(ValueError, match='unknown goal map policy'):
        goal.GoalActionPlanner(goal_map_policy='typo')


def test_clearance_graph_prefers_cells_away_from_occupied_space():
    # 0.2 m cells; a wall of occupied cells at x = 0, free cells at x = 1..4.
    occupied = np.zeros((5, 1, 1), bool); occupied[0] = True
    clearance = goal.clearance_grid(occupied, (5, 1, 1), [.2, .2, .2])
    assert clearance[0, 0, 0] == 0. and np.isclose(clearance[1, 0, 0], .1) and np.isclose(clearance[4, 0, 0], .7)
    graph = {(1, 0, 0): [((2, 0, 0), .2)], (3, 0, 0): [((4, 0, 0), .2)], (2, 0, 0): [], (4, 0, 0): []}
    view = goal.ClearanceGraph(graph, clearance)
    near, far = view[(1, 0, 0)][0][1], view[(3, 0, 0)][0][1]
    assert near > far >= .2  # weights only grow; near the wall they grow most
    assert np.isclose(near, .2 * (1 + 3. * (.6 - .1) / .6))
    assert set(view) == set(graph) and (1, 0, 0) in view and len(view) == 4
    with pytest.raises(ValueError, match='route_clearance'):
        goal.GoalActionPlanner(route_clearance='medial')


def test_spread_frontier_proposals_span_the_region():
    keys = [(x, 0, 5) for x in range(21)]
    centers = np.array([[.2 * x + .1, .1, 1.1] for x in range(21)])
    nav = dict(keys=keys, lookup={k: i for i, k in enumerate(keys)}, centers=centers,
        margin=np.ones(21, bool), frontier=np.ones(21, bool))
    topology = dict(regions=[dict(region_id='A', cells=[list(k) for k in keys])], current_region_id='A',
        topology_stable=False)
    current = np.eye(4); current[:3, 3] = centers[0] + [0., 0., .001]
    def frontier_x(spread):
        slate = room.reserve_proposals(nav, topology, current, frontier_spread=spread)
        return sorted(row['xyz'][0] for row in slate['rows'] if row['priority_class'] == 'frontier')
    near, spread = frontier_x(False), frontier_x(True)
    assert spread == [.1, 1.1, 2.1, 4.1] or np.allclose(spread, [.1, 1.1, 2.1, 4.1])  # farthest-point reservations
    assert max(near) < 3.  # default: row-key order among frontier proposals
    # Default (nearest_v1) planner state and validation.
    with pytest.raises(ValueError, match='frontier_proposals'):
        goal.GoalActionPlanner(frontier_proposals='farthest')


def test_spread_frontier_proposals_skip_disconnected_cells():
    keys = [(x, 0, 5) for x in range(21)]
    centers = np.array([[.2 * x + .1, .1, 1.1] for x in range(21)])
    # Cells 0-10 are connected; 11-20 form a separate free component.
    graph = {k: [] for k in keys}
    for a, b in zip(keys, keys[1:]):
        if a[0] != 10:
            graph[a].append((b, .2)); graph[b].append((a, .2))
    nav = dict(keys=keys, lookup={k: i for i, k in enumerate(keys)}, centers=centers, graph=graph,
        margin=np.ones(21, bool), frontier=np.ones(21, bool), origin=np.zeros(3), size=np.full(3, .2),
        robot_space=None, occupied_all=np.zeros(21, bool))
    topology = dict(regions=[dict(region_id='A', cells=[list(k) for k in keys])], current_region_id='A',
        topology_stable=False)
    current = np.eye(4); current[:3, 3] = centers[0] + [0., 0., .001]
    slate = room.reserve_proposals(nav, topology, current, frontier_spread=True)
    frontier = [row['xyz'][0] for row in slate['rows'] if row['priority_class'] == 'frontier']
    assert frontier and max(frontier) < 2.2  # only the connected half (x <= 2.1)


@pytest.mark.parametrize('bad',[True,False,None,float('nan'),float('inf'),1.99,8.01,'8'])
def test_score_lifetime_invalid_bounds_reject_in_constructor_and_consumer(bad):
    with pytest.raises(ValueError,match='goal_score_lifetime_s'):
        goal.GoalActionPlanner(goal_map_policy='historical_score_v1',goal_score_lifetime_s=bad)
    with pytest.raises(ValueError,match='goal_score_lifetime_s'):
        goal.validate_goal_batch(batch(),['episode','map-sha',3],np.eye(4),101.1,goal_score_lifetime_s=bad)


def test_score_lifetime_requires_historical_and_explicit_matching_declaration():
    with pytest.raises(ValueError,match='historical_score'):
        goal.GoalActionPlanner(goal_score_lifetime_s=8.)
    identity=['episode','estimator',3,10,'a'*64,'b'*64,'c'*64]
    value=batch();value['dependency_identity']=identity;value['expires_monotonic_s']=108.9
    with pytest.raises(goal.GoalUnavailable,match='undeclared'):
        goal.validate_goal_batch(value,identity,np.eye(4),105.,map_policy='historical_score_v1',goal_score_lifetime_s=8.)
    value['goal_score_lifetime_s']=8.
    before=copy.deepcopy(value)
    assert goal.validate_goal_batch(value,identity,np.eye(4),105.,map_policy='historical_score_v1',goal_score_lifetime_s=8.)==value['goals']
    assert value==before
    # A legacy consumer must not accept a batch claiming an extended policy,
    # even if its episode-clipped actual expiry is less than two seconds.
    clipped=dict(value,expires_monotonic_s=102.)
    with pytest.raises(goal.GoalUnavailable,match='mismatch'):
        goal.validate_goal_batch(clipped,identity,np.eye(4),101.1,map_policy='historical_score_v1')
    with pytest.raises(goal.GoalUnavailable,match='mismatch'):
        goal.validate_goal_batch(value,identity,np.eye(4),101.1,map_policy='historical_score_v1',goal_score_lifetime_s=6.)
    for now in (108.9,109.):
        with pytest.raises(goal.GoalUnavailable,match='expired'):
            goal.validate_goal_batch(value,identity,np.eye(4),now,map_policy='historical_score_v1',goal_score_lifetime_s=8.)
    value['expires_monotonic_s']=109.
    with pytest.raises(goal.GoalUnavailable,match='extended'):
        goal.validate_goal_batch(value,identity,np.eye(4),105.,map_policy='historical_score_v1',goal_score_lifetime_s=8.)


def test_nondefault_score_lifetime_reaches_both_admission_checks_and_lineage(monkeypatch):
    value,calls,request,old=historical_fixture(monkeypatch)
    value.goal_score_lifetime_s=8.;old.update(goal_score_lifetime_s=8.,expires_monotonic_s=108.9)
    validate=goal.validate_goal_batch;kwargs_seen=[]
    def observed(*args,**kwargs):
        kwargs_seen.append(kwargs.copy());return validate(*args,**kwargs)
    monkeypatch.setattr(goal,'validate_goal_batch',observed)
    before=copy.deepcopy(old)
    receipt,_,_=value.admit_goals(None,value._evidence,{},None,1.1,request,old)
    assert len(kwargs_seen)==2 and all(k['goal_score_lifetime_s']==8. for k in kwargs_seen)
    assert receipt['goal_score_lifetime_s']==8.
    row=receipt['rows'][receipt['room_choice']['selected_row']]
    assert row['goal_score_lifetime_s']==8. and row['final_jit_revalidation']
    assert calls.count('path')==calls.count('local')==2 and old==before


def test_default_score_lifetime_keeps_original_validation_call_interface(monkeypatch):
    value,calls,request=admission_fixture(monkeypatch)
    validate=goal.validate_goal_batch;kwargs_seen=[]
    def observed(*args,**kwargs):
        kwargs_seen.append(kwargs.copy());return validate(*args,**kwargs)
    monkeypatch.setattr(goal,'validate_goal_batch',observed)
    receipt,_,_=value.admit_goals(None,value._evidence,{},None,1.1,request,batch())
    assert len(kwargs_seen)==2 and all('goal_score_lifetime_s' not in k for k in kwargs_seen)
    assert 'goal_score_lifetime_s' not in receipt
    assert all('goal_score_lifetime_s' not in row for row in receipt['rows'])


def replan_fixture(monkeypatch, refuse):
    """commitment_policy replan_v1: committed goal = position 2; ``refuse(position, clearance)`` decides refusals."""
    value, _, request = admission_fixture(monkeypatch)
    value.goal_admission_policy = 'first_feasible_v1'; value.goal_candidates = 'global'
    value.commitment_policy = 'replan_v1'
    # 1.0 < GOAL_SWITCH_RATIO * 0.8: a feasible committed goal is kept over the better-ranked one
    original = batch([proposal(gain=1., index=0), proposal(gain=.9, index=1), proposal(gain=.8, index=2)])
    value._committed_goal = copy.deepcopy(goal.ranked_goals([proposal(gain=.8, index=2)])[0])
    route = value._admission_route; seen = []
    def traced(candidate, *args, **kwargs):
        clearance = getattr(value, 'route_clearance', 'none') == 'clearance_cost_v1'
        seen.append((candidate['position_id'], clearance))
        value.route_clearance = 'none'  # the fixture has no clearance grid: same route, refusal decided below
        try:
            row = route(candidate, *args, **kwargs)
        finally:
            value.route_clearance = 'clearance_cost_v1' if clearance else 'none'
        if refuse(candidate['position_id'], clearance):
            row.update(feasible=False, rejection='recent_local_hit_route_supercover')
        return row
    value._admission_route = traced
    return value, request, original, seen


def test_replan_v1_keeps_the_commitment_with_a_clearance_route_to_the_same_goal(monkeypatch):
    value, request, original, seen = replan_fixture(monkeypatch, lambda position, clearance: position == 2 and not clearance)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    selected = receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['position_id'] == 2 and selected['feasible'] and selected['final_jit_revalidation']
    assert selected['commitment_replan'] == 'same_goal_clearance'
    assert (2, False) in seen and (2, True) in seen and seen[-1] == (2, True)  # final JIT on the clearance route
    assert value._committed_goal['position_id'] == 2 and getattr(value, 'route_clearance', 'none') == 'none'


def test_replan_v1_holds_the_commitment_then_releases_it(monkeypatch):
    value, request, original, seen = replan_fixture(monkeypatch, lambda position, clearance: position == 2 or clearance)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    assert receipt['room_choice']['selected_row'] is None          # hold: no new goal, the vehicle stops
    assert value._committed_goal is not None and value._commit_hold_started == 101.1
    value._commit_hold_started = 101.1 - goal.COMMIT_HOLD_S - .1   # the hold has expired
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, copy.deepcopy(original))
    selected = receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['position_id'] == 0 and value._committed_goal['position_id'] == 0


def test_commitment_policy_is_validated():
    with pytest.raises(ValueError, match='commitment_policy'):
        goal.GoalActionPlanner(commitment_policy='unsupported')
