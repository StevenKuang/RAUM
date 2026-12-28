"""Current-cell operational allowance, using actual ownership/ledger/native graph math."""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from raum.planning import room_planner as room
from raum.planning.metrics import PhaseRecorder
from raum.planning.goal_actions import GoalActionPlanner
from raum.policy import goal_actions as policy
from test_current_start_integration import native,header,cell,mask,pose,owner
from recipes import WORKING_RECIPE

ROOT=Path(__file__).resolve().parents[2]


def restrict(value,current=None,mode='current_cell_v1'):
    return room.restrict_start_allowance(value,header(),pose() if current is None else current,mode)


def test_legacy_returns_original_object_without_new_receipt():
    value=mask(cell(),cell((4,3,3)))
    assert restrict(value,mode='native_v1')==(value,None)
    result,receipt=restrict(None,mode='native_v1');assert result is None and receipt is None


def test_new_intersects_native_mask_without_free_credit_or_invented_root():
    original=mask(cell(),cell((4,3,3)),cell((3,4,3)));before=original.copy();original.flags.writeable=False
    result,receipt=restrict(original)
    assert result.dtype==np.bool_ and np.flatnonzero(result).tolist()==[cell()]
    assert result is not original and not np.shares_memory(result,original)
    np.testing.assert_array_equal(original,before)
    assert not receipt['observed_masks_mutated']
    absent,_=restrict(mask(cell((4,3,3))));assert not absent.any()


def ownership_fixture(module,*,bridge,mode):
    h=header();keys=np.indices(tuple(h['dim'])).reshape(3,-1).T;observed=mask(cell((5,3,3)),cell((6,3,3))) if bridge else mask(cell((4,3,3)),cell((5,3,3)))
    native_allowance=mask(cell(),cell((4,3,3)));effective,_=restrict(native_allowance,mode=mode)
    graph=module.VoxelGrpah(h['size'],h['dim'],keys);graph.update_graph(observed|effective)
    data=dict(keys=keys,centers=(keys+.5)*h['size'],origin=h['origin'],size=h['size'],free=observed,margin=observed.copy(),occupied=mask(),unexplored=~observed,frontier=mask(),robot_space=effective,graph=graph.dense_graph)
    return room.observed_navigation(data)


def test_unknown_current_connects_to_direct_observed_margin_without_observation_mutation(native):
    module,_=native;data=ownership_fixture(module,bridge=False,mode='current_cell_v1');before={k:data[k].copy() for k in ['raw','margin','occupied_all']}
    result=room.current_place_ownership(data,pose())
    assert result['admitted'] and result['entry_keys']==[[4,3,3]]
    assert result['allowance_is_observation'] is False and not data['raw'][cell()]
    for k,v in before.items():np.testing.assert_array_equal(data[k],v)


def test_unknown_intermediate_bridge_removed_by_policy_using_real_native_graph(native):
    module,_=native;old=ownership_fixture(module,bridge=True,mode='native_v1');new=ownership_fixture(module,bridge=True,mode='current_cell_v1')
    assert room.current_place_ownership(old,pose())['admitted']
    result=room.current_place_ownership(new,pose())
    assert not result['admitted'] and result['reason']=='camera_absent_native_graph'
    assert not new['robot_space'][cell((4,3,3))]


@pytest.mark.parametrize('obstruction',['occupied','local_hit'])
def test_existing_occupied_and_hit_rules_remain_without_typed_prior(obstruction):
    value=owner(enabled=False,hits=[cell()] if obstruction=='local_hit' else ())
    value.start_allowance_policy='current_cell_v1'
    occupied=mask(cell()) if obstruction=='occupied' else mask();allowance=mask(cell(),cell((4,3,3)))
    with pytest.raises(ValueError):value._prepare_local_obstacles(header(),pose(),allowance,occupied)


def test_only_existing_typed_current_start_prior_can_admit_occupied_hit_root():
    value=owner(enabled=True,hits=[cell(),cell((4,3,3))]);value.start_allowance_policy='current_cell_v1';occupied=mask(cell(),cell((4,3,3)))
    result=value._prepare_local_obstacles(header(),pose(),mask(cell(),cell((4,3,3))),occupied)
    assert np.flatnonzero(result).tolist()==[cell()] and value._current_start_prior.cell_id==cell()
    assert value._current_start_prior.receipt()['observed_free'] is False
    assert cell((4,3,3)) in value._local_obstacle_ledger.cell_ids


@pytest.fixture(params=['native_v1','current_cell_v1'])
def agent(tmp_path,request):
    from raum.agent import build
    opts=yaml.safe_load((ROOT/WORKING_RECIPE).read_text())['method_options'];opts.update(output_dir=str(tmp_path/'agent'),episode_id='test-episode',goal_candidates='global',goal_production_policy='ready_state_v1')
    if request.param!='native_v1':opts['start_allowance_policy']=request.param
    value=build(opts)
    try:yield value
    finally:value.close_streaming();value.close_planning()


def test_actual_fast_slow_option_boundaries_and_default_absence(agent,monkeypatch):
    seen=[]
    class Boundary(Exception):pass
    def constructor(**kwargs):seen.append(kwargs);raise Boundary
    monkeypatch.setattr(agent,'room_planner_type',constructor)
    with pytest.raises(Boundary):agent.planner_class()
    agent.planner=SimpleNamespace(speed=.35,yaw_rate=.5,pitch_rate=.5,close=lambda:None)
    monkeypatch.setattr(policy,'GoalActionPlanner',constructor)
    job=SimpleNamespace(payload=dict(snapshot=None,evidence=None,accepted={},local_observation=None,context={},pin=None))
    with pytest.raises(Boundary):agent._compute_goal_job(job)
    expected=getattr(agent,'start_allowance_policy','native_v1')
    for kwargs in seen:
        assert kwargs.get('start_allowance_policy','native_v1')==expected
        assert ('start_allowance_policy' in kwargs)==(expected!='native_v1')
    assert len(seen)==2


def test_invalid_and_remote_new_policy_rejected_before_owner_setup(tmp_path):
    from raum.agent import build
    with pytest.raises(ValueError):GoalActionPlanner(start_allowance_policy='guess')
    opts=yaml.safe_load((ROOT/WORKING_RECIPE).read_text())['method_options'];opts.update(output_dir=str(tmp_path/'agent'),episode_id='test-episode',goal_candidates='global',goal_production_policy='ready_state_v1',goal_process=True,start_allowance_policy='guess')
    with pytest.raises(ValueError,match='start_allowance'):build(opts)


def test_real_cached_boundary_uses_effective_mask_and_identity_in_both_roles(native):
    import torch
    from raum.planning import navigation_cache as cache
    module,make=native;source=make();identity=('episode','estimator',0,7,'a'*64)
    bundle=cache.prepare_navigation(source,source_identity=identity)
    source_rows=tuple((k,tuple(v)) for k,v in source.graph.dense_graph.items());events=[];records=[]
    for index,extras,role in [(200,[201],'fast_admission'),(200,[202],'goal_production'),(201,[200],'fast_admission')]:
        voxel=copy.copy(source);voxel.graph=copy.copy(source.graph)
        current=np.eye(4);current[:3,3]=source.voxel_centers[index].numpy()
        h=dict(bundle.header,dim=np.asarray(bundle.table.dimensions,dtype=np.int64))
        value=owner(enabled=False,h=h,current=current);value.start_allowance_policy='current_cell_v1'
        value._evidence.voxel_map=voxel;value._evidence.navigation_cache=bundle
        value._start_allowance_role=role;value._start_allowance_sink=events.append
        robot=np.zeros(len(source.voxel_lo),bool);robot[[index]+extras]=True
        value._planner=SimpleNamespace(get_robot_space=lambda v:torch.from_numpy(robot),
            fibonaccisphere=SimpleNamespace(points=np.ones((1,3)),fov_mask=np.ones((1,1),bool)))
        data=room.NativeBoundary().prepare(value,current)
        assert np.flatnonzero(data['robot_space']).tolist()==[index]
        observed=room.observed_navigation(data)
        assert not observed['raw'][200]
        records.append(value._local_safety_receipt['start_allowance'])
        if index==201:assert tuple(source.voxel_indices[200].numpy()) not in data['graph']
    assert records[0]['effective_allowance_identity']==records[1]['effective_allowance_identity']
    assert records[0]['effective_allowance_identity']!=records[2]['effective_allowance_identity']
    assert [e['role'] for e in events]==['fast_admission','goal_production','fast_admission']
    assert all(e['effective_allowance_count']==1 and e['observed_masks_mutated'] is False for e in events)
    assert tuple((k,tuple(v)) for k,v in source.graph.dense_graph.items())==source_rows
