"""CPU parity for unused supervision; no native-render or online fidelity claim."""
import ast
import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

import test_gaussian_mapping as gm
from test_gaussian_mapping import maintained_cpu_publication_helpers


TREE=ast.parse((gm.ROOT/'gs_backend.py').read_text())
HELPER=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=='surface_supervision_positions')
SCOPE={};exec(compile(ast.Module(body=[HELPER],type_ignores=[]),'actual_surface_supervision','exec'),SCOPE)
required=SCOPE['surface_supervision_positions']


@pytest.fixture(autouse=True)
def actual_helper_and_camera(monkeypatch):
    # Import/physical-device boundaries only: execute the genuine keyframe view on CPU.
    monkeypatch.syspath_prepend(str(gm.ROOT))
    from util.keyframe_view import KeyframeView
    class CpuKeyframeView(KeyframeView):
        def __init__(self,*a,**kw):super().__init__(*a,device='cpu',**kw)
    monkeypatch.setitem(gm.native._process_shared_surface.__globals__,'KeyframeView',CpuKeyframeView)
    monkeypatch.setitem(gm.native._process_shared_surface.__globals__,'surface_supervision_positions',required)
    monkeypatch.setitem(sys.modules,'gs_backend',NS(surface_supervision_positions=required))


def tracker(policy,*,removed=False,empty=False):
    owner,packets,ids=gm.history_tracker()
    owner.gs.surface_supervision_policy=policy
    owner.gs._surface_poses={i:gm.poses(1)[0] for i in ids}
    if removed:owner.gs._surface_poses[777]=gm.poses(1)[0]
    owner.gs.gaussians=gm.Model()
    if empty:owner.gs.gaussians.prune_points(torch.ones(2,dtype=torch.bool))
    # Exercise full rotations, not translation-only view parity.
    owner.video.poses[3,3:7]=torch.tensor([math.sin(.3),0.,0.,math.cos(.3)])
    return owner,packets,ids


def apply(data,policy,*,counts=None,removed=False,empty=False):
    owner=gm.backend();owner.online_surface_only=True;owner.surface_supervision_policy=policy
    ids=data['tstamp'].long().tolist();owner._surface_seeded=set(ids[:6])
    owner._surface_poses={i:gm.poses(1)[0] for i in ids}
    if removed:
        owner._surface_poses[777]=gm.poses(1)[0]
        owner.gaussians.unique_kfIDs[:]=777  # Actual reconciliation prunes the whole map.
    if empty:owner.gaussians.prune_points(torch.ones(2,dtype=torch.bool))
    owner.admitted=[];owner.consumed=[]
    def camera(view):
        return (view.uid,view.original_image.clone(),view.depth.clone(),view.normal.clone(),
            view.static_weight.clone(),view.R.clone(),view.T.clone(),view.projection_matrix.clone(),
            torch.as_tensor(view.fx).clone(),torch.as_tensor(view.fy).clone(),view.rotation_delta.clone(),view.exposure_log_gain.clone())
    def seed(source,view,**kwargs):
        owner.admitted.append((source,camera(view),kwargs['init']))
        count=1 if counts is None else counts.get(source,0)
        if count and not len(owner.gaussians.get_xyz):
            owner.gaussians=gm.Model();owner.gaussians.unique_kfIDs[:]=source
        return count
    def mapping(window,iters,**kwargs):
        owner.training.append((list(window),iters,kwargs))
        owner.consumed.append([camera(owner.viewpoints[i]) for i in window]);owner.iteration_count+=iters
    owner.add_next_kf=seed;owner.map=mapping
    owner.process_track_data(data)
    return owner


@pytest.mark.parametrize('positions,counts,removed,empty',[
    (list(range(8)),None,False,False),
    (list(range(7)),{},False,False),
    ([],None,False,False),
    (list(range(7)),None,True,False),
    (list(range(7)),None,False,True)])
def test_real_used_camera_seed_pose_and_rng_parity(positions,counts,removed,empty):
    payloads=[];owners=[];rng=[]
    for policy in ['candidate_union_v1','unseeded_window_v1']:
        torch.manual_seed(33);np.random.seed(33)
        t,packets,_=tracker(policy,removed=removed,empty=empty)
        gm.call(t,torch.tensor(positions,dtype=torch.long));data=packets[0]
        payloads.append(data);owners.append(apply(data,policy,counts=counts,removed=removed,empty=empty))
        rng.append((torch.get_rng_state().clone(),np.random.get_state()))
    a,b=owners
    for key in ['admitted','training','consumed']:gm.assert_nested_equal(getattr(a,key),getattr(b,key))
    assert a._surface_seeded==b._surface_seeded and a.current_window==b.current_window
    assert a.iteration_count==b.iteration_count and torch.equal(a.gaussians.get_xyz,b.gaussians.get_xyz)
    for key in a._surface_poses:assert torch.equal(a._surface_poses[key],b._surface_poses[key])
    assert torch.equal(rng[0][0],rng[1][0])
    assert np.array_equal(rng[0][1][1],rng[1][1][1]) and rng[0][1][2:]==rng[1][1][2:]
    for key in ['tstamp','poses','intrinsics','seed_source_indices','source_ids','source_times_s',
                'depth_valid_pixel_counts','depth_unknown_pixel_counts','native_context']:
        gm.assert_nested_equal(payloads[0][key],payloads[1][key])
    diag=b._surface_metadata['surface_supervision']
    assert diag['effective_count']==len(payloads[1]['supervision_source_positions'])
    if removed or empty:
        assert diag['fallback_reason']==('source_removed' if removed else 'empty_model')
        assert diag['effective_count']==diag['original_count']
    elif positions:
        assert diag['eligible'] and diag['effective_count']<diag['original_count']


def test_empty_seed_retry_and_window_rollover_keep_original_candidate_order():
    for counts in ({},None):
        packets=[]
        for policy in ['candidate_union_v1','unseeded_window_v1']:
            t,p,_=tracker(policy);gm.call(t,torch.tensor(list(range(8))));packets.append(p[0])
        a=apply(packets[0],'candidate_union_v1',counts=counts)
        b=apply(packets[1],'unseeded_window_v1',counts=counts)
        assert [s for s,_,_ in a.admitted]==[47,3]==[s for s,_,_ in b.admitted]
        gm.assert_nested_equal(a.consumed,b.consumed)
        assert a.current_window==([20,4,65,8] if counts=={} else [65,8,47,3])


def test_backend_rederives_positions_before_any_mutation():
    t,p,_=tracker('unseeded_window_v1');gm.call(t,torch.tensor(list(range(8))))
    data=p[0];data['supervision_source_positions']=torch.arange(8)
    owner=gm.backend();owner.surface_supervision_policy='unseeded_window_v1';owner.online_surface_only=True
    owner._surface_seeded=set(t.gs._surface_seeded);owner._surface_poses=dict(t.gs._surface_poses)
    owner._reconcile_surface=lambda *a:pytest.fail('malformed payload mutated map')
    with pytest.raises(ValueError,match='exactly cover'):owner.process_track_data(data)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-.1,np.nextafter(np.float32(0),np.float32(1))])
def test_full_unused_disparity_still_rejects_bad_value_and_overflow(bad):
    owner,packets,_=tracker('unseeded_window_v1');owner.video.disps_up[8,0,0]=float(bad)
    with pytest.raises(FloatingPointError):gm.call(owner,torch.tensor(list(range(7))))
    assert not packets


def test_final_uses_original_all_inventory_and_policy_is_strict():
    positions,diag=required([1,2,3],{1},{1,2},set(),True,2,policy='unseeded_window_v1',online=True,final=True)
    assert positions==[0,1,2] and diag['fallback_reason']=='final_transaction'
    for ids,candidates in [([1,1],{1}),([1,2],{3})]:
        with pytest.raises(ValueError):required(ids,candidates,set(),set(),True,2,policy='unseeded_window_v1',online=True)
    cls=next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='GSBackEnd')
    init=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'))
    stop=next(i for i,n in enumerate(init.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='args' for t in n.targets))
    init.body=init.body[1:stop+1];scope={};exec(compile(ast.Module(body=[init],type_ignores=[]),'actual_ctor_prefix','exec'),scope)
    validator=gm.methods('gs_backend.py','GSBackEnd',{'validate_online_surface_owner'},{}).validate_online_surface_owner
    for policy in ['unknown','unseeded_window_v1']:
        owner=NS(validate_online_surface_owner=validator)
        with pytest.raises(ValueError):scope['__init__'](owner,{'Mapping':{'surface_supervision_policy':policy}},None,None)


def test_actual_weights_upsampling_is_independent_per_selected_view():
    tree=ast.parse((gm.ROOT/'dynamics.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DynamicUncertainty')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='weights')
    convert=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='static_weight')
    scope=dict(torch=torch,F=torch.nn.functional)
    exec(compile(ast.Module(body=[convert,method],type_ignores=[]),'actual_uncertainty_weights','exec'),scope)
    owner=NS(config={},uncertainties=torch.arange(9*6,dtype=torch.float).reshape(9,2,3)/60,
        observed=torch.tensor([True,False,True]*3))
    selected=torch.tensor([2,3,4,5,6,7]);old=torch.arange(8)
    full=scope['weights'](owner,old,mapping=True,upsample=(8,12))
    subset=scope['weights'](owner,selected,mapping=True,upsample=(8,12))
    assert torch.equal(full[selected],subset)


def test_candidate_noop_preserves_surface_without_repreparing():
    owner,packets,_=gm.online_transaction_owner();owner.gs.surface_supervision_policy='unseeded_window_v1'
    gm.call(owner,torch.tensor([],dtype=torch.long))
    metadata=owner.gs._surface_metadata;revision=owner.gs._surface_revision;steps=owner.gs.iteration_count
    gm.call(owner,torch.tensor([],dtype=torch.long))
    assert len(packets)==1 and owner.gs._surface_metadata is metadata
    assert owner.gs._surface_revision==revision and owner.gs.iteration_count==steps


def test_actual_empty_seed_retry_then_window_rollover():
    results=[]
    for policy in ['candidate_union_v1','unseeded_window_v1']:
        t,packets,_=tracker(policy);positions=torch.arange(8)
        gm.call(t,positions);counts={};state=apply(packets[0],policy,counts=counts)
        state.live_preview=False;counts.update({47:1,3:1});t.gs=state
        gm.call(t,positions)
        assert [s for s,_,_ in state.admitted]==[47,3,47,3]
        assert state.current_window==[65,8,47,3]
        results.append((state.admitted,state.consumed,state.training))
    gm.assert_nested_equal(*results)
