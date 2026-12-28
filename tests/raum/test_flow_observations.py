"""CPU actual pre-BA hook/identity and bounded durable diagnostic contracts."""
import ast
import copy
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import torch

from raum.diagnostics.flow_observations import FlowObservations,record_tracking,close_flow_observations
from test_gaussian_mapping import methods

ROOT=Path(__file__).resolve().parents[2]


def resolver_method():
    path=ROOT/'src/raum/native/abi312_v1/native_terminal_worker.py'
    node=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='_flow_identity')
    scope=dict(os=os);exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope['_flow_identity']


def fixture(tmp_path,enabled=True,regular=False):
    slots=[11,73,91];registry={i:dict(source_id=f'stream:{i:06d}',time_s=i/10) for i in slots}
    dynamics=SimpleNamespace(source_lookup=registry,context=dict(input_source_index=91,
        input_source_id='stream:000091',input_time_s=9.1),observed=torch.tensor([False,True,True]),
        uncertainties=torch.zeros(3,2,3))
    video=SimpleNamespace(IMU_initialized=True,solver_stats=dict(inertial_ba_steps=1),
        kf_source_indices=slots,kf_stamps=[1.1,7.3,9.1],dynamics=dynamics,dynamics_geometry_generation=3,
        poses=torch.tensor([[.11,0,0,0,0,0,1],[.73,0,0,0,0,0,1],[.91,0,0,0,0,0,1.]]),
        disps=torch.ones(3,2,3),intrinsics=torch.tensor([[2.,3.,1.,.5]]*3),ht=16,wd=24)
    worker=SimpleNamespace(slam=SimpleNamespace(video=video),joint_publisher=SimpleNamespace(episode_id='episode'))
    video._flow_identity_provider=lambda pairs:resolver_method()(worker,pairs)
    video._flow_observer=FlowObservations(tmp_path/'flow') if enabled else None
    edges=4 if regular else 3
    coords=torch.arange(edges*12,dtype=torch.float32).reshape(1,edges,2,3,2)/10
    valid=torch.ones(1,edges,2,3,1);valid[0,1,0,0,0]=0  # real geometric mask is float
    delta=torch.full_like(coords,.25);raw_weight=torch.full_like(coords,.7)
    calls=[]
    video.reproject=lambda ii,jj:(coords.clone(),valid.clone())
    def ba(target,weight,*args,**kwargs):
        if enabled:
            assert video._flow_observer.count==int(video.IMU_initialized and video.solver_stats['inertial_ba_steps']>0)
        calls.append((target.clone(),weight.clone(),
            tuple(v.clone() if isinstance(v,torch.Tensor) else v for v in args),copy.deepcopy(kwargs)))
    video.cuda_ba=ba;video.inertial_ba=ba;video.upsample=lambda *args:None
    class Correlation:
        def view(self,mask):return self
        def __call__(self,coordinate):return torch.zeros(1,edges,1,2,3)
    def update(net,inp,corr,motn,ii,jj):
        return net.clone(),delta,raw_weight,torch.full((len(torch.unique(ii)),2,3),.1),torch.zeros(1)
    graph=SimpleNamespace(video=video,ii=torch.tensor([1,2,2,2] if regular else [2,2,2]),
        jj=torch.tensor([0,0,1,2] if regular else [0,1,2]),
        corr=Correlation(),coords0=torch.zeros(2,3,2),target=torch.zeros_like(coords),weight=torch.zeros_like(coords),
        net=torch.zeros(1,edges,1,2,3),inp=torch.zeros(1,edges,1,2,3),update_op=update,
        damping=torch.zeros(3,2,3),age=torch.zeros(edges,dtype=torch.long),
        ii_inac=torch.tensor([0]),jj_inac=torch.tensor([1]),
        target_inac=torch.full((1,1,2,3,2),50.),weight_inac=torch.full((1,1,2,3,2),.9))
    return graph,worker,coords,valid,delta,raw_weight,calls


def operands(coords,valid,delta,weight):
    return dict(coords1=coords[:,:2],valid=valid[:,:2],target=(coords+delta)[:,:2],
                delta=delta[:,:2],raw_weight=weight[:,:2])


def test_real_factor_graph_hook_keeps_disabled_and_enabled_ba_math_and_raw_operands(tmp_path):
    native=methods('factor_graph.py','FactorGraph',{'update'},dict(torch=torch,time=time))
    states=[]
    for enabled in (False,True):
        graph,worker,coords,valid,delta,raw,calls=fixture(tmp_path/str(enabled),enabled)
        before=[x.clone() for x in (coords,valid,delta,raw)]
        native.update(graph,tracking=True,disable_vision=True)
        assert len(calls)==1 and torch.equal(calls[0][0],coords+delta)
        assert not calls[0][1].any()  # existing disable_vision semantics unchanged
        assert all(torch.equal(x,y) for x,y in zip((coords,valid,delta,raw),before))
        states.append((graph.target.clone(),graph.weight.clone(),graph.age.clone()))
        if enabled:
            saved=torch.load(tmp_path/'True/flow/record-00000.pt',weights_only=True)
            assert torch.equal(saved['operands']['coords1'],coords[:,:2])
            assert torch.equal(saved['operands']['delta'],delta[:,:2])
            assert torch.equal(saved['operands']['raw_weight'],raw[:,:2])
            assert torch.equal(saved['operands']['target'],(coords+delta)[:,:2])
            assert torch.equal(saved['operands']['valid'],valid[:,:2])
            assert saved['operands']['valid'].dtype==torch.float32
    assert all(torch.equal(x,y) for x,y in zip(*states))


def test_actual_resolver_binds_culled_slots_and_only_strict_past_edges(tmp_path):
    graph,worker,coords,valid,delta,raw,_=fixture(tmp_path)
    record_tracking(graph,coords,valid,coords+delta,delta,raw)
    record_tracking(graph,coords,valid,coords+delta,delta,raw)
    recorder=graph.video._flow_observer
    assert recorder.count==1 and recorder.skips['already_observed_newest_source']==1
    saved=torch.load(recorder.directory/'record-00000.pt',weights_only=True)
    identity=saved['identity']
    assert identity['newest_source_id']=='stream:000091'
    assert [(e['source']['source_index'],e['target']['source_index']) for e in identity['edges']]==[(91,11),(91,73)]
    assert identity['operand_slots']==[0,1,2] and identity['feature_grid']==[2,3]
    assert identity['prepared_image_size']==[16,24]
    assert torch.equal(saved['operands']['source_poses'],graph.video.poses)
    graph.video.dynamics.source_lookup[91]['time_s']=9.2
    assert resolver_method()(worker,[(2,0)]) is None
    with pytest.raises(ValueError,match='source identity'):record_tracking(graph,coords,valid,coords+delta,delta,raw)
    assert recorder.failed and not (recorder.directory/'complete.json').exists()


@pytest.mark.parametrize('failure',['missing_identity','bad_shape'])
def test_bad_identity_or_operand_shape_aborts_without_completion(tmp_path,failure):
    graph,worker,coords,valid,delta,raw,_=fixture(tmp_path)
    identity=resolver_method()(worker,[(2,0),(2,1)])
    data=operands(coords,valid,delta,raw)
    if failure=='missing_identity':identity['episode_id']=None
    else:data['raw_weight']=raw[:,:1]
    recorder=graph.video._flow_observer
    with pytest.raises(ValueError):recorder.observe(identity,data)
    with pytest.raises(RuntimeError):recorder.finish()
    assert (recorder.directory/'failed.json').exists() and not (recorder.directory/'complete.json').exists()


@pytest.mark.parametrize('limit',['records','bytes'])
def test_caps_publish_partial_population_never_full_capture_claim(tmp_path,limit):
    graph,worker,coords,valid,delta,raw,_=fixture(tmp_path/'input')
    recorder=FlowObservations(tmp_path/'limited',max_records=1,max_bytes=1 if limit=='bytes' else 100000)
    identity=resolver_method()(worker,[(2,0),(2,1)]);data=operands(coords,valid,delta,raw)
    recorder.observe(identity,data)
    if limit=='records':
        graph.video.kf_source_indices[2]=93;graph.video.kf_stamps[2]=9.3
        graph.video.dynamics.source_lookup[93]=dict(source_id='stream:000093',time_s=9.3)
        graph.video.dynamics.context=dict(input_source_index=93,input_source_id='stream:000093',input_time_s=9.3)
        assert recorder.observe(resolver_method()(worker,[(2,0),(2,1)]),data) is False
    receipt=recorder.finish()
    assert receipt['partial'] and receipt['qualified_capture_claim'] is False
    assert receipt['records']==(1 if limit=='records' else 0)
    assert not list(recorder.directory.glob('*.pending'))


def test_original_native_close_must_succeed_before_sealing(tmp_path):
    graph,worker,*_=fixture(tmp_path)
    recorder=graph.video._flow_observer
    with pytest.raises(RuntimeError,match='unsuccessful native close'):
        close_flow_observations(SimpleNamespace(failed=True),recorder,
            lambda request:dict(closed=True,final_optimization=False),{})
    assert recorder.failed and (recorder.directory/'failed.json').exists()
    assert not (recorder.directory/'complete.json').exists()


def test_finish_io_failure_never_leaves_a_success_completion_marker(tmp_path,monkeypatch):
    graph,worker,coords,valid,delta,raw,_=fixture(tmp_path)
    recorder=graph.video._flow_observer
    recorder.observe(resolver_method()(worker,[(2,0),(2,1)]),operands(coords,valid,delta,raw))
    def failed_fsync(fd):raise OSError('injected completion fsync failure')
    monkeypatch.setattr(os,'fsync',failed_fsync)
    with pytest.raises(OSError,match='completion fsync'):
        close_flow_observations(SimpleNamespace(failed=False),recorder,
            lambda request:dict(closed=True,final_optimization=False),{})
    assert (recorder.directory/'failed.json').exists()
    assert not (recorder.directory/'complete.json').exists()


def test_actual_hook_bounds_six_available_past_edges_to_four(tmp_path):
    graph,worker,coords,valid,delta,raw,_=fixture(tmp_path)
    video=graph.video;indices=[11,21,31,41,51,61,91]
    video.kf_source_indices=indices;video.kf_stamps=[v/10 for v in indices]
    video.dynamics.source_lookup={v:dict(source_id=f'stream:{v:06d}',time_s=v/10) for v in indices}
    video.poses=torch.zeros(7,7);video.poses[:,6]=1.
    video.disps=torch.ones(7,2,3);video.intrinsics=torch.tensor([[2.,3.,1.,.5]]*7)
    video.dynamics.observed=torch.ones(7,dtype=torch.bool);video.dynamics.uncertainties=torch.zeros(7,2,3)
    graph.ii=torch.full((6,),6);graph.jj=torch.arange(6)
    coords=torch.zeros(1,6,2,3,2);delta=torch.full_like(coords,.25);raw=torch.ones_like(coords)
    record_tracking(graph,coords,torch.ones(1,6,2,3,1),coords+delta,delta,raw)
    saved=torch.load(video._flow_observer.directory/'record-00000.pt',weights_only=True)
    assert len(saved['identity']['edges'])==saved['operands']['coords1'].shape[1]==4
    assert saved['identity']['operand_slots']==[0,1,2,3,6]


def test_regular_inertial_update_observes_correct_active_rows_without_changing_inactive_ba(tmp_path):
    native=methods('factor_graph.py','FactorGraph',{'update'},dict(torch=torch,time=time))
    results=[]
    for enabled in (False,True):
        graph,worker,coords,valid,delta,raw,calls=fixture(tmp_path/str(enabled),enabled,regular=True)
        original=[v.clone() for v in (coords,valid,delta,raw,graph.target_inac,graph.weight_inac)]
        native.update(graph,tracking=False,inertial=True,use_inactive=True)
        assert len(calls)==1
        target,weight,args,kwargs=calls[0]
        assert target.shape[1]==weight.shape[1]==5  # inactive factor plus all four actual RNN factors
        assert torch.equal(target[:,:1],graph.target_inac) and torch.equal(weight[:,:1],graph.weight_inac)
        assert torch.equal(target[:,1:],coords+delta) and torch.equal(weight[:,1:],raw)
        assert all(torch.equal(a,b) for a,b in zip(original,(coords,valid,delta,raw,graph.target_inac,graph.weight_inac)))
        results.append(calls[0])
        if enabled:
            saved=torch.load(graph.video._flow_observer.directory/'record-00000.pt',weights_only=True)
            # Row zero belongs to the older source73. Newest-source rows are
            # one/two, while row three is a self edge and must be excluded.
            assert torch.equal(saved['operands']['coords1'],coords[:,[1,2]])
            assert torch.equal(saved['operands']['target'],(coords+delta)[:,[1,2]])
            assert torch.equal(saved['operands']['delta'],delta[:,[1,2]])
            assert torch.equal(saved['operands']['raw_weight'],raw[:,[1,2]])
            assert torch.equal(saved['operands']['valid'],valid[:,[1,2]])
            assert [(e['source']['source_index'],e['target']['source_index']) for e in saved['identity']['edges']]==[(91,11),(91,73)]
            assert saved['identity']['update_flags']==dict(tracking=False,inertial=True,disable_vision=False)
    for a,b in zip(results[0][:2],results[1][:2]):assert torch.equal(a,b)
    for a,b in zip(results[0][2],results[1][2]):
        assert torch.equal(a,b) if isinstance(a,torch.Tensor) else a==b
    assert results[0][3]==results[1][3]


def test_tracking_flag_true_before_metric_only_records_explicit_skip(tmp_path):
    native=methods('factor_graph.py','FactorGraph',{'update'},dict(torch=torch,time=time))
    graph,worker,coords,valid,delta,raw,calls=fixture(tmp_path)
    graph.video.IMU_initialized=False;graph.video.solver_stats['inertial_ba_steps']=0
    native.update(graph,tracking=True)
    recorder=graph.video._flow_observer
    assert len(calls)==1 and recorder.count==0
    assert recorder.skips['nonmetric_generation']==1
    assert not list(recorder.directory.glob('record-*.pt'))
    receipt=recorder.finish()
    assert receipt['partial'] and receipt['qualified_capture_claim'] is False
