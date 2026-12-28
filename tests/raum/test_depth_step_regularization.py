"""Execute the actual inertial method on CPU; native calls are operand stand-ins."""
import ast
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

FORK=Path(__file__).resolve().parents[2]/'native'
spec=importlib.util.spec_from_file_location('depth_step_postmetric',FORK/'native_post_metric.py')
pm=importlib.util.module_from_spec(spec);sys.modules[spec.name]=pm;spec.loader.exec_module(pm)
tree=ast.parse((FORK/'estimator/depth_video.py').read_text())
method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='inertial_ba')


class Pose:
    def __init__(self,data):self.data=data
    def inv(self):return self
    def __mul__(self,other):return Pose(self.data+other.data)
    def __getitem__(self,index):return Pose(self.data[index])


def fixture(monkeypatch,*,active=True,owner=True,disabled=False,path='regular_update',configured=True):
    monkeypatch.setitem(sys.modules,'native_post_metric',pm)
    video=NS(args=NS() if owner is None else NS(online_surface_only=owner),
        IMU_initialized=active,solver_stats={'inertial_ba_steps':8 if active else 0},
        disable_mono=disabled,mono_depth_alpha=.01,fix_bias_after_init=False,
        counter=NS(value=5),kf_source_indices={i:(i+1)*10 for i in range(5)},
        kf_stamps={i:float(i+1) for i in range(5)},tstamp=torch.tensor([10.,20.,30.,40.,50.,0.,0.,0.]),
        _activebench_postmetric_episode_id='step-test',
        poses=torch.zeros(8,7),disps=torch.ones(8,2,2),intrinsics=torch.ones(8,4),
        velos_w=torch.zeros(8,3),biass_w=torch.zeros(8,6),dscales=torch.ones(8,2,2),
        disps_prior=(torch.arange(32)%3).reshape(8,2,2).float(),
        Tcb=Pose(torch.zeros(1,1,7)),Rwg=np.eye(3),
        preints={(i,i+1):NS(info2=[1.]) for i in range(4)},dynamics=None,get_lock=nullcontext)
    proof=dict(revision=7,manifest_sha256='a'*64,input_source_index=45,input_time_s=4.5,
        metric_initialized=True,finite_state_status=True,inertial_ba_steps=8,
        episode_id='step-test',native_child_pid=os.getpid()) if active else None
    settings=pm.Settings('completed_balanced_v1','post_metric_completed_1s_v1',1.) if configured else None
    pm.begin_track(video,settings,50,5.,proof)
    if configured:
        pm.motion_threshold(video,50,5.)
        pm.record_admission(video,50,5.,dict(input_source_index=50,input_time_s=5.),1.)
        pm.note_frontend(video,path)
    return video


def run(video,eta=None,ii=None,*,itrs=2,use_mono=True):
    ii=torch.tensor([0,4]) if ii is None else ii
    jj=torch.tensor([4,0]);eta=torch.full((4,2,2),1e-7) if eta is None else eta
    native=[];mono=[]
    def solve(*args):
        native.append(args)
        args[0].add_(.001);args[1].add_(.001)
        return torch.zeros(3,15)
    def jdsa(*args,**kwargs):
        mono.append(args)
        return args[4]+.01,args[7],None
    factors=lambda *a,**kw:[torch.ones(1,1,1)]*7
    def arange(*a,**kw):
        kw.pop('device',None);return torch.arange(*a,**kw)
    ns=dict(torch=NS(arange=arange,tensor=lambda a,**kw:torch.tensor(a,dtype=kw.get('dtype')),
        cat=torch.cat,unique=torch.unique,isfinite=torch.isfinite,long=torch.long,float=torch.float),
        np=np,SE3=Pose,lietorch=NS(SE3=Pose),raum_backends=NS(inertial_ba=solve),JDSA=jdsa,
        _get_preint_factors=factors,get_bias_factors_cuda=lambda *a,**kw:factors()[:6],
        get_bias_prior_factors_cuda=lambda *a,**kw:factors()[:2],
        velo_retr=lambda value,*a:value,bias_retr=lambda value,*a:value)
    exec(compile(ast.Module(body=[method],type_ignores=[]),'actual_depth_video_inertial_ba','exec'),ns)
    ns['inertial_ba'](video,torch.ones(2,2,2,2),torch.ones(2,2,2,2),eta,ii,jj,
        t0=2,t1=5,itrs=itrs,use_mono=use_mono)
    return eta,native,mono


def test_native_union_separate_eta_reused_and_jdsa_original(monkeypatch):
    video=fixture(monkeypatch);eta,native,mono=run(video)
    assert len(native)==2 and len(mono)==1
    kx=torch.tensor([0,2,3,4])  # Includes slots absent from noncontiguous ii.
    expected=eta+.01*(video.disps_prior[kx]>0)
    assert native[0][10] is native[1][10] and native[0][10] is not eta
    torch.testing.assert_close(native[0][10],expected,rtol=0,atol=0)
    assert mono[0][2] is eta
    torch.testing.assert_close(eta,torch.full_like(eta,1e-7),rtol=0,atol=0)
    rows=pm._state(video)['depth_step_regularization'];assert len(rows)==1
    row=rows[0]
    assert row['native_union_slots']==[0,2,3,4] and row['eta_shape']==[4,2,2]
    assert row['input_source_index']==50 and row['input_time_s']==5.
    assert row['inertial_ba_steps_before']==8 and row['itrs']==2 and row['use_mono'] is True
    assert row['positive_prior_pixel_count']==int((video.disps_prior[kx]>0).sum())
    assert row['prior_pixel_count']==16 and row['slot_sources'][1]==dict(slot=2,source_index=30,time_s=3.)
    # Existing publication carries the exact list without aliasing mutable state.
    for phase,index,use in [('first',0,False),('first',2,True),('second',0,True)]:
        pm.record_regular(video,phase,index,['inertial'],use,8)
    pm.note_culling(video,False)
    report=pm.finish_track(video);assert report['depth_step_regularization']==rows
    rows[0]['alpha']=9.;assert report['depth_step_regularization'][0]['alpha']==.01


@pytest.mark.parametrize('options',[{'owner':False},{'owner':None},{'active':False},
    {'disabled':True},{'path':'visual_initialization'},{'configured':False}])
def test_inactive_path_passes_original_eta_without_new_tensor_work(monkeypatch,options):
    video=fixture(monkeypatch,**options)
    # Invalid candidate-only fields must never be touched on inactive paths.
    video.mono_depth_alpha=float('nan');video.disps_prior.fill_(-1)
    eta,native,mono=run(video)
    assert all(args[10] is eta for args in native)
    if mono:assert mono[0][2] is eta
    state=pm._state(video)
    assert state is None or not state.get('depth_step_regularization')


def test_zero_prior_preserves_pixel_eta_and_multiple_calls_do_not_accumulate(monkeypatch):
    video=fixture(monkeypatch);video.disps_prior.zero_()
    eta,native,_=run(video,itrs=3,use_mono=False)
    assert len(native)==3 and all(args[10] is native[0][10] for args in native)
    torch.testing.assert_close(native[0][10],eta,rtol=0,atol=0)
    _,again,_=run(video,eta,use_mono=False)
    torch.testing.assert_close(again[0][10],eta,rtol=0,atol=0)
    rows=pm._state(video)['depth_step_regularization']
    assert [r['inertial_ba_steps_before'] for r in rows]==[8,11]
    assert all(r['positive_prior_pixel_count']==0 for r in rows)


@pytest.mark.parametrize('bad',['source','stamp','native_slot','proof','prior_negative','prior_nan',
    'eta_negative','eta_nan','shape','alpha_zero','alpha_nan','index','call_bound'])
def test_malformed_active_operands_fail_before_native(monkeypatch,bad):
    video=fixture(monkeypatch);eta=torch.full((4,2,2),1e-7);ii=torch.tensor([0,4])
    if bad=='source':video.kf_source_indices[4]=51
    if bad=='stamp':video.kf_stamps[4]=5.1
    if bad=='native_slot':video.tstamp[2]=999
    if bad=='proof':video._activebench_postmetric_execution['seal']['active']=False
    if bad=='prior_negative':video.disps_prior[2,0,0]=-1
    if bad=='prior_nan':video.disps_prior[2,0,0]=float('nan')
    if bad=='eta_negative':eta[0,0,0]=-1
    if bad=='eta_nan':eta[0,0,0]=float('nan')
    if bad=='shape':eta=eta[:2]
    if bad=='alpha_zero':video.mono_depth_alpha=0.
    if bad=='alpha_nan':video.mono_depth_alpha=float('nan')
    if bad=='index':ii=torch.tensor([-1,4])
    if bad=='call_bound':pm._state(video)['depth_step_regularization']=[{}]*6
    poses=video.poses.clone();disps=video.disps.clone()
    with pytest.raises(ValueError):run(video,eta,ii)
    torch.testing.assert_close(video.poses,poses,rtol=0,atol=0)
    torch.testing.assert_close(video.disps,disps,rtol=0,atol=0)
    assert video.solver_stats['inertial_ba_steps']==8
