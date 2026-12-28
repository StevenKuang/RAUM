"""Actual inertial_ba AST: three factor coefficient boundaries, no CUDA solve."""
import ast
from dataclasses import asdict
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_depth_step_regularization import fixture as raw_fixture,pm,Pose,method


def fixture(monkeypatch,multiplier=100.,active=True,owner=True,path='regular_update',proof=True):
    video=raw_fixture(monkeypatch,active=active,owner=owner,configured=False)
    previous=dict(revision=7,manifest_sha256='a'*64,input_source_index=45,input_time_s=4.5,
        metric_initialized=active,finite_state_status=True,inertial_ba_steps=video.solver_stats['inertial_ba_steps'],
        episode_id='step-test',native_child_pid=os.getpid()) if proof else None
    pm.begin_track(video,pm.Settings('completed_full_v1','post_metric_completed_1s_v1',1.,'legacy_v1',multiplier),50,5.,previous)
    pm.motion_threshold(video,50,5.);pm.record_admission(video,50,5.,dict(input_source_index=50,input_time_s=5.),1.)
    pm.note_frontend(video,path)
    return video


def run(video,body=method,use_mono=False):
    coefficients=[];solves=[];mono=[]
    def factors(family,count):
        def call(*a,**kw):
            coefficients.append((family,kw['preint_scale']))
            return [torch.ones(1,1,1)*kw['preint_scale']]*count
        return call
    def arange(*a,**kw):kw.pop('device',None);return torch.arange(*a,**kw)
    def solve(*args):solves.append(args);return torch.zeros(3,15)
    def jdsa(*a,**kw):mono.append((a,kw));return a[4],a[7],None
    scope=dict(torch=NS(arange=arange,tensor=lambda a,**kw:torch.tensor(a,dtype=kw.get('dtype')),cat=torch.cat,unique=torch.unique,isfinite=torch.isfinite,long=torch.long,float=torch.float),
        np=np,SE3=Pose,lietorch=NS(SE3=Pose),raum_backends=NS(inertial_ba=solve),JDSA=jdsa,
        _get_preint_factors=factors('preintegration',7),get_bias_factors_cuda=factors('bias_random_walk',6),
        get_bias_prior_factors_cuda=factors('bias_prior',2),velo_retr=lambda value,*a:value,bias_retr=lambda value,*a:value)
    exec(compile(ast.Module(body=[body],type_ignores=[]),'actual_depth_video_imu_weight','exec'),scope)
    scope['inertial_ba'](video,torch.ones(2,2,2,2),torch.ones(2,2,2,2),torch.full((4,2,2),1e-7),torch.tensor([0,4]),torch.tensor([4,0]),t0=2,t1=5,itrs=2,use_mono=use_mono)
    return coefficients,solves,mono


@pytest.mark.parametrize('invalid',[True,False,None,0,2,99,float('nan'),float('inf'),'100'])
def test_invalid_multiplier_and_noncompleted_configuration_rejected(invalid):
    cfg={'Tracking':dict(post_metric_backend_policy='completed_full_v1',motion_filter={'post_metric_temporal_policy':'post_metric_completed_1s_v1'},post_metric_imu_factor_multiplier=invalid)}
    with pytest.raises(ValueError,match='multiplier'):pm.validate_config(cfg)
    with pytest.raises(ValueError,match='requires completed'):pm.validate_config({'Tracking':{'post_metric_imu_factor_multiplier':100}})


@pytest.mark.parametrize('options',[{},dict(active=False),dict(proof=False),dict(owner=False),dict(owner=None),dict(path='visual_initialization')])
def test_actual_three_family_coefficients_only_active_online_regular(monkeypatch,options):
    video=fixture(monkeypatch,**options);coefs,solves,mono=run(video)
    applied=not options;expected=1e-3 if applied else 1e-5
    assert len(solves)==2 and video.solver_stats['inertial_ba_steps']==(2 if options.get('active') is False else 10)
    assert coefs==[(family,expected) for _ in range(2) for family in ('preintegration','bias_random_walk','bias_prior')]
    trace=pm._state(video)['imu_factor_calls']
    assert len(trace)==6 and all(r['effective_preint_scale']==expected for r in trace)
    assert all(r['effective_multiplier']==(100 if applied else 1) for r in trace)
    assert all(r['input_source_index']==50 and r['input_time_s']==5. for r in trace)


def test_actual_call_trace_binds_regular_phases_and_complete_report(monkeypatch):
    video=fixture(monkeypatch)
    for phase,indices in [('first',range(4)),('second',range(2))]:
        for index in indices:
            before=video.solver_stats['inertial_ba_steps'];run(video)
            pm.record_regular(video,phase,index,['inertial'],False,before)
    pm.note_culling(video,False);report=pm.finish_track(video)
    assert report['imu_factor_multiplier']==100 and report['imu_factor_entry_active']
    assert report['imu_factor_call_counts']==dict(preintegration=12,bias_random_walk=12,bias_prior=12)
    assert report['regular_inertial_ba_steps_delta']==12
    assert report['effective_phase_indices']=={'first':[0,1,2,3],'second':[0,1]}
    assert all(row['imu_factor_call_count']==6 for row in report['regular_updates'])
    assert [(r['regular_phase'],r['regular_original_index']) for r in report['imu_factor_calls'][::6]]==[('first',i) for i in range(4)]+[('second',i) for i in range(2)]
    assert all(r['previous_completed_revision']==7 and r['effective_preint_scale']==1e-3 for r in report['imu_factor_calls'])


def test_corrupt_prior_proof_and_mutated_sealed_settings_rejected(monkeypatch):
    video=fixture(monkeypatch)
    object.__setattr__(pm._state(video)['entry'].settings,'imu_factor_multiplier',1.)
    with pytest.raises(ValueError,match='mutated'):pm.imu_factor_scale(video)
    video=raw_fixture(monkeypatch,configured=False)
    proof=dict(revision=7,manifest_sha256='a'*64,input_source_index=45,input_time_s=4.5,metric_initialized=True,
        finite_state_status=False,inertial_ba_steps=8,episode_id='step-test',native_child_pid=os.getpid())
    with pytest.raises(ValueError,match='nonfinite'):pm.begin_track(video,pm.Settings('completed_full_v1','post_metric_completed_1s_v1',1.,'legacy_v1',100.),50,5.,proof)
