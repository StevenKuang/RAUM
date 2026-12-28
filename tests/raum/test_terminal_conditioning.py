"""CPU execution of native frontend branches; no estimator-quality claim."""
import ast
from collections import defaultdict
from contextlib import nullcontext
import importlib.util
import os
import math
import time
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch


FORK = Path(__file__).resolve().parents[2] / 'native'
spec = importlib.util.spec_from_file_location('terminal_postmetric', FORK/'native_post_metric.py')
pm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pm
spec.loader.exec_module(pm)
tree = ast.parse((FORK/'estimator/track_frontend.py').read_text())
owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrackFrontend')
methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in ('__update','__graph_update')]
helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
           and n.name in ('seed_current_metric_disparity','preserve_temporal_coverage')]
cls = ast.ClassDef(name='Frontend',bases=[],keywords=[],body=methods,decorator_list=[])
ns = dict(torch=NS(**dict(vars(torch), arange=lambda *a,**kw:torch.arange(*a))), post_metric=pm, math=math, time=time,
          prior_scale=lambda disp,prior:torch.ones(2,2))
exec(compile(ast.fix_missing_locations(ast.Module(body=helpers+[cls],type_ignores=[])),
             str(FORK/'estimator/track_frontend.py'),'exec'),ns)


def fixture(policy='completed_balanced_v1', active=True, owner=True, cull=False,
            disabled=False, configured=True, visual=False, missing_prior=False, mono_policy='legacy_v1', previous_proof=True):
    video = NS(IMU_initialized=active, solver_stats={'inertial_ba_steps':8 if active else 0},
        _activebench_postmetric_episode_id='terminal-test',disable_mono=disabled,
        counter=NS(value=4),kf_source_indices={i:(i+1)*10 for i in range(4)},
        kf_stamps={i:float(i+1) for i in range(4)},
        poses=torch.tensor([[0.,0,0,0,0,0,1]]*5),intrinsics=torch.ones(5,4),disps=torch.ones(5,2,2),disps_prior=torch.ones(5,2,2),
        dscales=torch.ones(5,2,2),velos_w=torch.zeros(5,3),biass_w=torch.zeros(5,6),
        dirty=torch.zeros(5,dtype=torch.bool),fix_bias_after_init=False,
        distance=lambda *a,**kw:torch.tensor(0. if cull else 10.),
        distance_covis=lambda *a,**kw:torch.tensor(0.),get_lock=nullcontext)
    if missing_prior: video.disps_prior[3].zero_()
    proof = dict(revision=7,manifest_sha256='a'*64,input_source_index=35,input_time_s=3.5,
        metric_initialized=True,finite_state_status=True,inertial_ba_steps=8,
        episode_id='terminal-test',native_child_pid=os.getpid()) if active and previous_proof else None
    settings=pm.Settings(policy,'post_metric_completed_1s_v1',1.,mono_policy) if configured else None
    pm.begin_track(video,settings,40,4.,proof)
    if configured:
        pm.motion_threshold(video,40,4.)
        pm.record_admission(video,40,4.,dict(input_source_index=40,input_time_s=4.),1.)
    events=[]; calls=[]
    def graph_update(*args,**kw):
        calls.append(kw.copy())
        if kw['inertial']:
            video.solver_stats['inertial_ba_steps'] += 2
            events.extend(['native','native'])
            if kw['use_mono'] and not video.disable_mono: events.append('jdsa')
        events.append('upsample')
    graph=NS(corr=None,ii=torch.tensor([0,1]),add_proximity_factors=lambda *a,**kw:None,
             rm_keyframe=lambda *a:events.append('cull'),update=graph_update)
    frontend=ns['Frontend']()
    frontend.__dict__.update(video=video,args=NS() if owner is None else NS(online_surface_only=owner),
        graph=graph,t1=3,iters1=4,iters2=2,first_pure_tracking=False,fast_after_imu=False,
        imu_init_after_s=None,imu_late_init_from=10 if visual else 1,frontend_window=10,frontend_radius=2,
        frontend_nms=1,frontend_thresh=10,max_age=25,keep_kf_once_deleted=False,
        delete_count=defaultdict(int),keyframe_thresh=1.)
    return frontend,video,calls,events


@pytest.mark.parametrize('options,flags,native,jdsa',[
    ({},[False,True,True],6,2),
    ({'policy':'completed_full_v1'},[False,False,True,True,False,True],12,3),
    ({'cull':True},[False,True],4,1),
    ({'owner':False},[False,True,False],6,1),
    ({'owner':None},[False,True,False],6,1),
    ({'active':False},[False,False,True,True,False,False],12,2),
    ({'configured':False},[False,False,True,True,False,False],12,2),
    ({'disabled':True},[False,True,False],6,0),
    ({'missing_prior':True},[False,True,True],6,2),
    ({'active':False,'visual':True},[False,False,False,False,True,True,True,True,False,False],0,0),
])
def test_actual_frontend_call_flags_receipts_and_native_counts(options,flags,native,jdsa):
    frontend,video,calls,events=fixture(**options)
    frontend._Frontend__update(False)
    assert [c['use_mono'] for c in calls]==flags
    assert events.count('native')==native and events.count('jdsa')==jdsa
    assert events.count('upsample')==len(calls)
    for i,event in enumerate(events):
        if event=='jdsa': assert events[i-1]=='native' and events[i+1]=='upsample'
    report=pm.finish_track(video)
    if report:
        # Visual first-phase calls share one original regular-update receipt.
        receipt_flags=[r['use_mono'] for r in report['regular_updates']]
        expected=flags if not options.get('visual') else [False,False,True,True,False,False]
        assert receipt_flags==expected
        assert report['regular_inertial_ba_steps_delta']==native
        assert report['frontend_deleted_penultimate']==options.get('cull',False)
        if options.get('missing_prior'):
            assert report['keyframe_seed']['skip_reason']=='current_monocular_prior_absent'


def test_helper_uses_effective_last_index_and_rejects_mutated_entry():
    frontend,video,_,_=fixture()
    assert pm.terminal_use_mono(video,frontend.args,0)
    assert not pm.terminal_use_mono(video,frontend.args,1)
    frontend,video,_,_=fixture(policy='completed_full_v1')
    assert not pm.terminal_use_mono(video,frontend.args,0)
    assert pm.terminal_use_mono(video,frontend.args,1)
    video._activebench_postmetric_execution['seal']['active']=False
    with pytest.raises(ValueError,match='mutated'):
        pm.terminal_use_mono(video,frontend.args,1)


def test_existing_native_jdsa_precedes_actual_factor_graph_upsample():
    graph=ast.parse((FORK/'estimator/factor_graph.py').read_text())
    update=next(n for n in ast.walk(graph) if isinstance(n,ast.FunctionDef) and n.name=='update')
    native=next(n for n in ast.walk(update) if isinstance(n,ast.Call)
                and isinstance(n.func,ast.Attribute) and n.func.attr=='inertial_ba')
    upsample=next(n for n in ast.walk(update) if isinstance(n,ast.Call)
                and isinstance(n.func,ast.Attribute) and n.func.attr=='upsample')
    assert native.lineno < upsample.lineno
    assert any(k.arg=='use_mono' and isinstance(k.value,ast.Name) and k.value.id=='use_mono' for k in native.keywords)
    depth=ast.parse((FORK/'estimator/depth_video.py').read_text())
    solve=next(n for n in ast.walk(depth) if isinstance(n,ast.FunctionDef) and n.name=='inertial_ba')
    guards=[n for n in ast.walk(solve) if isinstance(n,ast.If) and 'use_mono' in ast.unparse(n.test)]
    assert len(guards)==1 and 'not self.disable_mono' in ast.unparse(guards[0].test)
    assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='JDSA' for n in ast.walk(guards[0]))
