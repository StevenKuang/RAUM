"""Private cache-owner display contracts with CPU-only fake native interfaces."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
import sys
import time
import threading
import numpy as np
import pytest
import torch
from raum.planning.gaussian_map import GaussianRoomMap


def owner(sink):
    o=object.__new__(GaussianRoomMap)
    o._kf_view_sink=sink; o._closed=False; o._deadline=time.monotonic()+60
    o._kf_view_attempt=None; o.records=[]; o._record=o.records.append
    o._cpu_admission_operands=False  # Match the constructor's default in this fake owner.
    return o


def snapshot():
    return NS(revision=7, metadata={'gaussian_surface':{'metadata':{'training_source_indices':[2,4]}}},
        keyframes=[dict(source_id='old',source_index=2,time_s=1),dict(source_id='latest',source_index=4,time_s=3),
                   dict(source_id='untrained',source_index=8,time_s=9)])


def test_default_off_selection_and_global_throttle():
    snap=snapshot();o=owner(None)
    assert o._kf_view_target(snap) is None
    o._emit_kf_view(snap, object(), None)  # no native access/cpu transfer
    o._kf_view_sink=lambda *a,**k:None
    assert o._kf_view_target(snap)=='latest'
    assert o._kf_view_target(snap) is None
    o._kf_view_attempt-=2.1
    snap.metadata['gaussian_surface']['metadata']['training_source_indices']=[]
    assert o._kf_view_target(snap) is None  # no invented retained fallback


def test_one_query_colored_render_and_failure_isolation(monkeypatch):
    calls=[];published=[]
    def visible(**kwargs):
        calls.append(('visible',kwargs['out']));return {'hidden_points':torch.tensor([1,2])}
    monkeypatch.setitem(sys.modules,'utils.operations',NS(get_visible_points=visible,
        jet_colormap=lambda x: x[:,None].repeat(1,3)))
    surface=NS(points=torch.zeros(4,3),opacities=torch.ones(4,1),scales=torch.ones(4,3),rotations=torch.ones(4,4))
    def query(data):calls.append(('query',data));return torch.tensor([.2,.8])
    def render(*args,**kwargs):
        calls.append(('render',kwargs));assert len(args[0])==2 and kwargs=={'render_only':True}
        return dict(render=torch.ones(3,2,3)*.5,alpha=torch.ones(1,2,3))
    candidate=NS(hash_map=surface,metric_map=NS(query=query),observer=NS(render_simple=render),resolution=(2,3))
    o=owner(lambda *args,**kw:published.append((args,kw)));frame=NS(source_id='latest');out={'original':'full'}
    o._emit_kf_view(snapshot(),candidate,(frame,out,torch.eye(4)))
    assert [x[0] for x in calls]==['visible','query','render']
    assert published[0][0][1] is frame and published[0][0][3].shape==(2,3,3)
    assert published[0][0][4].shape==(2,3)
    assert o._kf_view_target(snapshot()) is None  # throttle begins at actual display completion
    o._kf_view_attempt -= 2.1
    assert o._kf_view_target(snapshot()) == 'latest'
    o._kf_view_sink=lambda *a,**k: (_ for _ in ()).throw(ValueError('display sink broken'))
    o._emit_kf_view(snapshot(),candidate,(frame,out,torch.eye(4)))
    assert not o._closed and o.records[-1]['event']=='gaussian_kf_view_failed'
    o._record=lambda row: (_ for _ in ()).throw(ValueError('logger broken'))
    o._emit_kf_view(snapshot(),candidate,(frame,out,torch.eye(4)))
    assert not o._closed and o._kf_view_target(snapshot()) is None
    o._record=o.records.append
    o._closed=True;before=len(calls)
    o._emit_kf_view(snapshot(),candidate,(frame,out,torch.eye(4)))
    assert len(calls)==before
    assert o.records[-1]['status']=='skipped' and o.records[-1]['optional_wall_s']>=0
    o._closed=False; o._deadline=time.monotonic()+.05
    o._emit_kf_view(snapshot(),candidate,(frame,out,torch.eye(4)))
    assert len(calls)==before and o.records[-1]['reason']=='insufficient_deadline_margin'


def test_build_wraps_only_selected_original_forward(monkeypatch):
    from raum.planning import gaussian_map as module, navigation_cache
    snap=snapshot();snap.episode_id='episode';snap.manifest_sha256='sha'
    snap.metadata.update(estimator_instance_id='instance',estimator_gauge_generation=0,current_pose_time_s=9)
    snap.metadata['gaussian_surface']['metadata'].update(map_generation=1,surface_revision=2)
    snap.to_legacy_snapshot=lambda: {};snap.array_for_path=lambda *a: None
    original_calls=[];seen=[]
    class Metric:
        def update_all(self,data):pass
    def stack(c):
        c.metric_map=Metric();c.voxel_map=object()
        c.observer=NS(render_simple=lambda *a,**k:original_calls.append(a) or {'contrib':'full'})
    def update(c,frame,**kwargs):
        out=c.observer.render_simple(1,2,3,4,frame.pose_c2w_cv,6)
        assert out=={'contrib':'full'};return {'metric_accepted':0}
    def rebuild(c,*a,**kw):
        c._new_native_stack()
        for sid in ('old','latest','untrained'):c._update_frame(NS(source_id=sid,pose_c2w_cv=sid))
        return {'metric_accepted':0}
    class Capture:
        def __init__(self,*a):pass
        def update_wrapper(self,fn):return fn
        def frame_context(self,frame):return nullcontext()
        def export(self):return {'accepted_point_index':np.array([],dtype=int)}
    monkeypatch.setattr(module,'AcceptedCapture',Capture)
    monkeypatch.setattr(module.R3ConEvidence,'_new_native_stack',stack)
    monkeypatch.setattr(module.R3ConEvidence,'_update_frame',update)
    monkeypatch.setattr(module.R3ConEvidence,'rebuild',rebuild)
    monkeypatch.setattr(navigation_cache,'prepare_navigation',lambda *a,**k:object())
    o=owner(lambda *a,**k:None);o._condition=threading.Condition();o._kwargs=dict(repo_root='third_party/r3con',volume=[[-1,-1,-1],[1,1,1]]);o._navigation_table=None
    o._emit_kf_view=lambda snapshot,candidate,saved:seen.append(saved)
    result=o._build(snap)
    assert len(original_calls)==3 and seen[0][0].source_id=='latest' and seen[0][1]=={'contrib':'full'}
    assert seen[0][2]=='latest' and result[0] is snap
    assert result[1].observer.render_simple.__name__ == '<lambda>'  # exact prior instance function restored
    seen.clear(); o._kf_view_attempt=None
    def broken_navigation(*args,**kwargs): raise ValueError('required navigation failed')
    monkeypatch.setattr(navigation_cache,'prepare_navigation',broken_navigation)
    with pytest.raises(ValueError,match='required navigation failed'): o._build(snap)
    assert seen==[]  # optional display cannot precede required cache preparation

