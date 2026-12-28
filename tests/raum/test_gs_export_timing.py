"""Observational scalar timing contracts; native quality is not exercised here."""
import ast
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from raum.ports.realtime_protocol import PlanningAnchor
from raum.policy.joint import JointSensorConsumer
from test_gaussian_export import worker, owned
from test_gaussian_mapping import (online_transaction_owner, call, maintained_cpu_publication_helpers)
from test_frontend_phase_publication import actual_methods, FORK
from recipes import WORKING_RECIPE


STAGES=('input_prepare','track','motion_filter','frontend','frontend_callback','gs_dispatch',
    'existing_track_sync','publication','retained_materialization','surface_snapshot',
    'surface_archive_hash','component_publish','publication_finalize')


def timing():
    return dict(spans={name:dict(start=None,end=None) for name in STAGES},missing_reasons={},gs_subspans={})


@pytest.mark.parametrize('value,expected',[(None,False),('0',False),('1',True),('',None),('true',None),('2',None)])
def test_strict_process_opt_in(value,expected,monkeypatch):
    if value is None:monkeypatch.delenv('ACTIVEBENCH_GS_EXPORT_TIMING',raising=False)
    else:monkeypatch.setenv('ACTIVEBENCH_GS_EXPORT_TIMING',value)
    if expected is None:
        with pytest.raises(ValueError,match='ACTIVEBENCH_GS_EXPORT_TIMING'):worker.NativeWorker()
    else:assert worker.NativeWorker().gs_export_timing is expected


def test_normal_callback_absence_and_filter_admission_preserved_with_timing():
    cls=actual_methods(FORK/'estimator/estimator.py','Estimator',['track'],dict(torch=torch,time=time))
    runs=[]
    for enabled in (False,True):
        calls=[]; f=cls(); f._gs_error=None; f.pgba=f._gs_parallel=False; f.shared_surface=f.gsmapping=True
        f.args=NS(buffer=64); f.images={}; f.gs=NS(live_preview=False)
        f.video=NS(counter=NS(value=1),ensure_capacity=lambda _:None,dynamics=None)
        def filtered(*a):calls.append('filter');f.video.counter.value+=1
        f.filterx=NS(track=filtered)
        def frontend(**kwargs):assert kwargs=={'is_last':False};calls.append('frontend');return []
        f.frontend=frontend;f.call_gs=lambda _:calls.append('gs')
        if enabled:f._gs_export_timing=timing()
        f.track(1,2.,None)
        runs.append(calls)
        if enabled:
            t=f._gs_export_timing
            assert t['new_frame_admitted'] is True and t['retained_count_before_filter']==1 and t['retained_count_after_filter']==2
            assert t['missing_reasons']['frontend_callback']=='callback_not_registered'
            assert t['spans']['frontend_callback']==dict(start=None,end=None)
            assert t['spans']['motion_filter']['end']<=t['spans']['frontend']['start']
    assert runs==[['filter','frontend','gs']]*2


def test_real_gs_transaction_metadata_then_noop_does_not_reuse_old_clocks():
    owner,received,_=online_transaction_owner();owner._gs_export_timing=timing()
    call(owner,torch.tensor([],dtype=torch.long))
    first=owner._gs_export_timing
    assert first['gs_outcome']=='process_track_data' and set(first['gs_subspans'])=={'preparation','reconciliation','camera_seed','mapping'}
    assert first['spans']['gs_dispatch']['start']<=first['gs_subspans']['preparation']['start']
    assert first['gs_subspans']['mapping']['end']<=first['spans']['gs_dispatch']['end']
    owner._gs_export_timing=timing();owner.surface_context.update(native_revision=999)
    call(owner,torch.tensor([],dtype=torch.long))
    second=owner._gs_export_timing
    assert len(received)==1 and second['gs_outcome']=='noop_unchanged_surface'
    assert second['gs_subspans']=={} and second['surface_revision']==first['surface_revision']


def test_actual_publication_spans_close_inside_parent_and_no_schema_keys(owned):
    owner,publish,_=owned;row=timing();owner._gs_timing_current=row
    receipt=publish(45.)
    spans=row['spans'];parent=spans['publication']
    for name in ['retained_materialization','surface_snapshot','surface_archive_hash','component_publish','publication_finalize']:
        span=spans[name]
        assert parent['start']<=span['start']<=span['end']<=parent['end']
    assert spans['publication_finalize']['end']==parent['end']
    assert row['completed_revision']==receipt['revision'] and row['manifest_sha256']==receipt['manifest_sha256']
    meta=json.loads(Path(receipt['manifest_path']).read_text())
    assert 'spans' not in meta and 'gs_export_timing' not in meta
    assert len(owner._fixture_surface_calls)==1


def test_publication_failure_preserves_unknown_end_and_original_error(owned):
    owner,publish,_=owned;row=timing();owner._gs_timing_current=row
    def broken(*a,**kw):raise RuntimeError('component commit failed')
    owner.joint_publisher.publish=broken
    # publish fixture normally supplies its own boundary; invoke actual method.
    source={'source_id':'rgb-0','source_index':0,'time':1.}
    with pytest.raises(RuntimeError,match='component commit failed'):
        owner.publish_joint_completed([source],source,np.array([[1.,0,0,0,0,0,0.]]))
    assert row['spans']['publication']['end'] is not None
    assert row['spans']['component_publish']['start'] is not None and row['spans']['component_publish']['end'] is None
    assert row['spans']['publication_finalize']==dict(start=None,end=None)


def ingest_owner(tmp_path,monkeypatch,fail_second=False):
    owner=worker.NativeWorker();owner.gs_export_timing=True;owner.output=tmp_path
    frames=[dict(source_id='s%d'%i,source_index=i,time=float(i+1),rgb_path='unused') for i in range(2)]
    imus=np.zeros((2,7));imus[:,0]=[1.,2.]
    owner.history=NS(frames=[],calibration={'intrinsics_px':[1,1,0,0]},
        stage=lambda *a:(imus,frames,None,None,{}),trackable=lambda *a:frames,commit=lambda _:None)
    owner.recovery=NS(set_epoch=lambda *a:None)
    owner.rgb_support=NS(policy='none',usable=lambda _:True,classify=lambda *a:True)
    owner.publication_mode='joint_components_v1';owner.joint_publisher=NS(episode_id='episode',revision=0)
    owner._frontend_pose=None
    calls=[]
    def track(index,*a,**kw):
        calls.append(index)
        if fail_second and index==1:raise RuntimeError('second input failed')
    owner.slam=NS(track=track,args=NS(image_size=[8,8]),video=NS(counter=NS(value=0),dynamics=None))
    def publish(*a):
        owner.joint_publisher.revision+=1
        return dict(revision=owner.joint_publisher.revision,manifest_sha256='a'*64,manifest_path='unused')
    owner._publish_joint_completed=publish
    monkeypatch.setattr(worker,'immutable_rgb_bytes',lambda _:np.zeros(1,np.uint8))
    import cv2
    monkeypatch.setattr(cv2,'imdecode',lambda *a:np.zeros((8,8,3),np.uint8))
    monkeypatch.setitem(sys.modules,'reconstruct',NS(prepare_image=lambda *a:(np.zeros((1,3,8,8)),None)))
    monkeypatch.setitem(sys.modules,'estimator',NS(Estimator=object()))
    sync=[];monkeypatch.setattr(torch.cuda,'synchronize',lambda:sync.append(1))
    return owner,calls,sync,dict(frames=[],imu_samples=[],snapshot_time_s=2.)


@pytest.mark.parametrize('failed',[False,True])
def test_real_ingest_selected_denominator_existing_syncs_and_failure(tmp_path,monkeypatch,failed):
    owner,calls,sync,request=ingest_owner(tmp_path,monkeypatch,failed)
    if failed:
        with pytest.raises(RuntimeError,match='second input failed'):owner._ingest(request,joint=True)
    else:
        result=owner._ingest(request,joint=True)
        assert len(result['publications'])==2
    rows=[json.loads(s) for s in (tmp_path/'gs-export-timing.jsonl').read_text().splitlines()]
    inputs=rows[:-1];batch=rows[-1]
    assert calls==[0,1] and len(inputs)==2 and [r['selected_position'] for r in inputs]==[0,1]
    assert batch['selected']==[dict(source_id='s%d'%i,source_index=i,time_s=float(i+1)) for i in range(2)]
    assert inputs[0]['outcome']=='completed' and inputs[1]['outcome']==('failed' if failed else 'completed')
    assert len(sync)==(1 if failed else 3)  # Only original per-track + original final sync.
    assert owner._gs_timing_current is owner._gs_timing_batch is owner.slam._gs_export_timing is None
    assert len(batch['record_append_spans'])==2
    if failed:assert inputs[1]['spans']['track']['end'] is None and 'second input failed' in inputs[1]['error']
    else:assert batch['spans']['existing_final_sync']['end']<=batch['native_return_ready_monotonic_s']


def test_off_ingest_has_no_log_or_slam_binding(tmp_path,monkeypatch):
    owner,calls,sync,request=ingest_owner(tmp_path,monkeypatch)
    owner.gs_export_timing=False
    owner._ingest(request,joint=True)
    assert calls==[0,1] and len(sync)==3 and not (tmp_path/'gs-export-timing.jsonl').exists()
    assert not hasattr(owner.slam,'_gs_export_timing')


@pytest.mark.parametrize('failed',[False,True])
@pytest.mark.parametrize('host_only',[False,True])
def test_host_publication_accounts_exact_receipt_and_failed_load(failed,host_only):
    owner=JointSensorConsumer.__new__(JointSensorConsumer)
    owner._gs_export_timing=not host_only
    owner._host_publication_timing=host_only
    owner.config=dict(episode_id='episode',variant='neutral',rgb_queue_policy='fifo')
    owner.ingest_count=0;owner.motion_gate=None;owner.last_tick=100
    now=time.monotonic();owner.context=dict(epoch_monotonic_s=now-10)
    owner.sources={'s':dict(source_id='s',time=1.,sequence=1,source_index=0,anchor=PlanningAnchor('s',1.,0))}
    records=[];calls=[];owner.record=records.append
    meta=dict(input_watermark_s=1.,imu_watermark_s=1.,current_pose_source_id=None,current_pose_time_s=None,
        current_pose_kind='unavailable',metric_initialized=False,inertial_ba_steps=0,finite_state_status=True,
        current_pose_c2w_cv=None,completed_monotonic_s=now-1,schema='fixture')
    snapshot=NS(revision=1,keyframes=[],metadata=meta)
    def load(*a,**kw):
        calls.append('load')
        if failed:raise RuntimeError('real load failed')
        return snapshot
    owner.store=NS(load=load)
    owner._finalize_native_publication=lambda publication,snapshot,sensor:(calls.append('finalize') or publication,snapshot)
    owner.snapshot_sink=lambda *a:calls.append('sink')
    receipt=dict(revision=1,manifest_sha256='a'*64,manifest_path='fixture')
    if failed:
        with pytest.raises(RuntimeError,match='real load failed'):owner._publication(receipt,NS(sequence=1,measurement_time_s=1.))
    else:owner._publication(receipt,NS(sequence=1,measurement_time_s=1.))
    row=records[-1]
    assert row['event']=='native_publication_host_timing' and row['revision']==1 and row['manifest_sha256']=='a'*64
    assert row['outcome']==('failed' if failed else 'prepared')
    assert calls==(['load'] if failed else ['load','finalize','sink'])
    if not failed:
        for span in row['spans'].values():assert row['started_monotonic_s']<=span['start']<=span['end']<=row['completed_monotonic_s']
    else:assert row['spans']['store_load']['end'] is None


def test_host_timing_rejects_synchronizing_profiler_before_output_or_native(tmp_path,monkeypatch):
    import yaml
    monkeypatch.syspath_prepend(str(FORK))
    monkeypatch.setenv('ACTIVEBENCH_GS_EXPORT_TIMING','1')
    calibration=yaml.safe_load((FORK.parent/WORKING_RECIPE).read_text())['method_options']['initial_calibration']
    owner=worker.NativeWorker()
    with pytest.raises(ValueError,match='incompatible with profile_stages'):
        owner.init(dict(calibration=calibration,profile_stages=True,output_dir=str(tmp_path/'must-not-exist')))
    assert owner.slam is None and not (tmp_path/'must-not-exist').exists()


@pytest.mark.parametrize('host,gs',[(None,None),('0','0'),('1','0'),('0','1'),('1','1')])
def test_host_only_switch_keeps_native_constructor_options_identical(tmp_path,monkeypatch,host,gs):
    import raum.policy.joint as joint
    for key,value in [('ACTIVEBENCH_HOST_PUBLICATION_TIMING',host),('ACTIVEBENCH_GS_EXPORT_TIMING',gs)]:
        if value is None:monkeypatch.delenv(key,raising=False)
        else:monkeypatch.setenv(key,value)
    calls=[]
    def client(*args,**kwargs):
        calls.append((args,kwargs));return NS(joint_state_root=tmp_path/'state')
    monkeypatch.setattr(JointSensorConsumer,'client_class',staticmethod(client))
    monkeypatch.setattr(joint,'JointStateStore',lambda *a,**kw:NS())
    config=dict(output_dir=str(tmp_path),episode_id='episode',initial_calibration={},config_path='native.yaml',
        native_python_exe='qualified-python',native_worker_path='worker.py',seed=0,buffer=512,
        timeout_s=10.,init_timeout_s=10.,rgb_timing_policy='uniform_10hz_v1',rgb_queue_policy='fifo',motion_policy='none')
    owner=JointSensorConsumer(config,lambda row:None)
    assert owner._host_publication_timing is (host=='1')
    assert owner._gs_export_timing is (gs=='1')
    assert calls==[((str(tmp_path/'native_client'),),dict(episode_id='episode',calibration={},
        config_path='native.yaml',python_exe='qualified-python',worker_path='worker.py',seed=0,buffer=512,
        timeout_s=10.,init_timeout_s=10.,prewarm=True,preset='activebench_frontend_only_v1',
        fill_current_pose=False,profile_stages=False))]
    # Native worker's independently read GS switch stays off in host-only mode.
    if gs in (None,'0'):assert worker.NativeWorker().gs_export_timing is False


@pytest.mark.parametrize('value',['','true','2','-1'])
def test_invalid_host_timing_refused_before_native_resources(monkeypatch,value):
    monkeypatch.delenv('ACTIVEBENCH_GS_EXPORT_TIMING',raising=False)
    monkeypatch.setenv('ACTIVEBENCH_HOST_PUBLICATION_TIMING',value)
    with pytest.raises(ValueError,match='ACTIVEBENCH_HOST_PUBLICATION_TIMING'):
        JointSensorConsumer({},lambda row:None)


def test_host_timing_default_emits_no_extra_publication_event():
    owner=JointSensorConsumer.__new__(JointSensorConsumer)
    records=[];owner.record=records.append
    sentinel=object();calls=[]
    owner._publication_impl=lambda receipt,sensor:(calls.append((receipt,sensor))or sentinel)
    assert owner._publication('receipt','sensor') is sentinel
    assert calls==[('receipt','sensor')] and records==[]
