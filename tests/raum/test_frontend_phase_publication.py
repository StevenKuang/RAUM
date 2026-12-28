"""CPU phase contracts; synthetic native operands do not qualify estimator quality."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from raum.perception import current_pose as cp
from raum.perception.direct_client import DirectCurrentPoseClient
from raum.perception.joint_state import JointStateStore
from raum.policy.current_pose import CurrentPoseConsumer
from raum.policy.unified import UnifiedCurrentPoseConsumer
from test_terminal_conditioning import fixture as frontend_fixture, pm

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT/'native'
spec = importlib.util.spec_from_file_location('_first_phase_cpu_base', FORK/'native_inertial_base.py')
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)


def actual_methods(path, owner, names, scope):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == owner)
    methods = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in methods} == set(names)
    node = ast.ClassDef(name='Owner',bases=[],keywords=[],body=methods,decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    return scope['Owner']


@pytest.mark.parametrize('cull',[False,True])
def test_actual_first_loop_boundary_keeps_all_native_calls_and_second_phase(cull):
    frontend,video,calls,events = frontend_fixture(cull=cull)
    video.dynamics_geometry_generation = 3
    observed=[]
    def early(entry):
        trace=pm._state(video)
        observed.append(copy.deepcopy(trace['regular_updates']))
        assert trace['frontend_deleted_penultimate'] is None
        assert entry['metric_initialized_at_entry'] is True
        assert entry['phase_entered_monotonic_s'] <= entry['phase_completed_monotonic_s']
        assert [c['use_mono'] for c in calls] == [False,True]
        events.append('early')
    frontend._Frontend__update(False,first_phase_commit=early)
    assert len(observed)==1 and [r['original_index'] for r in observed[0]] == [0,2]
    assert [r['use_mono'] for r in observed[0]] == [False,True]
    assert [c['use_mono'] for c in calls] == ([False,True] if cull else [False,True,True])
    if cull: assert events.index('early') < events.index('cull')
    else: assert events[-4:].count('native')==2
    assert pm.finish_track(video)['regular_inertial_ba_steps_delta'] == (4 if cull else 6)


def test_initialization_transition_has_zero_early_callbacks():
    frontend,video,calls,events = frontend_fixture(active=False)
    video.dynamics_geometry_generation=0
    frontend._Frontend__update(False,first_phase_commit=lambda _:pytest.fail('initialization early capture'))
    assert len(calls)==6


def test_no_update_and_visual_initialization_do_not_call_early():
    cls=actual_methods(FORK/'estimator/track_frontend.py','TrackFrontend',['__call__'],dict(post_metric=pm))
    for initialized,count,warmup in [(True,3,8),(False,3,3)]:
        f=cls(); f.video=NS(is_initialized=initialized,counter=NS(value=count)); f.t1=3; f.warmup=warmup
        f._Owner__initialize=lambda:[]
        # No configured postmetric entry; the actual selector still runs.
        f.video._activebench_postmetric_entry=None
        f.video._activebench_postmetric_execution=None
        assert f(False,first_phase_commit=lambda _:pytest.fail('excluded-path early capture')) == []


def test_real_track_keeps_final_before_gs_and_default_kwargs():
    cls=actual_methods(FORK/'estimator/estimator.py','Estimator',['track'],dict(torch=torch))
    for enabled in (False,True):
        events=[]; f=cls(); f.pgba=False; f._gs_parallel=False; f.shared_surface=f.gsmapping=True; f._gs_error=None
        f.args=NS(buffer=64); f.images={}; f.gs=NS(live_preview=False)
        f.video=NS(counter=NS(value=1),ensure_capacity=lambda _:None,dynamics=None)
        f.filterx=NS(track=lambda *a:events.append('filter'))
        def frontend(**kw):
            events.append('frontend')
            if enabled: kw['first_phase_commit']({}); events.append('after_early')
            else: assert set(kw)=={'is_last'}
            return []
        f.frontend=frontend; f.call_gs=lambda _:events.append('gs')
        extra={} if not enabled else dict(first_phase_commit=lambda _:events.append('early'))
        f.track(1,2.,None,frontend_commit=lambda:events.append('final'),**extra)
        assert events == (['filter','frontend','early','after_early','final','gs'] if enabled else ['filter','frontend','final','gs'])


def native_owner(monkeypatch,tmp_path,admitted=False):
    monkeypatch.setitem(sys.modules,'native_inertial_base',base)
    monkeypatch.setitem(sys.modules,'native_post_metric',pm)
    cls=actual_methods(FORK/'native_worker.py','NativeWorker',['_commit_first_vi_phase'],
        dict(threading=threading,time=time,os=os,Path=Path,hashlib=hashlib))
    f=cls(); f._frontend_pose_owner=threading.get_ident(); f.output=tmp_path
    f.joint_publisher=NS(episode_id='episode',revision=7)
    f.slam=NS(video=NS(dynamics_geometry_generation=0))
    f._frontend_pose=dict(active=False,revision=0,root=tmp_path,frontend_phase_policy='first_vi_phase_probe_v1',early_admission=lambda:admitted)
    return f


def test_no_host_admission_never_reads_native_arrays_and_retains_attempt(monkeypatch,tmp_path):
    f=native_owner(monkeypatch,tmp_path)
    f._commit_frontend_pose=lambda *a,**kw:pytest.fail('copied before admission')
    f._commit_first_vi_phase([],dict(source_id='s',source_index=1,time=2.),None,{})
    row=json.loads((tmp_path/'frontend-phase-events.jsonl').read_text())
    assert row['outcome']=='skipped' and row['commit_reference'] is None
    assert row['hook_started_monotonic_s']<=row['hook_completed_monotonic_s']


def test_native_failed_phase_keeps_failure_receipt(monkeypatch,tmp_path):
    f=native_owner(monkeypatch,tmp_path,True)
    f.slam.video._activebench_postmetric_entry='sentinel'
    monkeypatch.setattr(pm,'_state',lambda _:dict(entry=NS(active=True)))
    def broken(*a,**kw):raise ValueError('bad real phase')
    f._commit_frontend_pose=broken
    with pytest.raises(ValueError,match='bad real phase'):
        f._commit_first_vi_phase([],dict(source_id='s',source_index=1,time=2.),None,{})
    row=json.loads((tmp_path/'frontend-phase-events.jsonl').read_text())
    assert row['outcome']=='failed' and 'bad real phase' in row['reason']


def phase_rows(before=8):
    return [dict(phase='first',original_index=i,modes=['inertial'],use_mono=i==2,
        inertial_ba_steps_before=before+2*j,inertial_ba_steps_after=before+2*j+2,
        inertial_ba_steps_delta=2,graph_update_calls=1) for j,i in enumerate([0,2])]


@pytest.fixture
def capture(tmp_path,monkeypatch):
    """Real immutable archive + commit verifier; supplied geometry metadata is synthetic."""
    from test_gaussian_publication import PUBLISHER
    monkeypatch.setitem(sys.modules,'native_joint_state',PUBLISHER)
    root=tmp_path/'native'; (root/'manifests').mkdir(parents=True)
    local_root=tmp_path/'frontend_pose_commits'; local_root.mkdir()
    store=cp.CompositePoseStore.__new__(cp.CompositePoseStore)
    store.native_store=JointStateStore(root,'episode',gaussian_surface=True)
    store.frontend_phase_policy='first_vi_phase_probe_v1'; store.episode_id='episode'; store.native_pid=os.getpid()
    store.calibration_sha256='c'*64; store.create=True; store._revision=0
    now=time.monotonic(); sources=[dict(source_index=i,source_id='stream:%06d'%i,time=float(i+1),rgb_sha256=str(i)*64,anchor={}) for i in range(3)]
    rows=np.zeros((4,7),dtype='<f8'); rows[:,0]=[0.,1.,2.,3.]
    context=dict(epoch_monotonic_s=now-6,deadline_monotonic_s=now+100,validated_monotonic_s=now-2,
        consumed_packet=dict(measurement_time_s=3.),received_imu_count=4,received_imu_end_s=3.,received_imu_sha256=cp._sha(rows.tobytes()))
    prefixes=cp._frontend_prefixes(context,sources,rows)
    metadata=dict(metric_initialized=True,finite_state_status=True,inertial_ba_steps=8,inertial_base={},
        estimator_instance_id='episode:native:'+str(os.getpid()),estimator_gauge_generation=0,
        input_watermark_s=1.,current_pose_time_s=1.,completed_monotonic_s=now-3,
        publication_boundary='completed_fixture')
    snapshot=NS(revision=7,manifest_sha256='a'*64,metadata=metadata,gaussian_surface={'centers':np.ones((1,3))})
    record=dict(schema='activebench_frontend_pose_commit_v1',policy=base.FRONTEND_POLICY,boundary=cp.FIRST_VI_BOUNDARY,
        episode_id='episode',native_child_pid=os.getpid(),estimator_instance_id=metadata['estimator_instance_id'],
        estimator_gauge_generation=0,commit_revision=1,target_joint_revision=8,
        input_source_id=sources[1]['source_id'],input_source_index=1,input_time_s=2.,input_rgb_sha256='1'*64,
        source_id=sources[1]['source_id'],source_index=1,source_time_s=2.,source_rgb_sha256='1'*64,
        keyframe_slot=1,retained_keyframe_count=2,imu_count=3,imu_end_s=2.,imu_sha256=cp._sha(rows[:3].tobytes()),
        calibration_sha256='c'*64,metric_initialized=True,inertial_ba_steps=12,finite_state_status=True,
        finite_state_scope='all_retained_poses_velocities_biases',T_world_camera=np.eye(4,dtype=np.float32).tolist(),
        velocity_world_body_m_s=[0.,0.,0.],gyro_bias_body_rad_s=[0.,0.,0.],acc_bias_body_m_s2=[0.,0.,0.],
        gravity_world_m_s2=[0.,-9.81,0.],state_storage_dtype='float32',cpu_completed_monotonic_s=now)
    arrays=dict(pose_c2w_cv=np.eye(4,dtype=np.float32),prepared_rgb=np.zeros((2,2,3),np.uint8),
        depth=np.ones((2,2),np.float32),depth_valid=np.ones((2,2),bool),static_weight=np.ones((2,2),np.float32),
        intrinsics_px=np.array([1.,1.,0.,0.],np.float32))
    state=dict(root=local_root,revision=0,frontend_phase_policy='first_vi_phase_probe_v1')
    started=time.monotonic()
    record['local_observation']=base.persist_frontend_local_observation(state,record,arrays,False,'strict_positive_v1',[16,16],started,started)
    record['cpu_completed_monotonic_s']=time.monotonic()
    record['phase_receipt']=dict(schema='activebench_first_vi_phase_v1',input_source_index=1,input_time_s=2.,
        metric_initialized_at_entry=True,gauge_generation_at_entry=0,inertial_ba_steps_at_entry=8,
        first_phase_indices=[0,2],regular_updates=phase_rows(),previous_completed_proof=dict(revision=7,manifest_sha256='a'*64,
            input_source_index=0,input_time_s=1.,metric_initialized=True,finite_state_status=True,inertial_ba_steps=8,
            episode_id='episode',native_child_pid=os.getpid()),phase_entered_monotonic_s=now-1,
        phase_completed_monotonic_s=now-.5,capture_started_monotonic_s=started)
    proof=NS(context=context,sources=sources,frontend_imu_prefixes=prefixes,rows=rows)
    def write():
        data=cp._canonical(record); path=local_root/'00000001.json'; path.write_bytes(data)
        return dict(path=str(path),sha256=cp._sha(data),commit_revision=1)
    store._received=lambda _:proof; store._native=lambda _:True
    return NS(store=store,snapshot=snapshot,record=record,proof=proof,write=write,arrays=arrays)


def test_actual_archive_authentication_is_immutable_and_probe_creates_nothing(capture):
    f=capture; ref=f.write()
    f.store._publish=lambda *a,**kw:pytest.fail('probe published')
    c,completed=f.store.authenticate_frontend_capture(f.snapshot,ref,f.proof)
    assert completed>=c['cpu_completed_monotonic_s'] and f.store._revision==0
    _,_,local=f.store._frontend_commit(f.snapshot,ref,f.proof.context,f.proof.sources,f.proof.frontend_imu_prefixes,f.proof.rows)
    f.arrays['depth'][:]=9
    assert np.all(local['arrays']['depth']==1) and not local['arrays']['depth'].flags.writeable
    assert local['frontend_boundary']==cp.FIRST_VI_BOUNDARY
    with pytest.raises(ValueError,match='probe observation'):
        f.store.publish_frontend_pose(f.snapshot,ref,f.proof)


@pytest.mark.parametrize('bad', ['mono','counter','gauge','source','clock','boundary','phase_fields','sha','pose'])
def test_early_integrity_failures_are_not_silently_forwarded(capture,bad):
    f=capture; p=f.record['phase_receipt']
    if bad=='mono':p['regular_updates'][1]['use_mono']=False
    elif bad=='counter':p['regular_updates'][0]['inertial_ba_steps_delta']=0
    elif bad=='gauge':p['gauge_generation_at_entry']=1
    elif bad=='source':p['input_source_index']=0
    elif bad=='clock':p['phase_completed_monotonic_s']=p['capture_started_monotonic_s']+100
    elif bad=='boundary':f.record['boundary']='invented'
    elif bad=='phase_fields':p['invented']=1
    elif bad=='pose':f.record['T_world_camera'][0][0]=-1
    ref=f.write()
    if bad=='sha':ref['sha256']='0'*64
    with pytest.raises(ValueError):f.store.authenticate_frontend_capture(f.snapshot,ref,f.proof)


def test_two_track_newer_previous_manifest_keeps_old_geometry_pin(capture):
    f=capture; p=f.record['phase_receipt']; m=copy.deepcopy(f.snapshot.metadata)
    m.update(revision=8,schema=f.store.native_store.schema,full_inventory=True,episode_id='episode',
        worker_preset='activebench_sync_v1',online_gaussian_mapping=True,input_watermark_s=2.,
        current_pose_time_s=2.,inertial_ba_steps=14)
    path=f.store.native_store.root/'manifests/00000008.json'; data=cp._canonical(m); path.write_bytes(data)
    p['previous_completed_proof'].update(revision=8,manifest_sha256=cp._sha(data),input_source_index=1,input_time_s=2.,inertial_ba_steps=14)
    p.update(input_source_index=2,input_time_s=3.,inertial_ba_steps_at_entry=14,regular_updates=phase_rows(14))
    f.record.update(target_joint_revision=9,input_source_id=f.proof.sources[2]['source_id'],input_source_index=2,input_time_s=3.,input_rgb_sha256='2'*64,
        source_id=f.proof.sources[2]['source_id'],source_index=2,source_time_s=3.,source_rgb_sha256='2'*64,
        imu_count=4,imu_end_s=3.,imu_sha256=cp._sha(f.proof.rows.tobytes()),inertial_ba_steps=18)
    f.store.authenticate_frontend_capture(f.snapshot,f.write(),f.proof)
    assert f.snapshot.revision==7 and f.store._revision==0
    data=path.read_bytes(); path.write_bytes(data+b' ')
    with pytest.raises(ValueError,match='manifest SHA'):
        f.store._frontend_commit(f.snapshot,f.write(),f.proof.context,f.proof.sources,f.proof.frontend_imu_prefixes,f.proof.rows)


def consumer(capture,policy):
    f=capture; c=CurrentPoseConsumer.__new__(CurrentPoseConsumer); c._frontend_pose_enabled=True; c._frontend_phase_policy=policy
    c._owner=lambda:None; c.client=NS(_pending=(2,'ingest_joint')); witness={'postbootstrap':1}
    c.admission_provider=lambda:witness; c._received_proof=f.proof
    c._frontend_pose_batch=(f.proof,copy.deepcopy(witness),time.monotonic()+100)
    c._completed_native_snapshot=f.snapshot; c.composite_store=f.store
    c.events=[]; c.record=c.events.append; c.snapshot_sink=lambda *a:pytest.fail('probe snapshot sink')
    c.publication_sink=lambda *a:pytest.fail('probe publication sink')
    return c


def test_probe_calls_neither_sink_and_final_still_forwards(capture):
    c=consumer(capture,'first_vi_phase_probe_v1')
    assert c._frontend_pose_sink(capture.write())=={'status':'validated_capture'}
    assert c.events[-1]['outcome']=='validated_capture' and c.events[-1]['forwarded_monotonic_s'] is None
    assert 'host_revision' not in c.events[-1]
    capture.record.pop('phase_receipt'); capture.record['boundary']='frontend_complete_before_shared_surface'
    forwarded=[]; c.snapshot_sink=lambda *a:forwarded.append('snapshot'); c.publication_sink=lambda *a:forwarded.append('publication')
    pin=NS(host_revision=1,pose_context=dict(pose_commit_revision=1,target_joint_revision=8),geometry_snapshot=capture.snapshot)
    def publish(*a,**kw):
        assert kw['return_authentication'] is True
        return {'payload_sha256':'d'*64},pin,time.monotonic()
    c.composite_store.publish_frontend_pose=publish
    assert c._frontend_pose_sink(capture.write())=={'status':'forwarded'}
    assert forwarded==['snapshot','publication'] and c.events[-1]['host_revision']==1


def test_early_gate_preserves_bootstrap_revocation_deadline_and_integrity(capture):
    c=consumer(capture,'first_vi_phase_probe_v1'); assert c._early_frontend_admission()
    proof,witness,deadline=c._frontend_pose_batch
    for other,until in [(None,deadline),({'different':1},deadline),(witness,time.monotonic()-1)]:
        c._frontend_pose_batch=(proof,other,until)
        assert c._early_frontend_admission() is False
    c._frontend_pose_batch=(object(),witness,deadline)
    with pytest.raises(RuntimeError,match='sealed input'):c._early_frontend_admission()


def test_default_registration_kwargs_and_nondefault_direct_gate_identity(tmp_path):
    for policy in ['final_only_v1','first_vi_phase_probe_v1','first_vi_phase_v1']:
        root=tmp_path/policy/'frontend_pose_commits'; root.mkdir(parents=True)
        c=DirectCurrentPoseClient.__new__(DirectCurrentPoseClient)
        c._direct_owner=threading.get_ident(); c.initialized=True; c._closed=False; c._pending=None
        c._direct_failure=None; c._sequence=1; c.transport='direct_call'; c.episode_id='episode'
        c.joint_state_root=str(root.parent/'joint_state'); c._record=lambda _:None
        seen=[]
        def register(**kw):
            seen.append(kw)
            ack=dict(schema='activebench_frontend_pose_registration_v1',policy=base.FRONTEND_POLICY,
                episode_id='episode',native_pid=os.getpid(),estimator_instance_id='episode:native:'+str(os.getpid()),commit_root=str(root))
            if policy!='final_only_v1':ack['frontend_phase_policy']=policy
            return ack
        c._native_worker=NS(register_frontend_pose_sink=register)
        extra={} if policy=='final_only_v1' else dict(frontend_phase_policy=policy,early_admission=lambda:True)
        c.register_frontend_pose_sink(policy=base.FRONTEND_POLICY,sink=lambda _:None,**extra)
        assert set(seen[0]) == ({'policy','sink'} if not extra else {'policy','sink','frontend_phase_policy','early_admission'})
        if extra:
            with pytest.raises(RuntimeError,match='active direct ingest'):seen[0]['early_admission']()
            c._pending=(2,'ingest_joint'); assert seen[0]['early_admission']() is True


def test_factory_rejects_unsupported_policy_before_native():
    from raum.policy.unified import build
    for options in [dict(frontend_phase_policy='unknown'),dict(frontend_phase_policy='first_vi_phase_v1'),
            dict(frontend_phase_policy='first_vi_phase_v1',goal_action_policy='goal_action_split_v1',pose_source_age_policy='no_upper_bound_v1',goal_production_policy='ready_state_v1')]:
        with pytest.raises(ValueError):build(options)


def test_actual_phase_receipt_qualifies_exact_trace_then_rejects_second_phase(monkeypatch):
    monkeypatch.setitem(sys.modules,'native_post_metric',pm)
    frontend,video,calls,events=frontend_fixture(); video.dynamics_geometry_generation=0
    trace=pm._state(video)
    from dataclasses import asdict
    owner=NS(slam=NS(video=video),joint_publisher=NS(revision=7,episode_id='terminal-test'),
        post_metric_previous_completed=asdict(trace['entry'].previous_completed_proof))
    receipts=[]
    def commit(entry):
        receipts.append(base.first_vi_phase_receipt(owner,dict(source_index=40,time=4.),entry,time.monotonic()))
    frontend._Frontend__update(False,first_phase_commit=commit)
    assert len(receipts)==1 and receipts[0]['regular_updates']==phase_rows()
    late={k:receipts[0][k] for k in ('metric_initialized_at_entry','gauge_generation_at_entry','phase_entered_monotonic_s','phase_completed_monotonic_s')}
    with pytest.raises(ValueError,match='before culling'):
        base.first_vi_phase_receipt(owner,dict(source_index=40,time=4.),late,time.monotonic())


def test_final_schema_and_default_store_still_accept_original_record(capture):
    f=capture; f.record.pop('phase_receipt'); f.record['boundary']='frontend_complete_before_shared_surface'
    f.store.frontend_phase_policy='final_only_v1'
    c,_,local=f.store._frontend_commit(f.snapshot,f.write(),f.proof.context,f.proof.sources,f.proof.frontend_imu_prefixes,f.proof.rows)
    assert set(c)==cp._FRONTEND_FIELDS|{'local_observation'}
    assert 'frontend_boundary' not in local


@pytest.mark.parametrize('policy,boundary,accepted',[
    ('first_vi_phase_probe_v1',cp.FIRST_VI_BOUNDARY,True),
    ('first_vi_phase_v1',cp.FIRST_VI_BOUNDARY,False),
    ('first_vi_phase_probe_v1','frontend_complete_before_shared_surface',False)])
def test_actual_sink_response_only_allows_capture_for_early_probe(capture,policy,boundary,accepted):
    f=capture; f.record['boundary']=boundary
    state=dict(root=Path(f.record['local_observation']['path']).parent,revision=0,
        frontend_phase_policy=policy,sink=lambda _:dict(status='validated_capture'))
    if accepted:
        ref,result=base.persist_frontend_pose(state,f.record,return_result=True)
        assert result=={'status':'validated_capture'} and Path(ref['path']).exists()
    else:
        with pytest.raises(ValueError,match='sink result'):base.persist_frontend_pose(state,f.record)


def test_early_forward_authenticates_then_uses_both_original_sinks(capture):
    f=capture; c=consumer(f,'first_vi_phase_v1'); f.store.frontend_phase_policy='first_vi_phase_v1'
    pin=NS(host_revision=3,pose_context=dict(pose_commit_revision=1,target_joint_revision=8),geometry_snapshot=f.snapshot)
    calls=[]
    def publish(*args,**kwargs):
        assert kwargs['frontend'][0]['phase_receipt']['first_phase_indices']==[0,2]
        calls.append('composite'); return {'payload_sha256':'d'*64},pin
    f.store._publish=publish
    c.snapshot_sink=lambda *a:calls.append('snapshot'); c.publication_sink=lambda *a:calls.append('publication')
    assert c._frontend_pose_sink(f.write())=={'status':'forwarded'}
    event=c.events[-1]
    assert calls==['composite','snapshot','publication']
    assert event['received_monotonic_s']<=event['authenticated_completed_monotonic_s']<=event['forwarded_monotonic_s']


@pytest.mark.parametrize('policy,expected', [('per_publication',4),('end_of_run',0)])
def test_frontend_payload_barriers_and_atomic_readback(capture, tmp_path, monkeypatch, policy, expected):
    root=tmp_path/'barriers'; root.mkdir()
    state=dict(root=root,revision=0,persistence_policy=policy,sink=lambda _: {'status':'forwarded'})
    record=copy.deepcopy(capture.record)
    with np.load(record['local_observation']['path'],allow_pickle=False) as loaded:
        arrays={key:loaded[key].copy() for key in loaded.files}
    calls=[]; original=base.os.fsync
    def sync(fd): calls.append(fd); return original(fd)
    monkeypatch.setattr(base.os,'fsync',sync)
    now=time.monotonic()
    record['local_observation']=base.persist_frontend_local_observation(state,record,arrays,False,
        'strict_positive_v1',[16,16],now,now)
    reference=base.persist_frontend_pose(state,record)
    assert len(calls)==expected and state['revision']==1
    assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest()==reference['sha256']
    assert set(p.name for p in root.iterdir())=={'00000001.json','00000001.local.npz'}
    state['revision']=0
    with pytest.raises(FileExistsError):base.persist_frontend_pose(state,record)
    assert list(root.glob('.partial-*'))  # Failed exclusive link preserves its evidence.


@pytest.mark.parametrize('bad',[None,True,'background'])
def test_frontend_invalid_persistence_fails_before_writing(tmp_path,bad):
    state=dict(root=tmp_path,revision=0,persistence_policy=bad)
    with pytest.raises(ValueError,match='persistence policy'):
        base.persist_frontend_pose(state,dict(commit_revision=1))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('ack_policy',[None,'per_publication','end_of_run'])
def test_direct_registration_authenticates_deferred_policy(tmp_path,ack_policy):
    root=tmp_path/'frontend_pose_commits'; root.mkdir()
    c=DirectCurrentPoseClient.__new__(DirectCurrentPoseClient)
    c._direct_owner=threading.get_ident(); c.initialized=True; c._closed=False; c._pending=None
    c._direct_failure=None; c._sequence=1; c.transport='direct_call'; c.episode_id='episode'
    c.persistence_policy='end_of_run'; c.joint_state_root=str(tmp_path/'joint_state'); c._record=lambda _:None
    ack=dict(schema='activebench_frontend_pose_registration_v1',policy=base.FRONTEND_POLICY,
        episode_id='episode',native_pid=os.getpid(),estimator_instance_id='episode:native:'+str(os.getpid()),commit_root=str(root))
    if ack_policy is not None:ack['persistence_policy']=ack_policy
    c._native_worker=NS(register_frontend_pose_sink=lambda **kw:ack)
    if ack_policy=='end_of_run':
        assert c.register_frontend_pose_sink(policy=base.FRONTEND_POLICY,sink=lambda _:None)==ack
    else:
        with pytest.raises(ValueError,match='identity mismatch'):
            c.register_frontend_pose_sink(policy=base.FRONTEND_POLICY,sink=lambda _:None)
        assert c._direct_failure


@pytest.mark.parametrize('policy,publisher_policy', [('per_publication','per_publication'),
    ('end_of_run','end_of_run'),('end_of_run','per_publication'),('background','background')])
def test_native_registration_uses_initialized_policy(tmp_path,monkeypatch,policy,publisher_policy):
    monkeypatch.setitem(sys.modules,'native_inertial_base',base)
    monkeypatch.setattr(base,'settings',lambda owner: ({'cpu':'fixture'},None))
    cls=actual_methods(FORK/'native_worker.py','NativeWorker',['register_frontend_pose_sink'],
        dict(threading=threading,Path=Path,os=os))
    owner=cls();owner.post_metric_settings=None;owner._frontend_pose_owner=threading.get_ident()
    owner._frontend_pose=None;owner.history=NS(frames=[]);owner.failed=False;owner.slam=None
    owner._frontend_pose_ingested=False;owner.tracked_source_indices=[]
    owner.publication_mode='joint_components_v1';owner.shared_surface=True
    owner.preset='activebench_sync_v1';owner.fill_current_pose=False
    owner.config={'Tracking':{'pgba':{'active':False}},'Training':{'parallel':False}}
    owner._inertial_calibration_sha256=base.calibration_hash({'cpu':'fixture'})
    owner.output=str(tmp_path);owner.persistence_policy=policy
    owner.joint_publisher=NS(episode_id='episode',persistence_policy=publisher_policy)
    if policy!=publisher_policy or policy=='background':
        with pytest.raises(ValueError,match='persistence policy'):
            owner.register_frontend_pose_sink(policy=base.FRONTEND_POLICY,sink=lambda _:None)
        assert owner._frontend_pose is None and not list(tmp_path.iterdir())
    else:
        ack=owner.register_frontend_pose_sink(policy=base.FRONTEND_POLICY,sink=lambda _:None)
        assert owner._frontend_pose['persistence_policy']==policy
        assert ack.get('persistence_policy','per_publication')==policy
        assert ('persistence_policy' in ack)==(policy=='end_of_run')
