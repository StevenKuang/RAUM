"""Actual worker export/publication methods with CPU tensors and synthetic SE3.

No estimator, rasterizer, optimizer or GPU function is imported or executed.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]/'native'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


worker=load('_gaussian_export_cpu_worker',ROOT/'native_worker.py')
publisher=load('_gaussian_export_cpu_publisher',ROOT/'native_joint_state.py')


def surface():
    return dict(centers=np.array([[0.,0.,2.]],np.float32),scales=np.full((1,3),.1,np.float32),
        rotations=np.array([[1.,0.,0.,0.]],np.float32),opacities=np.full((1,1),.8,np.float32),
        colors=np.full((1,3),.5,np.float32),birth_source_indices=np.array([0],np.int64),
        source_poses_w2c=np.array([[0.,0.,0.,0.,0.,0.,1.]],np.float32))


class IdentitySE3:
    """Only identity poses are supplied by this explicitly synthetic fixture."""
    def __init__(self,value):
        assert torch.equal(value,torch.tensor([0.,0.,0.,0.,0.,0.,1.]).expand_as(value))
        self.shape=value.shape[:-1]
    def inv(self): return self
    def matrix(self): return torch.eye(4).expand(*self.shape,4,4)


@pytest.fixture
def owned(tmp_path,monkeypatch):
    owner=worker.NativeWorker(); owner.shared_surface=True; owner.output=tmp_path
    owner.fill_current_pose=False; owner.acquisition_deadline_monotonic_s=50.
    owner.tracked_source_indices={0}
    calls=[]
    owner._fixture_surface_calls = []
    def forbidden(*args,**kwargs): pytest.fail('Export must not optimize or access native live parameters')
    class GS:
        gaussians=SimpleNamespace(get_xyz=torch.tensor([[0.,0.,2.]]),optimizer=SimpleNamespace(step=forbidden))
        map=finalize=forbidden
        def close_gui(self,wait): calls.append(('gui',wait))
        def surface_snapshot(self,native_context):
            owner._fixture_surface_calls.append(copy.deepcopy(native_context))
            return dict(arrays=surface(),metadata=dict(native_context=copy.deepcopy(native_context),
                map_generation=0,surface_revision=owner.joint_publisher.revision+1,gaussian_count=1,
                snapshot_completed_monotonic_s=worker.time.monotonic(),
                preparation_started_monotonic_s=10.,mapping_completed_monotonic_s=20.,
                source_mapping_complete=True,source_indices=[0],source_ids=['rgb-0'],source_times_s=[1.]))
    video=SimpleNamespace(counter=SimpleNamespace(value=1),poses=torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]),
        velos_w=torch.zeros(1,3),biass_w=torch.zeros(1,6),tstamp=torch.tensor([0.]),
        disps=torch.ones(1,1,1),images=torch.full((1,3,8,8),128,dtype=torch.uint8),
        intrinsics=torch.tensor([[1.,1.,0.,0.]]),wd=8,ht=8,IMU_initialized=True,
        Rwg=np.eye(3),init_g=[0.,1.,0.],solver_stats={'inertial_ba_steps':1},dynamics_geometry_generation=0,
        dynamics=SimpleNamespace(config={},observed=torch.tensor([True]),
            weights=lambda *a,**k:torch.ones(1,1,1)))
    owner.slam=SimpleNamespace(gs=GS(),video=video,pgba=False,_gs_parallel=False,
        gsmapping=True,args=SimpleNamespace(gsmapping=True),images=SimpleNamespace(close=lambda:calls.append('images')),
        terminate=forbidden)
    owner.prewarmed=object()
    owner.joint_publisher=publisher.ComponentPublisher(tmp_path/'native','episode',gaussian_surface=True)
    monkeypatch.setitem(sys.modules,'lietorch',SimpleNamespace(SE3=IdentitySE3))
    monkeypatch.setitem(sys.modules,'native_joint_state',publisher)
    clock=[40.]
    monkeypatch.setattr(worker,'time',SimpleNamespace(monotonic=lambda:clock[0]))
    original=owner.joint_publisher.publish
    def publish(available, *, source_index=0, before_commit=None):
        def finish(metadata,frames):
            if before_commit is not None: before_commit(metadata,frames)
            receipt=original(metadata,frames); clock[0]=available
            return receipt
        owner.joint_publisher.publish=finish
        sources=[{'source_id':'rgb-'+str(i),'source_index':i,'time':float(i+1)} for i in range(source_index+1)]
        owner.tracked_source_indices.update(range(source_index+1))
        return owner.publish_joint_completed(sources,sources[-1],np.array([[float(source_index+1),0,0,0,0,0,0.]]))
    return owner,publish,calls


def test_finite_export_preserves_arrays_versions_and_source_proof(owned):
    owner,publish,calls=owned
    publication=publish(49.)
    reference=copy.deepcopy(owner.last_surface_export)
    report=owner.export({})
    assert report['preset']==owner.preset
    assert report['finite_gaussians'] and report['gaussian_count']==1
    assert report['available_within_acquisition_budget'] and report['final_optimization'] is False
    assert report['source']==reference and report['source']['publication']==publication
    assert report['source']['descriptor']['metadata']['native_context']=={'native_revision':1}
    with np.load(report['gaussians_path'],allow_pickle=False) as arrays:
        for key,value in surface().items(): assert np.array_equal(arrays[key],value)
        assert arrays['opacities'].shape==(1,1)
        assert np.array_equal(arrays['quats_wxyz'],arrays['rotations'])
    assert json.loads((Path(report['gaussians_path']).parent/'export.json').read_text())==report
    assert not calls  # Export never terminates or mutates the live owner.
    report['source']['descriptor']['sha256']='caller-mutation'
    assert owner.last_surface_export==reference


def test_late_publication_does_not_replace_last_qualified_surface(owned):
    owner,publish,_=owned
    publish(49.); qualified=copy.deepcopy(owner.last_surface_export)
    late=publish(51.)
    assert late['revision']==2 and owner.revision==2
    assert owner.last_surface_export==qualified
    assert owner.last_surface_export['available_monotonic_s']==49.
    assert owner.export({})['source']['publication']['revision']==1


def test_at_deadline_is_qualified_but_late_only_has_no_export(owned):
    owner,publish,_=owned
    publish(50.)
    assert owner.last_surface_export['available_monotonic_s']==50.
    owner.last_surface_export=None
    publish(50.001)
    with pytest.raises(RuntimeError,match='no completed qualified'):
        owner.export({})


def test_digest_tamper_rejected_before_creating_export(owned):
    owner,publish,_=owned; publish(49.)
    path=Path(owner.last_surface_export['descriptor']['path']); path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='bytes changed'):
        owner.export({})
    assert not (owner.output/'online_gaussians').exists()


def test_hash_matching_nonfinite_artifact_is_rejected(owned):
    owner,publish,_=owned; publish(49.)
    descriptor=owner.last_surface_export['descriptor']; values=surface(); values['centers'][0,0]=np.nan
    np.savez(descriptor['path'],**values)
    descriptor['sha256']=hashlib.sha256(Path(descriptor['path']).read_bytes()).hexdigest()
    with pytest.raises(FloatingPointError,match='nonfinite'):
        owner.export({})


def test_default_export_and_close_are_idempotent_without_extra_optimization(owned):
    owner,publish,calls=owned; publish(49.)
    first=owner.export({}); second=owner.export({})
    assert first==second and first is not second
    assert owner.surface_export_sealed
    with pytest.raises(RuntimeError,match='terminal export already sealed'):
        owner._ingest({},joint=True)
    before=Path(first['gaussians_path']).read_bytes()
    result=owner.close({}); again=owner.close({})
    assert result==again and result['gaussian_export']==first
    assert Path(first['gaussians_path']).read_bytes()==before
    assert calls==[('gui',False),'images'] and owner.slam is None and owner.prewarmed is None


def test_manual_directory_then_default_close_keeps_both_exports(owned):
    owner,publish,calls=owned; publish(49.)
    manual=owner.export({'directory':str(owner.output/'manual')})
    assert not owner.surface_export_sealed and owner.shared_export_report is None
    another=owner.export({'directory':str(owner.output/'manual-second')})
    assert Path(another['gaussians_path']).is_file() and not owner.surface_export_sealed
    class SensorStageReached(Exception): pass
    def stop(*args): raise SensorStageReached
    owner.history=SimpleNamespace(stage=stop)
    with pytest.raises(SensorStageReached):
        owner._ingest(dict(frames=[],imu_samples=[],snapshot_time_s=1.),joint=True)
    closed=owner.close({})
    assert Path(manual['gaussians_path']).is_file()
    assert Path(closed['gaussian_export']['gaussians_path']).is_file()
    assert manual['gaussians_path']!=closed['gaussian_export']['gaussians_path']
    assert len(calls)==2


def test_close_cleans_owner_even_when_export_source_is_corrupt(owned):
    owner,publish,calls=owned; publish(49.)
    Path(owner.last_surface_export['descriptor']['path']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='bytes changed'):
        owner.close({})
    assert owner.slam is None and owner.prewarmed is None
    assert calls==[('gui',False),'images']
    assert not owner.surface_export_sealed


def test_gui_close_failure_still_closes_frame_store_and_drops_native(owned):
    owner,publish,calls=owned; publish(49.)
    def broken_gui(wait): raise RuntimeError('synthetic GUI close failure')
    owner.slam.gs.close_gui=broken_gui
    with pytest.raises(RuntimeError,match='GUI close failure'):
        owner.close({})
    assert calls==['images'] and owner.slam is None and owner.prewarmed is None


def test_gs_off_export_and_close_remain_unavailable_and_do_not_autoconstruct():
    owner=worker.NativeWorker(); owner.online_gaussian_mapping=False
    report=owner.export({})
    assert report['native_gaussian_export_available'] is False
    assert report['gaussians_path'] is None and report['final_optimization'] is False
    assert owner.close({})=={'closed':True,'final_optimization':False}


def online_surface_owner(owned):
    owner,publish,calls=owned
    owner.slam.online_surface_only=True
    owner.slam._surface_content_token=object()
    return owner,publish,calls


def test_online_surface_reuse_skips_detach_and_npz_but_publishes_full_new_rgb_manifest(owned,monkeypatch):
    owner,publish,_=online_surface_owner(owned)
    first=publish(45.)
    before=json.loads(Path(first['manifest_path']).read_text())
    descriptor=copy.deepcopy(before['gaussian_surface']);path=Path(descriptor['path']);blob=path.read_bytes()
    weight_calls=[]
    def weights(*a,**k):weight_calls.append(1);return torch.ones(1,1,1)
    owner.slam.video.dynamics.weights=weights
    def forbidden(*a,**k):pytest.fail('Unchanged surface detached or serialized again')
    monkeypatch.setattr(owner.slam.gs,'surface_snapshot',forbidden)
    monkeypatch.setattr(worker.np,'savez',forbidden)
    second=publish(46.,source_index=1)
    after=json.loads(Path(second['manifest_path']).read_text())
    assert weight_calls==[1]  # Full retained-frame extraction still runs.
    assert second['revision']==2 and after['input_watermark_s']==2.
    assert after['current_pose_time_s']==1. and after['current_pose_kind']=='retained_stale'
    assert after['keyframes']==before['keyframes'] and after['changed_source_ids']==[]
    assert after['surface_publication']=={'reused_artifact':True,'prepared_monotonic_s':45.}
    assert before['surface_publication']=={'reused_artifact':False,'prepared_monotonic_s':40.}
    assert after['gaussian_surface']['metadata']['snapshot_completed_monotonic_s']==40.
    expected=copy.deepcopy(descriptor);expected['metadata']['native_context']={'native_revision':2}
    assert after['gaussian_surface']==expected and path.read_bytes()==blob
    assert len(list(path.parent.glob('*.npz')))==1
    assert owner.last_surface_export['publication']==second
    assert owner.last_surface_export['descriptor']==expected
    assert before['gaussian_surface']==descriptor
    assert type(owner._committed_surface_cache[0]) is object


@pytest.mark.parametrize('token_change',[True,False])
def test_new_or_unavailable_content_token_uses_fresh_detach_file(owned,token_change):
    owner,publish,_=online_surface_owner(owned)
    first=publish(45.);old=json.loads(Path(first['manifest_path']).read_text())['gaussian_surface']
    owner.slam._surface_content_token=object() if token_change else None
    second=publish(46.)
    new=json.loads(Path(second['manifest_path']).read_text())
    assert len(owner._fixture_surface_calls)==2
    assert new['gaussian_surface']['path']!=old['path']
    assert Path(old['path']).is_file() and Path(new['gaussian_surface']['path']).is_file()
    assert new['surface_publication']=={'reused_artifact':False,'prepared_monotonic_s':45.}
    assert (owner._committed_surface_cache is not None) is token_change


def test_online_surface_corruption_is_rejected_and_revokes_last_committed_cache(owned):
    owner,publish,_=online_surface_owner(owned);first=publish(45.)
    path=Path(json.loads(Path(first['manifest_path']).read_text())['gaussian_surface']['path'])
    original=path.read_bytes();path.write_bytes(original+b'changed')
    with pytest.raises(ValueError,match='surface bytes changed'):publish(46.)
    assert owner._committed_surface_cache is None and owner.joint_publisher.revision==1
    assert len(owner._fixture_surface_calls)==1
    path.write_bytes(original)
    second=publish(47.)
    assert len(owner._fixture_surface_calls)==2
    assert json.loads(Path(second['manifest_path']).read_text())['surface_publication']['reused_artifact'] is False


def test_failed_publication_cannot_reuse_previously_committed_surface(owned):
    owner,publish,_=online_surface_owner(owned);publish(45.)
    def fail(*a):raise RuntimeError('injected manifest failure')
    with pytest.raises(RuntimeError,match='manifest failure'):publish(46.,before_commit=fail)
    assert owner._committed_surface_cache is None and owner.joint_publisher.revision==1
    assert len(owner._fixture_surface_calls)==1
    second=publish(47.)
    assert len(owner._fixture_surface_calls)==2
    assert json.loads(Path(second['manifest_path']).read_text())['surface_publication']['reused_artifact'] is False


@pytest.mark.parametrize('online',[False,None])
def test_non_online_surface_path_ignores_private_token_and_keeps_original_snapshots(owned,online):
    owner,publish,_=owned
    if online is not None:owner.slam.online_surface_only=online
    owner.slam._surface_content_token=object()
    publish(45.);second=publish(46.)
    assert len(owner._fixture_surface_calls)==2 and owner._committed_surface_cache is None
    assert 'surface_publication' not in json.loads(Path(second['manifest_path']).read_text())


def test_ingest_binds_fixed_deadline_before_sensor_or_native_work():
    owner=worker.NativeWorker(); owner.shared_surface=True
    class StopAfterDeadline(Exception): pass
    def stop(*args): raise StopAfterDeadline
    owner.history=SimpleNamespace(stage=stop)
    request=dict(frames=[],imu_samples=[],snapshot_time_s=0.,acquisition_deadline_monotonic_s=50.)
    with pytest.raises(StopAfterDeadline): owner._ingest(request,joint=True)
    assert owner.acquisition_deadline_monotonic_s==50.
    with pytest.raises(StopAfterDeadline): owner._ingest(request,joint=True)
    with pytest.raises(ValueError,match='deadline changed'):
        owner._ingest(dict(request,acquisition_deadline_monotonic_s=51.),joint=True)
    assert owner.acquisition_deadline_monotonic_s==50.


@pytest.mark.parametrize('invalid',[True,float('nan'),float('inf'),'50'])
def test_invalid_deadline_rejected_before_sensor_stage(invalid):
    owner=worker.NativeWorker(); owner.shared_surface=True
    owner.history=SimpleNamespace(stage=lambda *a:pytest.fail('must validate deadline first'))
    with pytest.raises(ValueError,match='invalid acquisition deadline'):
        owner._ingest({'acquisition_deadline_monotonic_s':invalid},joint=True)


def test_content_once_reuses_owned_committed_surface_without_reaudit(owned, monkeypatch):
    owner, publish, _ = online_surface_owner(owned)
    owner.content_audit_policy = 'content_once'
    owner.joint_publisher.content_audit_policy = 'content_once'
    first = publish(45.)
    before = json.loads(Path(first['manifest_path']).read_text())
    path = Path(before['gaussian_surface']['path'])
    original_read = Path.read_bytes
    def read(target):
        if target.suffix in ('.npz', '.npy'):
            pytest.fail('previously authenticated owned content was read again')
        return original_read(target)
    monkeypatch.setattr(Path, 'read_bytes', read)
    second = publish(46.)
    after = json.loads(Path(second['manifest_path']).read_text())
    assert len(owner._fixture_surface_calls) == 1
    assert after['keyframes'] == before['keyframes']
    assert after['component_publication']['reused_components'] == 5
    assert after['content_audit_policy'] == 'content_once'
    assert after['gaussian_surface']['path'] == str(path)
    assert after['gaussian_surface']['metadata']['native_context'] == {'native_revision': 2}
    assert after['surface_publication']['reused_artifact']
