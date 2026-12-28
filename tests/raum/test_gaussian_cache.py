"""Synthetic CPU scheduling tests: authenticated native bytes, fake map kernels.

Composite authentication is explicitly substituted here; these tests do not
qualify native reconstruction, GPU rendering, or the composite verifier.
"""
import hashlib
import copy
import importlib.util
from pathlib import Path
import threading
import time
import sys
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from raum.perception.current_pose import CompositePosePin
from raum.perception.joint_state import JointStateStore, is_validated_snapshot
from raum.planning import gaussian_map as production
from raum.planning.room_map import CapturedRoomMap, _immutable_arrays


PUBLISHER = Path(__file__).resolve().parents[2]/'native/native_joint_state.py'
spec = importlib.util.spec_from_file_location('_gaussian_cache_cpu_publisher', PUBLISHER)
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


@pytest.fixture
def snapshots(tmp_path):
    writer = publisher.ComponentPublisher(tmp_path, 'synthetic', gaussian_surface=True)
    store = JointStateStore(tmp_path, 'synthetic', gaussian_surface=True)
    def create(*, gauge=0, surface=True):
        revision = writer.revision+1
        pose = np.eye(4); pose[0, 3] = revision*.1
        record = dict(source_id='rgb-0', source_index=0, time_s=1., image_size=[1,1],
            prepared_image_size=[8,8], uncertainty_observed=True, depth_metric=True,
            depth_kind='native_video_inverse_disparity_camera_z',
            rgb_grid='prepared_RGB_sampled_at_integer_native_disparity_grid_times_8',
            arrays=dict(pose_c2w_cv=pose, prepared_rgb=np.full((1,1,3),128,np.uint8),
                depth=np.full((1,1),2.,np.float32), static_weight=np.ones((1,1),np.float32),
                intrinsics_px=np.array([1.,1.,0.,0.])))
        metadata = dict(completed_monotonic_s=time.monotonic(), input_watermark_s=float(revision),
            tracking_watermark_s=float(revision), imu_watermark_s=float(revision),
            metric_initialized=True, inertial_ba_steps=revision, finite_state_status=True,
            estimated_gravity_direction=[0.,1.,0.], current_pose_c2w_cv=pose.tolist(),
            current_pose_time_s=1., current_pose_source_id='rgb-0',
            current_pose_kind='retained_current' if revision==1 else 'retained_stale',
            worker_preset='activebench_sync_v1', online_gaussian_mapping=True,
            publication_boundary=publisher.GAUSSIAN_BOUNDARY, estimator_instance_id='synthetic:native:cpu',
            estimator_world_gauge='native_estimated_world_no_GT_orientation',
            estimator_gauge_generation=gauge)
        if surface:
            path = tmp_path/f'surface-{revision}.npz'
            np.savez(path, centers=np.array([[0.,0.,2.]],np.float32),
                scales=np.full((1,3),.1,np.float32), rotations=np.array([[1.,0.,0.,0.]],np.float32),
                opacities=np.full((1,1),.8,np.float32), colors=np.full((1,3),.5,np.float32),
                birth_source_indices=np.array([0],np.int64),
                source_poses_w2c=np.array([[-pose[0,3],0.,0.,0.,0.,0.,1.]]))
            metadata['gaussian_surface'] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                metadata=dict(native_context={'native_revision':revision}, map_generation=gauge,
                    gaussian_count=1, source_mapping_complete=True,
                    surface_revision=revision, source_indices=[0], source_ids=['rgb-0'], source_times_s=[1.]))
        receipt = writer.publish(metadata,[record])
        result = store.load(receipt['manifest_path'],receipt['manifest_sha256'])
        assert is_validated_snapshot(result)
        return result
    return create


def pin(snapshot):
    pose = np.eye(4)
    # Keep roll and translation in the request; do not reduce to yaw.
    pose[:3,:3] = [[1,0,0],[0,0,-1],[0,1,0]]
    pose[:3,3] = [3,4,5]
    context = MappingProxyType(dict(T_world_camera=pose.tolist(), time_s=float(snapshot.revision)+.2,
        native_revision=snapshot.revision, native_manifest_sha256=snapshot.manifest_sha256,
        native_manifest_path=snapshot.manifest_path, geometry_signature=snapshot.geometry_signature,
        host_revision=snapshot.revision*10))
    return CompositePosePin(snapshot,context,{},'synthetic-host','synthetic-digest',snapshot.revision*10,'synthetic')


class Builder:
    def __init__(self):
        self.started = {}; self.release = {}; self.records = []; self.seen = []
        self.active = self.max_active = 0
        self.fail = set(); self.removed = set()

    def gate(self, revision):
        self.started.setdefault(revision,threading.Event())
        self.release.setdefault(revision,threading.Event())

    def build(self, snapshot):
        revision = snapshot.revision
        self.gate(revision); self.seen.append(revision)
        self.active += 1; self.max_active = max(self.max_active,self.active)
        self.started[revision].set()
        try:
            if not self.release[revision].wait(2.):
                raise TimeoutError('synthetic builder gate was not released')
            if revision in self.fail:
                raise ValueError('synthetic native build failure')
            if revision in self.removed:
                try:
                    raise FileNotFoundError('synthetic retired surface block r%d' % revision)
                except FileNotFoundError as missing:
                    raise ValueError('Gaussian surface authentication failed: %s' % missing) from missing
            gravity = np.eye(4); gravity[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
            evidence = SimpleNamespace(gravity_transform=gravity,current_pose=np.eye(4),current_pose_time_s=1.,
                diagnostics={'native_revision':revision},
                geometry=_immutable_arrays({'rows':np.array([[revision,0,2.]])}))
            accepted = _immutable_arrays({'accepted_point_index':np.array([0]),'source_index':np.array([0])})
            return snapshot,evidence,accepted,dict(completed_monotonic_s=time.monotonic(),
                map_native_revision=revision,map_source_time_s=1.,surface_revision=revision,
                gauge_identity=list(production.gauge_identity(snapshot)))
        finally:
            self.active -= 1


def eventually(predicate):
    end = time.monotonic()+1.
    while not predicate() and time.monotonic()<end:
        time.sleep(.002)
    assert predicate()


@pytest.fixture
def cache(monkeypatch):
    # Only CPU scheduling is qualified: real CompositePoseStore is tested elsewhere.
    monkeypatch.setattr(production,'is_validated_composite',lambda value:isinstance(value,CompositePosePin))
    builder = Builder()
    owner = production.GaussianRoomMap('.', [[-5,-5,-5],[5,5,5]], device='cpu',
        episode_deadline_monotonic_s=time.monotonic()+30.,record=builder.records.append)
    monkeypatch.setattr(owner,'_build',builder.build)
    yield owner,builder
    for release in builder.release.values():
        release.set()
    owner.close(time.monotonic()+3.)


def unavailable(owner, request):
    with pytest.raises(production.GaussianCachePending,match='not yet complete'):
        owner.update_composite(request, time.monotonic()+1.)


def test_request_graph_wrappers_do_not_mutate_completed_cache():
    source = SimpleNamespace(voxel_map=SimpleNamespace(graph=SimpleNamespace(dense_graph={'base': ()})))
    first = production.request_evidence(source)
    second = production.request_evidence(source)
    first.voxel_map.graph.dense_graph = {'request': ()}
    assert first is not source and first.voxel_map is not source.voxel_map
    assert first.voxel_map.graph is not source.voxel_map.graph
    assert second.voxel_map.graph is not first.voxel_map.graph
    assert source.voxel_map.graph.dense_graph == second.voxel_map.graph.dense_graph == {'base': ()}


def main_agent(cache,snapshot,monkeypatch,*,gaussian=True):
    """Real unified/current-pose/room/joint plan chain; synthetic verified pin."""
    from activebench.api import AgentAction
    from activebench.realtime_protocol import StateRef
    from raum.policy import current_pose
    from raum.policy.unified import RaumUnifiedAgent
    maps,builder=cache
    request_pin=pin(snapshot)
    monkeypatch.setattr(current_pose,'is_validated_composite',lambda value:value is request_pin)
    owner=RaumUnifiedAgent.__new__(RaumUnifiedAgent)
    now=time.monotonic()
    owner.config=dict(gaussian_surface=gaussian,bootstrap_policy='none')
    owner.condition=threading.Condition()
    owner.context=dict(epoch_monotonic_s=now-request_pin.pose_context['time_s'],
                       deadline_monotonic_s=maps._deadline)
    owner.error=None; owner.stop=False; owner.ever_ready=True
    owner.bootstrap_only=False; owner.planner_owner=None; owner.motion_gate=None; owner.panorama_pending=None
    owner._current_pose_admission={}; owner._composite_reader=object(); owner._active_pose_pin=None
    owner._observer_map_export=False; owner._display_cancelled=False
    owner.maps=maps; owner.planner_store=object(); owner.room_runtime_policy='causal_room_runtime_v1'
    owner._latest_native_identity=snapshot.revision,production.gauge_identity(snapshot)
    owner.latest_motion_generation=7
    anchor=dict(controller_anchor_id='original-anchor',measurement_time_s=request_pin.pose_context['time_s'],motion_generation=7)
    owner.delivered_anchors={'original-anchor':anchor}
    state=StateRef(request_pin.host_revision,request_pin.pose_context['time_s'],now-.02,now-.01,request_pin.manifest_path).to_dict()
    publication=dict(state_ref=state,ready_for_planning=True,planning_anchor=anchor,
                     payload_sha256=request_pin.manifest_sha256)
    owner.publications={request_pin.host_revision:publication}
    owner.snapshot_handoff=SimpleNamespace(lookup=lambda publication:request_pin)
    records=[]; planned=[]
    owner._record=records.append
    planner=SimpleNamespace(last_catalog=None,_diagnostics={},_ensure_planner=lambda:None,
        _check_recovery_deadline=lambda phase:None,_sync=lambda:None,decision_diagnostics=lambda:{'cpu_planner':True})
    action=AgentAction.move_rel([.1,0,0])
    def plan(stamp):
        planned.append((stamp,owner._active_pose_pin,planner._evidence.current_pose.copy()))
        return action
    planner._plan=plan; owner.planner=planner
    request=dict(request_id='request-1',state_ref=copy.deepcopy(state),anchor_id='original-anchor',
        reference_time_s=anchor['measurement_time_s'],motion_generation=7,submitted_monotonic_s=now,
        deadline_monotonic_s=maps._deadline)
    return owner,request,state,records,planned,action,request_pin


def test_actual_main_plan_cold_hover_then_completed_cache_enters_planning(cache,snapshots,monkeypatch):
    from activebench.api import AgentAction
    owner,request,state,records,planned,action,request_pin=main_agent(cache,snapshots(),monkeypatch)
    original=copy.deepcopy(request)
    response=owner.plan({},state_ref=state,request=request)
    assert response.to_dict()==AgentAction.hover(.2).to_dict()
    assert request==original and not planned
    assert owner._diagnostics['gaussian_cache_pending'] is True
    pending=[row for row in records if row['event']=='native_map_update_end'][-1]
    assert pending['status']=='pending' and not pending['success'] and 'error' not in pending
    assert pending['map_diagnostics']['request_native_revision']==1
    assert not cache[0]._closed
    eventually(lambda:1 in cache[1].release)
    cache[1].release[1].set(); eventually(lambda:cache[0]._complete is not None)
    next_request=dict(request,request_id='request-2',submitted_monotonic_s=time.monotonic())
    second_original=copy.deepcopy(next_request)
    assert owner.plan({},state_ref=state,request=next_request) is action
    assert len(planned)==1 and planned[0][1] is request_pin
    assert planned[0][0]==request['reference_time_s'] and next_request==second_original
    assert planned[0][2][0,3]==pytest.approx(-4.)  # Cache gravity transform times original full pose.
    assert [row for row in records if row['event']=='native_map_update_end'][-1]['status']=='completed'


def test_actual_main_plan_keeps_builder_failure_fatal(cache,snapshots,monkeypatch):
    owner,request,state,records,planned,_,_=main_agent(cache,snapshots(),monkeypatch)
    cache[1].fail.add(1)
    owner.plan({},state_ref=state,request=request)
    eventually(lambda:1 in cache[1].release); cache[1].release[1].set()
    eventually(lambda:cache[0]._failure is not None)
    with pytest.raises(RuntimeError,match='builder failed'):
        owner.plan({},state_ref=state,request=dict(request,request_id='request-2'))
    assert not planned
    failure=[row for row in records if row['event']=='native_map_update_end'][-1]
    assert failure['status']=='failed' and failure['error']['type']=='RuntimeError'


def test_actual_main_plan_does_not_mask_closed_admission(cache,snapshots,monkeypatch):
    owner,request,state,records,planned,_,_=main_agent(cache,snapshots(),monkeypatch)
    cache[0].stop_admission()
    with pytest.raises(RuntimeError,match='admission closed'):
        owner.plan({},state_ref=state,request=request)
    assert not planned
    assert [row for row in records if row['event']=='native_map_update_end'][-1]['status']=='failed'


def test_actual_main_plan_does_not_mask_invalid_request_geometry(cache,snapshots,monkeypatch):
    owner,request,state,records,planned,_,request_pin=main_agent(cache,snapshots(),monkeypatch)
    owner.plan({},state_ref=state,request=request)
    eventually(lambda:1 in cache[1].release); cache[1].release[1].set()
    eventually(lambda:cache[0]._complete is not None)
    # Synthetic authentication is explicitly substituted by this fixture; the
    # actual map geometry validator must still reject a non-rigid pose.
    request_pin.pose_context['T_world_camera'][0][0]=2.
    with pytest.raises(ValueError):
        owner.plan({},state_ref=state,request=dict(request,request_id='request-2'))
    assert not planned
    failure=[row for row in records if row['event']=='native_map_update_end'][-1]
    assert failure['status']=='failed' and failure['error']['type']=='ValueError'


def test_historical_mode_does_not_catch_new_pending_exception(cache,snapshots,monkeypatch):
    owner,request,state,records,planned,_,_=main_agent(cache,snapshots(),monkeypatch,gaussian=False)
    with pytest.raises(production.GaussianCachePending):
        owner.plan({},state_ref=state,request=request)
    assert not planned
    assert [row for row in records if row['event']=='native_map_update_end'][-1]['status']=='failed'


def test_one_build_latest_pending_requests_return_without_waiting(cache,snapshots):
    owner,builder = cache
    requests = [pin(snapshots()) for _ in range(4)]
    started = time.monotonic(); unavailable(owner,requests[0])
    assert time.monotonic()-started < .5
    eventually(lambda:builder.seen==[1])
    for request in requests[1:]:
        unavailable(owner,request)
    with owner._condition:
        assert owner._building==1 and owner._pending.revision==4
    builder.release[1].set()
    eventually(lambda:builder.seen==[1,4])
    assert builder.active==builder.max_active==1
    assert 2 not in builder.started and 3 not in builder.started


def test_old_cache_keeps_real_sources_and_uses_request_owned_pose(cache,snapshots):
    owner,builder = cache
    first = pin(snapshots()); unavailable(owner,first)
    eventually(lambda:1 in builder.release); builder.release[1].set()
    eventually(lambda:owner._complete is not None)
    second = pin(snapshots())
    result = owner.update_composite(second,time.monotonic()+1.)
    source,view,accepted = owner.planning_context()
    cached_evidence = owner._complete[1]
    assert source is first.geometry_snapshot and source.revision==1
    assert result['request_native_revision']==2 and result['map_native_revision']==1
    assert result['input_watermark_s']==1. and owner.current_pose_pin is second
    assert np.allclose(view.current_pose,view.gravity_transform@second.pose_context['T_world_camera'])
    assert view.current_pose_time_s==2.2 and cached_evidence.current_pose_time_s==1.
    assert np.array_equal(cached_evidence.current_pose,np.eye(4))
    assert view.geometry is cached_evidence.geometry and view is not cached_evidence
    with pytest.raises(ValueError):
        view.geometry['rows'].setflags(write=True)
    with pytest.raises(ValueError):
        accepted['accepted_point_index'].setflags(write=True)
    assert second.pose_context['T_world_camera'][0][3]==3  # controller anchor unchanged


def test_new_gauge_invalidates_old_committed_context_immediately(cache,snapshots):
    owner,builder = cache
    first = pin(snapshots()); unavailable(owner,first)
    eventually(lambda:1 in builder.release); builder.release[1].set()
    eventually(lambda:owner._complete is not None)
    owner.update_composite(first,time.monotonic()+1.)
    assert owner.committed_snapshot is first.geometry_snapshot
    newer = pin(snapshots(gauge=1)); unavailable(owner,newer)
    assert owner._complete is None
    assert owner.committed_snapshot is None
    assert owner.evidence is None and owner.current_pose_pin is None


def test_delayed_old_gauge_completion_is_never_admitted(cache,snapshots):
    owner,builder = cache
    unavailable(owner,pin(snapshots()))
    eventually(lambda:1 in builder.release)
    newer = pin(snapshots(gauge=1)); unavailable(owner,newer)
    builder.release[1].set()
    eventually(lambda:2 in builder.release)
    assert owner._complete is None
    assert builder.records[0]['map_native_revision']==1 and not builder.records[0]['admitted']
    builder.release[2].set(); eventually(lambda:owner._complete is not None)
    assert owner._complete[0] is newer.geometry_snapshot


def test_close_timeout_is_honest_then_join_discards_inflight_and_pending(cache,snapshots):
    owner,builder = cache
    unavailable(owner,pin(snapshots())); eventually(lambda:1 in builder.release)
    unavailable(owner,pin(snapshots()))
    with pytest.raises(TimeoutError,match='did not join'):
        owner.close(time.monotonic())
    assert owner._thread.is_alive() and owner._pending is None
    builder.release[1].set()
    receipt = owner.close(time.monotonic()+1.)
    assert receipt==dict(joined=True,builder_failed=False)
    assert builder.seen==[1] and owner._complete is None
    assert not builder.records[0]['admitted']


def test_cancel_stops_admission_without_signalling_other_threads(cache,snapshots):
    owner,builder = cache
    request = pin(snapshots()); unavailable(owner,request)
    eventually(lambda:1 in builder.release)
    owner.stop_admission()
    with pytest.raises(RuntimeError,match='admission closed'):
        owner.update_composite(request)
    assert owner._thread.is_alive()
    builder.release[1].set(); owner._thread.join(1.)
    assert not owner._thread.is_alive() and owner._complete is None


def test_build_failure_retained_and_propagated_with_cleanup_receipt(cache,snapshots):
    owner,builder = cache
    builder.fail.add(1)
    request = pin(snapshots()); unavailable(owner,request)
    eventually(lambda:1 in builder.release); builder.release[1].set()
    eventually(lambda:owner._failure is not None)
    with pytest.raises(RuntimeError,match='builder failed') as error:
        owner.update_composite(request)
    assert isinstance(error.value.__cause__,ValueError)
    owner._thread.join(1.)
    assert builder.records[-1]['event']=='gaussian_cache_failed'
    assert owner.close(time.monotonic()+1.)==dict(joined=True,builder_failed=True)


def test_retired_surface_payload_is_cancelled_when_a_newer_snapshot_follows(cache,snapshots):
    # A consumer that fell behind builds a snapshot whose surface blocks the native already retired.
    owner,builder = cache
    first, second = snapshots(), snapshots()
    builder.removed.add(first.revision)
    unavailable(owner,pin(first)); eventually(lambda:first.revision in builder.release)
    unavailable(owner,pin(second))
    builder.release[first.revision].set()
    eventually(lambda:second.revision in builder.release); builder.release[second.revision].set()
    eventually(lambda:any(r['event']=='gaussian_cache_completed' for r in builder.records))
    cancelled = [r for r in builder.records if r['event']=='gaussian_cache_cancelled']
    assert owner._failure is None and len(cancelled)==1
    assert cancelled[0]['reason']=='superseded_surface_payload_removed' and cancelled[0]['newer_revision']==second.revision


def test_retired_surface_payload_without_a_newer_snapshot_stays_fatal(cache,snapshots):
    owner,builder = cache
    owner._superseded_wait_s = .05
    only = snapshots()
    builder.removed.add(only.revision)
    unavailable(owner,pin(only)); eventually(lambda:only.revision in builder.release)
    builder.release[only.revision].set()
    eventually(lambda:owner._failure is not None)
    assert production.surface_payload_removed(owner._failure)
    assert builder.records[-1]['event']=='gaussian_cache_failed'


def test_episode_deadline_drops_completed_work(cache,snapshots):
    owner,builder = cache
    unavailable(owner,pin(snapshots())); eventually(lambda:1 in builder.release)
    owner._deadline=time.monotonic()-.1
    builder.release[1].set(); eventually(lambda:bool(builder.records))
    assert not builder.records[0]['admitted'] and owner._complete is None


def test_actual_build_cancellation_checkpoint_reports_cancel_not_failure(cache,snapshots,monkeypatch):
    owner,builder = cache
    entered, release = threading.Event(),threading.Event()
    owner._build = production.GaussianRoomMap._build.__get__(owner)
    def cpu_rebuild(candidate, snapshot, deadline_monotonic_s):
        entered.set()
        assert release.wait(1.)
        # Real nested Evidence cancellation check; no native stack is constructed.
        candidate._check_deadline(deadline_monotonic_s,'synthetic CPU frame boundary')
        return {'metric_accepted':0}
    monkeypatch.setattr(production.R3ConEvidence,'rebuild',cpu_rebuild)
    try:
        unavailable(owner,pin(snapshots()))
        assert entered.wait(1.)
        owner.stop_admission(); release.set()
        receipt = owner.close(time.monotonic()+1.)
        assert receipt==dict(joined=True,builder_failed=False)
        assert owner._failure is None and owner._complete is None
        assert builder.records[-1]['event']=='gaussian_cache_cancelled'
    finally:
        release.set()


def test_actual_build_binds_metric_once_and_captures_exact_source(cache,snapshots,monkeypatch):
    owner,_=cache
    snapshot=snapshots()
    calls=[]
    from raum.planning import navigation_cache
    navigation, navigation_calls = object(), []
    def prepare_navigation(voxel, table, *, source_identity, check, previous=None):
        navigation_calls.append((voxel, table, source_identity))
        check('synthetic_navigation_capture_boundary')
        return navigation
    monkeypatch.setattr(navigation_cache, 'prepare_navigation', prepare_navigation)
    accepted_data=dict(hidden_points=np.array([0]),normaliz_ray_points=np.array([[0.,0.,1.]]),
                       dist_points=np.array([2.]))
    class CPUMetric:
        def update_all(self,data):
            calls.append((self,data))
            return 'updated-once'
    def cpu_stack(candidate):
        candidate.metric_map=CPUMetric()
    def cpu_frame(candidate,frame,*,coded_depth=None):
        data=candidate._get_visible_points({'pixel_contrib':np.array([[0,0]])})
        assert data is accepted_data
        assert candidate.metric_map.update_all(data)=='updated-once'
        return {'metric_accepted':1}
    def cpu_rebuild(candidate,legacy,deadline_monotonic_s):
        # Execute both real nested hooks: stack binding and source context.
        candidate._new_native_stack()
        frame=SimpleNamespace(source_id='rgb-0',time_s=1.,uncertainty_observed=True,
            static_weight=np.array([[.75]],np.float32),
            pose_c2w_cv=snapshot.component('rgb-0','pose_c2w_cv'))
        return candidate._update_frame(frame)
    monkeypatch.setattr(production.R3ConEvidence,'_new_native_stack',cpu_stack)
    monkeypatch.setattr(production.R3ConEvidence,'_update_frame',cpu_frame)
    monkeypatch.setattr(production.R3ConEvidence,'rebuild',cpu_rebuild)
    monkeypatch.setitem(sys.modules,'utils.operations',SimpleNamespace(get_visible_points=lambda *a,**k:accepted_data))
    source,evidence,accepted,receipt=production.GaussianRoomMap._build(owner,snapshot)
    assert evidence.navigation_cache is navigation
    assert navigation_calls == [(None, None, production.navigation_source_identity(snapshot))]
    assert source is snapshot and calls==[(evidence.metric_map,accepted_data)]
    assert accepted['accepted_point_index'].tolist()==[0]
    assert accepted['accepted_source_id'].tolist()==['rgb-0']
    assert accepted['accepted_source_index'].tolist()==[0]
    assert accepted['accepted_time_s'].tolist()==[1.]
    assert accepted['accepted_static_weight'].tolist()==[.75]
    assert accepted['accepted_observed'].tolist()==[True]
    assert receipt['native_rebuild']['metric_accepted']==1


def test_unbound_episode_deadline_cannot_start_a_builder(cache,snapshots):
    owner,builder = cache
    owner._deadline = None
    with pytest.raises(ValueError,match='actual episode deadline'):
        owner.update_composite(pin(snapshots()),time.monotonic()+1.)
    assert owner._thread is None and not builder.seen


def test_expired_request_cannot_enqueue_or_renew_cache(cache,snapshots):
    owner,builder = cache
    with pytest.raises(TimeoutError,match='deadline exhausted'):
        owner.update_composite(pin(snapshots()),time.monotonic()-1.)
    assert owner._pending is None and owner._thread is None and not builder.seen


def test_default_captured_map_retains_synchronous_interface():
    original = CapturedRoomMap('.', [[-1,-1,-1],[1,1,1]],device='cpu')
    assert original._room_pin is None and original.current_pose_pin is None
    assert not hasattr(original,'_pending') and not hasattr(original,'_thread')
    assert original.update_composite is not production.GaussianRoomMap.update_composite


def same_content(snapshot, other):
    # CPU scheduling fixture supplies identities; payload authentication is
    # tested by JointStateStore, not by this deliberately synthetic builder.
    from dataclasses import replace
    return replace(snapshot, geometry_signature=other.geometry_signature)


def test_completed_content_skip_preserves_original_source_and_times(cache,snapshots):
    owner,builder=cache
    first=pin(snapshots()); unavailable(owner,first)
    eventually(lambda:1 in builder.release); builder.release[1].set()
    eventually(lambda:owner._complete is not None)
    completed=owner._complete
    newer=pin(same_content(snapshots(),first.geometry_snapshot))
    receipt=owner.update_composite(newer,time.monotonic()+1.)
    assert owner._submitted_revision==2 and owner._pending is None
    assert owner._building_identity is None and builder.seen==[1]
    assert owner._complete is completed
    assert owner.planning_context()[0] is first.geometry_snapshot
    assert owner.current_pose_pin is newer
    assert receipt['map_native_revision']==1 and receipt['request_native_revision']==2
    assert receipt['completed_monotonic_s']==completed[3]['completed_monotonic_s']
    assert receipt['map_source_time_s']==completed[3]['map_source_time_s']
    assert completed[1].current_pose_time_s==1.


def test_latest_building_identity_takes_priority_over_old_complete(cache,snapshots):
    owner,builder=cache
    first=pin(snapshots()); unavailable(owner,first)
    eventually(lambda:1 in builder.release); builder.release[1].set()
    eventually(lambda:owner._complete is not None)
    second=pin(snapshots()); owner.update_composite(second,time.monotonic()+1.)
    eventually(lambda:2 in builder.release)
    third=pin(same_content(snapshots(),first.geometry_snapshot))
    owner.update_composite(third,time.monotonic()+1.)
    assert owner._building==2
    assert owner._pending is third.geometry_snapshot
    builder.release[2].set(); eventually(lambda:3 in builder.release)
    assert builder.seen==[1,2,3]


def test_latest_pending_identity_takes_priority_over_building(cache,snapshots):
    owner,builder=cache
    first=pin(snapshots()); unavailable(owner,first)
    eventually(lambda:1 in builder.release)
    second=pin(snapshots()); unavailable(owner,second)
    third=pin(same_content(snapshots(),second.geometry_snapshot)); unavailable(owner,third)
    assert owner._pending is second.geometry_snapshot
    assert owner._submitted_revision==3 and owner._building==1
    builder.release[1].set(); eventually(lambda:2 in builder.release)
    assert builder.seen==[1,2]


def test_matching_building_content_skips_queue_but_new_gauge_builds(cache,snapshots):
    owner,builder=cache
    first=pin(snapshots()); unavailable(owner,first)
    eventually(lambda:1 in builder.release)
    second=pin(same_content(snapshots(),first.geometry_snapshot)); unavailable(owner,second)
    assert owner._pending is None and owner._submitted_revision==2
    third=pin(same_content(snapshots(gauge=1),first.geometry_snapshot)); unavailable(owner,third)
    assert owner._pending is third.geometry_snapshot
    builder.release[1].set(); eventually(lambda:3 in builder.release)
    assert builder.seen==[1,3]
    builder.release[3].set(); eventually(lambda:owner._complete is not None)
    assert owner._building_identity is None


def producer_pin(snapshot, *, watermark=None):
    value = pin(snapshot)
    context = dict(value.pose_context, received_input_watermark_s=(
        snapshot.metadata['input_watermark_s'] if watermark is None else watermark))
    from dataclasses import replace
    return replace(value, pose_context=MappingProxyType(context))


def test_independent_map_offer_builds_without_ever_claiming_request_owner(cache, snapshots):
    owner, builder = cache
    current = producer_pin(snapshots())
    fields = ('_owner_thread', '_room_pin', 'evidence', '_current_pose_pin',
        'committed_derived_revision', 'committed_geometry_signature')
    original = tuple(getattr(owner, name) for name in fields)
    builder.gate(1)
    result = owner.offer_composite(current, episode_deadline_monotonic_s=owner._deadline)
    assert result['queued'] and builder.started[1].wait(1.)
    assert tuple(getattr(owner, name) for name in fields) == original
    assert owner.completed_context(current) is None
    builder.release[1].set()
    eventually(lambda: owner.completed_context(current) is not None)
    context = owner.completed_context(current)
    assert context[0] is current.geometry_snapshot
    assert tuple(getattr(owner, name) for name in fields) == original
    assert owner.offer_composite(current, episode_deadline_monotonic_s=owner._deadline)['reason'] == 'deduplicated'


def test_independent_completion_cannot_supply_future_geometry_or_received_input(cache, snapshots):
    owner, builder = cache
    first, second = producer_pin(snapshots()), producer_pin(snapshots())
    builder.gate(2)
    owner.offer_composite(second, episode_deadline_monotonic_s=owner._deadline)
    assert builder.started[2].wait(1.)
    builder.release[2].set(); eventually(lambda: owner._complete is not None)
    assert owner.completed_context(first) is None  # Map revision is in the pin's future.
    assert owner.completed_context(producer_pin(second.geometry_snapshot, watermark=1.)) is None
    assert owner.completed_context(second) is not None


def test_read_only_rpc_cannot_offer_work_or_regress_independent_gauge(cache, snapshots):
    owner, builder = cache
    first = producer_pin(snapshots())
    builder.gate(1)
    owner.offer_composite(first, episode_deadline_monotonic_s=owner._deadline)
    assert builder.started[1].wait(1.)
    builder.release[1].set(); eventually(lambda: owner._complete is not None)
    owner.update_composite(first, time.monotonic()+1., offer=False)
    newer = producer_pin(snapshots(gauge=1))
    owner.offer_composite(newer, episode_deadline_monotonic_s=owner._deadline)
    wanted = owner._wanted_gauge
    with pytest.raises(production.GaussianCachePending):
        owner.update_composite(first, time.monotonic()+1., offer=False)
    assert owner._wanted_gauge == wanted
    assert owner._room_pin is None and owner.evidence is None
    assert owner._submitted_revision == newer.geometry_snapshot.revision


def test_mailbox_bind_deadline_once_and_closed_offer_never_restarts(cache, snapshots):
    owner, builder = cache
    current = producer_pin(snapshots())
    original = owner._deadline
    owner._deadline = None
    assert owner._thread is None
    owner.bind_episode_deadline(original)
    with pytest.raises(ValueError, match='original episode deadline'):
        owner.offer_composite(current, episode_deadline_monotonic_s=original+1.)
    assert owner._thread is None
    owner.stop_admission()
    assert owner.offer_composite(current, episode_deadline_monotonic_s=original)['reason'] == 'closed_or_episode_expired'
    assert owner._thread is None and owner._pending is None


def test_default_rpc_cache_eligibility_does_not_inherit_ready_only_future_guard(cache, snapshots):
    owner, builder = cache
    first, second = producer_pin(snapshots()), producer_pin(snapshots())
    builder.gate(2)
    owner.offer_composite(second, episode_deadline_monotonic_s=owner._deadline)
    assert builder.started[2].wait(1.)
    builder.release[2].set(); eventually(lambda: owner._complete is not None)
    assert owner.completed_context(first) is None
    # Existing default same-gauge cache binding remains unchanged by this opt-in.
    result = owner.update_composite(first, time.monotonic()+1.)
    assert result['map_native_revision'] == 2 and result['request_native_revision'] == 1
