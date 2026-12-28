"""CPU treatment scope: old pose may pass; local age and original clocks do not."""
import copy
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from raum.policy import goal_actions as policy
from raum.policy import joint
from raum.planning import goal_actions as goal
from raum.planning import room_planner as room
from test_goal_actions import owner as planner_owner, admission_fixture, batch


def method_owner(monkeypatch, choice='no_upper_bound_v1'):
    monkeypatch.setattr(policy.time,'monotonic',lambda:110.2)
    owner=object.__new__(policy.RaumGoalActionAgent)
    owner.pose_source_age_policy=choice;owner.goal_production_policy='rpc_v1'
    owner.context=dict(epoch_monotonic_s=100.,deadline_monotonic_s=120.)
    owner.bootstrap_only=False;owner.ever_ready=True;owner.takeoff_goal={'terminal':'command_completed'}
    owner.latest_motion_generation=3
    owner.delivered_anchors={'source':dict(measurement_time_s=1.,motion_generation=3)}
    owner.room_runtime_policy='causal_room_runtime_v1'
    owner.condition=threading.Condition();owner.publications={};owner.callbacks={'state':lambda _:None}
    owner.config={'bootstrap_policy':'vertical_cycle_040_020_4s_cw_v1'}
    owner.panorama_counts={'completed':0};owner.continuous_scan=None
    owner.full_scan_terminal_time_s=0.;owner.full_scan_publication_floor=0
    owner.stop=False;owner.error=None;owner.last_usable_monotonic_s=101.
    owner._record=lambda _:None
    return owner


def request():
    return dict(request_id='old',anchor_id='source',reference_time_s=1.,motion_generation=3,
        state_ref={'revision':1},submitted_monotonic_s=110.,deadline_monotonic_s=120.)


def test_method_removes_only_postbootstrap_estimated_pose_upper_bound(monkeypatch):
    owner=method_owner(monkeypatch);req=request();original=copy.deepcopy(req)
    assert owner._usable_anchor(req)
    assert owner._planning_deadline(req)==pytest.approx(111.9)
    assert not owner._usable_anchor(dict(req,state_ref=None))
    assert owner._planning_deadline(dict(req,state_ref=None))==pytest.approx(102.9)
    owner.takeoff_goal['terminal']='running'
    assert not owner._usable_anchor(req)
    owner.takeoff_goal['terminal']='command_completed'
    owner.pose_source_age_policy='bounded_v1'
    assert not owner._usable_anchor(req) and owner._planning_deadline(req)==pytest.approx(102.9)
    owner.pose_source_age_policy='no_upper_bound_v1'
    owner.latest_motion_generation=4
    assert not owner._usable_anchor(req)
    with pytest.raises(ValueError,match='exact delivered'):
        owner._usable_anchor(dict(req,anchor_id='unknown'))
    owner.latest_motion_generation=3
    owner.delivered_anchors['source']['measurement_time_s']=11.
    assert not owner._usable_anchor(dict(req,reference_time_s=11.))
    assert req==original
    owner.context['deadline_monotonic_s']=111.
    assert owner._planning_deadline(req)==111.


def ready(stamp=1., generation=3):
    return dict(state_ref={'revision':1},planning_anchor=dict(controller_anchor_id='source',
        measurement_time_s=stamp,motion_generation=generation),ready_for_planning=True)


@pytest.mark.parametrize('choice,stamp,generation,expected',[
    ('bounded_v1',1.,3,101.),('no_upper_bound_v1',1.,3,110.2),
    ('no_upper_bound_v1',11.,3,101.),('no_upper_bound_v1',1.,4,101.)])
def test_same_policy_refreshes_watchdog_without_disabling_its_original_30_seconds(monkeypatch,choice,stamp,generation,expected):
    owner=method_owner(monkeypatch,choice)
    owner._published(ready(stamp,generation))
    assert owner.last_usable_monotonic_s==expected
    assert joint.RaumJointAgent._watchdog_deadline(owner)==expected+30.


def test_first_postbootstrap_ready_gate_is_still_bounded(monkeypatch):
    owner=method_owner(monkeypatch);owner.ever_ready=False
    owner._published(ready())
    assert owner.publications[1]['ready_for_planning'] is False
    assert not owner.ever_ready and owner.last_usable_monotonic_s==101.


def qualification_context(value, *, now=10.2, stamp=1., evidence=None):
    pose=np.eye(4) if evidence is None else evidence.current_pose
    m=dict(episode_id='episode',metric_initialized=True,finite_state_status=True,inertial_ba_steps=2,
        valid_depth_pixel_count=1,current_pose_time_s=stamp,input_watermark_s=now,gauge_valid=True,
        estimator_instance_id='native',estimator_gauge_generation=0)
    pose_context=dict(kind='frontend_native',time_s=stamp,received_input_watermark_s=now,
        T_world_camera=pose.tolist(),anchor=dict(controller_anchor_id='source',measurement_time_s=stamp,motion_generation=3))
    if evidence is None:
        evidence=SimpleNamespace(current_pose=pose,gravity_transform=np.eye(4))
    evidence.current_pose_time_s=stamp;evidence.frames={'rgb':SimpleNamespace(time_s=stamp)}
    evidence.hash_map=SimpleNamespace(points=np.array([[0.,0.,1.]]));evidence.intrinsics_px=np.eye(3)
    value._context=dict(metadata=m,now=now,revision=1,accepted={'point':1},pose_context=pose_context,commands=[])
    value._evidence=evidence
    return evidence,pose_context


@pytest.mark.parametrize('slow',[False,True])
def test_fast_and_slow_stage_keep_actual_old_pose_and_original_job_request_budgets(monkeypatch,slow):
    monkeypatch.setattr(goal.time,'monotonic',lambda:110.2)
    value=planner_owner();value.pose_source_age_policy='no_upper_bound_v1'
    evidence,pose=qualification_context(value)
    value._ensure_planner=lambda:None
    # Real source/pin authentication is covered by existing store/goal tests.
    value.accept_composite_revision=lambda *args,**kwargs:None
    pin=SimpleNamespace(pose_context=pose)
    snapshot=SimpleNamespace(metadata={'episode_id':'episode'})
    context=dict(episode_id='episode',dependency_identity=['map'],epoch_monotonic_s=100.,
        deadline_monotonic_s=112.,reference_time_s=1.,submitted_monotonic_s=110.,
        action_deadline_monotonic_s=111.9,anchor_id='source',motion_generation=3,
        context_kind='goal_proposal',started_monotonic_s=110.,episode_deadline_monotonic_s=120.)
    original=copy.deepcopy(context)
    value._bind_stage(snapshot,evidence,{'point':1},pin,10.2,context,slow=slow)
    assert value._goal_stage_context['_effective_deadline_monotonic_s']==pytest.approx(112. if slow else 111.9)
    assert pose['time_s']==1. and context==original
    value._context['metadata']['metric_initialized']=False
    with pytest.raises(ValueError,match='native_metric_state_unqualified'):
        value._bind_stage(snapshot,evidence,{'point':1},pin,10.2,context,slow=slow)
    value._context['metadata']['metric_initialized']=True
    value.pose_source_age_policy='bounded_v1'
    assert value._qualification()=='native_original_pose_time_unqualified'
    value.pose_source_age_policy='no_upper_bound_v1';pose['time_s']=11.
    assert value._qualification()=='native_original_pose_time_unqualified'
    pose['time_s']=1.;value._context['metadata']['input_watermark_s']=12.
    assert value._qualification()=='native_input_watermark_unqualified'
    monkeypatch.setattr(goal.time,'monotonic',lambda:112.1)
    with pytest.raises(TimeoutError,match='deadline exhausted'):
        value._check_recovery_deadline('original deadline after slow work')


def test_old_pose_treatment_still_rejects_stale_local_depth_at_actual_consumption(monkeypatch):
    value,calls,req=admission_fixture(monkeypatch,stamp=1.)
    monkeypatch.setattr(goal.time,'monotonic',lambda:104.1)
    value.pose_source_age_policy='no_upper_bound_v1'
    evidence,pose=qualification_context(value,now=4.1,stamp=1.,evidence=value._evidence)
    value._ensure_planner=lambda:None
    value.accept_composite_revision=lambda *args,**kwargs:None
    value._bind_stage=goal.GoalActionPlanner._bind_stage.__get__(value)
    req.update(episode_id='episode',submitted_monotonic_s=104.,action_deadline_monotonic_s=105.9,
        anchor_id='source',motion_generation=3)
    goals=batch();goals.update(completed_monotonic_s=104.,expires_monotonic_s=106.)
    assert value._qualification() is None
    receipt,_,_=value.admit_goals(SimpleNamespace(metadata={'episode_id':'episode'}),evidence,
        {'point':1},SimpleNamespace(pose_context=pose),4.1,req,goals)
    assert receipt['qualification']['admitted'] is False
    assert 'stale_or_future_local_observation' in receipt['qualification']['reason']
    assert 'path' not in calls and 'original_pose' not in receipt['qualification']['reason']
