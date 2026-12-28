"""CPU contracts for the additive original-planner control; no native renderer."""
import copy
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from raum import launch
from raum.policy import native_r3con_control as c
from raum.policy import joint, unified
from raum.ports.api import AgentAction
from raum.ports.motion import AgentMotionModel
from raum.ports.feedback import validate_feedback


def test_full_native_path_keeps_order_positions_and_has_no_six_second_prefix():
    current=np.eye(4);a=np.eye(4);a[:3,3]=[2.,0.,0.];b=a.copy();b[:3,3]=[2.,2.,0.]
    full,action,receipt=c.native_full_action(current,[current,a,b],AgentMotionModel(.2,.3,.3))
    assert np.array_equal(full,np.stack([current,a,b]))
    assert len(action.waypoints)==2
    assert receipt['issued_execution_estimate_s']>6
    assert receipt['execution_prefix_applied'] is False
    assert np.allclose(action.waypoints[-1].position,[2.,2.,0.])


def test_roll_is_projected_only_for_controller_not_native_geometry():
    from raum.ports.convention import WORLD_YUP_TO_ZUP
    current=WORLD_YUP_TO_ZUP.copy();target=current.copy();target[:3,3]=[1.,.2,.3]
    angle=.4;r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
    target[:3,:3]=target[:3,:3]@r
    full,action,receipt=c.native_full_action(current,[target],AgentMotionModel(.5,.5,.5))
    assert np.array_equal(full[0],target)
    assert np.allclose(current[:3,:3]@action.waypoints[0].position+current[:3,3],target[:3,3])
    assert receipt['waypoint_roll_projection_residual_rad'][0]>0


def test_campaign_age_only_named_control_allows_short_smoke_and_defaults_stay_two_seconds(monkeypatch):
    e={'episode':{'max_sim_time':60,'realtime':{'max_source_age_s':300,'action_ttl_s':300,'pose_source_age_policy':'no_upper_bound_v1'}}}
    options=dict(planning_policy=c.POLICY,pose_source_age_policy='no_upper_bound_v1')
    assert launch.validate_source_age_contract(e,options)=='campaign_budget_source_age_v1'
    with pytest.raises(ValueError):launch.validate_source_age_contract(e,{'pose_source_age_policy':'no_upper_bound_v1'})
    old=object.__new__(joint.RaumJointAgent);new=object.__new__(c.NativeR3ConControlAgent)
    assert old._decision_action_ttl_s()==old._decision_source_age_limit_s()==2
    assert new._decision_action_ttl_s()==new._decision_source_age_limit_s()==300
    new.context={'epoch_monotonic_s':100.,'deadline_monotonic_s':400.}
    new.delivered_anchors={'a':{'measurement_time_s':1.,'motion_generation':3}};new.latest_motion_generation=3
    req=dict(anchor_id='a',reference_time_s=1.,motion_generation=3,submitted_monotonic_s=110.)
    monkeypatch.setattr(joint.time,'monotonic',lambda:120.)
    assert new._usable_anchor(req)
    new.latest_motion_generation=4
    assert not new._usable_anchor(req)
    assert req['reference_time_s']==1.
    assert new._planning_deadline(req)==pytest.approx(400.)


def test_explicit_factory_routes_only_new_policy_and_rejects_goal_prefix_options(monkeypatch):
    called=[]
    monkeypatch.setattr(c,'NativeR3ConControlAgent',lambda **kw:called.append(kw) or 'new')
    assert unified.build({'planning_policy':c.POLICY,'seed':2})=='new'
    assert called==[{'seed':2}]
    with pytest.raises(ValueError):unified.build({'planning_policy':'other'})


@pytest.mark.parametrize('key',['goal_candidates','goal_action_policy','action_execution_prefix_s','global_room_focus'])
def test_constructor_refuses_mixed_native_and_room_selector(key):
    with pytest.raises(ValueError,match='rejects'):
        c.NativeR3ConControlAgent(**{key:'unwanted'})


def test_pending_fullroute_returns_continue_without_new_plan_or_source_rebase():
    owner=object.__new__(c.NativeR3ConControlAgent)
    owner._native_route_issued={'request_id':'original'}
    req={'request_id':'later'};before=copy.deepcopy(req)
    action=owner.plan(None,state_ref=None,request=req)
    assert action==AgentAction.keep() and req==before
    assert owner._native_route_issued=={'request_id':'original'}


@pytest.mark.parametrize('event,reason,resync',[('command_completed',None,False),('command_completed','partial_collision',True),('command_expired','superseded',True),('command_rejected','collision_proposal_refused',True)])
def test_authenticated_terminal_keeps_nbv_only_on_full_success(monkeypatch,event,reason,resync):
    def authenticate(self,feedback):
        validate_feedback(feedback,self.last_feedback_id);self.last_feedback_id=feedback['feedback_id']
    monkeypatch.setattr(unified.RaumUnifiedAgent,'on_action_feedback',authenticate)
    owner=object.__new__(c.NativeR3ConControlAgent);owner.last_feedback_id=-1;owner._record=lambda row:None
    reasons=[];owner.planner=SimpleNamespace(request_resync=reasons.append)
    source=dict(anchor_id='a',reference_time_s=1.,state_ref=None)
    owner._native_route_issued=dict(request_id='r',source_ref=source,command_id='cmd',accepted=True,started=True)
    owner.on_action_feedback(dict(feedback_id=0,event=event,request_id='r',command_id='cmd',source_ref=copy.deepcopy(source),episode_time_s=5.,reason=reason))
    assert owner._native_route_issued is None
    assert bool(reasons)==resync


def test_wrong_feedback_source_does_not_release_route(monkeypatch):
    monkeypatch.setattr(unified.RaumUnifiedAgent,'on_action_feedback',lambda self,f:validate_feedback(f,-1))
    owner=object.__new__(c.NativeR3ConControlAgent)
    owner._native_route_issued=dict(request_id='r',source_ref=dict(anchor_id='a',reference_time_s=1.,state_ref=None),command_id=None)
    f=dict(feedback_id=0,event='command_rejected',request_id='r',command_id=None,source_ref=dict(anchor_id='other',reference_time_s=1.,state_ref=None),episode_time_s=5.,reason='refused')
    with pytest.raises(ValueError,match='source changed'):owner.on_action_feedback(f)
    assert owner._native_route_issued is not None


@pytest.mark.parametrize('execution_safety',['shared_local_v1','baseline_runtime_v1'])
def test_bridge_calls_native_plan_once_and_preserves_nbv_until_explicit_resync(execution_safety):
    import torch
    class NativeBoundary:
        def __init__(self):self.init=False;self.pose=torch.eye(4);self.calls=[]
        def plan(self,maps,camera,recorder,renderability_map=None):
            self.calls.append(dict(init=self.init,pose=self.pose.clone(),maps=maps,render=renderability_map))
            target=self.pose.clone();target[0,3]+=1.;self.pose=target;self.init=True
            return torch.stack((self.calls[-1]['pose'],target))
    native=NativeBoundary();p=object.__new__(c.NativeR3ConPlanner)
    current=np.eye(4);e=SimpleNamespace(current_pose=current,voxel_map=object(),resolution=(10,10),intrinsic=np.eye(3),sampler=object(),hash_map=object(),metric_map=object())
    snapshot=SimpleNamespace(episode_id='episode',metadata=dict(estimator_instance_id='instance',estimator_gauge_generation=1))
    request={'reference_time_s':1.};p.context_provider=lambda:(snapshot,e,{},1.,[],request)
    p._evidence=e;p._planner=native;p._native_gauge=None;p._native_resync_reason=None
    p.native_execution_safety=execution_safety
    checked=[];p._navigation_history=SimpleNamespace(checkout=lambda evidence,**kw:(e.voxel_map,{'gauge':kw['gauge_identity']}))
    p._accept_planning_revision=lambda *a:None;p._sync=lambda:None;p._check_recovery_deadline=checked.append
    p.motion=AgentMotionModel(.5,.5,.5)
    local_calls=[]
    def local_check(*a,**kw):
        assert execution_safety=='shared_local_v1', 'baseline control called method local veto'
        local_calls.append(kw);return dict(admitted=True)
    p._safety=local_check
    first=p._plan(1.);second=p._plan(1.)
    assert first.kind==second.kind=='trajectory' and p.native_route_ready
    assert len(native.calls)==2 and native.calls[0]['init'] is False and native.calls[1]['init'] is True
    assert native.calls[1]['pose'][0,3]==1. # Not refreshed to unchanged estimated current=0.
    assert native.calls[0]['maps']==(None,e.voxel_map)
    assert native.calls[0]['render']==(e.sampler,e.hash_map,e.metric_map)
    p.request_resync('command_expired:interrupted');p._plan(1.)
    assert native.calls[2]['pose'][0,3]==0.
    assert p._diagnostics['resync_reason']=='command_expired:interrupted'
    assert p._diagnostics['projection']['execution_prefix_applied'] is False
    assert p._diagnostics['method_local_check_performed']==(execution_safety=='shared_local_v1')
    if execution_safety=='baseline_runtime_v1':
        assert not local_calls and p._diagnostics['safety']['status']=='runtime_admission_pending'
        assert 'admitted' not in p._diagnostics['safety']
    else:assert len(local_calls)==6


def test_safety_vetoes_unknown_full_segment_without_native_goal_reselection():
    p=object.__new__(c.NativeR3ConPlanner)
    masks={'free':np.ones(27,dtype=bool),'unexplored':np.zeros(27,dtype=bool),'margin':np.ones(27,dtype=bool),'occupied':np.zeros(27,dtype=bool)}
    bundle=SimpleNamespace(header={},masks=masks)
    p._evidence=SimpleNamespace(navigation_cache=bundle)
    p._local_obstacle_ledger=SimpleNamespace(_grid=lambda h:(np.zeros(3),np.ones(3),np.array([3,3,3])),check_route=lambda *a,**kw:dict(admitted=True))
    p._validated_start_prior=lambda *a:None;p._check_recovery_deadline=lambda *a:None;p._local_now=lambda:1.
    current=np.eye(4);current[:3,3]=[.5,.5,.5];target=current.copy();target[0,3]=2.5
    assert p._safety(current,np.stack([target]),prepare=False)['admitted']
    masks['unexplored'][9]=True
    result=p._safety(current,np.stack([target]),prepare=False)
    assert result['admitted'] is False and result['reason']=='native_full_route_unknown_or_not_margin_free'


def test_native_initial_zero_motion_path_captures_without_replacing_geometry():
    current=np.eye(4);full,action,receipt=c.native_full_action(current,[current.copy(),current.copy()],AgentMotionModel(.5,.5,.5))
    assert action==AgentAction.capture()
    assert np.array_equal(full,np.stack([current,current]))
    assert receipt['capture_only'] and receipt['execution_prefix_applied'] is False


@pytest.mark.parametrize('started,event,reason,advance',[(False,'command_rejected','collision_proposal_refused',True),(True,'command_rejected','collision_proposal_refused',False),(False,'command_rejected','other',False),(False,'command_completed',None,False)])
def test_same_bootstrap_fallback_only_for_prestart_platform_refusal(monkeypatch,started,event,reason,advance):
    inherited=[]
    monkeypatch.setattr(unified.RaumUnifiedAgent,'_takeoff_feedback',lambda self,f:inherited.append(f))
    owner=object.__new__(c.NativeR3ConControlAgent)
    owner.takeoff_goal=dict(request_id='h4',started=started);owner.takeoff_fallback=('smaller',)
    owner.config={'bootstrap_policy':'original'};owner._record=lambda row:None
    feedback=dict(request_id='h4',event=event,reason=reason)
    owner._takeoff_feedback(feedback)
    assert (owner.takeoff_goal is None)==advance
    assert bool(inherited)==(not advance)
    if advance:assert owner._takeoff_profile=='smaller'


def test_private_shape_observer_preserves_objects_rng_and_native_class():
    import torch
    p=object.__new__(c.NativeR3ConPlanner)
    class Native:
        def generate_random_candidates(self,voxel,num):return torch.rand(num,4,4)
        def cal_utility(self,gaussian,voxel,candidates,*args):return {'utility':candidates}
    native=Native();original_sample=Native.generate_random_candidates;original_utility=Native.cal_utility
    p._planner=native;p._observe_native_counts()
    torch.manual_seed(8);expected=native.generate_random_candidates(None,50)
    state=torch.get_rng_state().clone()
    torch.manual_seed(8);p._observe_native_counts() # Idempotent, no double wrapping.
    actual=native.generate_random_candidates(None,50)
    assert torch.equal(expected,actual) and torch.equal(torch.get_rng_state(),state)
    subset=actual[:49];result=native.cal_utility(None,None,subset)
    assert result['utility'] is subset
    assert p._native_raw_sample_count==50 and p._native_utility_candidate_count==49
    assert Native.generate_random_candidates is original_sample and Native.cal_utility is original_utility


def test_actual_embodiment_receiver_installs_only_consumed_fields_once():
    from activebench.embodiment_receivers import configure_receiver
    owner=object.__new__(c.NativeR3ConControlAgent)
    native=SimpleNamespace(robot_size=.3,pitch_angle=[0.],flight_speed=9.)
    owner.planner=SimpleNamespace(speed=.35,yaw_rate=.2,pitch_rate=.2,_planner=native)
    installed=[];owner.maps=SimpleNamespace(set_safety_margin=installed.append)
    limits=dict(schema='activebench_embodiment_limits_v1',max_speed_m_s=.5,max_yaw_rate_rad_s=.6,
                max_pitch_rate_rad_s=.4,body_radius_m=.15,contact_margin_m=.005,min_pitch_rad=-.7,max_pitch_rad=.7)
    before=copy.deepcopy(limits)
    result,receipt=configure_receiver(owner,'raum',limits,'native_optional_v1')
    assert result is owner and limits==before
    assert owner.planner.speed==.5 and owner.planner.motion.speed==.5
    assert (owner.planner.yaw_rate,owner.planner.pitch_rate)==(.6,.4)
    assert installed==[pytest.approx(.155)]
    assert native.robot_size==.3 and native.pitch_angle==[0.] and native.flight_speed==.5
    assert owner.embodiment==limits
    # Receiver receipt must not claim the merely stored pitch-range fields.
    assert receipt['fields']['min_pitch_rad']['status']=='environment_only'
    assert receipt['fields']['max_speed_m_s']['status']=='configured'
    assert receipt['fields']['body_radius_m']['status']=='configured'
    with pytest.raises((ValueError,RuntimeError)):configure_receiver(owner,'raum',limits,'native_optional_v1')
    with pytest.raises(RuntimeError):owner.configure_embodiment(limits)


def test_native_receiver_leaves_the_declared_dynamics_group_environment_only():
    """Review fix 6/8: the native control receiver consumes no dynamics field."""
    import math
    from activebench.embodiment_receivers import configure_receiver
    from raum.ports.realtime_protocol import DYNAMICS_FIELDS
    owner=object.__new__(c.NativeR3ConControlAgent)
    owner.planner=SimpleNamespace(speed=.35,yaw_rate=.2,pitch_rate=.2,_planner=SimpleNamespace(flight_speed=9.))
    owner.maps=SimpleNamespace(set_safety_margin=lambda value:None)
    limits=dict(schema='activebench_embodiment_limits_v1',max_speed_m_s=.5,max_yaw_rate_rad_s=.6,
                max_pitch_rate_rad_s=.4,body_radius_m=.15,contact_margin_m=.005,
                motion_dynamics_model='jerk_limited_bspline_v2',max_acceleration_m_s2=5.,max_jerk_m_s3=10.,
                control_delay_s=.1,max_yaw_acceleration_rad_s2=math.radians(30.),
                max_pitch_acceleration_rad_s2=math.radians(30.),corner_policy='bspline_c2_v1',
                corner_max_deviation_m=.03,corner_max_cut_distance_m=.5,corner_max_deflection_rad=math.radians(60.),
                corner_geometric_budget_fraction=.5)
    _,receipt=configure_receiver(owner,'raum',limits,'native_optional_v1')
    assert {k for k,v in receipt['fields'].items() if v['status']=='configured'}=={
        'max_speed_m_s','max_yaw_rate_rad_s','max_pitch_rate_rad_s','body_radius_m','contact_margin_m'}
    assert all(receipt['fields'][k]['status']=='environment_only' for k in DYNAMICS_FIELDS)


def test_embodiment_requires_prepared_owners_and_matches_begin(monkeypatch):
    limits=dict(schema='activebench_embodiment_limits_v1',max_speed_m_s=.5,max_yaw_rate_rad_s=.6,max_pitch_rate_rad_s=.4)
    owner=object.__new__(c.NativeR3ConControlAgent)
    with pytest.raises(RuntimeError,match='prepared'):owner.configure_embodiment(limits)
    owner.planner=SimpleNamespace(_planner=None);owner.maps=SimpleNamespace()
    owner.begun=True
    with pytest.raises(RuntimeError,match='before episode'):owner.configure_embodiment(limits)
    owner.begun=False;owner.configure_embodiment(limits)
    called=[];monkeypatch.setattr(unified.RaumUnifiedAgent,'begin_episode',lambda self,ctx:called.append(ctx))
    with pytest.raises(ValueError,match='differs'):owner.begin_episode({'embodiment':dict(limits,max_speed_m_s=.7)})
    owner.begin_episode({'embodiment':limits})
    assert len(called)==1


def test_invalid_execution_safety_fails_explicitly():
    with pytest.raises(ValueError,match='native_execution_safety'):
        c.NativeR3ConControlAgent(gaussian_surface=True,local_obstacle_safety=True,native_execution_safety='skip')
