"""Named native ConfidencePano selector/path control on causal Estimator maps."""
import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from raum.ports.api import AgentAction
from raum.planning.base_planner import route_execution_time, CandidateNoMotion, project_action_pose
from raum.planning.evidence import validate_se3
from raum.planning.routes import exact_route_components
from raum.planning import navigation as NAV
from raum.policy.current_pose import CurrentPosePlanner
from raum.policy.unified import RaumUnifiedAgent

POLICY = 'native_r3con_plan_v1'
NAME = 'raum-native-r3con-plan-v1'
CAMPAIGN_TTL_S = 300.


def native_full_action(current, path, motion):
    """Keep native positions/order; only controller yaw/pitch discards roll."""
    matrices = np.stack([validate_se3(v) for v in path])
    duration = route_execution_time(current, matrices, motion)
    # The finite bound exceeds the complete route; no execution prefix is selected.
    try:
        full, action, projection, actual = exact_route_components(current, matrices, motion, max(duration, 1.) + 1.)
    except CandidateNoMotion:
        # Faithful endpoint semantics: a zero controller-motion native path captures.
        return matrices, AgentAction.capture(), dict(route_contract='original_native_full_path_no_prefix_v1',
            full_native_pose_count=len(matrices),full_route_duration_s=0.,execution_prefix_applied=False,
            capture_only=True,current_roll_projection_residual_rad=project_action_pose(current)[1],
            waypoint_roll_projection_residual_rad=[project_action_pose(p)[1] for p in matrices])
    if len(action.waypoints) > len(full):
        raise ValueError('native path conversion invented waypoints')
    projection.update(route_contract='original_native_full_path_no_prefix_v1', full_native_pose_count=len(full),
                      full_route_duration_s=actual, execution_prefix_applied=False)
    return full, action, projection


class NativeR3ConPlanner(CurrentPosePlanner):
    """One owner of original planner state and isolated native graph history."""
    def __init__(self, *args, native_execution_safety='shared_local_v1', **kwargs):
        if native_execution_safety not in ('shared_local_v1','baseline_runtime_v1'):
            raise ValueError('unsupported native_execution_safety')
        self.native_execution_safety=native_execution_safety
        super().__init__(*args, **kwargs)
        self._native_gauge = None
        self._native_resync_reason = None
        self._navigation_history = None
        self.native_route_ready = False

    def _observe_native_counts(self):
        """Observe only this private instance; preserve native values and RNG."""
        native=self._planner
        if getattr(native,'_raum_shape_observer_installed',False):
            return
        sample=native.generate_random_candidates
        utility=native.cal_utility
        def sample_observer(*args,**kwargs):
            result=sample(*args,**kwargs)
            self._native_raw_sample_count=int(result.shape[0])
            return result
        def utility_observer(*args,**kwargs):
            candidates=args[2] if len(args)>2 else kwargs['candidates']
            self._native_utility_candidate_count=int(candidates.shape[0])
            return utility(*args,**kwargs)
        native.generate_random_candidates=sample_observer
        native.cal_utility=utility_observer
        native._raum_shape_observer_installed=True

    def _ensure_planner(self):
        if self._planner is not None:
            return
        import sys
        import torch
        from omegaconf import OmegaConf
        root = str(Path(self.repo_root).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        from planning.confidence_panorama import ConfidencePano
        cfg = OmegaConf.load(Path(root)/'config/planner/confidence_pano.yaml')
        if cfg.sample_num != 50 or cfg.max_roi_sample_num != 0 or cfg.use_confidence:
            raise ValueError('native control requires original zero-ROI/random50 recipe')
        cfg.init_pose = validate_se3(self._evidence.current_pose).tolist()
        self._planner = ConfidencePano(cfg, torch.device(self.device))
        # Preserve native init=False: original first call moves to its voxel centre.
        if self._planner.init is not False:
            raise ValueError('native constructor did not preserve initial-position phase')
        self._planner.flight_speed = self.speed
        self._observe_native_counts()

    def request_resync(self, reason):
        self._native_resync_reason = reason

    def _safety(self, current, path, *, prepare):
        evidence = self._evidence
        bundle = evidence.navigation_cache
        if prepare:
            from raum.planning.navigation_cache import validate_bundle
            m=self._context['metadata']
            identity=(m['episode_id'],m['estimator_instance_id'],m['estimator_gauge_generation'],
                      self._context['revision'],self._context['manifest_sha256'])
            validate_bundle(bundle, identity)
            robot = self._planner.get_robot_space(evidence.voxel_map)
            robot = robot.detach().cpu().numpy()
            self._prepare_local_obstacles(bundle.header,current,robot,bundle.masks['occupied'])
        points=np.vstack((current[:3,3],path[:,:3,3]))
        prior=self._validated_start_prior(bundle.header,current)
        check=self._check_recovery_deadline
        origin,size,dim=self._local_obstacle_ledger._grid(bundle.header)
        cells=NAV.segment_supercover(points,origin,size,dim,check=check,start_prior=prior)
        known=bundle.masks['free'] & ~bundle.masks['unexplored'] & bundle.masks['margin']
        allowed=known[cells].copy()
        # Same explicit start prior may cover only the current cell, not unknown route.
        if prior is not None:
            allowed |= cells==prior.cell_id
        if not np.all(allowed):
            return dict(admitted=False,reason='native_full_route_unknown_or_not_margin_free',checked_cell_count=len(cells))
        result=self._local_obstacle_ledger.check_route(points,bundle.masks['occupied'],bundle.header,self._local_now(),
            check,**({'start_prior':prior} if prior is not None else {}))
        return result

    def _plan(self, source_time_s):
        snapshot,evidence,accepted,now,commands,request=self.context_provider()
        if evidence is not self._evidence or request['reference_time_s']!=source_time_s:
            raise RuntimeError('native plan changed authenticated request context')
        self.native_route_ready=False
        self._accept_planning_revision(snapshot,accepted,now,commands)
        from raum.planning.gaussian_map import gauge_identity
        from raum.planning.native_navigation import NativeNavigationHistory
        gauge=gauge_identity(snapshot)
        if self._navigation_history is None:
            self._navigation_history=NativeNavigationHistory()
        voxel,checkout=self._navigation_history.checkout(evidence,gauge_identity=gauge)
        current=validate_se3(evidence.current_pose)
        if self._native_gauge is not None and self._native_gauge!=gauge:
            self._planner=None
            self._ensure_planner()
            self._native_resync_reason=None
        self._native_gauge=gauge
        resync=self._native_resync_reason
        if resync is not None:
            import torch
            self._planner.pose=torch.tensor(current,dtype=torch.float32)
            self._native_resync_reason=None
        before_pose=self._planner.pose.detach().cpu().numpy().copy()
        init_before=bool(self._planner.init)
        # Prepare current local evidence without modifying native candidate/graph rules.
        method_local=getattr(self,'native_execution_safety','shared_local_v1')=='shared_local_v1'
        if method_local:
            try:
                self._safety(current,np.asarray([current]),prepare=True)
            except ValueError as e:
                self._diagnostics=dict(state='native_safety_veto',reason=str(e),native_plan_called=False,
                    native_execution_safety='shared_local_v1',method_local_check_performed=True)
                return AgentAction.hover(.2)
        camera=SimpleNamespace(resolution=evidence.resolution,intrinsic=evidence.intrinsic,
                               depth_range=[0.,5.],has_missing_surface=False)
        self._check_recovery_deadline('native_original_plan_entry')
        started=time.monotonic()
        self._native_raw_sample_count=0
        self._native_utility_candidate_count=0
        path=self._planner.plan((None,voxel),camera,None,
            renderability_map=(evidence.sampler,evidence.hash_map,evidence.metric_map))
        self._sync()
        self._check_recovery_deadline('native_original_plan_completed')
        raw=path.detach().cpu().numpy() if hasattr(path,'detach') else np.asarray(path)
        matrices,action,projection=native_full_action(current,raw,self.motion)
        safety=(self._safety(current,matrices,prepare=True) if method_local else
                dict(status='runtime_admission_pending',method_local_check_performed=False,
                     scope='Common runtime swept collision/embodiment controls; native robot-space allowance is not observed free evidence.'))
        self._diagnostics=dict(state='native_plan_full_path',policy=POLICY,native_plan_called=True,
            native_execution_safety=getattr(self,'native_execution_safety','shared_local_v1'),method_local_check_performed=method_local,
            wall_s=time.monotonic()-started,native_raw_sample_count=self._native_raw_sample_count,
            native_utility_candidate_count=self._native_utility_candidate_count,native_init_before=init_before,native_init_after=bool(self._planner.init),
            planner_pose_before=before_pose.tolist(),planner_pose_after=self._planner.pose.detach().cpu().numpy().tolist(),
            estimated_current_pose=current.tolist(),planner_estimate_position_error_m=float(np.linalg.norm(before_pose[:3,3]-current[:3,3])),
            resync_reason=resync,navigation_checkout=checkout,safety=safety,projection=projection,
            native_math='original ConfidencePano.plan; G/E and native normalized travel-cost scoring',
            original_path=matrices.tolist())
        if method_local and not safety['admitted']:
            self.request_resync('native_full_route_safety_refused')
            self._diagnostics['state']='native_safety_veto'
            return AgentAction.hover(.2)
        self.native_route_ready=action.kind=='trajectory'
        return action


class NativeR3ConControlAgent(RaumUnifiedAgent):
    room_planner_type=NativeR3ConPlanner

    def __init__(self, **options):
        # stop_memory records stops of the goal-action method's own timed
        # plans; this control issues the native full path without them, so it rejects the option explicitly.
        forbidden=[k for k in options if k.startswith('goal_') or k in (
            'action_execution_prefix_s','max_execution_prefix_s','near_view_policy','route_memory',
            'global_room_focus','contact_recovery','continuous_motion','defer_current_action','room_policy',
            'admission_candidates','idle_policy','stop_memory')]
        if forbidden:
            raise ValueError('native planning control rejects room/goal/prefix options: '+str(sorted(forbidden)))
        if options.get('variant','neutral')!='neutral':
            raise ValueError('native planning control requires neutral map metric')
        if options.get('gaussian_surface') is not True or options.get('local_obstacle_safety') is not True:
            raise ValueError('native planning control requires actual Gaussian map and local safety')
        self.native_execution_safety=options.pop('native_execution_safety','shared_local_v1')
        if self.native_execution_safety not in ('shared_local_v1','baseline_runtime_v1'):
            raise ValueError('unsupported native_execution_safety')
        pose_age=options.pop('pose_source_age_policy','no_upper_bound_v1')
        if pose_age!='no_upper_bound_v1':raise ValueError('native control requires declared campaign pose-age policy')
        fallback=options.pop('takeoff_fallback',None)
        self.takeoff_fallback=None if fallback is None else ((fallback,) if isinstance(fallback,str) else tuple(fallback))
        from raum.ports.realtime_takeoff import ALL_PROFILE_IDS
        if self.takeoff_fallback is not None and (not self.takeoff_fallback or any(v not in ALL_PROFILE_IDS for v in self.takeoff_fallback)):
            raise ValueError('takeoff_fallback must name takeoff profiles')
        self.pose_source_age_policy=pose_age
        self.local_observation_max_age_s=options.pop('local_observation_max_age_s',2.)
        self.local_hit_confirmation=options.pop('local_hit_confirmation','single_v1')
        self.local_hit_retirement=options.pop('local_hit_retirement','footprint_v1')
        super().__init__(**options)
        self._native_route_issued=None

    def configure_embodiment(self, limits):
        """Install only consumed SI motion/clearance fields before episode begin."""
        from raum.ports.realtime_protocol import validate_embodiment
        from raum.ports.motion import AgentMotionModel
        validate_embodiment(limits)
        if getattr(self,'_configured_embodiment',None) is not None or getattr(self,'begun',False):
            raise RuntimeError('embodiment setup requires one handshake before episode begin')
        if getattr(self,'planner',None) is None or getattr(self,'maps',None) is None:
            raise RuntimeError('embodiment setup requires prepared planner and maps')
        planner=self.planner
        planner.speed,planner.yaw_rate,planner.pitch_rate=(limits['max_speed_m_s'],
            limits['max_yaw_rate_rad_s'],limits['max_pitch_rate_rad_s'])
        planner.motion=AgentMotionModel(planner.speed,planner.yaw_rate,planner.pitch_rate)
        if getattr(planner,'_planner',None) is not None:
            planner._planner.flight_speed=planner.speed
        configured={'max_speed_m_s','max_yaw_rate_rad_s','max_pitch_rate_rad_s'}
        if 'body_radius_m' in limits:
            self.maps.set_safety_margin(limits['body_radius_m']+limits.get('contact_margin_m',0.))
            configured.add('body_radius_m')
            if 'contact_margin_m' in limits:configured.add('contact_margin_m')
        self.embodiment=dict(limits)
        self._configured_embodiment=dict(limits)
        # Original native robot_size/headings are untouched; pitch range remains
        # an environment execution constraint, not consumed by this selector.
        return sorted(configured)

    def begin_episode(self, context):
        configured=getattr(self,'_configured_embodiment',None)
        if configured is None or context.get('embodiment')!=configured:
            raise ValueError('native control episode embodiment differs from setup handshake')
        return super().begin_episode(context)

    def _takeoff_feedback(self, feedback):
        # Same pre-start ladder as policy.goal_actions.RaumGoalActionAgent; no scene query.
        scan=self.takeoff_goal;ladder=self.takeoff_fallback or ()
        current=getattr(self,'_takeoff_profile',None)
        step=0 if current is None else ladder.index(current)+1
        if (step<len(ladder) and scan is not None and feedback.get('request_id')==scan['request_id']
                and feedback.get('event')=='command_rejected' and feedback.get('reason')=='collision_proposal_refused'
                and not scan['started']):
            self._takeoff_profile=ladder[step]
            self._record(dict(event='takeoff_fallback',rejected_profile=current or self.config['bootstrap_policy'],
                              fallback_profile=ladder[step],ladder_step=step+1,feedback=copy.deepcopy(feedback)))
            self.takeoff_goal=None
            return
        return super()._takeoff_feedback(feedback)

    def info(self):
        suffix=('-execution_safety_'+self.native_execution_safety if self.native_execution_safety!='shared_local_v1' else '')
        return replace(super().info(),name=NAME+suffix+self._planning_volume_info_suffix())

    def planner_class(self, **options):
        options['native_execution_safety']=self.native_execution_safety
        options['local_observation_max_age_s']=self.local_observation_max_age_s
        options['local_hit_confirmation']=self.local_hit_confirmation
        if self.local_hit_retirement!='footprint_v1':
            options['local_hit_retirement']=self.local_hit_retirement
        return super().planner_class(**options)

    def _decision_action_ttl_s(self):
        return CAMPAIGN_TTL_S

    def _decision_source_age_limit_s(self):
        return CAMPAIGN_TTL_S

    def _planning_deadline(self, request):
        return min(self.context['deadline_monotonic_s'],request['submitted_monotonic_s']+CAMPAIGN_TTL_S-.1,
                   self.context['epoch_monotonic_s']+request['reference_time_s']+CAMPAIGN_TTL_S-.1)

    def plan(self, observation, *, state_ref, request):
        if self._native_route_issued is not None:
            self._diagnostics=dict(state='native_full_route_pending',request_id=request['request_id'],
                                   route_request_id=self._native_route_issued['request_id'],replacement_issued=False)
            return AgentAction.keep()
        action=super().plan(observation,state_ref=state_ref,request=request)
        if (getattr(self.planner,'native_route_ready',False) and action.kind=='trajectory'
                and self._diagnostics.get('state')!='hover'):
            self._native_route_issued=dict(request_id=request['request_id'],
                source_ref=dict(anchor_id=request['anchor_id'],reference_time_s=request['reference_time_s'],state_ref=copy.deepcopy(state_ref)),
                command_id=None,accepted=False,started=False)
            self._record(dict(event='native_full_route_issued',**copy.deepcopy(self._native_route_issued)))
        elif getattr(self.planner,'native_route_ready',False):
            self.planner.request_resync('native_result_not_issued')
        return action

    def on_action_feedback(self, feedback):
        super().on_action_feedback(feedback)
        issued=self._native_route_issued
        if feedback['event']=='episode_ended':
            if issued is not None:
                self.planner.request_resync('episode_ended')
                self._record(dict(event='native_full_route_terminal',feedback=copy.deepcopy(feedback),keep_native_nbv=False))
                self._native_route_issued=None
            return
        if issued is None or feedback['request_id']!=issued['request_id']:return
        if feedback['source_ref']!=issued['source_ref']:raise ValueError('native route feedback source changed')
        event=feedback['event'];command=feedback['command_id']
        if issued['command_id'] is not None and command!=issued['command_id']:
            raise ValueError('native route feedback command changed')
        if event=='command_accepted':
            if issued['accepted'] or not command:raise ValueError('invalid native route acceptance')
            issued.update(accepted=True,command_id=command)
        elif event=='command_started':
            if not issued['accepted'] or issued['started']:raise ValueError('invalid native route start')
            issued['started']=True
        elif event in ('command_completed','command_expired','command_rejected'):
            if event=='command_completed' and not issued['started']:raise ValueError('unstarted native route completion')
            reason=feedback['reason']
            if event!='command_completed' or reason is not None:
                self.planner.request_resync(event+':'+str(reason))
            self._record(dict(event='native_full_route_terminal',feedback=copy.deepcopy(feedback),
                              keep_native_nbv=event=='command_completed' and reason is None))
            self._native_route_issued=None
