"""Explicit map-goal / freshly anchored short-action experimental variant."""
import copy
from collections import OrderedDict, deque
from dataclasses import replace
import hashlib
import json
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from raum.ports.api import AgentAction
from raum.ports.realtime_protocol import POSE_SOURCE_AGE_POLICIES
from raum.planning.evidence import validate_se3
from raum.planning.gaussian_map import gauge_identity, request_evidence, cpu_admission_evidence
from raum.planning.goal_actions import GoalActionPlanner, room_option_kwargs
from raum.planning.goal_protocol import GoalWorker, ProposalJob
from raum.perception.current_pose import is_validated_composite
from raum.policy.current_pose import CurrentPosePlanner
from raum.policy.unified import RaumUnifiedAgent


def dependency_identity(snapshot, evidence):
    """Exact committed immutable map also binds its metric/support replay."""
    gravity = validate_se3(evidence.gravity_transform)
    digest = hashlib.sha256(np.asarray(gravity, dtype='<f8').tobytes()).hexdigest()
    return (*gauge_identity(snapshot), int(snapshot.revision),
        snapshot.manifest_sha256, snapshot.geometry_signature, digest)


def journal_catalog(receipt):
    """The catalog receipt for the goal_catalog_result journal row: each topology region's per-cell
    list (hundreds of KB per catalog; read only in process, by the catalog itself and by admission
    through the goal-set payload, never from this row) becomes its cell count and index bounds. The
    receipt object itself, and the goal-set payload built from it, are unchanged."""
    topology = receipt.get('topology') if isinstance(receipt, dict) else None
    if not isinstance(topology, dict) or not isinstance(topology.get('regions'), list):
        return receipt
    regions = []
    for region in topology['regions']:
        if not isinstance(region, dict) or 'cells' not in region:
            regions.append(region)
            continue
        cells = np.asarray(region['cells'])
        summary = {key: value for key, value in region.items() if key != 'cells'}
        summary.update(cell_count=int(len(cells)), cells_omitted_from_journal=True,
            cell_bounds=None if not len(cells) else [cells.min(axis=0).tolist(), cells.max(axis=0).tolist()])
        regions.append(summary)
    return dict(receipt, topology=dict(topology, regions=regions))


# v1 clamps issued pitch; v2 also plans goal headings within the range.
ATTITUDE_GUARDS = ('none', 'pitch_range_v1', 'pitch_range_v2')
# Used when the episode declares no pitch range: never past vertical, never inverted.
DEFAULT_PITCH_RANGE_RAD = (-np.radians(60.), np.radians(60.))
# The platform composes deltas on its true pitch, the guard on the estimated one: stay this far
# inside the range so estimate error (0.03 deg measured, smoke-pitch-apartment-120-01) cannot leak out.
ATTITUDE_MARGIN_RAD = np.radians(2.)
# host_v1: the method process admits goals on its own follow-up cache. planner_process_v1: the goal
# process admits each forwarded decision request (policy/goal_process.py, PLAN stage C).
ADMISSION_OWNERS = ('host_v1', 'planner_process_v1')
# Host share of a decision's deadline kept for reply post-processing and its final checks.
PLANNER_REPLY_RESERVE_S = .05
# Plausibility watchdog and retry stroke defaults (policy/joint.py P2/P5 methods): the excursion bound is
# the declared planning volume's diagonal (a correct state can be anywhere in the volume: 2026-11-04 an
# interior_0044 flight was declared unusable at a correct 20.1 m from the start under the earlier half-size
# bound), the speed bound the initializer's own.
INIT_WATCHDOG_DEFAULTS = dict(state_max_excursion_m=60., state_max_speed_m_s=3., state_implausible_streak=5,
                              init_retry_strokes=2)
# Commanded-vs-estimated displacement consistency check (policy/joint.py, displacement_check_v1): after each
# executed route command the estimated displacement (first state at or after command completion, the drone then
# stationary) is compared with the commanded one (the issued camera-frame action's last waypoint through the
# estimated anchor pose); flagged above max(threshold_m, median + adaptive_k * MAD of the recent unflagged
# mismatches) + threshold_frac * |commanded|. A flag holds routes for hold_s (hover); unusable_streak consecutive
# flags declare the estimate unusable (0 = never).
DISPLACEMENT_CHECK_DEFAULTS = dict(enabled=True, threshold_m=.25, threshold_frac=.15, adaptive_k=6., history=20,
                                   hold_s=2., unusable_streak=0)
# Bootstrap release (policy/joint.py readiness gate). takeoff_complete_v1:
# metric states are released for planning only after the takeoff command completed and a fresher pose arrived
# (measured: the first route at 27-33 s). metric_accepted_v1: released at the first ready publication whose
# native `initialization.status` is accepted while the takeoff command has started; the takeoff's remainder (its
# yaw tail) is cut by the first route superseding it or by its 2 s lease, and that terminal is journaled
# (bootstrap_takeoff_cut), not a failure. Retry strokes stay available while the native rejects.
BOOTSTRAP_RELEASE_POLICIES = ('takeoff_complete_v1', 'metric_accepted_v1')
# Route-progress admission (D2): a route runs at least this long before a handover may supersede it. The
# first D2b flights handed over short routes (1.3-2.7 s to a nearby goal, inside the 2.5 s handover horizon
# from their start) at every 0.5 s decision, each new route superseding the last before it progressed
# (mp3d: 188 commands, 114 superseded, routes re-selected among nearby goals).
HANDOVER_MIN_RUN_S = 1.
# stop_memory ahead_v1: the host's track of its own published pose estimates (time, T_world_camera, gauge), from which
# a stop's start and rest poses are estimated; 256 entries cover ~25 s at the ~10 Hz current-pose publication.
STOP_POSE_TRACK = 256
_PLANNER_ERRORS = {cls.__name__: cls for cls in (TimeoutError, RuntimeError, ValueError, KeyError,
                                                  TypeError, IndexError, AssertionError)}


def _planner_error(error):
    """The planner process's admission exception, re-raised on the host with its class and message
    (other classes become RuntimeError naming the original type)."""
    kind, message = error.get('type'), str(error.get('message'))
    cls = _PLANNER_ERRORS.get(kind)
    value = cls(message) if cls is not None else RuntimeError('%s: %s' % (kind, message))
    value.planner_process_error = dict(type=kind, message=message)
    return value


def guard_attitude(action, current, pitch_range):
    """Keep every waypoint's camera pitch within ``pitch_range`` (min, max rad).

    ``current`` is the anchor's estimated camera-to-planner pose (OpenCV axes,
    gravity-aligned, z up). Platform pitch is positive looking up; camera-frame
    waypoint pitch is a delta on the anchor pitch, so a waypoint's predicted
    pitch is the anchor elevation plus its delta. World-frame pitches are
    clamped directly. Returns the (possibly new) action and a receipt or None.
    """
    if action.kind not in ('trajectory', 'move_to'):
        return action, None
    low, high = pitch_range[0] + ATTITUDE_MARGIN_RAD, pitch_range[1] - ATTITUDE_MARGIN_RAD
    payload = action.to_dict()
    poses = payload['waypoints'] if action.kind == 'trajectory' else [payload['target']]
    base = float(np.arcsin(np.clip(current[2, 2], -1., 1.))) if action.frame == 'camera' else 0.
    inverted = bool(action.frame == 'camera' and -current[2, 1] < 0.)  # camera up below horizon
    clamped = []
    for index, pose in enumerate(poses):
        bounded = float(np.clip(base + pose[4], low, high)) - base
        if abs(bounded - pose[4]) > 1e-9:
            clamped.append(dict(index=index, requested_rad=float(pose[4]), issued_rad=bounded))
            pose[4] = bounded
    if not clamped and not inverted:
        return action, None
    receipt = dict(anchor_elevation_rad=base, pitch_range_rad=[float(low), float(high)],
                   inverted_estimate=inverted, clamped=clamped)
    return (AgentAction.from_dict(payload) if clamped else action), receipt


def same_route_up_to_timing(original, issued):
    """'retimed_v1' when ``issued`` is ``original`` with other leg times (the rotation cap), 'retimed_pitch_v1'
    when pitches differ too (the pitch guard), None otherwise. Positions and yaws of every waypoint, the kind, the
    frame, the capture mode and the target must be equal; waypoints are [x, y, z, yaw, pitch]."""
    if not isinstance(original, dict) or not isinstance(issued, dict):
        return None
    if original.get('kind') != 'trajectory' or issued.get('kind') != 'trajectory':
        return None
    if any(original.get(k) != issued.get(k) for k in ('frame', 'capture_mode', 'target')):
        return None
    before, after = original.get('waypoints') or [], issued.get('waypoints') or []
    # the issued action may be a CUT of the row's route (the admission's prefix cut: 52 of 77 admitted rows in
    # one flight on apartment_1 were cuts, and the refusal memory recorded 1 of that flight's 17 platform refusals,
    # 10 of them one stationary command re-submitted every 0.7 s), re-timed (rotation cap) and pitch-guarded
    if not before or not after or len(after) > len(before):
        return None
    cut = len(after) < len(before)
    try:
        if any([float(v) for v in a[:4]] != [float(v) for v in b[:4]] for a, b in zip(before, after)):
            return None
        pitch_same = all(float(a[4]) == float(b[4]) for a, b in zip(before, after))
    except (TypeError, ValueError, IndexError):
        return None
    if not cut and pitch_same and original.get('times') == issued.get('times'):
        return None                                  # identical: the exact matcher already handles it
    kind = 'cut_v1' if cut else 'retimed_v1'
    return kind if pitch_same else kind.replace('_v1', '_pitch_v1')


def _local_copy(raw):
    if raw is None:
        return None
    value = copy.deepcopy(raw)
    arrays = {}
    for key, array in value.items():
        if isinstance(array, np.ndarray):
            # Local depth descriptors deliberately alias `depth` and
            # `coded_depth`; preserve that authenticated operand relationship.
            if id(array) not in arrays:
                arrays[id(array)] = np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)
            value[key] = arrays[id(array)]
    return value


class GoalAdmissionPlanner(CurrentPosePlanner, GoalActionPlanner):
    """The original RPC planner owner retains only short-action admission."""
    # Owner-wiring arguments; everything else is the admission planner's own configuration.
    WIRING = ('context_provider', 'trace_sink', 'display_sink', 'query_preview_sink')

    def __init__(self, *args, **kwargs):
        # admission_owner planner_process_v1 builds this same owner class in the planner process
        # from exactly these arguments (policy/goal_process.py); nothing reads them otherwise.
        self._constructor_options = {key: value for key, value in kwargs.items() if key not in self.WIRING}
        super().__init__(*args, **kwargs)

    def _ensure_planner(self):
        if getattr(self, '_remote_admission', None) is not None:
            return  # planner_process_v1: the native planner lives in the planner process
        return super()._ensure_planner()

    def _plan(self, source_time_s):
        self._guarded_selected_reply = None
        remote = getattr(self, '_remote_admission', None)
        if remote is not None:
            # planner_process_v1: admission (and this guard) ran in the planner process.
            return remote(source_time_s)
        action = self._plan_action(source_time_s)
        agent = self.goal_agent
        if getattr(agent, 'attitude_guard', 'none') == 'none':
            return action
        # Every route/turn/recovery action leaves through here: none may command a
        # camera attitude outside the embodiment's pitch range (or turn it upside down).
        evidence, pin = self._evidence, self.current_pose_pin_provider()
        current = validate_se3(evidence.gravity_transform) @ validate_se3(pin.pose_context['T_world_camera'])
        guarded, receipt = guard_attitude(action, current, agent.pitch_range_rad)
        if receipt is not None:
            agent._record(dict(event='attitude_guard', request_id=agent._room_active_request['request_id'], **receipt))
        catalog=getattr(self,'last_catalog',None)
        selected=(catalog or {}).get('room_choice',{}).get('selected_row')
        if (not getattr(agent,'continuous_motion',False) and selected is not None
                and catalog['rows'][selected]['action']==action.to_dict()
                and guarded.to_dict()!=action.to_dict()):
            provenance=dict(request=copy.deepcopy(agent._room_active_request),selected_row=selected,
                proposal_id=catalog.get('proposal_id'),
                catalog_lineage={k:copy.deepcopy(catalog.get(k)) for k in ('goal_dependency_identity','admission_dependency_identity')},
                selected_row_sha256=hashlib.sha256(json.dumps(catalog['rows'][selected],sort_keys=True,allow_nan=False).encode()).hexdigest(),
                original_action=action.to_dict(),
                issued_action=guarded.to_dict(),current_pose=current.tolist(),
                pitch_range=list(agent.pitch_range_rad),guard_receipt=receipt)
            self._guarded_selected_reply=json.dumps(provenance,sort_keys=True,allow_nan=False).encode()
        return guarded

    def _plan_action(self, source_time_s):
        snapshot, evidence, accepted, now, commands, request = self.context_provider()
        if evidence is not self._evidence or request['reference_time_s'] != source_time_s:
            raise RuntimeError('goal admission differs from the original pinned request')
        pin = self.current_pose_pin_provider()
        agent = self.goal_agent
        backoff = agent._contact_backoff(evidence, pin, request)
        if backoff is None:
            backoff = agent._lockup_escape(evidence, pin, request, self)
        if backoff is not None:
            self.last_catalog = None
            self._diagnostics = dict(state='contact_backoff')
            return backoff
        identity = dependency_identity(snapshot, evidence)
        if getattr(agent, 'goal_production_policy', 'rpc_v1') == 'rpc_v1':
            agent._submit_goal_job(snapshot, evidence, accepted, pin, commands, identity)
        batch = agent._goal_worker.read(identity, map_policy=agent.goal_map_policy)
        if batch is None:
            self.last_catalog = None
            self._diagnostics = dict(state='goal_pending_or_invalid',
                dependency_identity=list(identity), goal_map_policy=agent.goal_map_policy,
                goal_failure=agent._goal_worker.last_failure)
            agent._record(dict(event='goal_admission_unavailable', request_id=request['request_id'],
                source_time_s=source_time_s, **self._diagnostics))
            reentry = agent._graph_reentry(evidence, pin, request, self)
            return reentry if reentry is not None else agent._idle_action(evidence, pin, request)
        started = time.monotonic()
        agent._record(dict(event='goal_admission_begin', request_id=request['request_id'],
            proposal_id=batch['proposal_id'], began_monotonic_s=started,
            goal_map_policy=agent.goal_map_policy,
            goal_dependency_identity=batch['dependency_identity'],
            admission_dependency_identity=list(identity),
            goal_completed_monotonic_s=batch['completed_monotonic_s'],
            goal_expires_monotonic_s=batch['expires_monotonic_s']))
        internal = dict(request, epoch_monotonic_s=agent.context['epoch_monotonic_s'],
            episode_id=agent.config['episode_id'], dependency_identity=identity,
            action_deadline_monotonic_s=self._act_deadline_monotonic_s,
            cancel_check=lambda: agent._check_goal_context(identity))
        fast_evidence = cpu_admission_evidence(evidence)
        if getattr(agent, 'goal_refusal_memory', 'none') == 'recent_refusal_v1':
            self.goal_refusal_memory = 'recent_refusal_v1'
            with agent.condition:
                self._goal_refusal_records = agent._goal_refusals
        if getattr(agent, 'goal_set_aside', 'none') == 'own_end_v1':
            # goal_set_aside own_end_v1: the host's immutable own-end records of this decision (planning/own_ends.py)
            self.goal_set_aside = 'own_end_v1'
            with agent.condition:
                self._goal_own_end_records = agent._goal_own_ends
        stop_memory = getattr(self, 'stop_memory', 'none') != 'none'
        if stop_memory:
            # The host's immutable stop records of this decision (forwarded with it in the planner process), in this
            # request's estimator gauge and planner frame; the route check computes their cells on its grid.
            with agent.condition:
                records = tuple(getattr(agent, '_stop_records', ()))
            self._stop_memory_context = dict(records=records, gauge=list(gauge_identity(snapshot)),
                gravity=validate_se3(evidence.gravity_transform),
                now_s=time.monotonic() - agent.context['epoch_monotonic_s'])
            self._stop_memory_cache = None
        self.timed_motion = agent._motion_start(evidence, snapshot) if agent.continuous_motion else None
        try:
            catalog, arrays, anchors = self.admit_goals(snapshot, fast_evidence, accepted,
                pin, now, internal, batch)
        finally:
            if stop_memory:
                cache, self._stop_memory_context = self._stop_memory_cache, None
        if 'goal_refusal_memory' in catalog:
            agent._record(dict(event='goal_refusal_admission', request_id=request['request_id'],
                               **catalog['goal_refusal_memory']))
        if 'goal_set_aside' in catalog:
            agent._record(dict(event='goal_set_aside_admission', request_id=request['request_id'],
                               **catalog['goal_set_aside']))
        if stop_memory:
            receipt = (dict(policy=self.stop_memory, active_records=0, reason='no_local_route_check')
                       if cache is None else dict(cache[3]))
            stopped = [row.get('row_id') for row in catalog.get('rows', [])
                       if row.get('rejection') == 'recent_stop_route_supercover']
            catalog['stop_memory'] = dict(receipt, refused_rows=stopped)
            agent._record(dict(event='stop_memory_admission', request_id=request['request_id'], **catalog['stop_memory']))
        catalog.update(goal_completed_monotonic_s=batch['completed_monotonic_s'],
            goal_expires_monotonic_s=batch['expires_monotonic_s'])
        agent._note_lockup(catalog)
        for row in catalog.get('rows', []):
            row['proposal_id'] = batch['proposal_id']
        self.last_catalog = catalog
        self._diagnostics = dict(room=catalog, goal_policy='goal_action_split_v1',
            goal_map_policy=agent.goal_map_policy,
            proposal_id=batch['proposal_id'], pinned_request=copy.deepcopy(request),
            pinned_snapshot_revision=snapshot.revision, fast_admission_wall_s=time.monotonic()-started)
        selected = catalog['room_choice']['selected_row']
        action = (agent._idle_action(evidence, pin, request) if selected is None
                  else AgentAction.from_dict(catalog['rows'][selected]['action']))
        if selected is not None:
            row = catalog['rows'][selected]
            if row.get('target_pose_c2w_cv') is not None and row.get('current_pose_c2w_cv') is not None:
                step = (np.asarray(row['target_pose_c2w_cv'])[:3, 3] - np.asarray(row['current_pose_c2w_cv'])[:3, 3])
                if np.linalg.norm(step) > 1e-6:
                    agent._issued_direction[request['request_id']] = step / np.linalg.norm(step)
        if selected is not None:
            self.remember_route(catalog['rows'][selected])
        if agent.continuous_motion and selected is not None:
            agent._motion_plans[request['request_id']] = dict(
                world=catalog['rows'][selected]['projection']['timed_world'],
                turn_end_s=catalog['rows'][selected]['projection'].get('turn_end_s'),
                created=getattr(agent, '_motion_predicted_at', None) or time.monotonic(),
                gravity=np.array(validate_se3(evidence.gravity_transform)), gauge=gauge_identity(snapshot))
            if getattr(agent, 'goal_set_aside', 'none') != 'none':
                from raum.planning.own_ends import plan_goal   # the goal the plan routes to (own-end records)
                agent._motion_plans[request['request_id']]['goal'] = plan_goal(catalog['rows'][selected])
        blob = json.dumps(catalog, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        agent._record(dict(event='goal_action_admission', request_id=request['request_id'],
            proposal_id=batch['proposal_id'], dependency_identity=list(identity),
            goal_dependency_identity=batch['dependency_identity'],
            admission_dependency_identity=list(identity), goal_map_policy=agent.goal_map_policy,
            goal_completed_monotonic_s=batch['completed_monotonic_s'],
            goal_expires_monotonic_s=batch['expires_monotonic_s'],
            original_source_time_s=source_time_s, catalog_sha256=hashlib.sha256(blob).hexdigest(),
            fast_admission_wall_s=time.monotonic()-started, catalog=catalog,
            action=action.to_dict()))
        agent._record(dict(event='goal_admission_end', request_id=request['request_id'],
            proposal_id=batch['proposal_id'], success=True, ended_monotonic_s=time.monotonic()))
        # Observer capture stays optional and charged to this same deadline.
        sink = getattr(self, 'display_sink', None)
        if sink is not None:
            try:
                sink(snapshot, evidence, catalog, arrays, request)
            except Exception as error:
                agent._record(dict(event='room_query_display_error', request_id=request['request_id'],
                    error=dict(type=type(error).__name__, message=str(error))))
        return action


# The takeoff ladder's helpers (module level: the ladder tests drive _takeoff_feedback with plain stand-ins).
def _ladder_start_left(agent):
    """A fallback after a started stroke is one more takeoff start: only within the platform's declared
    takeoff_retry_v1 allowance (further starts admitted while starts so far <= allowance); readiness already
    released at the native's acceptance (metric_accepted_v1) settles the takeoff as it is, no return or fallback."""
    guard = agent._init_guard() if callable(getattr(agent, '_init_guard', None)) else None
    allowance = int((guard or {}).get('retry_strokes', 0) or 0)
    return getattr(agent, '_takeoff_starts', 1) <= allowance and getattr(agent, '_bootstrap_release', None) is None


def _ladder_step(agent, scan, feedback, ladder, step, current, stopped, cause):
    agent._takeoff_profile = ladder[step]
    agent._ladder_stopped = dict(scan=scan, feedback=copy.deepcopy(feedback)) if stopped else None
    if stopped:
        # stopped in the air: return to the takeoff origin height before the fallback (platform takeoff_return)
        agent._takeoff_return = dict(trajectory_id=scan['trajectory_id'])
    record = dict(event='takeoff_fallback', rejected_profile=current or agent.config['bootstrap_policy'],
                  fallback_profile=ladder[step], ladder_step=step + 1, cause=cause, feedback=copy.deepcopy(feedback))
    if cause == 'own_non_progress':
        record['own_progress'] = copy.deepcopy((getattr(agent, '_own_takeoff', None) or {}).get('observed'))
    agent._record(record)
    agent.takeoff_goal = None  # the next control request starts the fallback profile


class RaumGoalActionAgent(RaumUnifiedAgent):
    room_planner_type = GoalAdmissionPlanner

    def __init__(self, **options):
        self.pose_source_age_policy = options.pop('pose_source_age_policy', 'bounded_v1')
        if self.pose_source_age_policy not in POSE_SOURCE_AGE_POLICIES:
            raise ValueError('unsupported pose source age policy')
        self.goal_production_policy = options.pop('goal_production_policy', 'rpc_v1')
        if self.goal_production_policy not in ('rpc_v1', 'ready_state_v1'):
            raise ValueError('unsupported goal production policy')
        self.goal_map_policy = options.pop('goal_map_policy', 'exact_map_v1')
        if self.goal_map_policy not in ('exact_map_v1', 'historical_score_v1'):
            raise ValueError('unsupported goal map policy')
        self.goal_score_lifetime_s = options.pop('goal_score_lifetime_s', 2.)
        if (type(self.goal_score_lifetime_s) not in (int, float)
                or not np.isfinite(self.goal_score_lifetime_s)
                or not 2. <= self.goal_score_lifetime_s <= 8.):
            raise ValueError('goal_score_lifetime_s must be finite and in [2, 8] seconds')
        self.goal_score_lifetime_s = float(self.goal_score_lifetime_s)
        if self.goal_score_lifetime_s != 2. and self.goal_map_policy != 'historical_score_v1':
            raise ValueError('extended goal_score_lifetime_s requires historical_score_v1')
        if options.get('gaussian_surface') is not True or options.get('local_obstacle_safety') is not True:
            raise ValueError('goal/action variant requires Gaussian mapping and local obstacle safety')
        options.setdefault('action_execution_prefix_s', .5)
        # Receding-horizon timed trajectories spliced at the predicted take-over
        # state; requires the runtime's anchored motion policy.
        self.continuous_motion = bool(options.pop('continuous_motion', False))
        self.motion_accel = float(options.pop('motion_accel', .5))
        # Cruise speed cap below the platform limit: the visual-inertial front end
        # tracks ~1 frame/s, and faster flight underestimated scale (rooms300-05..07).
        self.motion_max_speed = options.pop('motion_max_speed', None)
        # Continuous routes face along the path. legacy_v1 aligned the pose's +Z axis
        # with it, so the camera (imaging along -Z) flew backward; view_v1 looks ahead.
        self.forward_heading = options.pop('forward_heading', 'legacy_v1')
        # whole_turn_v1: an in-place turn runs as one command at the yaw limit (not
        # re-planned in 0.5 s slices), and turns no longer follow the cruise cap.
        self.turn_policy = options.pop('turn_policy', 'sliced_v1')
        # Continuous motion: continuous routes brake at motion_horizon_s (1.8 s = the
        # earlier receding horizon) and, with planner_process_v1 admission, a decision that arrives while the
        # running route still has more than handover_horizon_s to go replies keep (route-progress admission:
        # motion_continued route_in_progress) instead of being admitted every 0.5 s.
        self.motion_horizon_s = float(options.pop('motion_horizon_s', 1.8))
        self.handover_horizon_s = float(options.pop('handover_horizon_s', 0.))
        # Perception-paced handover (D, 2026-11-05): with continuous motion, a decision whose newest ready
        # publication is older than perception_pacing_s replies hover (the platform brakes the running route)
        # so the native catches up before the next route; 0 = off. The stationary method's stops were its
        # catch-up windows; this keeps only the ones the lag calls for.
        self.perception_pacing_s = float(options.pop('perception_pacing_s', 0.))
        # command_policy receding_v1: the planner's admitted timed route is
        # the intent; every command is its next executor_prefix_s re-timed with a braking tail (planning/receding.py),
        # so the platform never holds more than one short command; plan_horizon_v0 issues the planner's whole horizon.
        from raum.planning.receding import COMMAND_POLICIES, DEFAULT_PREFIX_S
        self.command_policy = options.pop('command_policy', 'plan_horizon_v0')
        self.executor_prefix_s = float(options.pop('executor_prefix_s', DEFAULT_PREFIX_S))
        if self.command_policy not in COMMAND_POLICIES:
            raise ValueError('command_policy must be one of ' + ', '.join(COMMAND_POLICIES))
        if self.command_policy == 'receding_v1' and not (self.continuous_motion and self.handover_horizon_s > 0.):
            raise ValueError('receding_v1 needs continuous_motion and a handover_horizon_s')
        if not np.isfinite(self.executor_prefix_s) or not .5 <= self.executor_prefix_s <= 6.:
            raise ValueError('executor_prefix_s must be in [0.5, 6] s')
        self._intent = None
        from raum.planning.receding import REFLEX_POLICIES
        self.reflex_policy = options.pop('reflex_policy', 'none')
        if self.reflex_policy not in REFLEX_POLICIES:
            raise ValueError('reflex_policy must be one of ' + ', '.join(REFLEX_POLICIES))
        if self.reflex_policy != 'none' and (self.command_policy != 'receding_v1'
                                             or options.get('execution_monitor') != 'evidence_grid_v1'):
            raise ValueError('reflex_policy needs command_policy receding_v1 and execution_monitor evidence_grid_v1')
        for name in ('motion_horizon_s', 'handover_horizon_s', 'perception_pacing_s'):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0. <= value <= 30. or name == 'motion_horizon_s' and value < .2:
                raise ValueError(name + ' must be a finite number of seconds (motion_horizon_s in [0.2, 30], handover_horizon_s and perception_pacing_s in [0, 30])')
        # keep_route_v1: same target -> keep the remaining previous route (planning/goal_actions.py).
        self.route_memory = options.pop('route_memory', 'none')
        # far_surface_v1: reward close views of surface seen only from afar (room_planner NEAR_*).
        self.near_view = options.pop('near_view', 'none')
        # observed_void_v1: exact-black (simulator void) rays explored but never free (planning/evidence.py).
        self.void_rays = options.pop('void_rays', 'none')
        # ray_depth_source: the planning map's rays from the reactive stream's scale-aligned MoGe-2 frames
        # (reactive/keyframe_depths.py) instead of the keyframes' 1/8 BA depth; needs the reactive stream.
        self.ray_depth_source = options.pop('ray_depth_source', 'native_v1')
        if self.ray_depth_source not in ('native_v1', 'moge_frames_v1', 'surface_v1'):
            raise ValueError('ray_depth_source must be native_v1, moge_frames_v1 or surface_v1')
        self.ray_depth_level = options.pop('ray_depth_level', 3)      # 3 = 67 x 50, 2 = 134 x 100, 1 = 268 x 200
        if self.ray_depth_level not in (1, 2, 3):
            raise ValueError('ray_depth_level must be 1, 2 or 3')
        # map_driven_v1: global goal candidates from the current map's frontiers and far-seen surface.
        # Named smaller takeoff profiles (one, or a ladder largest first), each tried when the
        # platform's collision preflight refuses the previous one before it starts (a start
        # on a table or under a low ceiling); no declared headroom.
        fallback = options.pop('takeoff_fallback', None)
        self.takeoff_fallback = None if fallback is None else (
            (fallback,) if isinstance(fallback, str) else tuple(fallback))
        from raum.ports.realtime_takeoff import ALL_PROFILE_IDS
        if self.takeoff_fallback is not None and (not self.takeoff_fallback
                or any(name not in ALL_PROFILE_IDS for name in self.takeoff_fallback)):
            raise ValueError('takeoff_fallback must name takeoff profiles')
        # takeoff_start_rejection: under plan_terminal_policy own_progress_v1 the ladder steps only
        # on the stroke's own IMU, so a stroke the platform rejects whole before it starts (reject_whole_action_v1:
        # the mp3d start under a low ceiling) ended the run. ladder_v1 also steps to the next named
        # profile when the platform rejects a takeoff stroke that never started (the platform's reject -> replan);
        # the rejection reason is never read (own_progress_v1 reads no feedback reason) and nothing about the refused
        # motion is kept. ladder_v1 is the default; under terminal_v0 such a rejection ends the run.
        self.takeoff_start_rejection = options.pop('takeoff_start_rejection', 'ladder_v1')
        if self.takeoff_start_rejection not in ('terminal_v0', 'ladder_v1'):
            raise ValueError('unsupported takeoff start rejection policy')
        # Initialization robustness, on by
        # default for this method only: published metric states must stay within
        # state_max_excursion_m of the first accepted state and below state_max_speed_m_s;
        # state_implausible_streak consecutive violations (planner prior refusals count) declare
        # the estimate unusable (0 disables the watchdog); after the takeoff completed, up to
        # init_retry_strokes extra takeoff strokes while the native initializer reports a rejection.
        self._init_watchdog = dict(
            max_excursion_m=options.pop('state_max_excursion_m', INIT_WATCHDOG_DEFAULTS['state_max_excursion_m']),
            max_speed_m_s=options.pop('state_max_speed_m_s', INIT_WATCHDOG_DEFAULTS['state_max_speed_m_s']),
            streak=options.pop('state_implausible_streak', INIT_WATCHDOG_DEFAULTS['state_implausible_streak']),
            retry_strokes=options.pop('init_retry_strokes', INIT_WATCHDOG_DEFAULTS['init_retry_strokes']))
        for name in ('max_excursion_m', 'max_speed_m_s'):
            value = self._init_watchdog[name]
            if type(value) not in (int, float) or not np.isfinite(value) or not 0. < value <= 1000.:
                raise ValueError('state_' + name + ' must be finite and in (0, 1000]')
            self._init_watchdog[name] = float(value)
        for name, bound in (('streak', 1000), ('retry_strokes', 10)):
            value = self._init_watchdog[name]
            if type(value) is not int or not 0 <= value <= bound:
                raise ValueError(('state_implausible_streak' if name == 'streak' else 'init_retry_strokes')
                                 + ' must be an integer in [0, %d]' % bound)
        check = options.pop('displacement_check', None)
        if check is not None and (not isinstance(check, dict) or set(check) - set(DISPLACEMENT_CHECK_DEFAULTS)):
            raise ValueError('displacement_check must be a mapping with keys among %s' % sorted(DISPLACEMENT_CHECK_DEFAULTS))
        check = dict(DISPLACEMENT_CHECK_DEFAULTS, **(check or {}))
        if type(check['enabled']) is not bool:
            raise ValueError('displacement_check.enabled must be Boolean')
        for name in ('threshold_m', 'threshold_frac', 'adaptive_k', 'hold_s'):
            value = check[name]
            if isinstance(value, bool) or type(value) not in (int, float) or not np.isfinite(value) or value < 0.:
                raise ValueError('displacement_check.%s must be a finite nonnegative number' % name)
            check[name] = float(value)
        for name in ('history', 'unusable_streak'):
            if type(check[name]) is not int or check[name] < 0:
                raise ValueError('displacement_check.%s must be a nonnegative integer' % name)
        self._displacement_check = check if check['enabled'] else None
        release = options.pop('bootstrap_release', 'takeoff_complete_v1')
        if release not in BOOTSTRAP_RELEASE_POLICIES:
            raise ValueError('bootstrap_release must be one of %s' % (BOOTSTRAP_RELEASE_POLICIES,))
        self._bootstrap_release_policy = release
        self.goal_proposals = options.pop('goal_proposals', 'farthest_v1')
        # explore_first_v1: unexplored space outranks near-view detail until exploration is done.
        self.goal_ranking = options.pop('goal_ranking', 'gain_v1')
        # Extra planning clearance (m) beyond the declared body radius and contact margin;
        # with it, inflation uses the half_cell_v1 kernel (evidence._prepare_navigation_margin).
        clearance = options.pop('planning_clearance_m', None)
        self.planning_clearance_m = None if clearance is None else float(clearance)
        if self.planning_clearance_m is not None and not 0. <= self.planning_clearance_m <= 1.:
            raise ValueError('planning_clearance_m must be within 0..1 m')
        if self.goal_ranking not in ('gain_v1', 'explore_first_v1'):
            raise ValueError('goal_ranking must be gain_v1 or explore_first_v1')
        if self.goal_proposals not in ('farthest_v1', 'map_driven_v1', 'r3con_local50_v1'):
            raise ValueError('unsupported goal_proposals')
        if self.void_rays not in ('none', 'observed_void_v1'):
            raise ValueError('void_rays must be none or observed_void_v1')
        if self.near_view not in ('none', 'far_surface_v1'):
            raise ValueError('near_view must be none or far_surface_v1')
        if self.route_memory not in ('none', 'keep_route_v1'):
            raise ValueError('route_memory must be none or keep_route_v1')
        if self.turn_policy not in ('sliced_v1', 'whole_turn_v1', 'arc_v1'):
            raise ValueError('turn_policy must be sliced_v1, whole_turn_v1 or arc_v1')
        if self.forward_heading not in ('legacy_v1', 'view_v1'):
            raise ValueError('forward_heading must be legacy_v1 or view_v1')
        # Angular diversity of issued routes (planning/goal_actions.py VIEW_SWEEPS): each stop
        # pans in place (stop_pan_v1) or the view swings while translating (travel_sweep_v1).
        from raum.planning.goal_actions import VIEW_SWEEPS
        self.view_sweep = options.pop('view_sweep', 'none')
        self.view_sweep_deg = options.pop('view_sweep_deg', 30.)
        if self.view_sweep not in VIEW_SWEEPS:
            raise ValueError('view_sweep must be one of ' + ', '.join(VIEW_SWEEPS))
        if type(self.view_sweep_deg) not in (int, float) or not 5. <= self.view_sweep_deg <= 60.:
            raise ValueError('view_sweep_deg must be in [5, 60]')
        if self.view_sweep != 'none' and self.continuous_motion:
            raise ValueError('view_sweep shapes exact (stationary-runtime) routes; not continuous_motion')
        # Camera yaw along exact routes as an optimisation variable (planning/route_headings.py).
        from raum.planning.goal_actions import ROUTE_HEADINGS
        self.route_heading = options.pop('route_heading', 'slerp_v1')
        if self.route_heading not in ROUTE_HEADINGS:
            raise ValueError('route_heading must be one of ' + ', '.join(ROUTE_HEADINGS))
        if self.route_heading != 'slerp_v1' and self.view_sweep != 'none':
            raise ValueError('route_heading and view_sweep both set the route yaw; choose one')
        # Admission path search (planning/goal_actions.py PATH_SEARCHES).
        from raum.planning.goal_actions import PATH_SEARCHES
        self.path_search = options.pop('path_search', 'native_v1')
        if self.path_search not in PATH_SEARCHES:
            raise ValueError('path_search must be one of ' + ', '.join(PATH_SEARCHES))
        # Goal catalog order (planning/goal_actions.py CATALOG_RANKINGS), computed in the goal process.
        from raum.planning.goal_actions import CATALOG_RANKINGS
        self.catalog_ranking = options.pop('catalog_ranking', 'gain_v1')
        if self.catalog_ranking not in CATALOG_RANKINGS:
            raise ValueError('catalog_ranking must be one of ' + ', '.join(CATALOG_RANKINGS))
        if self.catalog_ranking != 'gain_v1' and (self.route_heading == 'slerp_v1' or self.path_search == 'native_v1'
                                                   or not options.get('goal_process', False)
                                                   or options.get('goal_candidates', 'room') != 'global'):
            raise ValueError('joint_path_v1 catalogs need route_heading, compiled path_search, goal_process '
                             'and global goal candidates')
        self._motion_plans, self._motion_current, self._motion_latency = {}, None, []
        self._last_progress_monotonic_s, self._recovery_turns = time.monotonic(), 0
        # room: room-priority local slate; global: R3CON-style candidates over all free space.
        self.goal_candidates = options.pop('goal_candidates', 'room')
        self.global_room_focus = options.pop('global_room_focus', 'legacy5_v1')
        if self.global_room_focus not in ('legacy5_v1', 'uniform_v1'):
            raise ValueError('unsupported global_room_focus')
        if self.global_room_focus == 'uniform_v1' and self.goal_candidates != 'global':
            raise ValueError('uniform_v1 global_room_focus requires global goal candidates')
        if self.goal_proposals == 'r3con_local50_v1' and (
                self.goal_candidates != 'global' or self.goal_production_policy != 'ready_state_v1'):
            raise ValueError('r3con_local50_v1 requires global candidates and ready_state_v1')
        self.explore_voxels = options.pop('explore_voxels', 'all_unexplored')
        self.observed_range_m = options.pop('observed_range_m', 6.)
        self.surface_gap = options.pop('surface_gap', 'range_v1')
        if self.surface_gap not in ('range_v1', 'faces_v1'):
            raise ValueError('surface_gap must be range_v1 or faces_v1')
        self.commitment_policy = options.pop('commitment_policy', 'none')
        if self.commitment_policy not in ('none', 'replan_v1'):
            raise ValueError('commitment_policy must be none or replan_v1')
        self.ceiling_estimate = options.pop('ceiling_estimate', 'median_v1')
        self.sweep_at_stop = options.pop('sweep_at_stop', False)
        self.local_safety_scope = options.pop('local_safety_scope', 'route')
        self.local_body_clearance = options.pop('local_body_clearance', 'none')
        if self.local_body_clearance not in ('none', 'dilate_v1', 'dilate_native_v1'):
            raise ValueError('local_body_clearance must be none, dilate_v1 or dilate_native_v1')
        self.local_conflict_response = options.pop('local_conflict_response', 'refuse')
        if self.local_conflict_response not in ('refuse', 'truncate_v1'):
            raise ValueError('local_conflict_response must be refuse or truncate_v1')
        self.observe_pitch_policy = options.pop('observe_pitch_policy', 'band_v1')
        if self.observe_pitch_policy not in ('band_v1', 'height_v1'):
            raise ValueError('observe_pitch_policy must be band_v1 or height_v1')
        self.observe_pause_policy = options.pop('observe_pause_policy', 'every_v1')
        if self.observe_pause_policy not in ('every_v1', 'one_long_v1'):
            raise ValueError('observe_pause_policy must be every_v1 or one_long_v1')
        self.goal_heights = options.pop('goal_heights', 'two_v1')
        if self.goal_heights not in ('two_v1', 'band_v1'):
            raise ValueError('goal_heights must be two_v1 or band_v1')
        # low_view_height_m: the low goal view's height above the estimated floor (0.5 m = the body
        # sweep's floor clearance; one flight ended 0.42 m above the real floor on an 8 cm floor-estimate error).
        self.low_view_height_m = options.pop('low_view_height_m', .5)
        if not (isinstance(self.low_view_height_m, (int, float)) and 0. < float(self.low_view_height_m) <= 2.):
            raise ValueError('low_view_height_m must be a height in (0, 2] m')
        self.low_view_height_m = float(self.low_view_height_m)
        # proposal_fill (2026-11-08): any_v1 tops the global slate up to its capacity from all usable cells when the
        # out-of-room pool is short (planning/room_planner.PROPOSAL_FILLS); outside_v1 is today's behaviour.
        self.proposal_fill = options.pop('proposal_fill', 'outside_v1')
        if self.proposal_fill not in ('outside_v1', 'any_v1'):
            raise ValueError('proposal_fill must be outside_v1 or any_v1')
        # command_horizon (2026-11-08, refusal rate): refusal_aimd_v1 halves the command horizon on each platform
        # refusal of the method's own command and adds 2 s back per admitted motion start (planning/command_horizon.py); the
        # horizon reaches the admission as its command cap. none: today's behaviour.
        from raum.planning.command_horizon import COMMAND_HORIZONS, RefusalHorizon
        self.command_horizon = options.pop('command_horizon', 'none')
        if self.command_horizon not in COMMAND_HORIZONS:
            raise ValueError('command_horizon must be one of ' + ', '.join(COMMAND_HORIZONS))
        self._command_horizon = RefusalHorizon.for_policy(self.command_horizon)
        # room_segmentation / room_scheduler / commitment_switch (2026-11-07, apartment_1 d0 coverage analysis):
        # persistent rooms segmented over the floor..ceiling column stack, the need-driven focus room and arrival-held
        # cross-room commitments (planning/goal_actions.validate_room_options; defaults = today's behaviour).
        from raum.planning.goal_actions import ROOM_OPTION_DEFAULTS, validate_room_options
        rooms = validate_room_options(**{name: options.pop(name, default) for name, default in ROOM_OPTION_DEFAULTS.items()})
        for name, value in rooms.items():
            setattr(self, name, value)
        # reactive_v1: the running route is checked against every new depth (brake on a
        # conflict); planning/reactive_safety.py.
        self.execution_monitor = options.pop('execution_monitor', 'none')
        if self.execution_monitor not in ('none', 'latest_depth_v1', 'latest_depth_v2', 'latest_depth_v3',
                                          'frame_bank_v1', 'evidence_grid_v1'):
            raise ValueError('execution_monitor must be none, latest_depth_v1 / v2 / v3, frame_bank_v1 or evidence_grid_v1')
        # Two-layer reactive safety (reactive-layer round S3, 2026-11-06): the per-frame MoGe-2 stream's local layer
        # admits rows (frame_bank_v1) or is computed beside the ledger (frame_bank_shadow_v1); see
        # policy/reactive_host.py. ledger_v1 keeps every earlier recipe byte-identical.
        self.local_safety_source = options.pop('local_safety_source', 'ledger_v1')
        if self.local_safety_source not in ('ledger_v1', 'frame_bank_v1', 'frame_bank_shadow_v1', 'body_sweep_v1'):
            raise ValueError('local_safety_source must be ledger_v1, frame_bank_v1, frame_bank_shadow_v1 or body_sweep_v1')
        # look_first_v1 (planning strategy, 2026-11-07): a from-rest row refused as no_turn_uncertified is re-timed
        # with its start turn forced and admitted as the look alone (planning/room_planner._look_first).
        self.uncertified_start = options.pop('uncertified_start', 'refuse_v0')
        if self.uncertified_start not in ('refuse_v0', 'look_first_v1'):
            raise ValueError('uncertified_start must be refuse_v0 or look_first_v1')
        if self.uncertified_start != 'refuse_v0' and self.local_safety_source != 'frame_bank_v1':
            raise ValueError('uncertified_start look_first_v1 needs local_safety_source frame_bank_v1')
        self.takeover_turn = options.pop('takeover_turn', 'moving_v0')
        if self.takeover_turn not in ('moving_v0', 'rest_v1'):
            raise ValueError('takeover_turn must be moving_v0 or rest_v1')
        self.route_free_check = options.pop('route_free_check', 'graph_v0')
        if self.route_free_check not in ('graph_v0', 'clearance_v1'):
            raise ValueError('route_free_check must be graph_v0 or clearance_v1')
        self.route_centring = options.pop('route_centring', 'none')
        if self.route_centring not in ('none', 'clearance_v1'):
            raise ValueError('route_centring must be none or clearance_v1')
        from raum.planning.goal_actions import ROUTE_STARTS
        self.route_start = options.pop('route_start', 'estimate_v0')
        if self.route_start not in ROUTE_STARTS:
            raise ValueError('route_start must be one of ' + ', '.join(ROUTE_STARTS))
        self.rest_clearance = options.pop('rest_clearance', 'none')
        if self.rest_clearance not in ('none', 'open_v1'):
            raise ValueError('rest_clearance must be none or open_v1')
        self.reactive_stream = dict(options.pop('reactive_stream', None) or {})
        if self.reactive_stream and self.local_safety_source == 'ledger_v1':
            raise ValueError('reactive_stream options need a frame_bank local_safety_source')
        if self.execution_monitor == 'frame_bank_v1' and self.local_safety_source != 'frame_bank_v1':
            raise ValueError('execution_monitor frame_bank_v1 needs local_safety_source frame_bank_v1')
        if self.execution_monitor == 'evidence_grid_v1' and self.local_safety_source != 'body_sweep_v1':
            raise ValueError('execution_monitor evidence_grid_v1 needs local_safety_source body_sweep_v1')
        GoalActionPlanner._require_body_sweep_switches(self)    # admission_escape / route_repair / route_rules need the swept admission
        # route_rules (planning/route_rules.py; validated with the room options above): check_v1 applies the sweep's
        # test inside the compiled route search; with R3CON's own search it would be a silent no-op.
        if self.route_rules != 'none_v1' and self.path_search == 'native_v1':
            raise ValueError('route_rules %s tests the compiled route search: it needs path_search compiled_dijkstra_v1 '
                             'or compiled_local_v1' % self.route_rules)
        # route_repair (planning/route_repair.py; validated with the room options above): local_v1 repairs the timed
        # commands of continuous motion; local_continuous_v1 also answers the evidence_grid_v1 monitor by the ordinary
        # hand-over of a plan_horizon_v0 command. Any other recipe would carry the option as a silent no-op.
        if self.route_repair != 'none_v1' and not self.continuous_motion:
            raise ValueError('route_repair %s repairs timed commands: it needs continuous_motion' % self.route_repair)
        if self.route_repair == 'local_continuous_v1' and not (
                self.execution_monitor == 'evidence_grid_v1' and self.handover_horizon_s > 0.
                and self.command_policy == 'plan_horizon_v0'):
            raise ValueError('route_repair local_continuous_v1 answers the execution monitor by a hand-over: it needs '
                             'execution_monitor evidence_grid_v1, a handover_horizon_s and command_policy plan_horizon_v0')
        self._reactive = None
        # Take-over motion state (host only). hover_hold_v1 treats every
        # non-plan command start as a hover that holds the executing plan's pose; after an idle turn, a lockup escape
        # or a stall turn the next route then spliced from a pose the vehicle had left (interior_0044: every
        # decision from 164.7 s). invalidate_nonplan_v1 drops the plan's take-over state when a command that moves
        # the vehicle (move_to / trajectory / takeoff) but is not a timed plan starts.
        self.takeover_motion_policy = options.pop('takeover_motion_policy', 'hover_hold_v1')
        if self.takeover_motion_policy not in ('hover_hold_v1', 'invalidate_nonplan_v1'):
            raise ValueError('takeover_motion_policy must be hover_hold_v1 or invalidate_nonplan_v1')
        self._nonplan_motion_requests = {}
        # Plan end (platform lookahead_stop_v1): nominal_clock_v0 treats the executing plan as running
        # until its nominal end whatever the platform reports, so after a platform stop the host keeps replying keep
        # until the handover horizon. feedback_end_v1 ends the plan when its command ends early: completed with a
        # reason (stopped / truncated), rejected, or expired other than by supersession. own_progress_v1
        # (platform verdicts and stop reasons are never method inputs) ends the
        # plan only on its own observations: the command's completion event (its reason never read) and the method's
        # own non-progress check on its pose estimates (policy/own_progress.py); the takeoff ladder (completion_imu_v1)
        # steps only on the stroke's own IMU: non-progress during the stroke, or, triggered by its completion event, the
        # vehicle braking or at rest at the completion while the profile still moved (never rows after the completion).
        self.plan_terminal_policy = options.pop('plan_terminal_policy', 'nominal_clock_v0')
        if self.plan_terminal_policy not in ('nominal_clock_v0', 'feedback_end_v1', 'own_progress_v1'):
            raise ValueError('plan_terminal_policy must be nominal_clock_v0, feedback_end_v1 or own_progress_v1')
        if self.plan_terminal_policy == 'own_progress_v1':
            from raum.policy import own_progress
            self._own_pose_track = deque(maxlen=own_progress.POSE_TRACK)   # (time_s, T_world_camera, gauge)
            self._own_imu = deque(maxlen=own_progress.IMU_TRACK)           # [t, gx, gy, gz, ax, ay, az] during the takeoff
            self._own_takeoff = None              # the running stroke's own-progress state
            self._motion_current_request_id = None
        self.local_observation_max_age_s = float(options.pop('local_observation_max_age_s', 2.))
        # two_frame_v1: a local depth hit blocks routes only once two source frames hit its cell.
        self.local_hit_confirmation = options.pop('local_hit_confirmation', 'single_v1')
        if self.local_hit_confirmation not in ('single_v1', 'two_frame_v1', 'multiview_v1'):
            raise ValueError('local_hit_confirmation must be single_v1, two_frame_v1 or multiview_v1')
        # How newer frames retire local-hit cells.
        self.local_hit_retirement = options.pop('local_hit_retirement', 'footprint_v1')
        if self.local_hit_retirement not in ('footprint_v1', 'ray_v1'):
            raise ValueError('local_hit_retirement must be footprint_v1 or ray_v1')
        self.goal_admission_policy = options.pop('goal_admission_policy', 'compare3_v1')
        from raum.planning.goal_actions import GOAL_ADMISSION_POLICIES
        if self.goal_admission_policy not in GOAL_ADMISSION_POLICIES:
            raise ValueError('unsupported goal_admission_policy')
        if self.goal_admission_policy == 'joint_path_v1' and self.route_heading == 'slerp_v1':
            # Catalog planners (no route headings) see joint_path_v1 as compare3 with zero path gain.
            raise ValueError('joint_path_v1 admission scores the views on the way: it needs a route_heading')
        self.admission_candidates = options.pop('admission_candidates', 3)
        self.max_camera_pitch_deg = float(options.pop('max_camera_pitch_deg', 35.))
        # Without an admissible goal: hover, or turn in place toward level view.
        self.idle_policy = options.pop('idle_policy', 'hover')
        # Method-side rotation-rate cap (the method rotates at most 30 deg/s). It caps the
        # planner's yaw / pitch timing below the embodiment limits, and the issuing path (policy/rotation_cap.py) times
        # every camera-frame trajectory so that no leg turns faster. Fast in-place turns made the native's 25 deg RGB
        # bridge select two frames per batch, so its lag grew without bound (seen in flights). None keeps the
        # embodiment limits (the earlier recipes).
        cap = options.pop('rotation_rate_cap_deg_s', None)
        if cap is not None and not (isinstance(cap, (int, float)) and np.isfinite(cap) and cap > 0):
            raise ValueError('rotation_rate_cap_deg_s must be None or finite and > 0')
        self.rotation_rate_cap_rad_s = None if cap is None else float(np.radians(float(cap)))
        # rotation_rate_lag pose_age_v1 (policy/rotation_cap.LAG_POLICIES): a decision planned from an old estimate
        # times its turns slower (applied in the planner process, where the route is timed).
        from raum.policy.rotation_lag import LAG_POLICIES
        self.rotation_rate_lag = options.pop('rotation_rate_lag', 'none')
        if self.rotation_rate_lag not in LAG_POLICIES:
            raise ValueError('rotation_rate_lag must be none or pose_age_v1')
        if self.rotation_rate_lag != 'none' and self.rotation_rate_cap_rad_s is None:
            raise ValueError('rotation_rate_lag pose_age_v1 scales the method-side cap: set rotation_rate_cap_deg_s')
        # Rest between idle turns (seen in a flight: at 30 deg/s an idle turn lasts 0.83 s and the next one followed at
        # once, so almost no decision saw a resting start and every turn first was refused while moving). 0 = none.
        self.idle_rest_s = options.pop('idle_rest_s', 0.)
        if not (isinstance(self.idle_rest_s, (int, float)) and np.isfinite(self.idle_rest_s) and self.idle_rest_s >= 0):
            raise ValueError('idle_rest_s must be finite and >= 0')
        self.idle_rest_s = float(self.idle_rest_s)
        # turn_hold nonplan_turns_v1: an in-place turn without a planned row (the idle turn) holds later
        # decisions like the stall recovery turn: the turn keeps running and plans start from a view taken after it.
        # A decision anchored mid-turn is resolved at its anchor's pose, so the vehicle first turned back (29 of one
        # flight's 59 yaw reversals). recovery_only_v0 (historical): only the stall recovery turn holds.
        # own_motion_v2 adds, after planning: an idle turn (no take-over prediction) is replaced by keep
        # while an own motion command is open or when its anchor predates the end of the last motion command (an
        # idle turn anchored inside a planned turn that had just ended started 12-17 deg behind).
        self.turn_hold = options.pop('turn_hold', 'recovery_only_v0')
        if self.turn_hold not in ('recovery_only_v0', 'nonplan_turns_v1', 'own_motion_v2'):
            raise ValueError('turn_hold must be recovery_only_v0, nonplan_turns_v1 or own_motion_v2')
        # idle_turn_capture last: capture_mode 'all' commits one waypoint at a time and waits for each
        # waypoint's endpoint capture, so the three-step idle turn stopped twice; 'last' is one smooth command (the
        # periodic sensor stream continues). 'all' is the historical reading.
        self.idle_turn_capture = options.pop('idle_turn_capture', 'all')
        if self.idle_turn_capture not in ('all', 'last'):
            raise ValueError('idle_turn_capture must be all or last')
        self.goal_commitment = options.pop('goal_commitment', False)
        # Goal class precedence (planning/goal_actions.py CLASS_ORDERS).
        self.goal_class_order = options.pop('goal_class_order', 'static_first_v1')
        # Admission route cost (planning/goal_actions.py ClearanceGraph).
        self.route_clearance = options.pop('route_clearance', 'none')
        self.frontier_proposals = options.pop('frontier_proposals', 'nearest_v1')
        self.goal_taboo = options.pop('goal_taboo', 'none')
        if self.goal_taboo not in ('none', 'recent_target_v1'):
            raise ValueError('goal_taboo must be none or recent_target_v1')
        if self.frontier_proposals not in ('nearest_v1', 'spread_v1'):
            raise ValueError('frontier_proposals must be nearest_v1 or spread_v1')
        if self.route_clearance not in ('none', 'clearance_cost_v1'):
            raise ValueError('route_clearance must be none or clearance_cost_v1')
        if self.route_rules != 'none_v1' and self.route_clearance != 'none':
            raise ValueError('route_rules %s tests the compiled route search: route_clearance %s searches another graph'
                             % (self.route_rules, self.route_clearance))
        from raum.planning.goal_actions import CLASS_ORDERS
        if self.goal_class_order not in CLASS_ORDERS:
            raise ValueError('goal_class_order must be one of ' + ', '.join(CLASS_ORDERS))
        # After consecutive contact-stopped commands, back away along the last route.
        self.contact_recovery = options.pop('contact_recovery', 'none')
        if self.contact_recovery not in ('none', 'reverse_v1', 'lockup_escape_v1', 'lockup_escape_v2'):
            raise ValueError('contact_recovery must be none, reverse_v1 or lockup_escape_v1')
        self._lockup_streak = 0
        self._issued_direction, self._contact_streak, self._contact_direction = {}, 0, None
        # Camera outside the planning free graph: move back to the nearest margin-free cell.
        self.graph_reentry = options.pop('graph_reentry', 'none')
        if self.graph_reentry not in ('none', 'nearest_margin_v1'):
            raise ValueError('graph_reentry must be none or nearest_margin_v1')
        self._graph_absent_streak = 0
        self.goal_min_interval_s = float(options.pop('goal_min_interval_s', 0.))
        if not 0. <= self.goal_min_interval_s <= 10.:
            raise ValueError('goal_min_interval_s must be in [0, 10] seconds')
        # Goal proposals are world-frame and re-admitted against a fresh pose, so
        # their production may take longer than an action's 2 s lease.
        self.goal_job_deadline_s = float(options.pop('goal_job_deadline_s', 2.))
        if not 2. <= self.goal_job_deadline_s <= 8.:
            raise ValueError('goal_job_deadline_s must be in [2, 8] seconds')
        # level_turn_v1 (historical) steered pitch the wrong way and could invert the camera.
        if self.idle_policy not in ('hover', 'level_turn_v1', 'level_turn_v2', 'arc_turn_v1'):
            raise ValueError('idle_policy must be hover, level_turn_v1 or level_turn_v2')
        # pitch_range_v1: clamp every outgoing waypoint's pitch into the declared
        # embodiment range (DEFAULT_PITCH_RANGE_RAD when none is declared).
        self.attitude_guard = options.pop('attitude_guard', 'none')
        if self.attitude_guard not in ATTITUDE_GUARDS:
            raise ValueError('attitude_guard must be one of ' + ', '.join(ATTITUDE_GUARDS))
        if self.idle_policy == 'level_turn_v2' and self.attitude_guard == 'none':
            raise ValueError('level_turn_v2 requires an attitude guard')
        self.pitch_range_rad = DEFAULT_PITCH_RANGE_RAD
        # Goal catalogs in a child process (policy/goal_process.py), off the host GIL.
        self.goal_process = options.pop('goal_process', False)
        self.start_allowance_policy=options.pop('start_allowance_policy','native_v1')
        if self.start_allowance_policy not in ('native_v1','current_cell_v1'):
            raise ValueError('unsupported start_allowance_policy')
        # gaussian_v1: planning occupancy derived from the Gaussian map, not a depth replay.
        self.occupancy_source = options.pop('occupancy_source', 'depth_replay_v1')
        from raum.planning.evidence import OCCUPANCY_SOURCES
        if self.occupancy_source not in OCCUPANCY_SOURCES:
            raise ValueError('unsupported occupancy_source')
        # admission_only_v1: with the goal process building renderability for catalogs, the host
        # cache keeps only what admission reads (occupancy, navigation).
        # Host cache freshness bound (s): builds start at most this often. The host builder shares
        # the GIL with SLAM; rebuilding on every publication starved perception (2026-11-02).
        self.host_map_refresh_s = options.pop('host_map_refresh_s', 0.)
        if type(self.host_map_refresh_s) not in (int, float) or not 0 <= self.host_map_refresh_s < 60:
            raise ValueError('host_map_refresh_s must be in [0, 60) seconds')
        # goal_first_v1: the goal process builds the newest publication, then computes its catalogs
        # (one after the other); the host builds its admission cache only for the revisions the goal
        # process committed, so goals and admission read the same map revision.
        self.goal_map_sync = options.pop('goal_map_sync', 'host_first_v1')
        if self.goal_map_sync not in ('host_first_v1', 'goal_first_v1'):
            raise ValueError('unsupported goal_map_sync')
        self.host_planning_cache = options.pop('host_planning_cache', 'full_v1')
        if self.host_planning_cache not in ('full_v1', 'admission_only_v1'):
            raise ValueError('unsupported host_planning_cache')
        if self.host_planning_cache != 'full_v1' and not self.goal_process:
            raise ValueError('admission_only_v1 host cache requires goal_process')
        if self.goal_map_sync != 'host_first_v1' and not (self.goal_process and self.host_map_refresh_s == 0):
            raise ValueError('goal_first_v1 map sync requires goal_process and no host map refresh bound')
        # Build pacing of the goal_first_v1 child (policy/goal_process.py validate_build_pacing): interval_v1
        # builds the newest publication once the previous build's catalogs are done; event_v1 builds only
        # on new keyframes, camera motion or an expiring goal set, at most every goal_build_min_interval_s.
        from raum.policy.goal_process import GOAL_BUILD_PACING_DEFAULTS, validate_build_pacing
        self.goal_build_pacing = options.pop('goal_build_pacing', 'interval_v1')
        self.goal_build_pacing_options = validate_build_pacing(self.goal_build_pacing,
            {name: options.pop(name) for name in tuple(GOAL_BUILD_PACING_DEFAULTS) if name in options},
            goal_score_lifetime_s=self.goal_score_lifetime_s)
        if self.goal_build_pacing != 'interval_v1' and self.goal_map_sync != 'goal_first_v1':
            raise ValueError('goal_build_pacing event_v1 requires goal_process with goal_first_v1 map sync')
        self.goal_refusal_memory = options.pop('goal_refusal_memory', 'none')
        if self.goal_refusal_memory not in ('none', 'recent_refusal_v1'):
            raise ValueError('goal_refusal_memory must be none or recent_refusal_v1')
        self._goal_refusals = ()
        # stop_memory ahead_v1 (planning/stop_memory.py): a platform look-ahead
        # stop of an own timed plan is remembered for 15 s as the issued path's cells just ahead of the estimated rest
        # pose; admission refuses routes through them. The host owns the records (on_action_feedback) and the pose
        # track they are estimated from (_published); they travel with each decision as the refusal records do.
        from raum.planning.stop_memory import STOP_MEMORY_POLICIES
        self.stop_memory = options.pop('stop_memory', 'none')
        if self.stop_memory not in STOP_MEMORY_POLICIES:
            raise ValueError('stop_memory must be none or ahead_v1')
        if self.stop_memory != 'none' and not (self.continuous_motion and options.get('local_obstacle_safety') is True
                                               and self.local_safety_source == 'ledger_v1'):
            raise ValueError('stop_memory ahead_v1 needs continuous_motion and the local obstacle ledger (ledger_v1)')
        self._stop_records, self._stop_pose_track = (), deque(maxlen=STOP_POSE_TRACK)
        if self.plan_terminal_policy == 'own_progress_v1':
            # Every other consumer of a platform feedback reason stays off under own_progress_v1 (stop_memory reads
            # the lookahead_stop reason; it is parsed just above so this check sees its declared value).
            readers = [name for name, value in (('goal_refusal_memory', self.goal_refusal_memory),
                                                ('command_horizon', self.command_horizon),
                                                ('contact_recovery', self.contact_recovery),
                                                ('stop_memory', self.stop_memory)) if value != 'none']
            if readers:
                raise ValueError('plan_terminal_policy own_progress_v1 reads no platform feedback reason: '
                                 + ', '.join(readers) + ' must be none')
        # goal_set_aside own_end_v1 (planning/own_ends.py): a goal the
        # method's own plan ends repeatedly did not reach is withheld from goal production for a while. The host judges
        # each own plan end (the command's completion, its reason never read, or the own non-progress check) from its
        # own pose estimate after the end, so it needs own_progress_v1's pose track; no feedback reason is read, so it
        # is not one of the readers above. The host owns the records; they travel with each decision as the refusal
        # records do.
        from raum.planning.own_ends import GOAL_SET_ASIDE_POLICIES
        self.goal_set_aside = options.pop('goal_set_aside', 'none')
        if self.goal_set_aside not in GOAL_SET_ASIDE_POLICIES:
            raise ValueError('goal_set_aside must be none or own_end_v1')
        if self.goal_set_aside != 'none' and self.plan_terminal_policy != 'own_progress_v1':
            raise ValueError('goal_set_aside own_end_v1 needs plan_terminal_policy own_progress_v1 (its own pose track)')
        self._goal_own_ends = ()
        if self.goal_set_aside != 'none':
            self._own_end_pending = []          # own plan ends waiting for an own pose estimate after them
            self._own_end_seen = deque(maxlen=256)   # request ids whose end was noted (one judgement per plan)
        # plan_overdue_end own_v1 (stalls came from the commitment
        # hold; policy/own_progress.overdue_check): own_progress_v1 judges a plan only up to its nominal end, and the
        # own_motion_v2 open-motion hold (OPEN_MOTION_MAX_S) kept the vehicle idle while the platform ran a 4.36 s plan
        # for 59 s. The host ends the executing plan once its own clock is OVERDUE_W_S past the plan's nominal end, its
        # command has had no terminal feedback (the event; no reason is read) and its own pose estimate is farther than
        # ARRIVE_M from the plan's last sample; the end is an own-progress end (reactive cause own_non_progress, the
        # goal_set_aside own_end_v1 hooks) and the plan's command no longer holds idle turns as open motion.
        from raum.policy.own_progress import OVERDUE_END_POLICIES
        self.plan_overdue_end = options.pop('plan_overdue_end', 'none')
        if self.plan_overdue_end not in OVERDUE_END_POLICIES:
            raise ValueError('plan_overdue_end must be none or own_v1')
        if self.plan_overdue_end != 'none' and self.plan_terminal_policy != 'own_progress_v1':
            raise ValueError('plan_overdue_end own_v1 needs plan_terminal_policy own_progress_v1 (its own pose track)')
        # unstarted_plan_end own_v1 (policy/own_progress.UNSTARTED_END_POLICIES): a plan whose command ended before it
        # started is an own end at that time, judged from the own pose like a completed plan's.
        from raum.policy.own_progress import UNSTARTED_END_POLICIES
        self.unstarted_plan_end = options.pop('unstarted_plan_end', 'none')
        if self.unstarted_plan_end not in UNSTARTED_END_POLICIES:
            raise ValueError('unstarted_plan_end must be none or own_v1')
        if self.unstarted_plan_end != 'none' and (self.plan_terminal_policy != 'own_progress_v1'
                                                  or self.goal_set_aside == 'none'):
            raise ValueError('unstarted_plan_end own_v1 needs plan_terminal_policy own_progress_v1 and goal_set_aside own_end_v1')
        if type(self.goal_process) is not bool:
            raise ValueError('goal_process must be an explicit boolean')
        if self.goal_process and self.goal_production_policy != 'ready_state_v1':
            raise ValueError('goal_process requires goal_production_policy ready_state_v1')
        # planner_process_v1: the goal process also admits each decision request on the committed
        # map revision its goals came from; the host forwards the request and builds no planning map.
        self.admission_owner = options.pop('admission_owner', 'host_v1')
        if self.admission_owner not in ADMISSION_OWNERS:
            raise ValueError('admission_owner must be one of ' + ', '.join(ADMISSION_OWNERS))
        if self.admission_owner == 'planner_process_v1':
            if not (self.goal_process and self.goal_production_policy == 'ready_state_v1'
                    and self.goal_map_sync == 'goal_first_v1'):
                raise ValueError('planner_process_v1 admission requires goal_process, ready_state_v1 and goal_first_v1')
            # Phase 1: host-owned motion/recovery state and observer capture are not forwarded.
            # D2 (2026-11-05): continuous_motion is supported; the host forwards its motion state
            # with each decision and registers the admitted timed route from the reply.
            # lockup_escape_v1 / v2 run on the planner side (the decision agent binds them); reverse_v1 needs the
            # host's contact state and stays unsupported.
            unsupported = [name for name, value, default in (
                ('contact_recovery', 'none' if self.contact_recovery.startswith('lockup_escape') else self.contact_recovery,
                 'none'),
                ('graph_reentry', self.graph_reentry, 'none'),
                ('observer_map_export', options.get('observer_map_export', False), False)) if value != default]
            if options.get('native_pose_publication_policy', 'none') != 'frontend_pose_commit_v1':
                unsupported.append('native_pose_publication_policy')
            if unsupported:
                raise ValueError('planner_process_v1 admission does not support: ' + ', '.join(unsupported))
        super().__init__(**options)
        self._goal_slow_planner = None
        self._goal_sequence = 0
        self._goal_dependency_current = None
        self._goal_feedback = ()
        self._goal_feedback_generation = 0
        self._goal_worker = GoalWorker(self._compute_goal_job, record=self._record,
            close_owner=self._close_goal_owner, finalize=self._finalize_goal_job,
            **({'goal_score_lifetime_s': self.goal_score_lifetime_s}
               if self.goal_score_lifetime_s != 2. else {}))
        self._goal_process_context_sent = False
        if self.goal_process and self.admission_owner == 'planner_process_v1':
            # No host admission cache: the goal process's committed revisions are not followed here.
            from raum.policy.goal_process import RemoteGoalSets
            self._goal_worker = RemoteGoalSets(record=self._record, fail=self._fail,
                on_graph_absent=lambda value: setattr(self, '_graph_absent_streak', value), decisions=True)
            self._planner_reply = None
        elif self.goal_process:
            from raum.policy.goal_process import RemoteGoalSets
            self._goal_worker = RemoteGoalSets(record=self._record, fail=self._fail,
                on_graph_absent=lambda value: setattr(self, '_graph_absent_streak', value),
                on_map_committed=self._goal_map_committed if self.goal_map_sync == 'goal_first_v1' else None,
                on_map_build_started=self._goal_map_build_started if self.goal_map_sync == 'goal_first_v1' else None)

    def info(self):
        info = super().info()
        suffix = '' if self.goal_map_policy == 'exact_map_v1' else '-' + self.goal_map_policy
        if self.goal_production_policy != 'rpc_v1':
            suffix += '-' + self.goal_production_policy
        if self.pose_source_age_policy != 'bounded_v1':
            suffix += '-' + self.pose_source_age_policy
        if self.explore_voxels != 'all_unexplored':
            suffix += '-' + self.explore_voxels
            if self.explore_voxels == 'metric_observed_v1' and self.observed_range_m != 6.:
                suffix += '-range%gm' % self.observed_range_m
        if getattr(self, 'surface_gap', 'range_v1') != 'range_v1':
            suffix += '-gap_' + self.surface_gap
        if getattr(self, 'commitment_policy', 'none') != 'none':
            suffix += '-commit_' + self.commitment_policy
        if getattr(self, 'ceiling_estimate', 'median_v1') != 'median_v1':
            suffix += '-ceiling_' + self.ceiling_estimate
        if getattr(self, 'sweep_at_stop', False):
            suffix += '-sweep_at_stop'
        if self.local_safety_scope != 'route':
            suffix += '-local_' + self.local_safety_scope
        if getattr(self, 'local_body_clearance', 'none') != 'none':
            suffix += '-body_' + self.local_body_clearance
        if getattr(self, 'local_conflict_response', 'refuse') != 'refuse':
            suffix += '-conflict_' + self.local_conflict_response
        if getattr(self, 'observe_pitch_policy', 'band_v1') != 'band_v1':
            suffix += '-pitch_' + self.observe_pitch_policy
        if getattr(self, 'observe_pause_policy', 'every_v1') != 'every_v1':
            suffix += '-pause_' + self.observe_pause_policy
        if getattr(self, 'goal_heights', 'two_v1') != 'two_v1':
            suffix += '-heights_' + self.goal_heights
        if getattr(self, 'low_view_height_m', .5) != .5:
            suffix += '-lowview_%g' % self.low_view_height_m
        if getattr(self, 'proposal_fill', 'outside_v1') != 'outside_v1':
            suffix += '-fill_' + self.proposal_fill
        if getattr(self, 'command_horizon', 'none') != 'none':
            suffix += '-horizon_' + self.command_horizon
        if getattr(self, 'room_segmentation', 'camera_band_v1') != 'camera_band_v1':
            suffix += '-rooms_' + self.room_segmentation
        if getattr(self, 'room_scheduler', 'none') != 'none':
            from raum.planning.goal_actions import ROOM_OPTION_DEFAULTS
            suffix += '-sched_' + self.room_scheduler + ''.join(
                '_%s%g' % (short, getattr(self, name)) for name, short in
                (('room_leave_need', 'leave'), ('room_focus_gain', 'focus'), ('room_done_multiplier', 'done'),
                 ('room_stall_s', 'stall'), ('frontier_reach_m', 'reach'), ('frontier_focus_m', 'ffocus'))
                if getattr(self, name) != ROOM_OPTION_DEFAULTS[name])
            if getattr(self, 'room_stall_drop', None) is not None:
                suffix += '_stalldrop%g' % self.room_stall_drop
        if getattr(self, 'commitment_switch', 'ratio_v1') != 'ratio_v1':
            suffix += '-switch_' + self.commitment_switch
            if getattr(self, 'commitment_grace_s', 10.) != 10.:
                suffix += '_grace%gs' % self.commitment_grace_s
        if getattr(self, 'commitment_release', 'none') != 'none':
            suffix += '-commitrelease_' + self.commitment_release   # not -release_ (bootstrap_release)
        if getattr(self, 'body_sweep_margin_m', .05) != .05:
            suffix += '-margin%g' % self.body_sweep_margin_m
        if getattr(self, 'fast_free_backoff_m', None) is not None:
            suffix += '-fastfree%g' % self.fast_free_backoff_m
        if getattr(self, 'command_cap_s', None) is not None:
            suffix += '-cap%gs' % self.command_cap_s
        if getattr(self, 'admission_escape', 'none') != 'none':
            suffix += '-escape_' + self.admission_escape
        if getattr(self, 'route_repair', 'none_v1') != 'none_v1':
            suffix += '-repair_' + self.route_repair
        if getattr(self, 'route_rules', 'none_v1') != 'none_v1':
            suffix += '-rules_' + self.route_rules
        if getattr(self, 'execution_monitor', 'none') != 'none':
            suffix += '-monitor_' + self.execution_monitor
        if getattr(self, 'local_safety_source', 'ledger_v1') != 'ledger_v1':
            suffix += '-safety_' + self.local_safety_source
        if getattr(self, 'uncertified_start', 'refuse_v0') != 'refuse_v0':
            suffix += '-start_' + self.uncertified_start
        if getattr(self, 'takeover_turn', 'moving_v0') != 'moving_v0':
            suffix += '-takeover_' + self.takeover_turn
        if getattr(self, 'route_free_check', 'graph_v0') != 'graph_v0':
            suffix += '-free_' + self.route_free_check
        if getattr(self, 'route_centring', 'none') != 'none':
            suffix += '-centred_' + self.route_centring
        if getattr(self, 'route_start', 'estimate_v0') != 'estimate_v0':
            suffix += '-route_start_' + self.route_start
        if getattr(self, 'rest_clearance', 'none') != 'none':
            suffix += '-rest_' + self.rest_clearance
        if getattr(self, 'takeover_motion_policy', 'hover_hold_v1') != 'hover_hold_v1':
            suffix += '-takeover_' + self.takeover_motion_policy
        if getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') != 'nominal_clock_v0':
            suffix += '-planend_' + self.plan_terminal_policy
        if getattr(self, 'plan_overdue_end', 'none') != 'none':
            suffix += '-overdue_' + self.plan_overdue_end
        if getattr(self, 'unstarted_plan_end', 'none') != 'none':
            suffix += '-unstarted_' + self.unstarted_plan_end
        if getattr(self, 'command_policy', 'plan_horizon_v0') != 'plan_horizon_v0':
            suffix += '-%s_%gs' % (self.command_policy, self.executor_prefix_s)
        if getattr(self, 'reflex_policy', 'none') != 'none':
            suffix += '-reflex_' + self.reflex_policy
        if self.local_observation_max_age_s != 2.:
            suffix += '-local_age_%gs' % self.local_observation_max_age_s
        if self.local_hit_confirmation != 'single_v1':
            suffix += '-local_hits_' + self.local_hit_confirmation
        if getattr(self, 'local_hit_retirement', 'footprint_v1') != 'footprint_v1':
            suffix += '-local_retire_' + self.local_hit_retirement
        if self.goal_admission_policy != 'compare3_v1':
            suffix += '-admission_' + self.goal_admission_policy
        if self.admission_candidates != 3:
            suffix += '-admit_top%d' % self.admission_candidates
        if self.max_camera_pitch_deg != 35.:
            suffix += '-pitch%g' % self.max_camera_pitch_deg
        if self.idle_policy != 'hover':
            suffix += '-idle_' + self.idle_policy
        if getattr(self, 'rotation_rate_cap_rad_s', None) is not None:
            suffix += '-rot%gdps' % round(float(np.degrees(self.rotation_rate_cap_rad_s)), 6)
        if getattr(self, 'rotation_rate_lag', 'none') != 'none':
            suffix += '-rotlag_' + self.rotation_rate_lag
        if getattr(self, 'idle_rest_s', 0.):
            suffix += '-idle_rest%gs' % self.idle_rest_s
        if getattr(self, 'turn_hold', 'recovery_only_v0') != 'recovery_only_v0':
            suffix += '-turn_hold_' + self.turn_hold
        if getattr(self, 'idle_turn_capture', 'all') != 'all':
            suffix += '-idle_capture_' + self.idle_turn_capture
        if self.goal_commitment:
            suffix += '-commit'
        if self.goal_class_order != 'static_first_v1':
            suffix += '-' + self.goal_class_order
        if self.route_clearance != 'none':
            suffix += '-route_' + self.route_clearance
        if self.frontier_proposals != 'nearest_v1':
            suffix += '-frontier_' + self.frontier_proposals
        if self.graph_reentry != 'none':
            suffix += '-reentry_' + self.graph_reentry
        if self.goal_taboo != 'none':
            suffix += '-taboo_' + self.goal_taboo
        if self.contact_recovery != 'none':
            suffix += '-contact_' + self.contact_recovery
        if self.goal_min_interval_s:
            suffix += '-goal_every_%gs' % self.goal_min_interval_s
        if getattr(self, 'goal_build_pacing', 'interval_v1') != 'interval_v1':
            from raum.policy.goal_process import GOAL_BUILD_PACING_DEFAULTS
            suffix += '-build_' + self.goal_build_pacing + ''.join(
                '_%s%g' % (name[len('goal_build_'):], value) for name, value in self.goal_build_pacing_options.items()
                if value != GOAL_BUILD_PACING_DEFAULTS[name])
        if self.goal_job_deadline_s != 2.:
            suffix += '-goal_job_%gs' % self.goal_job_deadline_s
        if self.goal_score_lifetime_s != 2.:
            suffix += '-goal_score_lifetime_%gs' % self.goal_score_lifetime_s
        if self.goal_process:
            suffix += '-goal_process'
        if getattr(self, 'admission_owner', 'host_v1') != 'host_v1':
            suffix += '-admission_owner_' + self.admission_owner
        if self.goal_refusal_memory != 'none':
            suffix += '-refusal_' + self.goal_refusal_memory
        if getattr(self, 'goal_set_aside', 'none') != 'none':
            suffix += '-setaside_' + self.goal_set_aside
        if getattr(self, 'stop_memory', 'none') != 'none':
            suffix += '-stop_memory_' + self.stop_memory
        if getattr(self,'start_allowance_policy','native_v1')!='native_v1':
            suffix += '-start_allowance_' + self.start_allowance_policy
        if self.attitude_guard != 'none':
            suffix += '-attitude_' + self.attitude_guard
        if self.forward_heading != 'legacy_v1':
            suffix += '-heading_' + self.forward_heading
        if self.turn_policy != 'sliced_v1':
            suffix += '-turn_' + self.turn_policy
        if getattr(self, 'motion_horizon_s', 1.8) != 1.8:
            suffix += '-horizon_%gs' % self.motion_horizon_s
        if getattr(self, 'handover_horizon_s', 0.):
            suffix += '-handover_%gs' % self.handover_horizon_s
        if getattr(self, 'perception_pacing_s', 0.):
            suffix += '-pacing_%gs' % self.perception_pacing_s
        if self.route_memory != 'none':
            suffix += '-route_' + self.route_memory
        if self.near_view != 'none':
            suffix += '-near_' + self.near_view
        if self.void_rays != 'none':
            suffix += '-void_' + self.void_rays
        if getattr(self, 'ray_depth_source', 'native_v1') != 'native_v1':
            suffix += '-rays_' + self.ray_depth_source
            if getattr(self, 'ray_depth_level', 3) != 3:
                suffix += '_L%d' % self.ray_depth_level
        if self.goal_proposals != 'farthest_v1':
            suffix += '-proposals_' + self.goal_proposals
        if self.takeoff_fallback is not None:
            suffix += '-takeoff_fallback'
        if (getattr(self, 'takeoff_start_rejection', 'ladder_v1') == 'ladder_v1' and self.takeoff_fallback is not None
                and getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1'):
            # the default, named where it changes behaviour (own_progress_v1 with a ladder)
            suffix += '-takeoff_start_rejection_ladder_v1'
        if self.goal_ranking != 'gain_v1':
            suffix += '-ranking_' + self.goal_ranking
        if getattr(self, 'global_room_focus', 'legacy5_v1') != 'legacy5_v1':
            suffix += '-room_focus_' + self.global_room_focus
        if self.planning_clearance_m is not None:
            suffix += '-clearance_%gm' % self.planning_clearance_m
        if getattr(self, 'view_sweep', 'none') != 'none':
            suffix += '-sweep_%s_%gdeg' % (self.view_sweep, self.view_sweep_deg)
        if getattr(self, 'route_heading', 'slerp_v1') != 'slerp_v1':
            suffix += '-route_heading_' + self.route_heading
        if getattr(self, 'path_search', 'native_v1') != 'native_v1':
            suffix += '-paths_' + self.path_search
        if getattr(self, 'catalog_ranking', 'gain_v1') != 'gain_v1':
            suffix += '-catalog_' + self.catalog_ranking
        check = getattr(self, '_displacement_check', None)
        if check is None:
            suffix += '-displacement_check_off'
        elif any(check[k] != DISPLACEMENT_CHECK_DEFAULTS[k] for k in DISPLACEMENT_CHECK_DEFAULTS):
            suffix += '-displacement_check_%gm_%gf_h%gs_u%d' % (check['threshold_m'], check['threshold_frac'], check['hold_s'], check['unusable_streak'])
        if getattr(self, '_bootstrap_release_policy', 'takeoff_complete_v1') != 'takeoff_complete_v1':
            suffix += '-release_' + self._bootstrap_release_policy
        guard = getattr(self, '_init_watchdog', None) or {}
        if guard:
            if guard['streak'] == 0:
                suffix += '-init_watchdog_off'
            else:
                if guard['streak'] != INIT_WATCHDOG_DEFAULTS['state_implausible_streak']:
                    suffix += '-implausible_streak%d' % guard['streak']
                if guard['max_excursion_m'] != INIT_WATCHDOG_DEFAULTS['state_max_excursion_m']:
                    suffix += '-excursion%gm' % guard['max_excursion_m']
                if guard['max_speed_m_s'] != INIT_WATCHDOG_DEFAULTS['state_max_speed_m_s']:
                    suffix += '-speed%gms' % guard['max_speed_m_s']
            if guard['retry_strokes'] != INIT_WATCHDOG_DEFAULTS['init_retry_strokes']:
                suffix += '-init_retry%d' % guard['retry_strokes']

        return replace(info, name=info.name + '-goal_action_split_v1' + suffix)

    def _room_issued_row(self, catalog, action):
        row=super()._room_issued_row(catalog,action)
        if row is None and getattr(self,'continuous_motion',False):
            # continuous motion: the 30 deg/s rotation cap re-times the first legs and the pitch guard
            # shifts pitches after admission, so the byte-exact match failed for 25 of one flight's 28 platform-refused
            # commands; recent_refusal_v1 then recorded 3 of them and the same route was re-proposed up to ten
            # times. A route equal up to leg timing and pitch is the same issued row.
            selected=catalog['room_choice']['selected_row']
            if selected is not None:
                original=catalog['rows'][selected]['action'];issued=action.to_dict()
                match=same_route_up_to_timing(original,issued)
                lineage={k:copy.deepcopy(catalog.get(k)) for k in ('goal_dependency_identity','admission_dependency_identity')}
                if match is not None and not any(v is None for v in lineage.values()):
                    row=copy.deepcopy(catalog['rows'][selected])
                    row.update(lineage)        # _room_command_completed reads them when credit is denied
                    row.update(action=issued,original_selected_action=copy.deepcopy(original),
                        issued_action_transform=dict(kind=match,request_id=(self._room_active_request or {}).get('request_id')))
                    if match.endswith('_pitch_v1'):
                        row.update(policy_credit_eligible=False,policy_credit_reason='pitch_guard_changed_selected_view')
                    if match.startswith('cut_'):
                        row.update(policy_credit_eligible=False,policy_credit_reason='admission_cut_shortened_route')
                    return row
        if row is not None or getattr(self,'continuous_motion',False):
            return row
        blob=getattr(self.planner,'_guarded_selected_reply',None)
        if not isinstance(blob,bytes):
            return None
        provenance=json.loads(blob)
        request=getattr(self,'_room_active_request',None)
        selected=catalog['room_choice']['selected_row']
        if (request is None or provenance['request']!=request or selected is None
                or provenance['selected_row']!=selected or provenance['proposal_id']!=catalog.get('proposal_id')):
            return None
        if provenance['selected_row_sha256']!=hashlib.sha256(json.dumps(catalog['rows'][selected],sort_keys=True,allow_nan=False).encode()).hexdigest():
            return None
        lineage={k:copy.deepcopy(catalog.get(k)) for k in ('goal_dependency_identity','admission_dependency_identity')}
        if any(v is None for v in lineage.values()) or lineage!=provenance['catalog_lineage']:
            return None
        original=catalog['rows'][selected]['action'];issued=action.to_dict()
        if provenance['original_action']!=original or provenance['issued_action']!=issued:
            return None
        # Independently enforce pitch-only transformation, then replay the exact guard.
        if original['kind'] not in ('trajectory','move_to') or issued['kind']!=original['kind']:
            return None
        if any(original[k]!=issued.get(k) for k in original if k not in ('waypoints','target')):
            return None
        before=original['waypoints'] if original['kind']=='trajectory' else [original['target']]
        after=issued['waypoints'] if issued['kind']=='trajectory' else [issued['target']]
        if len(before)!=len(after) or any(a[:4]!=b[:4] for a,b in zip(before,after)):
            return None
        if original['kind']=='trajectory' and original.get('target')!=issued.get('target'):
            return None
        expected,receipt=guard_attitude(AgentAction.from_dict(original),
            validate_se3(provenance['current_pose']),tuple(provenance['pitch_range']))
        if expected.to_dict()!=issued or receipt!=provenance['guard_receipt']:
            return None
        row=copy.deepcopy(catalog['rows'][selected])
        row.update(lineage)
        row.update(action=issued,original_selected_action=copy.deepcopy(original),
            policy_credit_eligible=False,policy_credit_reason='pitch_guard_changed_selected_view',
            issued_action_transform=dict(kind='deterministic_pitch_guard',request_id=request['request_id'],
                proposal_id=provenance['proposal_id'],selected_row=selected,
                guard_receipt=copy.deepcopy(receipt)))
        return row

    def _perception_lag(self, request):
        """Age (s) of the newest ready publication's planning anchor at this decision, or None without one."""
        anchors = [p['planning_anchor']['measurement_time_s'] for p in getattr(self, 'publications', {}).values()
                   if p.get('ready_for_planning')]
        if not anchors:
            return None
        return time.monotonic() - self.context['epoch_monotonic_s'] - max(anchors)

    def _monitor_depth(self, gauge):
        """The newest authenticated same-gauge depth (frontend local or newest keyframe) as plain arrays."""
        with self.condition:
            pins = tuple(pin for publication in self.publications.values()
                if publication['ready_for_planning'] and (pin := self.snapshot_handoff.lookup(publication)) is not None)
        kind, pin, source = self._select_local_observation(pins, gauge)
        if kind == 'frontend_local':
            arrays = source['arrays']
            return dict(kind=kind, source_id=source['source_id'], time_s=float(source['time_s']),
                        depth=arrays['depth'], depth_valid=arrays.get('depth_valid'),
                        pose_c2w_cv=arrays['pose_c2w_cv'], intrinsics_px=arrays['intrinsics_px'])
        native, sid = pin.geometry_snapshot, source['source_id']
        return dict(kind=kind, source_id=sid, time_s=float(source['time_s']), depth=native.component(sid, 'depth'),
                    depth_valid=native.component(sid, 'depth_valid') if 'depth_valid' in source['components'] else None,
                    pose_c2w_cv=native.component(sid, 'pose_c2w_cv'), intrinsics_px=native.component(sid, 'intrinsics_px'))

    def _execution_monitor(self, request):
        """reactive_v1: the running route's next HORIZON_S against the newest depth; True brakes the vehicle."""
        from raum.planning import reactive_safety as RS
        plan = getattr(self, '_motion_current', None)
        if plan is None or plan.get('started_s') is None or not self._motion_running():
            return False
        began = time.monotonic()
        tau = began - self.context['epoch_monotonic_s'] - plan['started_s']
        receipt = dict(event='execution_monitor', policy=self.execution_monitor, request_id=request.get('request_id'),
                       tau_s=float(tau), horizon_s=RS.HORIZON_S)
        brake = False
        try:
            samples = RS.horizon_samples(plan['world'], tau, end_s=plan.get('end_s'))
            depth = self._monitor_depth(tuple(plan['gauge']))
            age = began - self.context['epoch_monotonic_s'] - depth['time_s']
            receipt.update(depth_kind=depth['kind'], depth_source_id=depth['source_id'], depth_age_s=float(age))
            if age > RS.MAX_DEPTH_AGE_S:
                brake, receipt['reason'] = True, 'stale_depth'
            else:
                radius = (float(getattr(self, '_declared_body_radius_m', None) or .15)
                          + float(getattr(self, '_declared_contact_margin_m', 0.) or 0.) + RS.EXTRA_MARGIN_M)
                points = RS.depth_points(depth['depth'], depth['intrinsics_px'], depth['pose_c2w_cv'], plan['gravity'],
                                         depth_valid=depth['depth_valid'])
                result = RS.check(points, samples, radius)
                receipt.update(result, in_view=RS.in_view(samples, depth['intrinsics_px'], depth['pose_c2w_cv'],
                                                          plan['gravity'], np.asarray(depth['depth']).shape))
                if self.execution_monitor == 'latest_depth_v3':
                    receipt.update(in_view_far=RS.in_view(samples, depth['intrinsics_px'], depth['pose_c2w_cv'],
                        plan['gravity'], np.asarray(depth['depth']).shape, min_distance_m=RS.MIN_VIEW_M),
                        departs_in_s=RS.time_to_departure(plan['world'], tau, end_s=plan.get('end_s')))
                    if not np.isfinite(receipt['departs_in_s']):
                        receipt['departs_in_s'] = None  # an in-place turn or a held end: no departure (receipts are finite JSON)
                travel = float(np.linalg.norm(samples[-1] - samples[0])) if len(samples) else 0.
                receipt['horizon_travel_m'] = travel
                if result['brake']:
                    brake, receipt['reason'] = True, 'depth_conflict'
                elif (self.execution_monitor == 'latest_depth_v2' and travel >= RS.MOVING_MIN_M
                        and (receipt['in_view'] or 0.) < RS.MIN_SEEN_SHARE):
                    # Look before you go: the newest frame does not show where the vehicle is about to fly.
                    brake, receipt['reason'] = True, 'route_unseen'
                elif (self.execution_monitor == 'latest_depth_v3' and travel >= RS.MOVING_MIN_M
                        and receipt['departs_in_s'] is not None and receipt['departs_in_s'] <= RS.DEPART_DEFER_S
                        and receipt['in_view_far'] is not None and receipt['in_view_far'] < RS.MIN_SEEN_SHARE):
                    # Look before you go, judged only when the plan is about to translate.
                    brake, receipt['reason'] = True, 'route_unseen'
        except ValueError as error:
            # No same-gauge authenticated depth: no judgement is no permission.
            brake, receipt['reason'] = True, 'no_depth: %s' % error
        receipt.update(brake=brake, wall_s=time.monotonic() - began)
        self._record(receipt)
        return brake

    def enqueue_sensor(self, packet):
        super().enqueue_sensor(packet)
        if getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1' and not self.ever_ready:
            self._own_offer_imu(packet)     # the takeoff stroke's own progress signal (gyro rows)
        reactive = getattr(self, '_reactive', None)
        if reactive is not None:
            reactive.offer(packet)      # O(1), never raises (reactive/client.py)

    def _configure_consumer(self, consumer):
        result = super()._configure_consumer(consumer)
        if getattr(self, 'local_safety_source', 'ledger_v1') != 'ledger_v1':
            consumer.reactive_commit_sink = self._reactive_commit
        return result

    def _reactive_commit(self, reference, commit_record):
        reactive = getattr(self, '_reactive', None)
        if reactive is None or commit_record is None:
            return
        reactive.commit(reference, commit_record)

    def _frame_bank_monitor(self, request):
        """execution_monitor frame_bank_v1 (DESIGN 6.6): T4's verdict on the executing plan. brake -> hover;
        shorten -> re-plan instead of keeping; a verdict that is missing, mismatched or stale while the plan still
        translates is no permission (brake). Returns (brake, shorten)."""
        plan = getattr(self, '_motion_current', None)
        if plan is None or plan.get('started_s') is None or plan.get('request_id') is None or not self._motion_running():
            return False, False
        began = time.monotonic()
        status, verdict = self._reactive.verdict(plan['request_id'], now_monotonic_s=began)
        tau = began - self.context['epoch_monotonic_s'] - plan['started_s']
        world = plan['world']
        stop = plan.get('end_s')
        pts = [np.asarray(sample['c2w'], float)[:3, 3] for sample in world
               if float(sample['t']) >= tau and (stop is None or float(sample['t']) <= stop)]
        translating = len(pts) >= 2 and float(np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=1).sum()) > .01
        value = None if verdict is None else verdict.get('verdict')
        brake = value == 'brake' or (status != 'current' and translating)
        shorten = not brake and value == 'shorten'
        self._record(dict(event='execution_monitor', policy='frame_bank_v1', request_id=request.get('request_id'),
                          plan_id=plan['request_id'], tau_s=float(tau), status=status, verdict=value,
                          reason=None if verdict is None else verdict.get('reason'), translating=translating,
                          brake=brake, shorten=shorten, verdict_receipt=copy.deepcopy(verdict),
                          wall_s=time.monotonic() - began))
        return brake, shorten

    GRID_MONITOR_WAIT_S = .25        # the planner process answers a monitor query at once unless a decision is running
    GRID_MONITOR_HORIZON_S = 2.5     # the part of the executing route flown before the next hand-over
    # route_repair local_continuous_v1 (at an obstacle the vehicle
    # need not stop first, it avoids it while it keeps moving).
    # MONITOR_BRAKE_RESERVE_S: what a brake needs before the block, in time on the executing route. The motion profile
    # cruises at 0.95 x 0.5 m/s and decelerates at motion_accel 0.5 m/s^2: it stops within v^2 / 2a = 0.23 m, which is
    # 0.475 s of cruise; the take-over join of a new command adds 0.13 s (routes.TAKEOVER_POSITION_M).
    # MONITOR_MIN_REACTION_S: a conflict nearer than this brakes as before. Planning in the decision must fit before
    # the reserve: the decision round trip measured over 24 flights (2,666 decisions) is 0.39 s in
    # the median, 0.79 s at p90, 0.94 s at p95 and 1.24 s at p99, so 0.6 + 0.94 = 1.5 s lets 95 % of the decisions
    # answer in time (with 1.0 s only the faster half would). The monitor looks once per decision period (0.5 s) over
    # GRID_MONITOR_HORIZON_S, so a block that enters the window is seen with 2.0-2.5 s to go; of the 64 conflicts of
    # those flights 30 were at least 1.5 s ahead (37 at least 1.0 s). A decision that has not answered when only the
    # reserve is left is not waited for: the vehicle brakes then, still short of the block.
    MONITOR_MIN_REACTION_S = 1.5
    MONITOR_BRAKE_RESERVE_S = .6

    def _evidence_grid_monitor(self, request):
        """execution_monitor evidence_grid_v1 (an obstacle that has been seen must be recognised as a danger and
        not be hit): at every decision while a route is executing, the planner process re-sweeps the route's next
        GRID_MONITOR_HORIZON_S on the evidence grid as it stands now (map lane + every fast frame published since the
        admission; the admission itself only looked once, at decision time, and 6 s commands were flown blind to what
        appeared afterwards). A
        blocked sample brakes the vehicle (hover; the next decision re-plans on the grid that holds the obstacle).
        No reply within GRID_MONITOR_WAIT_S (the planner process is busy deciding) is recorded and does not brake:
        the route was admitted on evidence and the monitor is the extra net, not the gate. Returns True to brake."""
        plan = getattr(self, '_motion_current', None)
        if plan is None or plan.get('started_s') is None or not self._motion_running():
            return False
        began = time.monotonic()
        tau = began - self.context['epoch_monotonic_s'] - plan['started_s']
        stop = plan.get('end_s')
        horizon = tau + self.GRID_MONITOR_HORIZON_S
        samples = [[float(v) for v in np.asarray(sample['c2w'], float)[:3, 3]] for sample in plan['world']
                   if tau <= float(sample['t']) <= horizon and (stop is None or float(sample['t']) <= stop)]
        receipt = dict(event='execution_monitor', policy='evidence_grid_v1', request_id=request.get('request_id'),
                       plan_id=plan.get('request_id'), tau_s=float(tau), samples=len(samples), brake=False)
        if len(samples) < 2:
            self._record(dict(receipt, reason='route_ending'))
            return False
        radius = (float(getattr(self, '_declared_body_radius_m', None) or .15)
                  + float(getattr(self, '_declared_contact_margin_m', 0.) or 0.))
        from raum.planning.evidence_feed import BODY_SWEEP_MARGIN_M
        message = dict(kind='monitor', request=dict(request_id=request.get('request_id')), samples=samples,
                       radius_m=radius + BODY_SWEEP_MARGIN_M, plan_id=plan.get('request_id'))
        result = self._goal_worker.decide(message, wait_until_monotonic_s=began + self.GRID_MONITOR_WAIT_S)
        reply = result.get('reply') or {}
        receipt.update(outcome=result.get('outcome'), status=reply.get('status'), wall_s=time.monotonic() - began)
        brake = False
        if reply.get('status') == 'monitor':
            receipt.update(first_index=reply.get('first_index'), clear_m=reply.get('clear_m'), grid=reply.get('grid'),
                           swept_frames=reply.get('swept_frames'))
            if reply.get('leave') is not None:        # admission_escape leave_v1: the window began inside the radius
                receipt['leave'] = reply['leave']
            brake = bool(reply.get('brake'))
            receipt['brake'] = brake
            receipt['reason'] = 'grid_conflict' if brake else None
        else:
            receipt['reason'] = 'no_reply_' + str(result.get('outcome'))
        self._record(receipt)
        if brake and getattr(self, 'route_repair', 'none_v1') == 'local_continuous_v1':
            # route_repair local_continuous_v1: how far ahead the first blocked sample is now (_monitor_replan)
            stamps = [float(sample['t']) for sample in plan['world']
                      if tau <= float(sample['t']) <= horizon and (stop is None or float(sample['t']) <= stop)]
            index, seen = reply.get('first_index'), time.monotonic()
            ahead = (None if type(index) is not int or not 0 <= index < len(stamps)
                     else stamps[index] - (seen - self.context['epoch_monotonic_s'] - plan['started_s']))
            self._monitor_conflict = dict(plan_id=plan.get('request_id'), first_index=index, time_to_block_s=ahead,
                                          seen_monotonic_s=seen)
        return brake

    def _monitor_replan(self, request):
        """route_repair local_continuous_v1, after the evidence-grid monitor found the executing route blocked ahead:
        True when this decision plans instead of braking. The first blocked sample must be at least
        MONITOR_MIN_REACTION_S ahead on the executing route (nearer: brake as before, branch brake_too_close), and no
        turn hold may be running (a plan could not be issued: brake, branch brake_no_plan). The decision then plans
        from the hand-over's predicted pose with the committed goal tried first, exactly as a hand-over under
        handover_horizon_s does; the admission's route repair routes around the block, and _monitor_replanned lets
        only a command that passes the block supersede the executing one. False under every other route_repair value
        (the brake of the base behaviour, no journal row)."""
        self._monitor_replanning = None
        if getattr(self, 'route_repair', 'none_v1') != 'local_continuous_v1':
            return False
        conflict = dict(self.__dict__.pop('_monitor_conflict', None) or dict(plan_id=None, first_index=None,
                        time_to_block_s=None, seen_monotonic_s=time.monotonic()), request_id=request['request_id'])
        ahead = conflict['time_to_block_s']
        if ahead is None or ahead < self.MONITOR_MIN_REACTION_S:
            self._monitor_branch(conflict, 'brake_too_close')
            return False
        if getattr(self, 'turn_hold', 'recovery_only_v0') != 'recovery_only_v0' and self._turn_hold_active(request):
            self._monitor_branch(conflict, 'brake_no_plan', why='turn_hold')
            return False
        # the planner process is waited for only while a brake would still stop short of the block
        conflict['reply_until_monotonic_s'] = conflict['seen_monotonic_s'] + ahead - self.MONITOR_BRAKE_RESERVE_S
        self._monitor_replanning = conflict
        return True

    def _monitor_branch(self, conflict, branch, **extra):
        """The journal row of one monitor conflict under local_continuous_v1: the time to the first blocked sample, the
        branch taken (brake_too_close, replanned_moving, brake_no_plan) and the superseding command's request id."""
        self._monitor_replanning = None
        self._record(dict(event='route_repair_monitor', policy='local_continuous_v1', request_id=conflict['request_id'],
                          plan_id=conflict['plan_id'], first_index=conflict['first_index'],
                          time_to_block_s=conflict['time_to_block_s'], min_reaction_s=self.MONITOR_MIN_REACTION_S,
                          branch=branch, superseding_request_id=extra.pop('superseding_request_id', None), **extra))

    def _monitor_unplanned(self, why):
        """The decision that was to plan around a monitor conflict ends without a plan (the caller brakes or fails)."""
        conflict = getattr(self, '_monitor_replanning', None)
        if conflict is not None:
            self._monitor_branch(conflict, 'brake_no_plan', why=why)

    def _monitor_replanned(self, request, action, selected, now):
        """route_repair local_continuous_v1: the action of a decision that planned around a monitor conflict. The
        newly admitted command supersedes the executing one (the ordinary hand-over: it starts from the predicted
        take-over pose and speed, so the motion continues) when its row passes the block: a row whose own command was
        swept clear, or one the admission repaired. Anything else brakes as before (hover): no admitted row, a row
        that was only cut short of a block (it would fly up to the block and stop there), a recovery turn or an
        unfinished in-place turn of the executing plan (the conditions under which a decision keeps instead of
        issuing)."""
        conflict = self._monitor_replanning
        catalog = getattr(self.planner, 'last_catalog', None) or {}
        row = None if selected is None else catalog['rows'][selected]
        sweep = ((row or {}).get('local_obstacle_safety') or {}).get('body_sweep') or {}
        repaired = (sweep.get('route_repair') or {}).get('outcome') == 'repaired'
        turn_until = getattr(self, '_recovery_turn_until', 0.)
        current = getattr(self, '_motion_current', None)
        why = None
        if row is None or action.kind != 'trajectory' or request['request_id'] not in self._motion_plans:
            why = 'no_admitted_row'
        elif not ((sweep.get('first') or {}).get('admitted') or repaired):
            why = 'cut_row'
        elif now < turn_until or self.context['epoch_monotonic_s'] + request['reference_time_s'] < turn_until:
            why = 'recovery_turn'
        elif (current is not None and current.get('turn_end_s') is not None
              and now - self.context['epoch_monotonic_s'] - current['started_s']
              < min(current['turn_end_s'], current.get('end_s', np.inf)) - .1):
            why = 'in_place_turn'
        self._last_progress_monotonic_s = now      # a safety brake is not a stall; a new route is progress
        if why is not None:
            # the planned command is not issued: nothing of it may be taken for the executing plan
            self._motion_plans.pop(request['request_id'], None)
            getattr(self, '_room_issued', {}).pop(request['request_id'], None)
            self._monitor_branch(conflict, 'brake_no_plan', why=why)
            return AgentAction.hover(.2)
        self._monitor_branch(conflict, 'replanned_moving', superseding_request_id=request['request_id'],
                             repaired=repaired, goal_id=row.get('goal_id'))
        return action

    NONPLAN_MOTION_KINDS = ('move_to', 'trajectory', 'timed_takeoff')
    NONPLAN_MOTION_MEMORY = 256
    OPEN_MOTION_MAX_S = 15.   # own_motion_v2: longer than any issued command here (routes <= 7 s)
    # plan_overdue_end own_v1: the method's own end of a timed plan (own non-progress or overdue) releases its command's
    # open-motion entry at once (_release_open_motion); OPEN_MOTION_MAX_S still bounds every other open command.

    def plan(self, observation, *, state_ref, request):
        if getattr(self, 'stop_memory', 'none') != 'none' and getattr(self, 'context', None) is not None:
            self._expire_stop_records()   # the host is the records' only writer
        action = self._plan_decision(observation, state_ref=state_ref, request=request)
        if getattr(self, 'turn_hold', 'recovery_only_v0') == 'own_motion_v2':
            # own_motion_v2: which returned actions move the vehicle (their feedback bounds the anchors' validity)
            issued = self.__dict__.setdefault('_issued_motion', {})
            issued[request['request_id']] = action.kind in self.NONPLAN_MOTION_KINDS
            while len(issued) > self.NONPLAN_MOTION_MEMORY:
                issued.pop(next(iter(issued)))
        if (getattr(self, 'takeover_motion_policy', 'hover_hold_v1') == 'invalidate_nonplan_v1'
                and action.kind in self.NONPLAN_MOTION_KINDS
                and request['request_id'] not in getattr(self, '_motion_plans', {})):
            # A motion command without a timed plan (idle turn, lockup escape, stall turn, backoff): its start
            # invalidates the executing plan's take-over state (on_action_feedback).
            issued = self._nonplan_motion_requests
            issued[request['request_id']] = action.kind
            while len(issued) > self.NONPLAN_MOTION_MEMORY:
                issued.pop(next(iter(issued)))
        return action

    def _plan_decision(self, observation, *, state_ref, request):
        live = getattr(self, 'ever_ready', False) and getattr(self, 'error', None) is None
        shorten = False
        replan = False    # route_repair local_continuous_v1: a monitor conflict answered by planning in this decision
        if (live and getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1'
                and getattr(self, 'continuous_motion', False)):
            self._own_progress_check(request)     # before anything reads the executing plan
            if getattr(self, 'plan_overdue_end', 'none') != 'none':
                self._own_overdue_check(request)  # past its nominal end + OVERDUE_W_S, not arrived, command open
        if (live and getattr(self, 'execution_monitor', 'none') == 'frame_bank_v1'
                and getattr(self, 'continuous_motion', False) and request.get('state_ref') is not None):
            brake, shorten = self._frame_bank_monitor(request)
            if brake:
                self._last_progress_monotonic_s = time.monotonic()  # a safety brake is not a stall
                return AgentAction.hover(.2)
        elif (live and getattr(self, 'execution_monitor', 'none') == 'evidence_grid_v1'
                and getattr(self, 'continuous_motion', False) and request.get('state_ref') is not None
                and self._evidence_grid_monitor(request)):
            replan = self._monitor_replan(request)      # False unless route_repair local_continuous_v1 plans instead
            if not replan:
                self._last_progress_monotonic_s = time.monotonic()  # a safety brake is not a stall
                return AgentAction.hover(.2)
        elif (live and getattr(self, 'execution_monitor', 'none') not in ('none', 'evidence_grid_v1')
                and getattr(self, 'continuous_motion', False)
                and request.get('state_ref') is not None and self._execution_monitor(request)):
            self._last_progress_monotonic_s = time.monotonic()  # a safety brake is not a stall
            return AgentAction.hover(.2)
        if live and getattr(self, 'turn_hold', 'recovery_only_v0') != 'recovery_only_v0' and self._turn_hold_active(request):
            # before planning: the turn finishes in one piece and the next plan starts from a view taken after it
            self._record(dict(event='motion_continued', request_id=request['request_id'], reason='turn_hold',
                              hold=getattr(self, '_turn_hold_reason', 'recovery_turn'),
                              hold_remaining_s=float(self._recovery_turn_until - time.monotonic()),
                              anchor_before_hold_end_s=float(self._recovery_turn_until - self.context['epoch_monotonic_s']
                                                             - float(request['reference_time_s']))))
            return AgentAction.keep()
        if live and not shorten and not replan and self._receding():
            continued = self._executor_prefix(request)
            if continued is not None:
                return continued
        remaining = (self._route_in_progress(request) if live and not shorten and not replan and not self._receding()
                     else None)
        if remaining is not None:
            self._record(dict(event='motion_continued', request_id=request['request_id'], reason='route_in_progress',
                              remaining_s=remaining, handover_horizon_s=self.handover_horizon_s))
            return AgentAction.keep()
        pacing = getattr(self, 'perception_pacing_s', 0.)
        if live and pacing and getattr(self, 'continuous_motion', False) and request.get('state_ref') is not None:
            lag = self._perception_lag(request)
            if lag is not None and lag > pacing:
                # The newest tracked pose is too old to hand a route over from: hover (the running route is
                # superseded and the vehicle brakes) until the native has caught up.
                self._record(dict(event='perception_pacing_hold', request_id=request['request_id'], lag_s=float(lag),
                                  perception_pacing_s=pacing, motion_running=bool(self._motion_running())))
                self._last_progress_monotonic_s = time.monotonic()  # a deliberate hold is not a stall
                if replan:
                    self._monitor_unplanned('perception_pacing')
                return AgentAction.hover(.2)
        try:
            action = super().plan(observation, state_ref=state_ref, request=request)
        except BaseException:
            if replan:
                self._monitor_unplanned('planning_failed')
            raise
        catalog = getattr(self.planner, 'last_catalog', None)
        unusable = self._observe_catalog_qualification(catalog, request)
        if unusable is not None and self.error:
            # P5: the refusal streak declared the estimate unusable; no idle turn is issued.
            raise RuntimeError(self.error)
        selected = (catalog or {}).get('room_choice', {}).get('selected_row')
        registered=self._room_issued.get(request['request_id'])
        guarded_row=(registered['row'] if registered is not None and registered.get('request')==request
                     and registered['row'].get('issued_action_transform',{}).get('kind')=='deterministic_pitch_guard'
                     and registered['row']['action']==action.to_dict() else None)
        if guarded_row is not None:
            self._record(dict(event='goal_guarded_action_registered',request_id=request['request_id'],
                source_ref=copy.deepcopy(registered['source_ref']),original_action=guarded_row['original_selected_action'],
                issued_action=guarded_row['action'],policy_credit_eligible=False,
                transform=guarded_row['issued_action_transform']))
        if selected is not None:
            row = guarded_row if guarded_row is not None else catalog['rows'][selected]
            if (row.get('policy_credit_eligible') is False
                    and row.get('action') == action.to_dict()
                    and time.monotonic() >= catalog['goal_expires_monotonic_s']):
                # Optional display/logging and the original outer checks also
                # consume the old goal's lifetime; discard before returning.
                self._room_issued.pop(request['request_id'], None)
                self._record(dict(event='goal_action_discarded', request_id=request['request_id'],
                    proposal_id=catalog['proposal_id'], reason='original_goal_expired_before_reply',
                    goal_expires_monotonic_s=catalog['goal_expires_monotonic_s']))
                action = self._hover('original goal expired before action reply', request)
        if not getattr(self, 'continuous_motion', False):
            return action
        now = time.monotonic()
        if replan:
            return self._monitor_replanned(request, action, selected, now)
        turn_until = getattr(self, '_recovery_turn_until', 0.)
        if now < turn_until or self.context['epoch_monotonic_s'] + request['reference_time_s'] < turn_until:
            # A route (or a hover, which would freeze the turn) issued mid-turn, or
            # planned from an anchor taken mid-turn, would start tens of degrees from
            # where the platform is; let the in-place turn finish at the yaw-rate limit
            # and plan from a later view.
            self._record(dict(event='motion_continued', request_id=request['request_id'], reason='recovery_turn'))
            return AgentAction.keep()
        current = getattr(self, '_motion_current', None)
        if current is not None and current.get('turn_end_s') is not None and not self._receding():
            tau = now - self.context['epoch_monotonic_s'] - current['started_s']
            if tau < min(current['turn_end_s'], current.get('end_s', np.inf)) - .1:
                # whole_turn_v1: let the issued in-place turn finish in one piece.
                self._record(dict(event='motion_continued', request_id=request['request_id'], reason='in_place_turn',
                                  turn_remaining_s=float(current['turn_end_s'] - tau)))
                return AgentAction.keep()
        if (selected is None and action.kind == 'trajectory' and self._rotation_only(action)
                and self._motion_running() and not self._safety_stop()):
            # D2 (2026-11-05): no admissible goal at the handover (goal set pending/invalid for the moving
            # pose): finish the running route instead of stopping for an idle turn; the next decision
            # retries with a fresher map and pose. The idle turn remains for a stationary vehicle
            # (the screen flight issued 35 idle turns mid-route, the control 1).
            self._record(dict(event='motion_continued', request_id=request['request_id'], reason='idle_turn_deferred',
                              diagnostics_state=(self._diagnostics or {}).get('state')))
            continued = self._executor_prefix(request, allow_short=True, reason='idle_turn_deferred')
            return continued if continued is not None else AgentAction.keep()
        hold_policy = getattr(self, 'turn_hold', 'recovery_only_v0')
        idle_turn = selected is None and action.kind == 'trajectory' and self._rotation_only(action)
        if hold_policy == 'own_motion_v2' and idle_turn:
            stale = self._idle_turn_anchor_stale(request, now)
            if stale is not None:
                # the idle turn would be resolved at a pose the vehicle has since left
                self._record(dict(event='motion_continued', request_id=request['request_id'],
                                  reason='idle_turn_stale_anchor', **stale))
                return AgentAction.keep()
        if hold_policy != 'recovery_only_v0' and idle_turn:
            self._hold_nonplan_turn(action, request, now)
        if action.kind != 'hover':
            self._last_progress_monotonic_s = now
        elif (self._motion_running() or self._receding() and self._intent is not None) and not self._safety_stop():
            self._record(dict(event='motion_continued', request_id=request['request_id'],
                diagnostics_state=(self._diagnostics or {}).get('state')))
            continued = self._executor_prefix(request, allow_short=True, reason='no_new_route')
            if continued is not None:
                return continued
            if self._motion_running():
                return AgentAction.keep()
        elif self.ever_ready and now - self._last_progress_monotonic_s >= 3.:
            # Standing still while planning keeps failing never yields new
            # observations; turn in place (no translation) to look elsewhere.
            self._recovery_turns += 1
            self._last_progress_monotonic_s = now
            yaw = np.pi / 4 * (1 if self._recovery_turns % 2 else -1)
            self._recovery_turn_until = now + abs(yaw) / self.planner.motion.yaw_rate + .3
            self._turn_hold_reason = 'recovery_turn'
            self._motion_current = None  # the turn leaves the last plan's heading
            self._record(dict(event='stall_recovery_turn', request_id=request['request_id'], yaw_rad=yaw,
                diagnostics_state=(self._diagnostics or {}).get('state')))
            if getattr(self, 'rotation_rate_cap_rad_s', None) is not None:
                # the capped turn as a timed camera-frame trajectory (a move_to would turn at the embodiment limit)
                return AgentAction.from_dict(dict(kind='trajectory', frame='camera', capture_mode='all', target=None,
                                                  waypoints=[[0., 0., 0., float(yaw), 0.]],
                                                  times=[abs(float(yaw)) / self.rotation_rate_cap_rad_s]))
            return AgentAction.move_rel([0., 0., 0.], dyaw=yaw)
        return action

    def _takeoff_feedback(self, feedback):
        scan = self.takeoff_goal
        if scan is not None and scan.get('kind') == 'return':
            # The return to the takeoff origin height before a fallback stroke: any terminal (completed, stopped,
            # rejected, expired) hands over to the fallback start, from wherever the vehicle is.
            if feedback.get('request_id') != scan['request_id']:
                return None
            event = feedback.get('event')
            if event == 'command_accepted':
                scan.update(accepted=True, command_id=feedback.get('command_id'))
            elif event == 'command_started':
                scan['started'] = True
            elif event in ('command_completed', 'command_rejected', 'command_expired'):
                self._record(dict(event='takeoff_return_terminal', feedback=copy.deepcopy(feedback),
                                  returned=event == 'command_completed' and feedback.get('reason') is None))
                self.takeoff_goal = None   # the next control request starts the fallback profile
            return None
        if scan is not None and scan.get('init_retry'):
            # A retry stroke (joint.py P2) never steps the collision-refusal ladder: its refusal
            # restores the completed takeoff and ends retries.
            return super()._takeoff_feedback(feedback)
        ladder = getattr(self, 'takeoff_fallback', None) or ()
        current = getattr(self, '_takeoff_profile', None)
        step = 0 if current is None else ladder.index(current) + 1
        own = getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1'
        if (scan is not None and feedback.get('request_id') == scan['request_id']
                and feedback.get('event') == 'command_started'):
            self._takeoff_starts = getattr(self, '_takeoff_starts', 0) + 1
            if own:
                # own_progress_v1: the stroke's own progress is judged from its start against its profile
                self._own_takeoff = dict(request_id=scan['request_id'], started_s=float(feedback['episode_time_s']),
                                         profile=current or self.config['bootstrap_policy'], observed=None, pending=None)
        stopped_before = getattr(self, '_ladder_stopped', None)
        if (stopped_before is not None and scan is not None and feedback.get('request_id') == scan['request_id']
                and feedback.get('event') == 'command_rejected'
                and (own or feedback.get('reason') != 'collision_proposal_refused')):
            # The platform refused the fallback start after a stopped stroke (e.g. no takeoff_retry_v1 start left):
            # the stopped stroke is the completed takeoff, as an init-retry refusal restores its completed takeoff.
            # (own_progress_v1 never steps on a refusal, so any rejection of the fallback start restores it.)
            self._ladder_stopped = None
            self._record(dict(event='takeoff_fallback_refused', reason=feedback.get('reason'),
                              restored_request_id=stopped_before['scan']['request_id']))
            self.takeoff_goal = stopped_before['scan']
            return super()._takeoff_feedback(stopped_before['feedback'])
        unstarted_rejection = (feedback.get('event') == 'command_rejected' and scan is not None and not scan['started'])
        refused = unstarted_rejection and (
            (not own and feedback.get('reason') == 'collision_proposal_refused')
            # takeoff_start_rejection ladder_v1 under own_progress_v1: a stroke the platform did not start was not
            # executed, whatever the reason (never read): the next named profile is tried
            or (own and getattr(self, 'takeoff_start_rejection', 'ladder_v1') == 'ladder_v1'))
        # lookahead_stop_v1 has no preflight: a profile with too little headroom starts and the platform stops it
        # within the stopping distance of the contact (mp3d flights: the 1.0 m stroke cut at 4.35 s, the native
        # never initialized). That stop steps the ladder like a refusal; the platform's takeoff_retry_v1 allowance
        # admits the fallback start after the stopped takeoff is terminal, and a takeoff_return first brings the
        # vehicle back to the origin height (on mp3d every fallback started higher and was stopped again).
        stopped = (not own and feedback.get('event') == 'command_completed'
                   and feedback.get('reason') == 'lookahead_stop' and scan is not None and scan['started'])
        if stopped:
            stopped = _ladder_start_left(self)
        cause = 'stopped' if stopped else 'refused'
        if (own and scan is not None and feedback.get('request_id') == scan['request_id'] and scan['started']
                and feedback.get('event') in ('command_completed', 'command_expired')):
            # own_progress_v1 (takeoff ladder completion_imu_v1): the ladder steps only on the stroke's own IMU against
            # its profile, non-progress during the stroke or braking / rest at its completion (the verdict may wait
            # for the IMU rows up to the completion; rows after it are never read).
            verdict = self._own_takeoff_terminal(scan, feedback, step < len(ladder))
            if verdict == 'defer':
                return None
            stopped, cause = verdict == 'stopped', 'own_non_progress'
        if (step < len(ladder) and scan is not None and feedback.get('request_id') == scan['request_id']
                and (refused or stopped)):
            _ladder_step(self, scan, feedback, ladder, step, current, stopped, cause)
            return
        return super()._takeoff_feedback(feedback)

    # ---- own_progress_v1 takeoff ladder completion_imu_v1 (policy/own_progress.py stroke_check, completion_check) ----
    def _own_takeoff_terminal(self, scan, feedback, step_left):
        """'stopped' (own non-progress: step the ladder), 'complete' (the base terminal handling) or 'defer' (the IMU
        rows up to the completion have not all arrived: judged at the next control request). Called under
        self.condition from the feedback path. The completion event only triggers the judgement: the verdict comes
        from the IMU rows measured by the completion (own_progress.completion_check); the reason is never read."""
        state = getattr(self, '_own_takeoff', None)
        if state is None or state['request_id'] != scan['request_id'] or not step_left or not _ladder_start_left(self):
            return 'complete'
        t = float(feedback['episode_time_s'])
        observed = state['observed']
        if observed is not None and float(observed['measured_until_s']) <= t + 1e-9:
            return 'stopped'          # non-progress seen during the stroke, measured before its terminal
        if observed is not None:
            # An in-stroke window measured past the terminal judged motion after it: never evidence.
            self._record(dict(event='own_progress_takeoff_verdict_dropped', request_id=scan['request_id'],
                              terminal_time_s=t, verdict=copy.deepcopy(observed), reason='window_after_terminal'))
            state['observed'] = None
        if feedback['event'] != 'command_completed':
            return 'complete'
        state['pending'] = dict(feedback=copy.deepcopy(feedback), since_monotonic_s=time.monotonic())
        verdict = self._own_completion_verdict(state)
        if verdict is None:
            from raum.policy import own_progress
            self._record(dict(event='own_progress_takeoff_pending', request_id=scan['request_id'], completion_time_s=t,
                              reason='imu_rows_up_to_the_completion_pending', **own_progress.declared()))
            return 'defer'
        state['pending'] = None
        if verdict['non_progress']:
            state['observed'] = verdict
            self._own_takeoff_record(scan, verdict, time.monotonic() - self.context['epoch_monotonic_s'])
            return 'stopped'
        self._own_takeoff_completed(scan, verdict, t)
        return 'complete'

    def _own_completion_verdict(self, state):
        from raum.policy import own_progress
        from raum.ports.realtime_takeoff import get_profile
        return own_progress.completion_check(get_profile(state['profile']), state['started_s'], tuple(self._own_imu),
                                             float(state['pending']['feedback']['episode_time_s']),
                                             gravity_m_s2=self._own_gravity_m_s2())

    def _own_gravity_m_s2(self):
        """|g| of the recorded IMU calibration (the vertical channel of completion_imu_v1), or None."""
        try:
            gravity = float(np.linalg.norm(np.asarray(self.config['initial_calibration']['gravity_world_m_s2'],
                                                      dtype=float)))
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return gravity if np.isfinite(gravity) and gravity > 0. else None

    def _own_takeoff_observe(self):
        """At each takeoff control request (under self.condition): judge the running stroke from the gyro, and settle a
        completion that waits for the IMU rows up to it. Returns a no_command reply while those rows are pending, else
        None (the base takeoff control continues)."""
        from raum.policy import own_progress
        from raum.ports.realtime_takeoff import TakeoffControlReply, get_profile
        state, scan = getattr(self, '_own_takeoff', None), self.takeoff_goal
        if (state is None or scan is None or scan.get('kind') == 'return'
                or scan.get('request_id') != state['request_id']):
            return None
        pending = state['pending']
        now_s = time.monotonic() - self.context['epoch_monotonic_s']
        if pending is None:
            imu = tuple(self._own_imu)
            if scan['terminal'] is None and scan['started'] and state['observed'] is None and imu:
                verdict = own_progress.stroke_check(get_profile(state['profile']), state['started_s'], imu, imu[-1][0])
                if verdict is not None and verdict['non_progress']:
                    state['observed'] = verdict
                    self._own_takeoff_record(scan, verdict, now_s)
            return None
        completion = float(pending['feedback']['episode_time_s'])
        verdict = self._own_completion_verdict(state)
        if verdict is None and time.monotonic() - pending['since_monotonic_s'] < own_progress.TAKEOFF_VERDICT_MAX_WAIT_S:
            return TakeoffControlReply.no_command()
        state['pending'] = None
        feedback = pending['feedback']
        ladder = getattr(self, 'takeoff_fallback', None) or ()
        current = getattr(self, '_takeoff_profile', None)
        step = 0 if current is None else ladder.index(current) + 1
        if verdict is not None and verdict['non_progress'] and step < len(ladder) and _ladder_start_left(self):
            state['observed'] = verdict
            self._own_takeoff_record(scan, verdict, now_s)
            _ladder_step(self, scan, feedback, ladder, step, current, True, 'own_non_progress')
            return None
        self._own_takeoff_completed(scan, verdict, completion)
        super()._takeoff_feedback(feedback)
        return None

    def _own_takeoff_completed(self, scan, verdict, completion):
        from raum.policy import own_progress
        self._record(dict(event='own_progress_takeoff_completed', request_id=scan['request_id'],
                          time=time.monotonic() - self.context['epoch_monotonic_s'], completion_time_s=completion,
                          verdict=copy.deepcopy(verdict), takeoff_ladder=own_progress.TAKEOFF_LADDER,
                          reason=None if verdict is not None else 'imu_rows_unavailable'))

    def _own_takeoff_record(self, scan, verdict, now_s):
        self._record(dict(event='own_progress_end', kind='takeoff_stroke', request_id=scan['request_id'], time=now_s,
                          expected_rad=verdict['expected_rad'], observed_rad=verdict['observed_rad'],
                          window_s=verdict['window_s'], t0_s=verdict['t0_s'], t1_s=verdict['t1_s'],
                          fraction=verdict['fraction'], policy=verdict['policy'],
                          takeoff_ladder=verdict['takeoff_ladder'], rule=verdict['rule'],
                          rotation=copy.deepcopy(verdict.get('rotation')), vertical=copy.deepcopy(verdict.get('vertical'))))

    def _takeoff_reply(self, state_ref, request):
        if getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1':
            held = self._own_takeoff_observe()
            if held is not None:
                return held
        return super()._takeoff_reply(state_ref, request)

    def _turn_hold_active(self, request):
        """turn_hold nonplan_turns_v1: a held in-place turn is still running, or the request's anchor was taken before
        it ended (its plan would be resolved at a pose the vehicle has left)."""
        hold = getattr(self, '_recovery_turn_until', 0.)
        anchor = self.context['epoch_monotonic_s'] + float(request['reference_time_s'])
        return time.monotonic() < hold or anchor < hold

    def _track_own_motion(self, feedback):
        """own_motion_v2: the open motion commands (started, no terminal feedback yet) and the last motion end, from
        the platform feedback of requests whose returned action moved the vehicle."""
        if not (self.__dict__.get('_issued_motion') or {}).get(feedback.get('request_id')):
            return
        opened = self.__dict__.setdefault('_open_motion', {})
        if feedback['event'] == 'command_started':
            opened[feedback['request_id']] = time.monotonic()
        elif feedback['event'] in ('command_completed', 'command_expired', 'command_rejected'):
            opened.pop(feedback['request_id'], None)
            self._last_motion_end_monotonic = max(getattr(self, '_last_motion_end_monotonic', 0.),
                self.context['epoch_monotonic_s'] + float(feedback['episode_time_s']))

    def _idle_turn_anchor_stale(self, request, now):
        """own_motion_v2: None when the idle turn's anchor was taken at rest after the last own motion; else the
        receipt (an open motion command, or the anchor's lead over the last motion end). An open entry older than
        OPEN_MOTION_MAX_S (no terminal feedback) never holds."""
        anchor = self.context['epoch_monotonic_s'] + float(request['reference_time_s'])
        open_motion = sorted(rid for rid, started in (self.__dict__.get('_open_motion') or {}).items()
                             if now - started < self.OPEN_MOTION_MAX_S)
        last_end = float(getattr(self, '_last_motion_end_monotonic', 0.))
        if not open_motion and last_end <= anchor:
            return None
        return dict(open_motion=open_motion, anchor_before_motion_end_s=float(last_end - anchor))

    def _hold_nonplan_turn(self, action, request, now):
        """Hold later decisions for an issued in-place turn without a planned row (the idle turn): its duration (the
        capped times, else its legs at the capped or planner yaw / pitch rate) plus the recovery turn's 0.3 s."""
        d = action.to_dict()
        if d.get('times'):
            duration = float(d['times'][-1])
        else:
            rate = getattr(self, 'rotation_rate_cap_rad_s', None) or float(self.planner.motion.yaw_rate)
            duration, prev = 0., (0., 0.)
            for w in d['waypoints']:
                dyaw = abs((float(w[3]) - prev[0] + np.pi) % (2 * np.pi) - np.pi)
                duration += max(dyaw, abs(float(w[4]) - prev[1])) / rate
                prev = (float(w[3]), float(w[4]))
        self._recovery_turn_until = max(getattr(self, '_recovery_turn_until', 0.), now + duration + .3)
        self._turn_hold_reason = 'idle_turn'
        self._record(dict(event='turn_hold_set', request_id=request['request_id'], reason='idle_turn',
                          turn_s=float(duration), hold_s=float(self._recovery_turn_until - now)))

    @staticmethod
    def _rotation_only(action):
        waypoints = (action.to_dict() or {}).get('waypoints') or []
        return bool(waypoints) and all(abs(w[0]) + abs(w[1]) + abs(w[2]) < 1e-9 for w in waypoints)

    def _motion_running(self):
        plan = self._motion_current
        if plan is None:
            return False
        tau = time.monotonic() - self.context['epoch_monotonic_s'] - plan['started_s']
        return tau < min(plan.get('end_s', np.inf), plan['world'][-1]['t'])

    def _safety_stop(self):
        catalog = getattr(self.planner, 'last_catalog', None) or {}
        reasons = [catalog.get('qualification'), [row.get('rejection') for row in catalog.get('rows', [])]]
        return 'obstacle' in json.dumps(reasons, default=str)

    def begin_episode(self, context):
        """The platform's embodiment limits are planning inputs: every timed route
        is built within them (planner motion model) instead of fixed method constants."""
        limits = context.get('embodiment')
        configured = getattr(self, '_configured_embodiment', None)
        if configured is not None and limits != configured:
            raise ValueError('episode embodiment differs from the configured setup handshake')
        if limits is not None:
            from raum.ports.realtime_protocol import validate_embodiment
            validate_embodiment(limits)
            self.embodiment = dict(limits)
            if configured is None:
                self._apply_motion_limits(limits)
            # The declared body radius is the planning maps' obstacle inflation.
            self._declared_body_radius_m = limits.get('body_radius_m')
            self._declared_contact_margin_m = limits.get('contact_margin_m', 0.)
            if configured is None:
                self._apply_body_radius()
                self._apply_pitch_range(limits)
        self.camera_pitch_range_deg = self._planning_pitch_range_deg()
        super().begin_episode(context)
        if getattr(self, '_reactive', None) is not None:
            from pathlib import Path
            if getattr(self, 'native_state_root', None) is None:
                self.ready.wait(30.)
            commit_root = (Path(self.native_state_root).parent / 'frontend_pose_commits').resolve()
            self._reactive.begin(context=context, config=self.config, commit_root=commit_root,
                                 embodiment=context.get('embodiment'))
        self._record(dict(event='embodiment_limits', camera_pitch_range_deg=self.camera_pitch_range_deg, declared=limits is not None,
            body_radius_m=None if limits is None else limits.get('body_radius_m'),
            contact_margin_m=None if limits is None else limits.get('contact_margin_m'),
            planning_safety_margin_m=getattr(getattr(self, 'maps', None), '_kwargs', {}).get('safety_margin_m'),
            speed_m_s=self.planner.speed if getattr(self, 'planner', None) is not None else None,
            yaw_rate_rad_s=self.planner.yaw_rate if getattr(self, 'planner', None) is not None else None,
            pitch_rate_rad_s=self.planner.pitch_rate if getattr(self, 'planner', None) is not None else None,
            attitude_guard=getattr(self, 'attitude_guard', 'none'),
            pitch_range_rad=list(getattr(self, 'pitch_range_rad', DEFAULT_PITCH_RANGE_RAD)),
            pitch_range_declared=limits is not None and 'min_pitch_rad' in limits))

    def configure_embodiment(self, limits):
        """Install declared SI planning limits once, after planner/map preparation."""
        from raum.ports.realtime_protocol import DYNAMICS_FIELDS, validate_embodiment
        validate_embodiment(limits)
        if getattr(self, '_configured_embodiment', None) is not None or getattr(self, 'begun', False):
            raise RuntimeError('embodiment setup requires one handshake before episode begin')
        if getattr(self, 'planner', None) is None or getattr(self, 'maps', None) is None:
            raise RuntimeError('embodiment setup requires prepared planner and maps')
        self._apply_motion_limits(limits)
        self._declared_body_radius_m = limits.get('body_radius_m')
        self._declared_contact_margin_m = limits.get('contact_margin_m', 0.)
        self._apply_body_radius()
        self._apply_pitch_range(limits)
        self.embodiment = dict(limits)
        self._configured_embodiment = dict(limits)
        # Only consumed fields: the declared dynamics group stays environment_only (platform_execution).
        return sorted(set(limits) - {'schema'} - DYNAMICS_FIELDS)

    def _apply_motion_limits(self, limits):
        if getattr(self, 'planner', None) is not None:
            from raum.ports.motion import AgentMotionModel
            planner = self.planner
            yaw, pitch = limits['max_yaw_rate_rad_s'], limits['max_pitch_rate_rad_s']
            cap = getattr(self, 'rotation_rate_cap_rad_s', None)
            if cap is not None:                      # method-side cap below the embodiment limits
                yaw, pitch = min(float(yaw), cap), min(float(pitch), cap)
            planner.speed, planner.yaw_rate, planner.pitch_rate = (limits['max_speed_m_s'], yaw, pitch)
            planner.motion = AgentMotionModel(planner.speed, planner.yaw_rate, planner.pitch_rate)

    def _apply_pitch_range(self, limits):
        if 'min_pitch_rad' in limits:
            self.pitch_range_rad = (float(limits['min_pitch_rad']), float(limits['max_pitch_rad']))

    def _planning_pitch_range_deg(self):
        """pitch_range_v2: goal heading band = guard range (with margin) within the symmetric band."""
        if getattr(self, 'attitude_guard', 'none') != 'pitch_range_v2':
            return None
        band = self.max_camera_pitch_deg
        low = max(-band, float(np.degrees(self.pitch_range_rad[0] + ATTITUDE_MARGIN_RAD)))
        high = min(band, float(np.degrees(self.pitch_range_rad[1] - ATTITUDE_MARGIN_RAD)))
        if not low < high:
            raise ValueError('declared pitch range leaves no goal heading band')
        return (low, high)

    def _apply_body_radius(self):
        radius = getattr(self, '_declared_body_radius_m', None)
        if radius is not None and getattr(self, 'maps', None) is not None:
            clearance = getattr(self, 'planning_clearance_m', None)
            if clearance is None:
                self.maps.set_safety_margin(radius + getattr(self, '_declared_contact_margin_m', 0.))
            else:
                self.maps.set_safety_margin(radius + (getattr(self, '_declared_contact_margin_m', 0.) or 0.) + clearance,
                                            kernel_policy='half_cell_v1')

    def prepare_planning(self):
        result = super().prepare_planning()
        if getattr(self, 'local_safety_source', 'ledger_v1') != 'ledger_v1' and self._reactive is None:
            from raum.policy.reactive_host import ReactiveHost
            if getattr(self, 'admission_owner', None) != 'planner_process_v1':
                raise ValueError('frame_bank local safety needs admission_owner planner_process_v1')
            self._reactive = ReactiveHost(mode=self.local_safety_source, options=self.reactive_stream,
                                          episode_id=self.config['episode_id'],
                                          output_dir=self.config['output_dir'], record=self._record)
            self._reactive.spawn()
        if getattr(self, 'embodiment', None) is not None:
            self._apply_motion_limits(self.embodiment)
        self._apply_body_radius()  # maps may be built after the episode context arrived
        if getattr(self, 'goal_process', False):
            self._start_goal_process()
        return result

    def _start_goal_process(self):
        """Setup only: the child prepares its map/planner while native init proceeds."""
        import os
        from pathlib import Path
        config_keys = ('episode_id', 'variant', 'repo_root', 'device', 'seed', 'depth_validity_policy',
            'gaussian_surface', 'content_audit_policy', 'initial_calibration', 'frontend_phase_policy')
        goal_options = dict(goal_candidates=self.goal_candidates, explore_voxels=self.explore_voxels,
            observed_range_m=self.observed_range_m, ceiling_estimate=self.ceiling_estimate, sweep_at_stop=self.sweep_at_stop,
            surface_gap=getattr(self, 'surface_gap', 'range_v1'),
            **({'commitment_policy': self.commitment_policy} if getattr(self, 'commitment_policy', 'none') != 'none' else {}),
            pose_source_age_policy=self.pose_source_age_policy, room_runtime_policy=self.room_runtime_policy,
            max_execution_prefix_s=self.max_execution_prefix_s, _current_start_prior=self._current_start_prior,
            local_safety_scope=self.local_safety_scope, local_observation_max_age_s=self.local_observation_max_age_s,
            local_hit_confirmation=self.local_hit_confirmation,
            **({'local_hit_retirement': self.local_hit_retirement}
               if getattr(self, 'local_hit_retirement', 'footprint_v1') != 'footprint_v1' else {}),
            **({'local_body_clearance': self.local_body_clearance}
               if getattr(self, 'local_body_clearance', 'none') != 'none' else {}),
            **({'local_conflict_response': self.local_conflict_response}
               if getattr(self, 'local_conflict_response', 'refuse') != 'refuse' else {}),
            **({'observe_pitch_policy': self.observe_pitch_policy}
               if getattr(self, 'observe_pitch_policy', 'band_v1') != 'band_v1' else {}),
            **({'observe_pause_policy': self.observe_pause_policy}
               if getattr(self, 'observe_pause_policy', 'every_v1') != 'every_v1' else {}),
            **({'goal_heights': self.goal_heights} if getattr(self, 'goal_heights', 'two_v1') != 'two_v1' else {}),
            # The goal process's catalog planner reads these from its own attributes (set from goal_options only):
            # at first neither was forwarded, so a recipe's low_view_height_m 0.65 and
            # proposal_fill any_v1 never reached the proposals; the child used the defaults 0.5 m / outside_v1.
            **({'low_view_height_m': self.low_view_height_m} if getattr(self, 'low_view_height_m', .5) != .5 else {}),
            **({'proposal_fill': self.proposal_fill} if getattr(self, 'proposal_fill', 'outside_v1') != 'outside_v1' else {}),
            **room_option_kwargs(self),
            max_camera_pitch_deg=self.max_camera_pitch_deg, goal_job_deadline_s=self.goal_job_deadline_s,
            near_view=getattr(self, 'near_view', 'none'), goal_proposals=getattr(self, 'goal_proposals', 'farthest_v1'),
            goal_ranking=getattr(self, 'goal_ranking', 'gain_v1'),
            goal_min_interval_s=self.goal_min_interval_s, continuous_motion=self.continuous_motion,
            goal_class_order=self.goal_class_order, frontier_proposals=self.frontier_proposals)
        if getattr(self, 'catalog_ranking', 'gain_v1') != 'gain_v1':
            # The catalog planner plans the top goals' routes and headings (planning/goal_actions.py).
            goal_options.update(catalog_ranking=self.catalog_ranking, route_heading=self.route_heading,
                                path_search=self.path_search)
        goal_options.update(self._planning_volume_options())
        if getattr(self, 'global_room_focus', 'legacy5_v1') != 'legacy5_v1':
            goal_options['global_room_focus'] = self.global_room_focus
        if getattr(self, 'goal_admission_policy', 'compare3_v1') != 'compare3_v1':
            goal_options['goal_admission_policy'] = self.goal_admission_policy
        # The child stamps the same score lifetime and plans from the same start allowance
        # as the host's fast admission, which validates both.
        if getattr(self, 'goal_score_lifetime_s', 2.) != 2.:
            goal_options['goal_score_lifetime_s'] = self.goal_score_lifetime_s
        if getattr(self, 'start_allowance_policy', 'native_v1') != 'native_v1':
            goal_options['start_allowance_policy'] = self.start_allowance_policy
        if getattr(self, 'goal_map_sync', 'host_first_v1') != 'host_first_v1':
            goal_options['goal_map_sync'] = self.goal_map_sync
        if getattr(self, 'goal_build_pacing', 'interval_v1') != 'interval_v1':
            # The child re-validates the same parameters (goal_process.validate_build_pacing).
            goal_options.update(goal_build_pacing=self.goal_build_pacing, **self.goal_build_pacing_options)
        # The host's RAUM_DEFER_SURFACE setting (the expression its sensor consumer's JointStateStore
        # is built with, policy/joint.py): the child's stores defer the Gaussian surface the same way,
        # so its first real reader (the map builder, through the snapshot's lazy surface and the same
        # validators) materializes it, never the decision thread. Absent or 0: the payload and the
        # child's stores are as before.
        if os.environ.get('RAUM_DEFER_SURFACE') == '1':
            goal_options['defer_surface'] = True
        map_options = {key: value for key, value in self._planning_map_options().items()
            if key in ('occupancy_resolution_m', 'local_obstacle_safety', 'rgb_ray_policy', 'occupancy_source',
                       'ray_depth_source', 'ray_depth_level')}
        admission = None
        if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
            goal_options['admission_owner'] = self.admission_owner
            admission = self._planner_admission_init()
        output = Path(self.config['output_dir']) / 'goal_process'
        output.mkdir(parents=True, exist_ok=True)
        init = dict(config={key: self.config[key] for key in config_keys if key in self.config}, goal_options=goal_options,
            map_options=map_options, planner_timing_policy=self.planner_timing_policy,
            cwd=os.getcwd(), output_dir=str(output))
        if admission is not None:
            init['admission'] = admission
        pid = self._goal_worker.start(init, stderr_path=str(output / 'stderr.log'))
        self._record(dict(event='goal_process_started', child_pid=pid, method_pid=os.getpid(),
            started_monotonic_s=time.monotonic(), init=init))

    # planner_process_v1 -------------------------------------------------------

    def _planner_admission_init(self):
        """The host admission planner's exact construction and the agent options its
        _plan/_plan_action read, for the planner process's own GoalAdmissionPlanner."""
        options = getattr(getattr(self, 'planner', None), '_constructor_options', None)
        if options is None:
            raise RuntimeError('planner_process_v1 admission requires the prepared host admission planner')
        def plain(value):
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, np.ndarray):
                return value.tolist()
            raise TypeError('admission planner option is not JSON data: ' + type(value).__name__)
        planner_options = json.loads(json.dumps(options, default=plain, allow_nan=False))
        if planner_options.get('device') != 'cpu':
            raise ValueError('planner-process admission must run on cache-owned CPU operands')
        agent_options = dict(goal_map_policy=self.goal_map_policy, goal_refusal_memory=self.goal_refusal_memory,
                attitude_guard=self.attitude_guard, idle_policy=self.idle_policy,
                start_allowance_policy=getattr(self, 'start_allowance_policy', 'native_v1'),
                continuous_motion=bool(self.continuous_motion), motion_accel=self.motion_accel,
                motion_max_speed=self.motion_max_speed, forward_heading=self.forward_heading,
                turn_policy=self.turn_policy, motion_horizon_s=getattr(self, 'motion_horizon_s', 1.8))
        if self.contact_recovery.startswith('lockup_escape'):
            # Only the planner-side lockup escapes run in the planner process; older recipes keep their exact payload.
            agent_options['contact_recovery'] = self.contact_recovery
        # The idle turn is built in the planner process: its rest and rate (at first neither reached it, so idle
        # turns were never rested). Only when set, so older recipes keep their exact payload.
        if getattr(self, 'idle_rest_s', 0.):
            agent_options['idle_rest_s'] = self.idle_rest_s
        if getattr(self, 'rotation_rate_cap_rad_s', None) is not None:
            agent_options['rotation_rate_cap_rad_s'] = self.rotation_rate_cap_rad_s
        if getattr(self, 'rotation_rate_lag', 'none') != 'none':
            agent_options['rotation_rate_lag'] = self.rotation_rate_lag
        if getattr(self, 'idle_turn_capture', 'all') != 'all':
            agent_options['idle_turn_capture'] = self.idle_turn_capture
        if getattr(self, 'stop_memory', 'none') != 'none':
            agent_options['stop_memory'] = self.stop_memory   # the decision agent hands the forwarded records over
        if getattr(self, 'goal_set_aside', 'none') != 'none':
            agent_options['goal_set_aside'] = self.goal_set_aside   # the forwarded own-end records reach its admission
        return dict(schema='raum_planner_admission_v1', planner_options=planner_options, agent_options=agent_options)

    def _planner_decision(self, snapshot, deadline_monotonic_s):
        """Forward the pinned request to the planner process and wait for its admission.

        Called as this variant's planning-map step: no map work happens here. The request's
        publication and the newest same-gauge local-depth publication (a metadata-only choice over
        the ready handoff pins) travel as references; the planner process re-opens them. Refusal
        records are the host's immutable snapshot (the host stays their only writer)."""
        from raum.planning.gaussian_map import GaussianCachePending, gauge_identity
        self._planner_reply = None
        pin, request = self._active_pose_pin, self._room_active_request
        if not is_validated_composite(pin) or pin.geometry_snapshot is not snapshot:
            raise RuntimeError('planner-process admission lost its original request pin')
        if request is None or request['state_ref']['revision'] != pin.host_revision:
            raise RuntimeError('planner-process admission pin differs from active request')
        if self.bootstrap_only or not self._takeoff_settled():
            raise RuntimeError('heavy room work forbidden before completed H4 or in bootstrap-only mode')
        gauge = gauge_identity(snapshot)
        with self.condition:
            publication = copy.deepcopy(self.publications.get(pin.host_revision))
            ready = [(registered, candidate) for registered in self.publications.values()
                if registered['ready_for_planning']
                and (candidate := self.snapshot_handoff.lookup(registered)) is not None]
            refusals = tuple(self._goal_refusals)
            stops = tuple(getattr(self, '_stop_records', ()))
            own_ends = tuple(getattr(self, '_goal_own_ends', ()))
            latest = self._latest_native_identity
        if publication is None or publication['state_ref'] != request['state_ref'] or not publication['ready_for_planning']:
            raise ValueError('planner-process admission requires the exact registered ready publication')
        pins = tuple(candidate for _, candidate in ready)
        if all(candidate is not pin for candidate in pins):
            pins = (*pins, pin)
        local = None
        try:
            kind, local_pin, source = self._select_local_observation(pins, gauge)
        except ValueError:
            local_pin = None  # the planner process repeats the choice and reports the same refusal
        if local_pin is not None and local_pin is not pin:
            registered = next(registered for registered, candidate in ready if candidate is local_pin)
            local = dict(publication=copy.deepcopy(registered), kind=kind, source_id=source['source_id'],
                         time_s=float(source['time_s']))
        reactive = None
        if getattr(self, '_reactive', None) is not None:
            current = getattr(self, '_motion_current', None)
            executing = None
            if current is not None and current.get('started_s') is not None and current.get('end_s') is None:
                executing = current.get('reactive_admission')
            reactive = self._reactive.decision_payload(executing=executing)
        message = dict(request=copy.deepcopy(request), publication=publication, local=local, reactive=reactive,
            motion_state=self._motion_state_payload() if self.continuous_motion else None,
            action_deadline_monotonic_s=float(deadline_monotonic_s),
            decision_context=copy.deepcopy(self._diagnostics.get('decision_deadline')),
            latest_native_identity=None if latest is None else [latest[0], list(latest[1])],
            refusal_records=[record.decode() if isinstance(record, bytes) else record for record in refusals],
            **({'stop_records': [record.decode() for record in stops]}
               if getattr(self, 'stop_memory', 'none') != 'none' else {}),
            **({'own_end_records': [record.decode() for record in own_ends]}
               if getattr(self, 'goal_set_aside', 'none') != 'none' else {}),
            **({} if getattr(self, '_command_horizon', None) is None
               else {'command_horizon_s': self._command_horizon.value_at(time.monotonic() - self.context['epoch_monotonic_s'])}))
        wait_until = deadline_monotonic_s - PLANNER_REPLY_RESERVE_S
        replanning = getattr(self, '_monitor_replanning', None)
        if replanning is not None and replanning['request_id'] == request['request_id']:
            # route_repair local_continuous_v1: planning around a monitor conflict is waited for only while a brake
            # would still stop short of the block (_monitor_replan); a later reply is abandoned like any late one
            wait_until = min(wait_until, replanning['reply_until_monotonic_s'])
        result = self._goal_worker.decide(message, wait_until_monotonic_s=wait_until)
        reply = result.get('reply')
        for row in (reply or {}).get('records', ()):
            row = dict(row, planner_process=True)
            row['child_monotonic_s'] = row.pop('monotonic_s', None)
            self._record(row)
        receipt = dict(event='planner_decision', request_id=request['request_id'], decision_seq=result['decision_seq'],
            outcome=result['outcome'], status=None if reply is None else reply.get('status'),
            reason=None if reply is None else reply.get('reason'),
            action_deadline_monotonic_s=float(deadline_monotonic_s),
            wait_until_monotonic_s=wait_until,
            host_queued_monotonic_s=result.get('queued_monotonic_s'),
            host_sent_monotonic_s=result.get('sent_monotonic_s'),
            host_received_monotonic_s=None if reply is None else reply.get('host_received_monotonic_s'),
            host_returned_monotonic_s=result.get('returned_monotonic_s'),
            local_forwarded=local is not None, refusal_records=len(refusals),
            **({'stop_records': len(stops)} if getattr(self, 'stop_memory', 'none') != 'none' else {}),
            **({'own_end_records': len(own_ends)} if getattr(self, 'goal_set_aside', 'none') != 'none' else {}))
        if reply is not None:
            receipt.update({key: reply.get(key) for key in ('child_received_monotonic_s', 'child_started_monotonic_s',
                'child_completed_monotonic_s', 'goal_map', 'same_revision', 'timing')})
        self._record(receipt)
        if result['outcome'] == 'timeout':
            self._record(dict(event='planner_decision_timeout', request_id=request['request_id'],
                decision_seq=result['decision_seq'], action_deadline_monotonic_s=float(deadline_monotonic_s),
                waited_until_monotonic_s=wait_until,
                host_sent_monotonic_s=result.get('sent_monotonic_s'), returned_monotonic_s=result.get('returned_monotonic_s')))
        if result['outcome'] == 'child_exited':
            raise RuntimeError('goal process exited during a planner decision')
        if reply is not None and reply.get('status') == 'error':
            raise _planner_error(reply.get('error') or {})
        if reply is not None and reply.get('status') == 'cache_pending':
            self.maps.diagnostics = dict(status='pending', committed=False, mode='planner_process_v1',
                reason=reply.get('reason'), request_native_revision=snapshot.revision,
                host_pose_revision=pin.host_revision, gauge_identity=list(gauge))
            raise GaussianCachePending('Gaussian query cache not yet complete in this coordinate generation')
        self._planner_reply = dict(outcome=result['outcome'], status=None if reply is None else reply.get('status'))
        if reply is not None and reply.get('status') == 'completed':
            self._planner_reply.update(reply)
            return dict(reply.get('map_diagnostics') or {}, mode='planner_process_v1', host_map_work=False)
        return dict(status=result['outcome'] if reply is None else reply.get('status'), committed=False,
                    mode='planner_process_v1', host_map_work=False)

    def _planner_decision_action(self, source_time_s):
        """The planner's action for this request, or a host hover without one (no map authority)."""
        planner, request = self.planner, self._room_active_request
        if request is None or request['reference_time_s'] != source_time_s:
            raise RuntimeError('goal admission differs from the original pinned request')
        reply = getattr(self, '_planner_reply', None) or {}
        if reply.get('status') != 'completed':
            planner.last_catalog = None
            reason = ('planner decision reply missed its deadline' if reply.get('outcome') == 'timeout'
                      else 'planner decision unavailable: ' + str(reply.get('status') or reply.get('outcome')))
            return self._hover(reason, request)
        planner.last_catalog = reply.get('catalog')
        guarded = reply.get('guarded_selected_reply')
        planner._guarded_selected_reply = None if guarded is None else guarded.encode()
        planner._diagnostics = reply.get('planner_diagnostics') or {}
        catalog = planner.last_catalog or {}
        selected = catalog.get('room_choice', {}).get('selected_row')
        if selected is not None:
            row = catalog['rows'][selected]
            if row.get('target_pose_c2w_cv') is not None and row.get('current_pose_c2w_cv') is not None:
                step = (np.asarray(row['target_pose_c2w_cv'])[:3, 3] - np.asarray(row['current_pose_c2w_cv'])[:3, 3])
                if np.linalg.norm(step) > 1e-6:
                    self._issued_direction[request['request_id']] = step / np.linalg.norm(step)
            if self.continuous_motion and reply.get('gravity_transform') is not None \
                    and (row.get('projection') or {}).get('timed_world'):
                self._motion_plans[request['request_id']] = dict(
                    world=row['projection']['timed_world'], turn_end_s=row['projection'].get('turn_end_s'),
                    created=getattr(self, '_motion_predicted_at', None) or time.monotonic(),
                    gravity=np.array(validate_se3(reply['gravity_transform'])), gauge=tuple(reply['goal_map']['gauge']))
                if getattr(self, 'goal_set_aside', 'none') != 'none':
                    from raum.planning.own_ends import plan_goal   # the goal the plan routes to
                    self._motion_plans[request['request_id']]['goal'] = plan_goal(row)
                if getattr(self, '_reactive', None) is not None:
                    # The plan reference of the reactive child: anchor identity and the planner-frame anchor pose
                    # the route was computed from; the row's admitted samples feed the take-over exemption.
                    self._motion_plans[request['request_id']].update(
                        request_id=request['request_id'],
                        reactive_ref=dict(anchor_id=request['anchor_id'], reference_time_s=request['reference_time_s'],
                                          motion_generation=request['motion_generation'],
                                          current_c2w_cv=row['current_pose_c2w_cv']),
                        reactive_admission=(row.get('local_obstacle_safety') or {}).get('reactive_admission'))
                if self._receding():
                    first = self._new_intent(request, row)
                    if first is not None:
                        return first
        return AgentAction.from_dict(reply['action'])

    # ---- receding executor (command_policy receding_v1; planning/receding.py) ----
    RECEDING_MAX_JOIN_GAP_M = .5   # predicted start this far from the intent: it no longer describes the flight

    def _receding(self):
        return getattr(self, 'command_policy', 'plan_horizon_v0') == 'receding_v1'

    def _receding_horizon_s(self):
        return max(min(self.executor_prefix_s, self.context['deadline_monotonic_s'] - time.monotonic() - .2), .2)

    def _new_intent(self, request, row):
        """A new admitted plan becomes the intent; the command is its first executor_prefix_s (from the planner's own
        take-over start and speed). The registered motion plan is the issued prefix (what the platform executes)."""
        from raum.planning import receding
        entry = self._motion_plans[request['request_id']]
        world = entry['world']
        built = receding.prefix(np.asarray(row['current_pose_c2w_cv'], float), world, 0, self.planner.motion,
                                start=np.asarray(world[0]['c2w'], float), v0=float(world[0].get('speed', 0.)),
                                horizon_s=self._receding_horizon_s(), accel=self.motion_accel,
                                max_speed=self.motion_max_speed, whole_turn=self.turn_policy in ('whole_turn_v1', 'arc_v1'))
        if built is None:
            self._intent = None
            return None
        _, action, projection, _ = built
        self._intent = dict(world=world, gravity=np.array(entry['gravity']), gauge=tuple(entry['gauge']),
                            request_id=request['request_id'], join=0, started_s=None)
        if getattr(self, 'goal_set_aside', 'none') != 'none':
            self._intent['goal'] = entry.get('goal')    # the intent's prefixes route to its goal
        entry.update(world=projection['timed_world'], turn_end_s=projection.get('turn_end_s'), intent_id=request['request_id'])
        self._record(dict(event='executor_prefix', request_id=request['request_id'], intent_id=request['request_id'],
                          reason='new_intent', issued=True, join_index=0, join_gap_m=0., remaining_s=float(world[-1]['t']),
                          horizon_s=self._receding_horizon_s(), issued_s=float(action.times[-1]),
                          v0=float(world[0].get('speed', 0.)), predicted_start=True))
        return action

    def _reflex_prefix(self, request, built, receipt, *, anchor, index, start, v0, horizon):  # noqa: C901
        """reflex_policy prefix_check_v1: sweep the prefix's samples on the evidence grid as it stands now (the
        execution monitor's planner-process query, with every fast frame published since the last decision). A
        conflict cuts the prefix to rest short of it, or holds (hover) when it is too close; either ends the intent
        (the next decision plans on the grid that holds the obstacle). No reply in time: the prefix goes out as built,
        as a keep did before. Returns (built or None for hover, receipt)."""
        from raum.planning import receding
        from raum.planning.evidence_feed import BODY_SWEEP_MARGIN_M
        began = time.monotonic()
        samples = [[float(v) for v in np.asarray(s['c2w'], float)[:3, 3]] for s in built[2]['timed_world']]
        radius = (float(getattr(self, '_declared_body_radius_m', None) or .15)
                  + float(getattr(self, '_declared_contact_margin_m', 0.) or 0.))
        message = dict(kind='monitor', request=dict(request_id=request.get('request_id')), samples=samples,
                       radius_m=radius + BODY_SWEEP_MARGIN_M, plan_id='prefix:' + str(request.get('request_id')))
        result = self._goal_worker.decide(message, wait_until_monotonic_s=began + self.GRID_MONITOR_WAIT_S)
        reply = result.get('reply') or {}
        check = dict(policy='prefix_check_v1', outcome=result.get('outcome'), status=reply.get('status'),
                     samples=len(samples), wall_s=time.monotonic() - began)
        if reply.get('status') != 'monitor':
            check['action'] = 'unchecked'
            return built, check
        check.update(brake=bool(reply.get('brake')), first_index=reply.get('first_index'), clear_m=reply.get('clear_m'))
        if not reply.get('brake'):
            check['action'] = 'clear'
            return built, check
        self._intent = None
        clear = float(reply.get('clear_m') or 0.)
        cut = None
        if clear >= receding.REFLEX_CUT_MIN_M:
            try:
                cut = receding.prefix(anchor, self._reflex_world, index, self.planner.motion, start=start,
                                      v0=v0, horizon_s=horizon, accel=self.motion_accel, max_speed=self.motion_max_speed,
                                      whole_turn=self.turn_policy in ('whole_turn_v1', 'arc_v1'),
                                      max_progress_m=clear - receding.REFLEX_CUT_BACKOFF_M)
            except Exception as error:
                check['cut_error'] = type(error).__name__ + ': ' + str(error)
        check['action'] = 'cut' if cut is not None else 'hold'
        self._record(dict(receipt, issued=cut is not None, why='reflex_' + check['action'], reflex=check))
        return cut, check

    def _executor_prefix(self, request, *, allow_short=False, reason='intent_continued'):
        """The intent's next prefix for this request without a planner round trip, or None (no usable intent, a
        changed gauge or a vehicle far from the intent: the planner decides; near the intent end: the planner's
        handover decision, unless allow_short)."""
        from raum.planning import receding
        intent = getattr(self, '_intent', None)
        if not self._receding() or intent is None or request.get('state_ref') is None:
            return None
        began = time.monotonic()
        with self.condition:
            registered = self.publications.get(request['state_ref']['revision'])
        pin = (None if registered is None or registered['state_ref'] != request['state_ref']
               else self.snapshot_handoff.lookup(registered))
        receipt = dict(event='executor_prefix', request_id=request['request_id'], intent_id=intent['request_id'],
                       reason=reason)
        if pin is None or not is_validated_composite(pin):
            self._record(dict(receipt, issued=False, why='request_pin_unavailable'))
            return None
        if tuple(gauge_identity(pin.geometry_snapshot)) != tuple(intent['gauge']):
            self._intent = None
            self._record(dict(receipt, issued=False, why='gauge_changed'))
            return None
        anchor = validate_se3(intent['gravity']) @ validate_se3(pin.pose_context['T_world_camera'])
        self._reflex_world = intent['world']
        plan, start, v0 = self._motion_current, None, 0.
        if plan is not None and plan.get('started_s') is not None and tuple(plan['gauge']) == tuple(intent['gauge']):
            latency = float(np.median(self._motion_latency[-10:])) if self._motion_latency else .05
            tau = began + latency - self.context['epoch_monotonic_s'] - plan['started_s']
            world = plan['world'] if plan.get('end_s') is None else (
                [s for s in plan['world'] if s['t'] <= plan['end_s']] or plan['world'][:1])
            start, v0, stopped = receding.predict_on(world, tau)
            v0 = 0. if stopped else v0
        index, gap = receding.join_index(intent['world'], anchor if start is None else start, after=intent['join'])
        remaining = receding.remaining_s(intent['world'], index)
        ran = (0. if intent.get('started_s') is None
               else began - self.context['epoch_monotonic_s'] - intent['started_s'])
        receipt.update(join_index=int(index), join_gap_m=float(gap), remaining_s=float(remaining), v0=float(v0),
                       predicted_start=start is not None)
        if gap > self.RECEDING_MAX_JOIN_GAP_M:
            self._intent = None
            self._record(dict(receipt, issued=False, why='far_from_intent'))
            return None
        if not allow_short and remaining <= self.handover_horizon_s and ran >= HANDOVER_MIN_RUN_S:
            return None   # the planner's handover decision (its own receipts follow)
        horizon = self._receding_horizon_s()
        try:
            built = receding.prefix(anchor, intent['world'], index, self.planner.motion, start=start, v0=v0,
                                    horizon_s=horizon, accel=self.motion_accel, max_speed=self.motion_max_speed,
                                    whole_turn=self.turn_policy in ('whole_turn_v1', 'arc_v1'))
        except Exception as error:
            # The fast path is optional: a prefix it cannot build is recorded and the planner decides instead.
            self._intent = None
            self._record(dict(receipt, issued=False, why='prefix_error', error=type(error).__name__ + ': ' + str(error)))
            return None
        if built is None:
            self._record(dict(receipt, issued=False, why='intent_ended'))
            return None
        if getattr(self, 'reflex_policy', 'none') == 'prefix_check_v1':
            built, check = self._reflex_prefix(request, built, receipt, anchor=anchor, index=index, start=start, v0=v0,
                                               horizon=horizon)
            receipt['reflex'] = check
            if built is None:
                return AgentAction.hover(.2)
        _, action, projection, _ = built
        intent['join'] = int(index)
        self._motion_predicted_at = began
        self._motion_plans[request['request_id']] = dict(world=projection['timed_world'],
            turn_end_s=projection.get('turn_end_s'), created=began, gravity=np.array(intent['gravity']),
            gauge=tuple(intent['gauge']), intent_id=intent['request_id'])
        if getattr(self, 'goal_set_aside', 'none') != 'none':
            self._motion_plans[request['request_id']]['goal'] = intent.get('goal')
        action = self._cap_issued_rotation(action)
        self._record(dict(receipt, issued=True, horizon_s=horizon, issued_s=float(action.times[-1]),
                          wall_s=time.monotonic() - began))
        self._last_progress_monotonic_s = time.monotonic()
        return action

    def _motion_state_payload(self):
        """The host-owned motion state the planner process needs for the take-over prediction (D2):
        the executing plan (timed world samples, its gravity frame and gauge, start/end), the recent
        take-over latencies, and this prediction time (the latency measure's origin, as _motion_start)."""
        self._motion_predicted_at = time.monotonic()
        plan = self._motion_current
        current = None
        if plan is not None and plan.get('started_s') is not None:
            current = dict(world=plan['world'], turn_end_s=plan.get('turn_end_s'), started_s=plan['started_s'],
                           gravity=np.asarray(plan['gravity']).tolist(), gauge=list(plan['gauge']))
            if plan.get('end_s') is not None:  # a hover interrupted the plan: it holds its pose there
                current['end_s'] = float(plan['end_s'])
        return dict(current=current, latency=[float(v) for v in self._motion_latency[-10:]],
                    predicted_at_monotonic_s=self._motion_predicted_at)

    def _route_in_progress(self, request):
        """Route-progress admission (D2): while the executing plan has more than handover_horizon_s
        left, a decision replies keep; None otherwise (admit). Only with continuous_motion and a
        handover horizon; a safety stop (obstacle qualification) always admits."""
        horizon = getattr(self, 'handover_horizon_s', 0.)
        plan = getattr(self, '_motion_current', None)
        if not getattr(self, 'continuous_motion', False) or not horizon or plan is None or request.get('state_ref') is None:
            return None
        tau = time.monotonic() - self.context['epoch_monotonic_s'] - plan['started_s']
        remaining = min(plan.get('end_s', np.inf), plan['world'][-1]['t']) - tau
        if remaining <= 0. or self._safety_stop():
            return None
        if remaining <= horizon and tau >= HANDOVER_MIN_RUN_S:
            return None
        return float(remaining)

    def _map_action_qualified(self):
        if getattr(self, 'admission_owner', 'host_v1') != 'planner_process_v1':
            return super()._map_action_qualified()
        reply = getattr(self, '_planner_reply', None) or {}
        if reply.get('status') != 'completed':
            return True  # a host hover carries no map-derived authority
        from raum.planning.gaussian_map import gauge_identity
        try:
            return (tuple(self._latest_native_identity[1]) == tuple(reply['goal_map']['gauge'])
                    == tuple(gauge_identity(self._active_pose_pin.geometry_snapshot)))
        except (ValueError, AttributeError, TypeError, KeyError):
            return False

    def _goal_map_build_started(self, state_ref):
        """goal_first_v1: hold the pin the goal process is building until it commits.

        The ready handoff keeps only the newest few pins, and pins held outside it count against
        its byte budget, so only the one or two maps being built are held."""
        with self.condition:
            registered = self.publications.get(state_ref['revision'])
            pin = None if registered is None or registered['state_ref'] != state_ref else self.snapshot_handoff.lookup(registered)
            held = self.__dict__.setdefault('_goal_map_pins', OrderedDict())
            if pin is not None:
                held[state_ref['revision']] = (registered, pin)
                while len(held) > 2:
                    held.popitem(last=False)
        if pin is None:
            self._record(dict(event='host_map_follow_pin_missing', state_ref=state_ref))

    def _goal_map_committed(self, state_ref, native_revision):
        """goal_first_v1: build the host admission cache for the revision the goal process committed."""
        with self.condition:
            if self.stop or self.error or self.context is None:
                return
            registered, pin = getattr(self, '_goal_map_pins', {}).pop(state_ref['revision'], (None, None))
            if registered is None or registered['state_ref'] != state_ref:
                pin = None
        receipt = dict(event='host_map_follows_goal_map', state_ref=state_ref, native_revision=native_revision,
                       pin_available=pin is not None)
        if pin is not None:
            if pin.geometry_snapshot.revision != native_revision:
                raise ValueError('goal map revision differs from its publication snapshot')
            receipt['offer'] = self.maps.offer_composite(pin,
                episode_deadline_monotonic_s=self.context['deadline_monotonic_s'])['reason']
        self._record(receipt)

    def _forward_goal_offer(self, registered, source, started):
        """Reference-only offer to the goal process: publications, not operands."""
        from raum.policy.goal_process import map_kwargs_digest
        with self.condition:
            if self.stop or self.error:
                return 'stopped_before_goal_submission'
            candidates = [copy.deepcopy(p) for p in self.publications.values() if p['ready_for_planning']
                and self.snapshot_handoff.lookup(p) is not None]
            feedback, generation = self._goal_feedback, self._goal_feedback_generation
            latest = self._latest_native_identity
        if not self._goal_process_context_sent:
            planner = self.planner
            context = dict(type='context', epoch_monotonic_s=self.context['epoch_monotonic_s'],
                deadline_monotonic_s=self.context['deadline_monotonic_s'],
                composite_root=self._composite_root, joint_state_root=str(self.planner_store.root),
                composite_inventory_root=getattr(self, '_composite_inventory_root', None),
                native_pid=self._composite_native_pid,
                planner_rates=dict(speed=planner.speed, yaw_rate=planner.yaw_rate, pitch_rate=planner.pitch_rate),
                camera_pitch_range_deg=getattr(self, 'camera_pitch_range_deg', None),
                safety_margin_m=self.maps._kwargs.get('safety_margin_m'),
                body_radius_m=getattr(self, '_declared_body_radius_m', None),
                safety_kernel_policy=self.maps._kwargs.get('safety_kernel_policy', 'ceil_v1'),
                host_map_kwargs=map_kwargs_digest(self.maps._kwargs))
            if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
                # The attitude guard's declared embodiment range, known only after the episode begins.
                context['pitch_range_rad'] = [float(value) for value in self.pitch_range_rad]
            self._goal_worker.send(context)
            self._goal_process_context_sent = True
        sent = self._goal_worker.offer(dict(publication=copy.deepcopy(registered),
            cache_source=dict(manifest_path=str(source.manifest_path), manifest_sha256=source.manifest_sha256,
                revision=source.revision),
            # Feedback commands are canonical JSON bytes; the child parses them identically.
            local_candidates=candidates, feedback=[command.decode() if isinstance(command, bytes) else command
                for command in feedback], feedback_generation=generation,
            latest_native_identity=[latest[0], list(latest[1])], offered_monotonic_s=started))
        return 'forwarded_to_goal_process' if sent else 'goal_process_unavailable'

    def _motion_start(self, evidence, snapshot):
        """Predicted take-over pose (planner frame) and speed on the executing plan.

        The take-over latency is measured from this prediction (before admission
        work) to the command's actual start, so admission time is included."""
        self._motion_predicted_at = time.monotonic()
        remaining = self.context['deadline_monotonic_s'] - time.monotonic() - .2
        heading = getattr(self, 'forward_heading', 'legacy_v1')
        timed = dict(horizon_s=max(min(getattr(self, 'motion_horizon_s', 1.8), remaining), .2), accel=self.motion_accel,
                     forward_facing=True if heading == 'legacy_v1' else heading,
                     max_speed=self.motion_max_speed)
        if getattr(self, 'turn_policy', 'sliced_v1') in ('whole_turn_v1', 'arc_v1'):
            timed['whole_turn'] = True
        if getattr(self, 'turn_policy', 'sliced_v1') == 'arc_v1':
            from raum.planning.routes import ARC_TURN_RADIUS_M
            timed['arc_turn_radius_m'] = ARC_TURN_RADIUS_M     # the start turn as a level arc
        plan = self._motion_current
        if plan is None or plan['gauge'] != gauge_identity(snapshot):
            return timed
        latency = float(np.median(self._motion_latency[-10:])) if self._motion_latency else .05
        tau = time.monotonic() + latency - self.context['epoch_monotonic_s'] - plan['started_s']
        world = plan['world']
        stamps = [sample['t'] for sample in world]
        if tau < 0.:
            return timed
        # A completed or interrupted plan leaves the vehicle hovering at its end
        # pose, which is newer than the (possibly older) anchor estimate.
        end = min(plan.get('end_s', stamps[-1]), stamps[-1])
        stopped = tau >= end
        tau = min(tau, end)
        index = min(int(np.searchsorted(stamps, tau, side='right')) - 1, len(world) - 2)
        a, b = world[index], world[index + 1]
        f = float(np.clip((tau - a['t']) / (b['t'] - a['t']), 0., 1.))
        ra, rb = np.array(a['c2w'])[:3, :3], np.array(b['c2w'])[:3, :3]
        pose = np.eye(4)
        pose[:3, :3] = Slerp([0., 1.], Rotation.from_matrix([ra, rb]))(f).as_matrix()
        pose[:3, 3] = (1 - f) * np.array(a['c2w'])[:3, 3] + f * np.array(b['c2w'])[:3, 3]
        transform = validate_se3(evidence.gravity_transform) @ np.linalg.inv(plan['gravity'])
        return dict(timed, start=transform @ pose, v0=0. if stopped else (1 - f) * a['speed'] + f * b['speed'])

    # Within the 25 deg RGB-bridge rotation cap, so a turn adds no catch-up frames.
    IDLE_TURN_RAD, IDLE_TURN_STEPS = np.radians(25.), 3

    ARC_TURN_CHECK_SAMPLES = 12

    def _arc_turn_waypoints(self, evidence, current, delta, steps, request):
        """idle_policy arc_turn_v1 (many problems came from turning in place): the idle turn
        follows a level circle whose diameter is the body (radius = declared body radius) around a pivot behind
        the camera, the yaw turning with it, so the camera translates sideways (25 deg: about 6.5 cm) and the
        keyframes of the turn have parallax (an in-place turn leaves the BA disparity unconstrained). Successive
        turns stay on one circle (the pivot does not move). The arc must lie in the planner's free graph (or the
        start cell); otherwise None and the in-place turn stands."""
        r = float(getattr(self, '_declared_body_radius_m', None) or .15)
        c = current[:3, 3]
        # The nose direction (the camera sits on the drone's nose; yawing the drone in place about its centre,
        # one body radius behind the camera, moves the camera on this circle): the optical axis projected on the
        # horizontal plane, or, with the camera pitched steeply, the projected image-up axis (OpenCV -y), which
        # points along the nose when looking down and against it when looking up.
        forward = current[:3, 2].copy()
        forward[2] = 0.
        if np.linalg.norm(forward) < .2:
            up = -current[:3, 1].copy()
            up[2] = 0.
            forward = up if current[2, 2] < 0 else -up
        if np.linalg.norm(forward) < 1e-3:
            return None
        forward /= np.linalg.norm(forward)
        left = np.cross([0., 0., 1.], forward)  # positive platform yaw turns the camera to its left
        pivot = c - r * forward

        def at(phi):
            return pivot + r * (np.cos(phi) * forward + np.sin(phi) * left)
        dense = [at(self.IDLE_TURN_RAD * k / self.ARC_TURN_CHECK_SAMPLES)
                 for k in range(1, self.ARC_TURN_CHECK_SAMPLES + 1)]
        if not self._arc_turn_free(evidence, c, dense):
            self._record(dict(event='arc_turn_refused', request_id=request['request_id'], radius_m=r))
            return None
        waypoints = []
        for f in steps:
            local = current[:3, :3].T @ (at(self.IDLE_TURN_RAD * f) - c)
            waypoints.append([float(local[0]), float(local[1]), float(local[2]), float(self.IDLE_TURN_RAD * f), delta * f])
        self._record(dict(event='idle_turn_issued', request_id=request['request_id'], yaw_rad=float(self.IDLE_TURN_RAD),
                          pitch_delta_rad=delta, policy='arc_turn_v1', radius_m=r,
                          translation_m=float(np.linalg.norm(at(self.IDLE_TURN_RAD) - c))))
        return AgentAction.from_dict(dict(kind='trajectory', frame='camera',
                                          capture_mode=getattr(self, 'idle_turn_capture', 'all'),
                                          target=None, waypoints=waypoints))

    def _arc_turn_free(self, evidence, start, points):
        """Every arc sample's cell is in the planner's traversable graph, or the start cell the vehicle is in."""
        try:
            import torch
            voxel_map = evidence.voxel_map
            graph = voxel_map.graph.dense_graph
            device = getattr(getattr(voxel_map, 'size', None), 'device', 'cpu')
            keys = voxel_map.xyz_2_index(torch.as_tensor(np.vstack([start, points]), dtype=torch.float32, device=device))
            keys = [tuple(int(v) for v in k) for k in np.asarray(keys.cpu() if hasattr(keys, 'cpu') else keys).reshape(-1, 3)]
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False
        return all(key == keys[0] or key in graph for key in keys[1:])

    def _idle_action(self, evidence, pin, request):
        """Hover, or (level_turn_v1) a rotation-only camera-frame turn that also
        levels the view: walls are covered frontally only from near-level views."""
        if getattr(self, 'idle_policy', 'hover') == 'hover' or getattr(self, '_estimate_unusable', None) is not None:
            return AgentAction.hover(.2)
        rest = getattr(self, 'idle_rest_s', 0.)
        now = time.monotonic()
        if rest > 0 and now < getattr(self, '_idle_rest_until', 0.):
            # rest between idle turns: the next decisions see a resting start (turn first is admitted only from rest)
            self._record(dict(event='idle_rest', request_id=request['request_id'],
                              remaining_s=float(self._idle_rest_until - now)))
            return AgentAction.hover(.2)
        current = validate_se3(evidence.gravity_transform) @ validate_se3(pin.pose_context['T_world_camera'])
        # Planner frame is gravity-aligned with z up; elevation > 0 looks up.
        elevation = float(np.arcsin(np.clip(current[2, 2], -1., 1.)))
        # Platform pitch is positive looking up, so leveling is a -elevation delta.
        # v1 sent +elevation, doubling the tilt each turn until the view inverted.
        delta = elevation if self.idle_policy == 'level_turn_v1' else -elevation
        steps = np.arange(1, self.IDLE_TURN_STEPS + 1) / self.IDLE_TURN_STEPS
        if rest > 0:
            rate = getattr(self, 'rotation_rate_cap_rad_s', None) or getattr(getattr(self, 'planner', None), 'yaw_rate',
                                                                          np.pi / 3)
            self._idle_rest_until = now + max(abs(self.IDLE_TURN_RAD), abs(delta)) / float(rate) + rest
        if self.idle_policy == 'arc_turn_v1':
            arc = self._arc_turn_waypoints(evidence, current, delta, steps, request)
            if arc is not None:
                return arc
        waypoints = [[0., 0., 0., float(self.IDLE_TURN_RAD * f), delta * f] for f in steps]
        self._record(dict(event='idle_turn_issued', request_id=request['request_id'],
                          yaw_rad=float(self.IDLE_TURN_RAD), pitch_delta_rad=delta))
        return AgentAction.from_dict(dict(kind='trajectory', frame='camera',
                                          capture_mode=getattr(self, 'idle_turn_capture', 'all'),
                                          target=None, waypoints=waypoints))

    def planner_class(self, **options):
        # Native route/robot-space operations run on cache-owned CPU copies.
        # The inherited outer _sync remains intact and is a CPU no-op here.
        options['device'] = 'cpu'
        options['goal_map_policy'] = self.goal_map_policy
        if getattr(self, 'goal_score_lifetime_s', 2.) != 2.:
            options['goal_score_lifetime_s'] = self.goal_score_lifetime_s
        options['pose_source_age_policy'] = self.pose_source_age_policy
        options['goal_candidates'] = self.goal_candidates
        if getattr(self, 'global_room_focus', 'legacy5_v1') != 'legacy5_v1':
            options['global_room_focus'] = self.global_room_focus
        options['explore_voxels'] = self.explore_voxels
        options['observed_range_m'] = self.observed_range_m
        options['surface_gap'] = getattr(self, 'surface_gap', 'range_v1')
        if getattr(self, 'commitment_policy', 'none') != 'none':
            options['commitment_policy'] = self.commitment_policy
        options['ceiling_estimate'] = self.ceiling_estimate
        options['sweep_at_stop'] = self.sweep_at_stop
        options['local_safety_scope'] = self.local_safety_scope
        if getattr(self, 'local_body_clearance', 'none') != 'none':
            options['local_body_clearance'] = self.local_body_clearance
        if getattr(self, 'local_conflict_response', 'refuse') != 'refuse':
            options['local_conflict_response'] = self.local_conflict_response
        if getattr(self, 'observe_pitch_policy', 'band_v1') != 'band_v1':
            options['observe_pitch_policy'] = self.observe_pitch_policy
        if getattr(self, 'observe_pause_policy', 'every_v1') != 'every_v1':
            options['observe_pause_policy'] = self.observe_pause_policy
        if getattr(self, 'goal_heights', 'two_v1') != 'two_v1':
            options['goal_heights'] = self.goal_heights
        options.update(room_option_kwargs(self))
        # execution_monitor is host-only (the planner never sees it).
        if getattr(self, 'local_safety_source', 'ledger_v1') != 'ledger_v1':
            options['local_safety_source'] = self.local_safety_source
        if getattr(self, 'uncertified_start', 'refuse_v0') != 'refuse_v0':
            options['uncertified_start'] = self.uncertified_start
        if getattr(self, 'takeover_turn', 'moving_v0') != 'moving_v0':
            options['takeover_turn'] = self.takeover_turn
        if getattr(self, 'route_free_check', 'graph_v0') != 'graph_v0':
            options['route_free_check'] = self.route_free_check
        if getattr(self, 'route_centring', 'none') != 'none':
            options['route_centring'] = self.route_centring
        if getattr(self, 'route_start', 'estimate_v0') != 'estimate_v0':
            options['route_start'] = self.route_start
        if getattr(self, 'rest_clearance', 'none') != 'none':
            options['rest_clearance'] = self.rest_clearance
        options['local_observation_max_age_s'] = self.local_observation_max_age_s
        options['local_hit_confirmation'] = self.local_hit_confirmation
        if getattr(self, 'local_hit_retirement', 'footprint_v1') != 'footprint_v1':
            options['local_hit_retirement'] = self.local_hit_retirement
        if getattr(self, 'stop_memory', 'none') != 'none':
            options['stop_memory'] = self.stop_memory   # the admission planner's route check (planning/room_planner.py)
        if getattr(self, 'goal_admission_policy', 'compare3_v1') != 'compare3_v1':
            options['goal_admission_policy'] = self.goal_admission_policy
        options['admission_candidates'] = self.admission_candidates
        options['max_camera_pitch_deg'] = self.max_camera_pitch_deg
        options['goal_commitment'] = self.goal_commitment
        options['goal_class_order'] = self.goal_class_order
        options['route_clearance'] = self.route_clearance
        options['goal_taboo'] = self.goal_taboo
        if getattr(self,'start_allowance_policy','native_v1')!='native_v1':
            options['start_allowance_policy']=self.start_allowance_policy
        options['route_memory'] = getattr(self, 'route_memory', 'none')
        if getattr(self, 'view_sweep', 'none') != 'none':
            options.update(view_sweep=self.view_sweep, view_sweep_deg=self.view_sweep_deg)
        if getattr(self, 'route_heading', 'slerp_v1') != 'slerp_v1':
            options['route_heading'] = self.route_heading
        if getattr(self, 'path_search', 'native_v1') != 'native_v1':
            options['path_search'] = self.path_search
        planner = super().planner_class(**options)
        if getattr(self,'start_allowance_policy','native_v1')!='native_v1':
            planner._start_allowance_role='fast_admission'
            planner._start_allowance_sink=self._record
        planner.goal_agent = self
        if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
            planner._remote_admission = self._planner_decision_action
        return planner

    def _unbounded_estimated_request(self, request):
        return (getattr(self, 'pose_source_age_policy', 'bounded_v1') == 'no_upper_bound_v1'
            and request.get('state_ref') is not None and not self.bootstrap_only and self.ever_ready
            and self._takeoff_settled())

    def _usable_anchor(self, request):
        if getattr(self, 'continuous_motion', False):  # anchored runtime: the camera may have moved since the anchor
            anchor = self.delivered_anchors.get(request['anchor_id'])
            if anchor is None or anchor['measurement_time_s'] != request['reference_time_s']:
                raise ValueError('plan must bind an exact delivered sensor anchor')
            age = time.monotonic()-self.context['epoch_monotonic_s']-request['reference_time_s']
            return bool(0. <= age and (age <= 2. or self._unbounded_estimated_request(request)))
        if not self._unbounded_estimated_request(request):
            return super()._usable_anchor(request)
        anchor = self.delivered_anchors.get(request['anchor_id'])
        if (anchor is None or anchor['measurement_time_s'] != request['reference_time_s']
                or anchor['motion_generation'] != request['motion_generation']):
            raise ValueError('plan must bind an exact delivered sensor anchor')
        age = time.monotonic()-self.context['epoch_monotonic_s']-request['reference_time_s']
        return bool(np.isfinite(age) and age >= 0.) and request['motion_generation'] == self.latest_motion_generation

    def _planning_deadline(self, request):
        if self._unbounded_estimated_request(request):
            return min(self.context['deadline_monotonic_s'], request['submitted_monotonic_s']+1.9)
        return super()._planning_deadline(request)

    def _planning_map_options(self):
        options = dict(super()._planning_map_options(), cpu_admission_operands=True)
        if getattr(self, 'void_rays', 'none') == 'observed_void_v1':
            options['rgb_ray_policy'] = 'exact_zero_observed_void_v1'
        if getattr(self, 'occupancy_source', 'depth_replay_v1') != 'depth_replay_v1':
            options['occupancy_source'] = self.occupancy_source
        if getattr(self, 'ray_depth_source', 'native_v1') != 'native_v1':
            options['ray_depth_source'] = self.ray_depth_source
            if getattr(self, 'ray_depth_level', 3) != 3:
                options['ray_depth_level'] = self.ray_depth_level
        if getattr(self, 'host_planning_cache', 'full_v1') == 'admission_only_v1':
            options['renderability'] = False  # host maps only; the child map options omit it
        if getattr(self, 'host_map_refresh_s', 0.):
            options['refresh_interval_s'] = float(self.host_map_refresh_s)  # host builder only
        return options

    def _update_planning_map(self, snapshot, deadline_monotonic_s):
        if self.goal_production_policy == 'rpc_v1':
            return super()._update_planning_map(snapshot, deadline_monotonic_s)
        if getattr(self, 'admission_owner', 'host_v1') == 'planner_process_v1':
            return self._planner_decision(snapshot, deadline_monotonic_s)
        pin = self._active_pose_pin
        if not is_validated_composite(pin) or pin.geometry_snapshot is not snapshot:
            raise RuntimeError('ready-state admission lost its original request pin')
        self.maps._record = self._record
        self.maps.bind_episode_deadline(self.context['deadline_monotonic_s'])
        return self.maps.update_composite(pin, deadline_monotonic_s, offer=False)

    def _published(self, publication):
        super()._published(publication)
        if getattr(self, 'stop_memory', 'none') != 'none':
            self._track_stop_pose(publication)
        if getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1':
            self._own_track_pose(publication)
            if getattr(self, 'goal_set_aside', 'none') != 'none':
                self._own_end_judge()   # pending own plan ends, on the own pose estimates after them
        if self.goal_production_policy == 'ready_state_v1':
            self._produce_ready_goal(publication)

    def _own_pose_entry(self, publication):
        """The host's own pose estimate of a registered ready publication (its current-pose pin, every decision's pose
        source) as (time_s, T_world_camera, gauge), or None. Read under self.condition by the callers below."""
        registered = self.publications.get(publication['state_ref']['revision'])
        if registered is None or registered['state_ref'] != publication['state_ref'] or not registered['ready_for_planning']:
            return None
        pin = self.snapshot_handoff.lookup(registered)
        if pin is None or not is_validated_composite(pin):
            return None
        try:
            return (float(pin.pose_context['time_s']), validate_se3(pin.pose_context['T_world_camera']),
                    tuple(gauge_identity(pin.geometry_snapshot)))
        except (ValueError, KeyError, TypeError):
            return None

    # ---- stop_memory ahead_v1 (planning/stop_memory.py) ----
    def _track_stop_pose(self, publication):
        """The host's own pose estimates (the registered ready publications' current-pose pins, the pose source of
        every decision) as (time_s, T_world_camera, gauge); the stop records are estimated from this track."""
        with self.condition:
            entry = self._own_pose_entry(publication)
            if entry is not None:
                self._stop_pose_track.append(entry)

    def _record_stop_memory(self, feedback):
        """A look-ahead stop of an own timed plan becomes a stop record. Method-visible inputs only: the plan registered
        for the request (the issued row's timed samples, their planner frame and gauge, the command_started time), the
        host's pose track and the feedback time. The estimated start pose is the first estimate at or after the
        command start (else the newest), the rest is estimated from the newest estimate (stop_memory.estimate_rest)."""
        from raum.planning.stop_memory import make_stop_record, split_records, stop_cells, MAX_RECORDS
        from raum.planning.navigation import LocalObstacleLedger
        rid, now_s = feedback.get('request_id'), feedback.get('episode_time_s')
        plan = getattr(self, '_motion_plans', {}).get(rid)
        receipt = dict(event='stop_memory_recorded', policy=self.stop_memory, request_id=rid,
                       command_id=feedback.get('command_id'), time_s=now_s)
        reason, track = None, []
        if plan is None:
            reason = 'not_an_own_timed_plan'
        elif plan.get('started_s') is None:
            reason = 'plan_not_started'
        else:
            gauge = tuple(plan['gauge'])
            with self.condition:
                track = sorted((entry for entry in self._stop_pose_track if entry[2] == gauge), key=lambda entry: entry[0])
            if not track:
                reason = 'no_pose_estimate_in_plan_gauge'
        if reason is None:
            start = next((entry for entry in track if entry[0] >= plan['started_s']), track[-1])
            gravity = validate_se3(plan['gravity'])
            blob, fields = make_stop_record(request_id=rid, command_id=feedback.get('command_id'), time_s=now_s,
                gauge=list(plan['gauge']), gravity_transform=gravity, timed_world=plan['world'],
                command_start_s=plan['started_s'], start_pose=gravity @ start[1], start_pose_time_s=start[0],
                pose=gravity @ track[-1][1], pose_time_s=track[-1][0])
            receipt.update(fields)
            reason = fields.get('reason') if blob is None else None
        if reason is not None:
            self._record(dict(receipt, event='stop_memory_skipped', reason=reason))
            return
        header = getattr(getattr(self, 'prepared_grid_cache', None), 'header', None)
        if header is not None:
            # Receipt only: the cells on the host's declared grid (each route check recomputes them on its own grid);
            # a failure here never drops the record or aborts the run.
            try:
                origin, size, dim = LocalObstacleLedger._grid(header)
                cells, rest_cell = stop_cells(fields['window'], np.asarray(fields['rest_pose'])[:3, 3], origin, size, dim)
                receipt.update(cells=cells.tolist(), rest_cell=rest_cell, empty_window=not len(cells),
                               grid=dict(origin=origin.tolist(), size=size.tolist(), dim=dim.tolist()))
            except (ValueError, TypeError, KeyError) as error:
                receipt.update(cells=None, receipt_cells_error=str(error)[:200])
        with self.condition:
            kept, expired = split_records(self._stop_records, now_s)
            self._stop_records = (tuple(kept) + (blob,))[-MAX_RECORDS:]
            active = len(self._stop_records)
        self._stop_records_expired(expired, now_s)
        self._record(dict(receipt, active_records=active,
                          scope='operational route memory of an own stop; not occupancy evidence'))

    def _expire_stop_records(self):
        from raum.planning.stop_memory import split_records
        now_s = time.monotonic() - self.context['epoch_monotonic_s']
        with self.condition:
            kept, expired = split_records(self._stop_records, now_s)
            self._stop_records = tuple(kept)
        self._stop_records_expired(expired, now_s)

    def _stop_records_expired(self, expired, now_s):
        from raum.planning.stop_memory import TTL_S
        for row in expired:
            self._record(dict(event='stop_memory_expired', policy=self.stop_memory, request_id=row['request_id'],
                              time_s=row['time_s'], expired_at_s=now_s, ttl_s=TTL_S))

    # ---- plan_terminal_policy own_progress_v1 (policy/own_progress.py) ----
    def _own_track_pose(self, publication):
        """The host's own pose estimates (_own_pose_entry) as (time_s, T_world_camera, gauge): the input of the own
        non-progress check."""
        with self.condition:
            entry = self._own_pose_entry(publication)
            track = self._own_pose_track
            if entry is not None and (not track or entry[0] > track[-1][0]):
                track.append(entry)

    def _own_progress_check(self, request):
        """own_progress_v1: end the executing plan when the method's own estimates show it is not progressing
        (own_progress.plan_check); in-place turns expect no translation and are never judged."""
        from raum.policy import own_progress
        plan = getattr(self, '_motion_current', None)
        if plan is None or plan.get('started_s') is None:
            return None
        gauge, gravity = tuple(plan['gauge']), np.asarray(plan['gravity'], dtype=float)
        with self.condition:
            track = [(entry[0], gravity @ entry[1]) for entry in self._own_pose_track if entry[2] == gauge]
        verdict = own_progress.plan_check(plan, track)
        if verdict is None or not verdict['non_progress']:
            return None
        request_id = getattr(self, '_motion_current_request_id', None)
        now_s = time.monotonic() - self.context['epoch_monotonic_s']
        if self._motion_current is not plan:
            return None      # the feedback path started or ended a plan meanwhile: that state stands
        reactive_end = self._own_plan_end(plan, request_id, now_s)
        receipt = dict(event='own_progress_end', request_id=request_id, decision_request_id=request.get('request_id'),
                       time=now_s, expected_m=verdict['expected_m'], observed_m=verdict['observed_m'],
                       along_m=verdict['along_m'], observed_rad=verdict['observed_rad'], window_s=verdict['window_s'],
                       t0_s=verdict['t0_s'], t1_s=verdict['t1_s'], fraction=verdict['fraction'],
                       turning_rad=verdict['turning_rad'], plan_started_s=plan['started_s'], policy=own_progress.POLICY,
                       reactive_plan_end=reactive_end)
        if getattr(self, 'plan_overdue_end', 'none') != 'none':
            receipt['open_motion_released'] = self._release_open_motion(request_id)
        self._record(receipt)
        if getattr(self, 'goal_set_aside', 'none') != 'none':
            self._own_end_noted(request_id, plan, now_s, 'own_progress_end')
        return receipt

    def _own_plan_end(self, plan, request_id, now_s):
        """An own end of the executing plan (own non-progress, plan_overdue_end): no executing plan, its receding intent
        ended, the reactive child told (contract cause own_non_progress); returns the reactive receipt."""
        self._motion_current = None
        intent = getattr(self, '_intent', None)
        if intent is not None and plan.get('intent_id') == intent['request_id']:
            self._intent = None
        reactive, reactive_end = getattr(self, '_reactive', None), None
        if reactive is not None and request_id is not None:
            # The reactive child stops judging the plan (contract cause own_non_progress, as any non-hover end).
            plan_open = getattr(reactive, 'plan_open', None)
            open_before = bool(plan_open(request_id)) if callable(plan_open) else None
            forwarded = bool(reactive.plan_ended(request_id, end_s=now_s - plan['started_s'], cause='own_non_progress'))
            reactive_end = dict(cause='own_non_progress', forwarded=forwarded, open_before=open_before)
            if not forwarded and open_before is not False:
                # An open plan whose end was not forwarded: the child would keep judging it (a failure, recorded).
                self._record(dict(event='own_progress_reactive_end_failed', request_id=request_id,
                                  cause='own_non_progress', open_before=open_before, time=now_s))
        return reactive_end

    def _release_open_motion(self, request_id):
        """plan_overdue_end own_v1: the method ended the plan by its own judgement, so its command no longer holds
        idle turns as open motion (own_motion_v2); True when an open entry was released. The command's later terminal
        feedback still sets the last motion end; OPEN_MOTION_MAX_S still bounds every other open command."""
        opened = self.__dict__.get('_open_motion')
        return bool(opened) and opened.pop(request_id, None) is not None

    def _own_overdue_check(self, request):
        """plan_overdue_end own_v1: end the executing plan when the method's own clock is OVERDUE_W_S past its
        nominal end, its command has had no terminal feedback (the plan is still registered: the event, never a
        reason) and the newest own pose estimate since the nominal end is farther than ARRIVE_M from its last sample
        (own_progress.overdue_check; in-place turns are never ended). An own-progress end: the reactive child is told
        (cause own_non_progress), the command's open-motion hold is released and goal_set_aside judges the end."""
        from raum.policy import own_progress
        plan = getattr(self, '_motion_current', None)
        request_id = getattr(self, '_motion_current_request_id', None)
        if plan is None or plan.get('started_s') is None or request_id is None:
            return None
        if request_id not in getattr(self, '_motion_plans', {}):
            return None      # its command had terminal feedback: the completion path owns the end
        now_s = time.monotonic() - self.context['epoch_monotonic_s']
        gauge, gravity = tuple(plan['gauge']), np.asarray(plan['gravity'], dtype=float)
        with self.condition:
            track = [(entry[0], gravity @ entry[1]) for entry in self._own_pose_track if entry[2] == gauge]
        verdict = own_progress.overdue_check(plan, track, now_s)
        if verdict is None or not verdict['overdue']:
            return None
        if self._motion_current is not plan:
            return None      # the feedback path started or ended a plan meanwhile: that state stands
        reactive_end = self._own_plan_end(plan, request_id, now_s)
        receipt = dict(verdict, event='own_overdue_end', request_id=request_id,
                       decision_request_id=request.get('request_id'), time=now_s, plan_started_s=plan['started_s'],
                       reactive_plan_end=reactive_end, open_motion_released=self._release_open_motion(request_id))
        self._record(receipt)
        if getattr(self, 'goal_set_aside', 'none') != 'none':
            self._own_end_noted(request_id, plan, now_s, 'own_overdue_end')
        return receipt

    def _own_offer_imu(self, packet):
        """own_progress_v1, before readiness: the causal calibrated IMU rows of each sensor packet (the takeoff
        stroke's own progress signal), kept as [t, gx, gy, gz, ax, ay, az] (accelerometer NaN when a row has none);
        rows already kept and rows with a non-finite time or gyro are skipped."""
        try:
            rows = np.asarray(packet['observation']['imu_samples'], dtype=float)
        except (KeyError, TypeError, ValueError):
            return
        if rows.ndim != 2 or rows.shape[1] < 4 or not len(rows):
            return
        with self.condition:
            imu = self._own_imu
            last = imu[-1][0] if imu else -np.inf
            for row in rows:
                if row[0] > last and np.isfinite(row[:4]).all():
                    accel = tuple(float(v) for v in row[4:7]) if len(row) >= 7 else (np.nan,) * 3
                    imu.append((float(row[0]), float(row[1]), float(row[2]), float(row[3])) + accel)
                    last = row[0]

    # ---- goal_set_aside own_end_v1 (planning/own_ends.py) ----
    OWN_END_PENDING_MAX = 64

    def _own_end_noted(self, request_id, plan, end_s, kind):
        """An own end of an executing motion plan under own_progress_v1: its command's completion (``kind``
        command_completed; the feedback's reason is never read) or the own non-progress check (own_progress_end), at
        episode time ``end_s``. A plan that expects translation and routes to a goal waits for the host's own pose
        estimate at or after the end (_own_end_judge); everything else is receipted as not judged. One judgement per
        plan (request id)."""
        from raum.planning import own_ends
        goal = plan.get('goal') if isinstance(plan, dict) else None
        receipt = dict(event='own_end_not_judged', policy=own_ends.POLICY, request_id=request_id, end_kind=kind,
                       end_time_s=end_s, goal_id=None if goal is None else goal['goal_id'])
        with self.condition:
            seen = request_id in self._own_end_seen
            if not seen:
                self._own_end_seen.append(request_id)
        expected, _, why = (None, None, 'end_already_noted') if seen else own_ends.judge_end(
            plan.get('world') if isinstance(plan, dict) else None, None)
        if why is None and (not isinstance(request_id, str) or not request_id):
            why = 'no_request_identity'
        if why is None and goal is None:
            why = 'no_goal_identity'
        if why is not None:
            self._record(dict(receipt, why=why, expected_m=expected))
            return
        with self.condition:
            self._own_end_pending.append(dict(request_id=request_id, plan=plan, end_s=float(end_s), kind=kind,
                                              goal=goal))
            del self._own_end_pending[:-self.OWN_END_PENDING_MAX]
        self._own_end_judge()

    def _own_end_judge(self):
        """Judge each pending own end on the host's own pose estimate nearest at or after its end in the plan's gauge;
        an end without one after OWN_END_MAX_WAIT_S (episode time) is dropped (receipted, never judged)."""
        from raum.planning import own_ends
        with self.condition:
            if not self._own_end_pending:
                return
        now_s = time.monotonic() - self.context['epoch_monotonic_s']
        ready, dropped = [], []
        with self.condition:
            kept, track = [], tuple(self._own_pose_track)
            for end in self._own_end_pending:
                gauge = tuple(end['plan']['gauge'])
                after = next((entry for entry in track if entry[2] == gauge and entry[0] >= end['end_s']), None)
                if after is not None:
                    ready.append((end, after))
                elif now_s - end['end_s'] > own_ends.OWN_END_MAX_WAIT_S:
                    dropped.append(end)
                else:
                    kept.append(end)
            self._own_end_pending = kept
        for end in dropped:
            self._record(dict(event='own_end_not_judged', policy=own_ends.POLICY, request_id=end['request_id'],
                              end_kind=end['kind'], end_time_s=end['end_s'], goal_id=end['goal']['goal_id'],
                              why='no_own_pose_in_time', waited_s=now_s - end['end_s'],
                              max_wait_s=own_ends.OWN_END_MAX_WAIT_S))
        for end, entry in ready:
            self._own_end_judged(end, entry)

    def _own_end_judged(self, end, entry):
        from raum.planning import own_ends
        plan, goal = end['plan'], end['goal']
        gravity = validate_se3(plan['gravity'])
        own = gravity @ validate_se3(entry[1])          # the own estimate in the plan's planner frame
        expected, remaining, why = own_ends.judge_end(plan['world'], own)
        receipt = dict(policy=own_ends.POLICY, request_id=end['request_id'], end_kind=end['kind'],
                       end_time_s=end['end_s'], pose_time_s=float(entry[0]), expected_m=expected, remaining_m=remaining,
                       goal_id=goal['goal_id'], arrive_m=own_ends.ARRIVE_M)
        if why != 'not_arrived':
            self._record(dict(receipt, event='own_end_not_judged', why=why))
            return
        gauge = tuple(plan['gauge'])
        basis = own_ends.make_basis(self.config['episode_id'], gauge[1], gauge[2], gravity)
        blob = own_ends.make_own_end_record(basis, own, goal['target_pose_c2w_cv'], end['request_id'],
                                            goal['goal_id'], end['end_s'])
        if blob is None:
            self._record(dict(receipt, event='own_end_not_judged', why='invalid_record_identity'))
            return
        with self.condition:
            self._goal_own_ends = (own_ends.live_records(self._goal_own_ends, end['end_s']) + (blob,))[
                -own_ends.MAX_RECORDS:]
            active = len(self._goal_own_ends)
        self._record(dict(receipt, event='own_end_recorded', active_records=active, own_pose=own[:3, 3].tolist(),
                          declared=own_ends.declared(),
                          scope='own plan end that did not arrive; not occupancy evidence, no platform reason'))

    def _produce_ready_goal(self, publication):
        started = time.monotonic()
        with self.condition:
            registered = self.publications.get(publication['state_ref']['revision'])
            if (registered is None or registered['state_ref'] != publication['state_ref']
                    or not registered['ready_for_planning'] or self.bootstrap_only or not self._takeoff_settled()):
                return  # The inherited bootstrap gate is the sole readiness authority.
            pin = self.snapshot_handoff.lookup(registered)
            latest = self._latest_native_identity
            stopped = self.stop or self.error or started >= self.context['deadline_monotonic_s']
        receipt = dict(event='goal_producer_trigger', production_policy='ready_state_v1',
            trigger_kind='ready_publication', host_revision=registered['state_ref']['revision'],
            payload_sha256=registered['payload_sha256'],
            source_time_s=registered['planning_anchor']['measurement_time_s'],
            geometry_native_revision=None if pin is None else pin.geometry_snapshot.revision,
            gauge_identity=None if pin is None else list(gauge_identity(pin.geometry_snapshot)),
            offered_monotonic_s=started, cache_native_revision=None,
            cache_completed_monotonic_s=None, cache_read_monotonic_s=None, result_reason='not_submitted',
            submitted=False, job_id=None, original_job_deadline_monotonic_s=None)
        try:
            if stopped:
                receipt['result_reason'] = 'stopped_or_episode_expired'
                return
            if pin is None:
                receipt['result_reason'] = 'ready_handoff_pin_missing'
                return
            if (not is_validated_composite(pin) or pin.host_revision != receipt['host_revision']
                    or pin.manifest_sha256 != receipt['payload_sha256']
                    or pin.episode_id != self.config['episode_id']):
                raise ValueError('registered ready producer pin identity mismatch')
            if latest is None or gauge_identity(pin.geometry_snapshot) != latest[1]:
                receipt['result_reason'] = 'latest_coordinate_generation_mismatch'
                return
            # Attach an existing logging function; no callable enters JSON map options.
            self.maps._record = self._record
            if getattr(self, 'goal_map_sync', 'host_first_v1') == 'goal_first_v1':
                # The goal process builds this publication's own snapshot; the host cache
                # follows the revisions it commits (_goal_map_committed).
                receipt['result_reason'] = self._forward_goal_offer(registered, pin.geometry_snapshot, started)
                receipt['submitted'] = receipt['result_reason'] == 'forwarded_to_goal_process'
                return
            offered = self.maps.offer_composite(pin,
                episode_deadline_monotonic_s=self.context['deadline_monotonic_s'])
            receipt['map_offer_reason'] = offered['reason']
            if offered['reason'] == 'closed_or_episode_expired':
                receipt['result_reason'] = offered['reason']
                return
            completed = self.maps.completed_context(pin)
            receipt['cache_read_monotonic_s'] = time.monotonic()
            if completed is None:
                receipt['result_reason'] = 'compatible_cache_pending'
                return
            source, evidence, accepted, build = completed
            receipt.update(cache_native_revision=source.revision,
                cache_completed_monotonic_s=build['completed_monotonic_s'],
                cache_completed_to_ready_offer_s=started-build['completed_monotonic_s'],
                cache_completed_to_producer_read_s=receipt['cache_read_monotonic_s']-build['completed_monotonic_s'])
            if getattr(self, 'goal_process', False):
                receipt['result_reason'] = self._forward_goal_offer(registered, source, started)
                receipt['submitted'] = receipt['result_reason'] == 'forwarded_to_goal_process'
                return
            position = np.asarray(pin.pose_context['T_world_camera'], dtype=float)[:3, 3]
            last = getattr(self, '_goal_last_submission', None)
            interval = getattr(self, 'goal_min_interval_s', 0.)
            if interval and last is not None and started - last[1] < interval:
                # Goal jobs share the host GIL with native ingest and the map cache;
                # proposals are re-admitted against a fresh pose, so space them out.
                receipt['result_reason'] = 'throttled_min_interval'
                return
            if (getattr(self, 'continuous_motion', False) and last is not None and last[0] == source.revision
                    and started - last[1] < 1. and np.linalg.norm(position - last[2]) < .15):
                # Same map, nearly the same pose: the previous goals still apply, so
                # leave the GPU to perception instead of recomputing them.
                receipt['result_reason'] = 'throttled_same_map_and_pose'
                return
            with self.condition:
                if self.stop or self.error:
                    receipt['result_reason'] = 'stopped_before_goal_submission'
                    return
                pins = tuple(candidate for p in self.publications.values() if p['ready_for_planning']
                    and (candidate := self.snapshot_handoff.lookup(p)) is not None)
                feedback, generation = self._goal_feedback, self._goal_feedback_generation
            if all(candidate is not pin for candidate in pins):
                pins = (*pins, pin)
            selected = self._select_local_observation(pins, gauge_identity(source))
            # Retain only the pose pin and the selected local pin, never the registry tuple.
            kind, local_pin, local_source = selected
            local_identity = (kind, local_pin.host_revision, local_pin.manifest_sha256,
                local_source['source_id'], float(local_source['time_s']),
                local_source.get('target_joint_revision', local_pin.geometry_snapshot.revision),
                local_source.get('commit_revision'))
            identity = dependency_identity(source, evidence)
            created = time.monotonic()
            deadline = min(created+getattr(self, 'goal_job_deadline_s', 2.), self.context['deadline_monotonic_s'])
            if created >= deadline:
                receipt['result_reason'] = 'episode_expired_before_goal_submission'
                return
            self._goal_sequence += 1
            job_id = 'goal-%06d' % self._goal_sequence
            payload = dict(completed=completed, pin=pin, selected_local=selected,
                feedback=feedback, production_policy='ready_state_v1')
            job = ProposalJob(job_id, identity, (*identity, pin.host_revision, local_identity, generation),
                created, deadline, self.context['deadline_monotonic_s'], payload)
            # Read replacement identity atomically with the existing mailbox's
            # reentrant submit; neither the agent nor map condition is held.
            with self._goal_worker.condition:
                replaced = self._goal_worker.pending
                submitted = self._goal_worker.submit(job)
            if submitted:
                self._goal_last_submission = (source.revision, started, position)
            receipt.update(submitted=submitted, job_id=job_id,
                original_job_deadline_monotonic_s=deadline, local_identity=list(local_identity),
                feedback_generation=generation,
                replaced_job_id=replaced.job_id if submitted and replaced is not None else None,
                result_reason='queued' if submitted else 'duplicate_or_stopped')
        except Exception as error:
            receipt.update(result_reason='producer_integrity_failure',
                error=dict(type=type(error).__name__, message=str(error)))
            self._fail('ready goal producer integrity failure: '+type(error).__name__+': '+str(error))
            raise
        finally:
            receipt['callback_wall_s'] = time.monotonic()-started
            self._record(receipt)

    def _submit_goal_job(self, snapshot, evidence, accepted, pin, commands, identity):
        started = time.monotonic()
        deadline = min(started+getattr(self, 'goal_job_deadline_s', 2.), self.context['deadline_monotonic_s'])
        if self.stop or deadline <= started:
            return
        with self.condition:
            self._goal_dependency_current = identity
        # All mutable wrappers belong to the slow owner; tensor data is read-only.
        private = request_evidence(evidence)
        private.metric_map = copy.copy(evidence.metric_map)
        private.diagnostics = copy.deepcopy(evidence.diagnostics)
        raw = _local_copy(self._fresh_local_observation(evidence))
        self._goal_sequence += 1
        context = dict(context_kind='goal_proposal', episode_id=self.config['episode_id'],
            epoch_monotonic_s=self.context['epoch_monotonic_s'], started_monotonic_s=started,
            deadline_monotonic_s=deadline,
            episode_deadline_monotonic_s=self.context['deadline_monotonic_s'],
            dependency_identity=identity, completed_policy_commands=copy.deepcopy(commands),
            cancel_check=lambda: self._check_goal_context(identity), defer_policy_commit=True)
        payload = dict(snapshot=snapshot, evidence=private, accepted=accepted,
            pin=pin, context=context, local_observation=raw)
        job = ProposalJob('goal-%06d' % self._goal_sequence, identity,
            (*identity, pin.host_revision, len(commands)), started, deadline,
            self.context['deadline_monotonic_s'], payload)
        submitted = self._goal_worker.submit(job)
        record = getattr(self, '_record', None)
        if record is not None:
            record(dict(event='goal_producer_trigger', production_policy='rpc_v1', trigger_kind='action_rpc',
                job_id=job.job_id, host_revision=pin.host_revision, submitted=bool(submitted),
                offered_monotonic_s=started, original_job_deadline_monotonic_s=deadline,
                result_reason='queued' if submitted else 'duplicate_or_stopped',
                dependency_identity=list(identity)))

    def _check_goal_context(self, identity):
        with self.condition:
            independent = getattr(self, 'goal_production_policy', 'rpc_v1') == 'ready_state_v1'
            if self.stop or self.error or (not independent and self._goal_dependency_current != identity):
                raise TimeoutError('goal context cancelled or superseded')
            if independent and time.monotonic() >= self.context['deadline_monotonic_s']:
                raise TimeoutError('goal episode deadline exhausted')
            if self._latest_native_identity is None or tuple(identity[:3]) != self._latest_native_identity[1]:
                raise TimeoutError('goal estimator coordinate generation changed')

    def _compute_goal_job(self, job):
        data = job.payload
        independent = data.get('production_policy') == 'ready_state_v1'
        if independent:
            try:
                self._check_goal_context(job.dependency_identity)
                snapshot, cached, accepted, _ = data['completed']
                private = request_evidence(cached)
                private.metric_map = copy.copy(cached.metric_map)
                private.diagnostics = copy.deepcopy(cached.diagnostics)
                private.current_pose = validate_se3(cached.gravity_transform) @ validate_se3(data['pin'].pose_context['T_world_camera'])
                private.current_pose_time_s = float(data['pin'].pose_context['time_s'])
                raw = _local_copy(self._materialize_local_observation(private, snapshot, data['selected_local']))
                context = dict(context_kind='goal_proposal', episode_id=self.config['episode_id'],
                    epoch_monotonic_s=self.context['epoch_monotonic_s'], started_monotonic_s=job.created_monotonic_s,
                    deadline_monotonic_s=job.deadline_monotonic_s,
                    episode_deadline_monotonic_s=job.episode_deadline_monotonic_s,
                    dependency_identity=job.dependency_identity,
                    completed_policy_commands=[json.loads(command) for command in data['feedback']],
                    cancel_check=lambda: self._check_goal_context(job.dependency_identity), defer_policy_commit=True)
            except TimeoutError:
                raise
            except Exception as error:
                self._fail('ready goal operand integrity failure: '+type(error).__name__+': '+str(error))
                raise
        else:
            snapshot, private, accepted = data['snapshot'], data['evidence'], data['accepted']
            raw, context = data['local_observation'], data['context']
        if self._goal_slow_planner is None:
            planner = GoalActionPlanner(goal_candidates=self.goal_candidates, explore_voxels=self.explore_voxels,
                observed_range_m=self.observed_range_m, ceiling_estimate=self.ceiling_estimate, sweep_at_stop=self.sweep_at_stop,
                surface_gap=getattr(self, 'surface_gap', 'range_v1'),
                commitment_policy=getattr(self, 'commitment_policy', 'none'),
                **self._planning_volume_options(),
                variant=self.config['variant'], repo_root=self.config['repo_root'],
                pose_source_age_policy=self.pose_source_age_policy,
                device=self.config['device'], seed=self.config['seed'], speed=self.planner.speed,
                yaw_rate=self.planner.yaw_rate, pitch_rate=self.planner.pitch_rate,
                preset='activebench_frontend_only_v1', output_dir=None,
                room_runtime_policy=self.room_runtime_policy, max_execution_prefix_s=self.max_execution_prefix_s,
                neighbor_policy='canonical_keys_v1', local_obstacle_safety=True,
                current_start_prior=self._current_start_prior,
                # Goal catalogs apply the same local-safety options as action admission.
                local_safety_scope=self.local_safety_scope,
                local_body_clearance=getattr(self, 'local_body_clearance', 'none'),
                local_conflict_response=getattr(self, 'local_conflict_response', 'refuse'),
                observe_pitch_policy=getattr(self, 'observe_pitch_policy', 'band_v1'),
                observe_pause_policy=getattr(self, 'observe_pause_policy', 'every_v1'),
                goal_heights=getattr(self, 'goal_heights', 'two_v1'),
                low_view_height_m=getattr(self, 'low_view_height_m', .5),
                **({'proposal_fill': self.proposal_fill} if getattr(self, 'proposal_fill', 'outside_v1') != 'outside_v1' else {}),
                **room_option_kwargs(self),
                local_observation_max_age_s=self.local_observation_max_age_s,
                local_hit_confirmation=self.local_hit_confirmation,
                **({'local_hit_retirement': self.local_hit_retirement}
                   if getattr(self, 'local_hit_retirement', 'footprint_v1') != 'footprint_v1' else {}),
                max_camera_pitch_deg=self.max_camera_pitch_deg,
                camera_pitch_range_deg=getattr(self, 'camera_pitch_range_deg', None),
                near_view=getattr(self, 'near_view', 'none'),
                goal_proposals=getattr(self, 'goal_proposals', 'farthest_v1'),
                goal_ranking=getattr(self, 'goal_ranking', 'gain_v1'),
                goal_class_order=getattr(self, 'goal_class_order', 'static_first_v1'),
                frontier_proposals=getattr(self, 'frontier_proposals', 'nearest_v1'),
                **({'goal_admission_policy': self.goal_admission_policy}
                   if getattr(self, 'goal_admission_policy', 'compare3_v1') != 'compare3_v1' else {}),
                **({'start_allowance_policy': self.start_allowance_policy}
                   if getattr(self,'start_allowance_policy','native_v1')!='native_v1' else {}),
                **({'global_room_focus': self.global_room_focus}
                   if getattr(self, 'global_room_focus', 'legacy5_v1') != 'legacy5_v1' else {}),
                **({'catalog_ranking': self.catalog_ranking, 'route_heading': self.route_heading,
                    'path_search': self.path_search}
                   if getattr(self, 'catalog_ranking', 'gain_v1') != 'gain_v1' else {}))
            planner._graph_key_table = self.prepared_graph_key_table
            if getattr(self,'start_allowance_policy','native_v1')!='native_v1':
                planner._start_allowance_role='goal_production'
                planner._start_allowance_sink=self._record
            self._goal_slow_planner = planner
        planner = self._goal_slow_planner
        planner.local_observation_provider = lambda _: raw
        # planner_process_v1 (goal process only): catalog check points give way to decisions.
        planner._yield_point = getattr(self, '_catalog_yield_point', None)
        try:
            receipt, _, _ = planner.goal_catalog(snapshot, private, accepted,
                data['pin'], time.monotonic()-self.context['epoch_monotonic_s'], context)
        except TimeoutError:
            raise
        except Exception as error:
            # Missing/stale operands are ordinary unqualified receipts. A true
            # source/owner failure must not silently turn into repeated hover.
            self._fail('goal proposal integrity failure: '+type(error).__name__+': '+str(error))
            raise
        finally:
            if independent:
                planner.local_observation_provider = None
        reason = str((receipt.get('qualification') or {}).get('reason'))
        absent = 'camera_absent_native_graph' in reason or 'no_observed_margin_free_entrance' in reason
        self._graph_absent_streak = getattr(self, '_graph_absent_streak', 0) + 1 if absent else 0
        self._record(dict(event='goal_catalog_result', proposal_id=job.job_id,
            dependency_identity=list(job.dependency_identity), catalog=journal_catalog(receipt)))
        return receipt

    CONTACT_STREAK, CONTACT_BACKOFF_M = 2, .3

    def _contact_backoff(self, evidence, pin, request):
        """reverse_v1: a camera-frame translation opposite to the last contact-stopped
        route (its planner-frame direction), after CONTACT_STREAK consecutive stops."""
        if getattr(self, 'contact_recovery', 'none') != 'reverse_v1' or self._contact_streak < self.CONTACT_STREAK \
                or self._contact_direction is None:
            return None
        current = validate_se3(evidence.gravity_transform) @ validate_se3(pin.pose_context['T_world_camera'])
        offset = current[:3, :3].T @ (-self._contact_direction * self.CONTACT_BACKOFF_M)
        self._record(dict(event='contact_backoff_issued', request_id=request['request_id'],
                          streak=self._contact_streak, camera_offset_m=offset.tolist()))
        self._contact_streak, self._contact_direction = 0, None
        if hasattr(self, 'planner') and self.planner is not None:
            self.planner._committed_goal = None
        return AgentAction.from_dict(dict(kind='trajectory', frame='camera', capture_mode='all',
            target=None, waypoints=[[float(offset[0]), float(offset[1]), float(offset[2]), 0., 0.]]))

    LOCKUP_STREAK, LOCKUP_ESCAPE_M, LOCKUP_NEAR_M = 2, .4, 1.

    # lockup_escape_v2 (a flight on apartment_1: boxed in beside a table for 200 s, every route refused by recent hits
    # next to the vehicle or by the smoothed route leaving the cube-margin free graph; 188 idle turns).
    LOCKUP_V2_REASONS = ('recent_local_hit_route_supercover', 'recent_local_hit_body_clearance',
                         'native_occupied_body_clearance', 'native smoothed route leaves free graph')

    def _note_lockup(self, catalog):
        """A lockup: no selected route and every route rejected by recent local hits (v2: or by the body clearance or
        the free graph next to the vehicle)."""
        rows = catalog.get('rows', [])
        reasons = (self.LOCKUP_V2_REASONS if getattr(self, 'contact_recovery', 'none') == 'lockup_escape_v2'
                   else ('recent_local_hit_route_supercover',))
        locked = (catalog.get('room_choice', {}).get('selected_row') is None and bool(rows)
                  and all(row.get('rejection') in reasons for row in rows))
        self._lockup_streak = getattr(self, '_lockup_streak', 0) + 1 if locked else 0

    def _lockup_escape(self, evidence, pin, request, planner):
        """lockup_escape_v1: after LOCKUP_STREAK lockups, a level LOCKUP_ESCAPE_M move away
        from the recent local hits within LOCKUP_NEAR_M, along a segment that crosses no
        hit cell (the platform's collision handling still applies; native occupancy is
        not rechecked for this short segment)."""
        if (getattr(self, 'contact_recovery', 'none') not in ('lockup_escape_v1', 'lockup_escape_v2')
                or getattr(self, '_lockup_streak', 0) < self.LOCKUP_STREAK):
            return None
        ledger = getattr(planner, '_local_obstacle_ledger', None)
        grid = getattr(evidence, 'occupancy_grid', None)
        current = validate_se3(evidence.gravity_transform) @ validate_se3(pin.pose_context['T_world_camera'])
        position = current[:3, 3]
        receipt = dict(event='lockup_escape', request_id=request['request_id'], streak=self._lockup_streak)
        self._lockup_streak = 0
        if ledger is None or grid is None or not len(ledger.cell_ids):
            self._record(dict(receipt, issued=False, reason='no_local_hits'))
            return None
        origin = np.asarray(grid['bounds'][0], float)
        size = np.broadcast_to(np.asarray(grid['effective_size_m'], float), (3,))
        dim = tuple(int(x) for x in grid['dimensions'])
        ids = np.asarray(ledger.cell_ids, dtype=np.int64)
        centers = origin + (np.stack(np.unravel_index(ids, dim), axis=1) + .5) * size
        near = centers[np.linalg.norm(centers - position, axis=1) < self.LOCKUP_NEAR_M]
        if not len(near):
            self._record(dict(receipt, issued=False, reason='no_nearby_local_hits'))
            return None
        hits = set(ids.tolist())
        # v2: the escape keeps the body clearance to the map's occupied cells too (one-cell ring of the segment's
        # cells, the start cell's block exempt), as route admission does.
        occupied = getattr(planner, '_local_safety_native_occupied', None)
        guard = getattr(self, 'contact_recovery', 'none') == 'lockup_escape_v2' and occupied is not None
        start_key = np.floor((position - origin) / size).astype(np.int64)
        best = None
        directions = [np.array([np.cos(a), np.sin(a), 0.]) for a in np.radians(np.arange(0, 360, 45))]  # z-up
        if guard:
            # v2: also down, up and 45 deg downward (M10-lookdown was boxed in under the ceiling, 192 idle turns).
            directions += [np.array([0., 0., -1.]), np.array([0., 0., 1.])] + [
                np.array([np.cos(a) * .7071, np.sin(a) * .7071, -.7071]) for a in np.radians(np.arange(0, 360, 45))]
        for direction in directions:
            samples = position + direction * np.arange(.05, self.LOCKUP_ESCAPE_M + 1e-9, .05)[:, None]
            keys = np.floor((samples - origin) / size).astype(np.int64)
            if np.any(keys < 0) or np.any(keys >= np.asarray(dim)):
                continue
            if hits & set(np.ravel_multi_index(keys.T, dim).tolist()):
                continue
            if guard:
                offsets = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing='ij'), -1).reshape(-1, 3)
                ring = (keys[:, None, :] + offsets[None]).reshape(-1, 3)
                ring = ring[np.all((ring >= 0) & (ring < np.asarray(dim)), axis=1)
                            & ~np.all(np.abs(ring - start_key) <= 1, axis=1)]
                if len(ring) and np.asarray(occupied, bool)[np.ravel_multi_index(ring.T, dim)].any():
                    continue
            clearance = float(np.min(np.linalg.norm(near - samples[-1], axis=1)))
            if best is None or clearance > best[0]:
                best = (clearance, direction)
        if best is None:
            self._record(dict(receipt, issued=False, reason='every_escape_crosses_local_hits',
                              nearby_hits=len(near)))
            return None
        offset = current[:3, :3].T @ (best[1] * self.LOCKUP_ESCAPE_M)
        self._record(dict(receipt, issued=True, nearby_hits=len(near), end_clearance_m=best[0],
                          planner_direction=best[1].tolist(), camera_offset_m=offset.tolist()))
        if getattr(planner, '_committed_goal', None) is not None:
            planner._committed_goal = None
        return AgentAction.from_dict(dict(kind='trajectory', frame='camera', capture_mode='all',
            target=None, waypoints=[[float(offset[0]), float(offset[1]), float(offset[2]), 0., 0.]]))

    REENTRY_STREAK, REENTRY_STEP_M, REENTRY_RADIUS_M, REENTRY_BAND_M = 3, .5, 2., .3

    def _graph_reentry(self, evidence, pin, request, planner):
        """nearest_margin_v1: after REENTRY_STREAK goal catalogs found the camera outside the
        native free graph, step (<= REENTRY_STEP_M) toward the nearest observed margin-free
        cell within REENTRY_RADIUS_M in the camera's flight band, along a segment crossing no
        recent local hit cell (the platform's collision handling still applies)."""
        if (getattr(self, 'graph_reentry', 'none') != 'nearest_margin_v1'
                or getattr(self, '_graph_absent_streak', 0) < self.REENTRY_STREAK):
            return None
        from raum.planning.metrics import as_array
        receipt = dict(event='graph_reentry', request_id=request['request_id'], streak=self._graph_absent_streak)
        self._graph_absent_streak = 0
        try:
            fast = cpu_admission_evidence(evidence)
            voxel = fast.voxel_map
            margin = as_array(voxel.free_mask_w_margin).reshape(-1).astype(bool)
            centers = as_array(voxel.voxel_centers).reshape(-1, 3).astype(float)
        except Exception as error:
            self._record(dict(receipt, issued=False, reason='map_unavailable:' + type(error).__name__))
            return None
        current = validate_se3(evidence.gravity_transform) @ validate_se3(pin.pose_context['T_world_camera'])
        position = current[:3, 3]
        candidates = centers[margin]
        offsets = candidates - position
        near = (np.abs(offsets[:, 2]) <= self.REENTRY_BAND_M) & (np.linalg.norm(offsets, axis=1) <= self.REENTRY_RADIUS_M)
        if not near.any():
            self._record(dict(receipt, issued=False, reason='no_margin_free_cell_nearby'))
            return None
        order = np.argsort(np.linalg.norm(offsets[near], axis=1))
        grid = getattr(evidence, 'occupancy_grid', None)
        ledger = getattr(planner, '_local_obstacle_ledger', None)
        hits = set() if ledger is None else set(np.asarray(ledger.cell_ids, dtype=np.int64).tolist())
        for index in order[:16]:
            target = offsets[near][index]
            distance = float(np.linalg.norm(target))
            step = target / max(distance, 1e-9) * min(self.REENTRY_STEP_M, distance)
            if hits and grid is not None:
                origin = np.asarray(grid['bounds'][0], float)
                size = np.broadcast_to(np.asarray(grid['effective_size_m'], float), (3,))
                dim = tuple(int(x) for x in grid['dimensions'])
                samples = position + step * np.linspace(.1, 1., 10)[:, None]
                keys = np.floor((samples - origin) / size).astype(np.int64)
                if np.any(keys < 0) or np.any(keys >= np.asarray(dim)):
                    continue
                if hits & set(np.ravel_multi_index(keys.T, dim).tolist()):
                    continue
            offset = current[:3, :3].T @ step
            self._record(dict(receipt, issued=True, target_distance_m=distance, planner_step=step.tolist(),
                              camera_offset_m=offset.tolist(), candidates=int(near.sum())))
            return AgentAction.from_dict(dict(kind='trajectory', frame='camera', capture_mode='all',
                target=None, waypoints=[[float(offset[0]), float(offset[1]), float(offset[2]), 0., 0.]]))
        self._record(dict(receipt, issued=False, reason='every_reentry_crosses_local_hits', candidates=int(near.sum())))
        return None

    def on_action_feedback(self, feedback):
        super().on_action_feedback(feedback)
        horizon = getattr(self, '_command_horizon', None)
        if horizon is not None and isinstance(feedback, dict):
            event = None
            if feedback.get('event') == 'command_rejected' and feedback.get('reason') == 'collision_proposal_refused':
                event = horizon.refused(feedback.get('request_id'), feedback.get('episode_time_s', 0.))
            elif (feedback.get('event') == 'command_started'
                  and feedback.get('request_id') in getattr(self, '_motion_plans', {})):
                event = horizon.started(feedback.get('request_id'), feedback.get('episode_time_s', 0.))
            if event is not None:
                self._record(event)
        if (getattr(self, 'goal_refusal_memory', 'none') == 'recent_refusal_v1'
                and isinstance(feedback, dict) and feedback.get('event') == 'command_rejected'
                and feedback.get('reason') == 'collision_proposal_refused'):
            from raum.planning.goal_refusals import make_refusal_record, MAX_RECORDS, TTL_S
            issued = self._room_issued.get(feedback['request_id'])
            basis = None if issued is None else issued['row'].get('refusal_memory_basis')
            if basis is not None:
                blob = make_refusal_record(basis['basis'], basis['start_pose'], basis['target_pose'],
                    issued['source_ref'], basis['dependency_identity'], feedback['episode_time_s'])
                if blob is not None:
                    now_s = feedback['episode_time_s']
                    with self.condition:
                        previous = tuple(r for r in self._goal_refusals
                            if 0 <= now_s-json.loads(r)['time_s'] < TTL_S)
                        self._goal_refusals = (previous + (blob,))[-MAX_RECORDS:]
                    self._record(dict(event='goal_refusal_recorded', request_id=feedback['request_id'],
                        episode_time_s=now_s, active_records=len(self._goal_refusals),
                        scope='generic_execution_refusal_not_obstacle_classification'))
        if (getattr(self, 'stop_memory', 'none') != 'none' and isinstance(feedback, dict)
                and feedback.get('event') == 'command_completed' and feedback.get('reason') == 'lookahead_stop'):
            self._record_stop_memory(feedback)   # before the plan's entry is released below
        if isinstance(feedback, dict) and feedback.get('event') == 'command_completed' \
                and getattr(self, 'contact_recovery', 'none') != 'none':
            direction = self._issued_direction.pop(feedback.get('request_id'), None)
            if feedback.get('reason') == 'partial_collision' and direction is not None:
                self._contact_streak, self._contact_direction = self._contact_streak + 1, direction
            elif direction is not None:
                self._contact_streak = 0
        if getattr(self, 'turn_hold', 'recovery_only_v0') == 'own_motion_v2' and isinstance(feedback, dict):
            self._track_own_motion(feedback)
        plan = getattr(self, '_motion_plans', {}).get(feedback['request_id']) if isinstance(feedback, dict) else None
        reactive = getattr(self, '_reactive', None)
        if plan is not None and feedback['event'] == 'command_started':
            previous = getattr(self, '_motion_current', None)
            if reactive is not None and previous is not None and previous.get('request_id') not in (None, feedback['request_id']):
                reactive.plan_ended(previous['request_id'], end_s=feedback['episode_time_s'] - previous['started_s'],
                                    cause='superseded')
            plan['started_s'] = feedback['episode_time_s']
            self._motion_current = plan
            if getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1':
                self._motion_current_request_id = feedback['request_id']
            intent = getattr(self, '_intent', None)
            if intent is not None and intent.get('started_s') is None and plan.get('intent_id') == intent['request_id']:
                intent['started_s'] = feedback['episode_time_s']
            self._motion_latency.append(plan['started_s'] - (plan['created'] - self.context['epoch_monotonic_s']))
            if reactive is not None:
                reactive.plan_started(feedback['request_id'], plan, plan['started_s'])
        elif plan is not None and feedback['event'] in ('command_completed', 'command_expired', 'command_rejected'):
            self._motion_plans.pop(feedback['request_id'], None)
            if reactive is not None and plan.get('started_s') is not None:
                reactive.plan_ended(feedback['request_id'], end_s=feedback['episode_time_s'] - plan['started_s'],
                                    cause=feedback['event'])
            own = getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'own_progress_v1'
            # own_progress_v1 reads no feedback reason: only the method's own non-progress check ends an intent early
            early = (not own and (feedback['event'] == 'command_rejected'
                     or (feedback['event'] == 'command_completed' and feedback.get('reason') is not None)
                     or (feedback['event'] == 'command_expired' and feedback.get('reason') != 'superseded')))
            intent = getattr(self, '_intent', None)
            if early and intent is not None and plan.get('intent_id') == intent['request_id']:
                # receding_v1: the platform ended a prefix early (stop, truncation): the intent no longer describes
                # where the vehicle is or what is safe; the next decision asks the planner.
                self._intent = None
                self._record(dict(event='executor_intent_ended', request_id=feedback['request_id'],
                                  intent_id=intent['request_id'], feedback_event=feedback['event'],
                                  reason=feedback.get('reason'), episode_time_s=feedback['episode_time_s']))
            if (getattr(self, 'plan_terminal_policy', 'nominal_clock_v0') == 'feedback_end_v1' and early
                    and (getattr(self, '_motion_current', None) is plan
                         or (getattr(self, '_motion_current', None) or {}).get('request_id') == feedback['request_id'])):
                self._motion_current = None
                self._record(dict(event='motion_plan_ended', request_id=feedback['request_id'],
                                  feedback_event=feedback['event'], reason=feedback.get('reason'),
                                  episode_time_s=feedback['episode_time_s'], policy=self.plan_terminal_policy))
            if (own and feedback['event'] == 'command_completed'
                    and (getattr(self, '_motion_current', None) is plan
                         or getattr(self, '_motion_current_request_id', None) == feedback['request_id'])):
                # own_progress_v1: the command's completion (whatever its reason, which is never read) ends the plan;
                # the next route starts from the method's own estimate.
                self._motion_current = None
                self._record(dict(event='motion_plan_ended', request_id=feedback['request_id'],
                                  feedback_event=feedback['event'], episode_time_s=feedback['episode_time_s'],
                                  policy=self.plan_terminal_policy))
                if getattr(self, 'goal_set_aside', 'none') != 'none':
                    # goal_set_aside own_end_v1: judged from the own pose after the end (never from the reason)
                    self._own_end_noted(feedback['request_id'], plan, feedback['episode_time_s'], 'command_completed')
            if (own and getattr(self, 'unstarted_plan_end', 'none') == 'own_v1' and plan.get('started_s') is None
                    and feedback['event'] == 'command_rejected'):
                # unstarted_plan_end own_v1: the plan's command ended before it started; an own end at that time,
                # judged from the own pose after it (the event says when, never why)
                self._own_end_noted(feedback['request_id'], plan, feedback['episode_time_s'], 'command_unstarted')
        elif plan is None and isinstance(feedback, dict) and feedback['event'] == 'command_started' \
                and getattr(self, '_motion_current', None) is not None:
            kind = getattr(self, '_nonplan_motion_requests', {}).pop(feedback['request_id'], None)
            if kind is not None:
                # invalidate_nonplan_v1: a non-plan motion command moved the vehicle away from the plan's pose.
                if reactive is not None and self._motion_current.get('request_id') is not None:
                    reactive.plan_ended(self._motion_current['request_id'], cause='nonplan_motion',
                                        end_s=feedback['episode_time_s'] - self._motion_current['started_s'])
                self._motion_current = None
                self._intent = None
                self._record(dict(event='motion_state_invalidated', request_id=feedback['request_id'],
                                  policy=self.takeover_motion_policy, command_kind=kind,
                                  episode_time_s=feedback['episode_time_s']))
            else:
                # Another command (hover) interrupted the plan: the vehicle holds the plan's pose there.
                current = self._motion_current
                held = feedback['episode_time_s'] - current['started_s']
                self._motion_current = dict(current, end_s=min(held, current.get('end_s', held)))
                if reactive is not None and current.get('request_id') is not None and current.get('end_s') is None:
                    reactive.plan_ended(current['request_id'], end_s=self._motion_current['end_s'], cause='hover_hold')
        if self.goal_production_policy == 'ready_state_v1':
            if len(self._room_completed_commands) == self._goal_feedback_generation:
                return
            # The authenticated feedback owner is the only history writer.
            # Bytes/tuple form an immutable snapshot for the perception reader.
            frozen = self._goal_feedback + tuple(json.dumps(command, sort_keys=True, allow_nan=False).encode()
                for command in self._room_completed_commands[self._goal_feedback_generation:])
            with self.condition:
                self._goal_feedback = frozen
                self._goal_feedback_generation = len(frozen)

    def _room_command_completed(self, completed, row):
        # The verified completion is delivered on the next immutable goal job.
        # Only its slow owner can update policy history; rejected jobs roll back.
        if len(self._room_completed_commands) >= 1024:
            raise RuntimeError('bounded authenticated goal feedback history exhausted')
        completed['_goal_choice'] = copy.deepcopy(row)
        completed['proposal_id'] = row.get('proposal_id')
        if row.get('policy_credit_eligible') is False:
            completed['policy_credit_eligible'] = False
            completed['policy_credit_reason'] = row.get('policy_credit_reason','historical_goal_without_current_region_identity')
            completed['goal_dependency_identity'] = copy.deepcopy(row['goal_dependency_identity'])
            completed['admission_dependency_identity'] = copy.deepcopy(row['admission_dependency_identity'])

    def _finalize_goal_job(self, job, accepted):
        if self._goal_slow_planner is not None:
            with self.condition:
                if accepted:
                    self._check_goal_context(job.dependency_identity)
                self._goal_slow_planner.finish_goal_catalog(commit=accepted)

    def _close_goal_owner(self):
        if self._goal_slow_planner is not None:
            self._goal_slow_planner.finish_goal_catalog(commit=False)
            self._goal_slow_planner.close()
            self._goal_slow_planner = None

    def cancel_streaming(self, reason='runtime close', *, deadline_monotonic_s=None):
        self._stop_goal_admission(reason)
        if getattr(self, '_reactive', None) is not None:
            self._reactive.cancel(reason)
        return super().cancel_streaming(reason, deadline_monotonic_s=deadline_monotonic_s)

    def _stop_goal_admission(self, reason):
        if self.goal_production_policy == 'rpc_v1':
            self._goal_worker.stop_admission()
            return
        with self._goal_worker.condition:
            pending = self._goal_worker.pending
            self._goal_worker.stop_admission()
        if pending is not None:
            self._record(dict(event='goal_producer_pending_cancelled', production_policy='ready_state_v1',
                job_id=pending.job_id, reason=reason))

    def close_planning(self):
        deadline = self._owner_cleanup_deadline('goal_planner')
        try:
            if self.goal_production_policy == 'ready_state_v1':
                self._stop_goal_admission('planning close')
            receipt = self._goal_worker.close(deadline)
            self._record(dict(event='goal_owner_closed', **receipt))
        finally:
            if getattr(self, '_reactive', None) is not None:
                self._reactive.close(max(deadline, time.monotonic() + 10.))
            super().close_planning()
