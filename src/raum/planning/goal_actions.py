"""Explicit goal/action split variant using the existing native room operands.

Goal jobs have their own computation deadline and no movement authority. Only
fresh admission constructs a route/action under an original controller request.
The parent owns immutable batch transport and authentic controller feedback.
"""
import copy
import hashlib
import json
import math
import time
from collections.abc import Mapping

import numpy as np

from raum.planning import metrics as METRICS
from raum.planning import regions as REGIONS
from raum.planning.evidence import validate_se3
from raum.planning.goal_protocol import GOAL_MAP_POLICIES, goal_identity_compatible
from raum.planning.room_planner import (
    ROOM_SCHEDULERS, RoomOnlinePolicy, _LocalObstacleRejected, _native_neighbors,
    bind_place_ownership, current_place_ownership, observed_navigation,
)
from raum.planning.route_repair import ROUTE_REPAIRS
from raum.planning.route_rules import ROUTE_RULES
from raum.planning.routes import (
    TRAVEL_SWEEP_WAVELENGTH_M, exact_route_components, route_duration, stop_pan_components, travel_sweep,
)


POLICY_FIELDS = ('_regions', '_scheduler', '_anchor_state', '_aliases',
    '_seen_observation_sources', '_consumed_commands', '_source_history',
    '_choice_history', '_last_gravity_transform', '_applied_identity_resets',
    '_revision_quarantine', '_room_ledger', '_room_focus')
CLASS_ORDER = dict(static=0, frontier=1, debt=2, discovery=3)
# Goal class precedence before gain. explore_first_v1 puts unseen-direction
# (frontier) and unvisited-region (discovery) goals ahead of re-viewing observed
# surface (static) and debt returns.
CLASS_ORDERS = dict(static_first_v1=CLASS_ORDER,
    explore_first_v1=dict(frontier=0, discovery=1, static=2, debt=3))
GOAL_TABOO_M, GOAL_TABOO_COUNT, GOAL_TABOO_S = .4, 2, 60.
# keep_route_v1: re-planning toward the same target keeps the remaining previous route while it
# stays feasible and at most this much longer than the new one (no flips around an obstacle).
ROUTE_KEEP_TARGET_M, ROUTE_KEEP_RATIO, ROUTE_KEEP_SLACK_M = .3, 1.3, .3
GOAL_REACHED_M = .5  # global goals: commitment ends within this distance
GOAL_SWITCH_RATIO = 1.5  # a new goal must score this much higher to replace the committed one
# commitment_switch (2026-11-07, apartment_1 d0: 44 of 52 admitted cross-room goals were replaced before arrival by
# fresh current-room goals carrying the ROOM_FOCUS gain): arrival_v1 skips the GOAL_SWITCH_RATIO replacement while
# the committed goal's persistent room (row field ``room``, room_segmentation column_stack_v1) differs from the
# current room; reached / refusal-memory / replan_v1 / contact paths release the goal as before.
COMMITMENT_SWITCHES = ('ratio_v1', 'arrival_v1', 'reached_v1')
# commitment_grace_s: under arrival_v1 a committed cross-room goal whose own route is refused (door
# approaches: body_sweep_floor, native graph unreachable) stays committed, with no new goal, for up to this long
# since the first refusal before it is released (replan_v1's 2 s hold released 21-27 cross-room goals per flight).
COMMITMENT_GRACE_S = 10.
# commitment_release (stalls came from the commitment hold): under
# none the arrival_v1 grace clock restarts at every feasible admission of the committed goal and on its own expiry, so a
# replan_v1 hold still true on the expiring decision keeps the commitment and the next refusal starts a fresh grace
# (stalls of 34-53 s, every arm). single_clock_v1: one release clock per commitment, started at its first refused
# admission (the admission refusal or the final check of the kept route). It keeps running through feasible admissions
# of the committed goal (a one-decision feasible flip changes nothing) and is reset only when the commitment ends
# (reached, released, withheld, replaced by another goal) or once the committed goal has been admitted (final check
# passed) at every admission for at least commitment_grace_s since the first such admission after its last refusal. A
# refused admission with the clock at or past commitment_grace_s releases the commitment whatever replan_v1's hold says
# and the admission proceeds to the feasible candidates; before that the rules are arrival_v1's (kept while the
# committed goal's room differs from the current one, else while the replan_v1 hold lasts). Needs arrival_v1.
COMMITMENT_RELEASES = ('none', 'single_clock_v1')
# commitment_hold (measured: 7-15 holds and 20-47 s per flight spent in idle turns while another
# row was feasible at 80-95 % of the hold decisions; the committed goal became admissible again in 0-2 holds per
# flight): stop_v1 keeps the commitment with no new goal while the replan_v1 hold or the arrival_v1 grace lasts (the
# vehicle stops; today's behaviour). feasible_first_v1 holds only when no other row is feasible: a refused commitment
# is released at that decision when the admission found a feasible row, which is flown. Needs single_clock_v1.
# feasible_first_same_room_v1 does that only for the replan_v1 hold (the committed goal is in the current room or its
# room is unknown); the arrival_v1 grace of a goal in another room is kept (waiting at a door has a purpose: with
# feasible_first_v1 the apartment_1 D0 flights travelled 56-68 m and covered 81.5-83.6 % against 88.4-89.9 %, the
# vehicle turning back into its room at the first refused door approach).
COMMITMENT_HOLDS = ('stop_v1', 'feasible_first_v1', 'feasible_first_same_room_v1')
ROOM_OPTION_DEFAULTS = dict(room_segmentation='camera_band_v1', room_scheduler='none', room_leave_need=50,
                            room_focus_gain=5., room_done_multiplier=1., commitment_switch='ratio_v1',
                            room_stall_s=30., room_stall_drop=None, commitment_grace_s=COMMITMENT_GRACE_S,
                            frontier_reach_m=2., frontier_focus_m=1.,
                            # admission options of the evidence-grid body sweep (2026-11-09 rule study); forwarded
                            # with the room options because they travel the same way (non-default values only)
                            body_sweep_margin_m=.05, fast_free_backoff_m=None, command_cap_s=None,
                            commitment_release='none', commitment_hold='stop_v1',
                            # admission_escape (ADMISSION_ESCAPES): what a command may do whose start sample already
                            # lies inside the swept radius of occupied evidence
                            admission_escape='none',
                            # route_repair (planning/route_repair.ROUTE_REPAIRS): what the swept admission does with a
                            # route that is first blocked part-way
                            route_repair='none_v1',
                            # route_rules (planning/route_rules.ROUTE_RULES): the rules of the admission's route search
                            route_rules='none_v1')
# admission_escape: none (flown: a start sample inside the swept radius refuses every command at sample 0, the vehicle
# is trapped in its own evidence until the cells change); leave_v1: such a command may leave (EvidenceGrid.
# sweep_leaving: clearance from the occupied cells never below its value at the start and not decreasing, clear at the
# flown radius within LEAVE_MAX_M, the flown rule from there on); the execution monitor reads the same rule.
ADMISSION_ESCAPES = ('none', 'leave_v1')
# route_repair: none_v1 (a route whose swept command is first blocked
# part-way is cut short of the block, or refused); local_v1: the blocked span is replaced by a detour on the evidence
# grid's own cells and the spliced command is issued when it passes further than the plain cut (planning/
# route_repair.py, room_planner._route_repair); local_continuous_v1: local_v1, and on the host a monitor conflict far
# enough ahead is answered by planning in the same decision instead of a brake (policy/goal_actions.py). The values
# are ROUTE_REPAIRS (imported above).
# route_rules: none_v1 (the route is searched on the 0.2 m free-voxel graph and the
# timed command is then swept on the evidence grid: two rules); check_v1: the search applies the sweep's own test (a
# graph cell is usable only if the sweep's point test passes at its centre, the route starts at the command's start
# over a tested first leg, the found route is tested and re-searched until it passes: planning/route_rules.py). The
# sweep of the timed command, its cut and route_repair are unchanged and independent of this option. check_v2:
# check_v1, and the search prefers cells with room beyond the swept radius (route_rules.NEAR_COST / MID_COST).


def room_option_kwargs(owner):
    """The room segmentation / scheduler / commitment-switch options an owner holds at non-default values, as
    GoalActionPlanner keyword arguments (nothing under the defaults: construction is then exactly as before)."""
    return {name: getattr(owner, name) for name, default in ROOM_OPTION_DEFAULTS.items()
            if getattr(owner, name, default) != default}


def focus_rows_first(goals):
    """room_scheduler need_v2: the goals in the scheduler's focus (row field room_focus) first, then the others, each
    part in its given order (a stable partition; the scheduler picks where, the catalog score picks the view there)."""
    return [goal for goal in goals if goal.get('room_focus')] + [goal for goal in goals if not goal.get('room_focus')]


def validate_room_options(room_segmentation, room_scheduler, room_leave_need, room_focus_gain, room_done_multiplier,
                          commitment_switch, body_sweep_margin_m=.05, fast_free_backoff_m=None, command_cap_s=None,
                          room_stall_s=30., room_stall_drop=None, commitment_grace_s=COMMITMENT_GRACE_S,
                          frontier_reach_m=2., frontier_focus_m=1., commitment_release='none',
                          commitment_hold='stop_v1', admission_escape='none', route_repair='none_v1',
                          route_rules='none_v1'):
    """Validated, normalized room options and the body-sweep admission options (ValueError names the allowed set).
    body_sweep_margin_m: margin beyond the declared body radius in the evidence-grid sweep; fast_free_backoff_m: the
    fast lane's free samples stop this far short of its measured depth (None = one cell); command_cap_s: the
    admission cuts a command at this duration (None = no cap); commitment_release: COMMITMENT_RELEASES;
    admission_escape: ADMISSION_ESCAPES; route_repair: ROUTE_REPAIRS; route_rules: ROUTE_RULES."""
    from raum.planning.rooms import ROOM_SEGMENTATIONS
    admission = {}
    if not isinstance(admission_escape, str) or admission_escape not in ADMISSION_ESCAPES:
        raise ValueError('admission_escape must be one of ' + ', '.join(ADMISSION_ESCAPES))
    admission['admission_escape'] = admission_escape
    if not isinstance(route_repair, str) or route_repair not in ROUTE_REPAIRS:
        raise ValueError('route_repair must be one of ' + ', '.join(ROUTE_REPAIRS))
    admission['route_repair'] = route_repair
    if not isinstance(route_rules, str) or route_rules not in ROUTE_RULES:
        raise ValueError('route_rules must be one of ' + ', '.join(ROUTE_RULES))
    admission['route_rules'] = route_rules
    for name, value, low in (('body_sweep_margin_m', body_sweep_margin_m, 0.), ('fast_free_backoff_m', fast_free_backoff_m, 0.),
                             ('command_cap_s', command_cap_s, .5)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not np.isfinite(value) or value < low):
            raise ValueError('%s must be a finite number >= %g' % (name, low))
        admission[name] = None if value is None else float(value)
    if admission['body_sweep_margin_m'] is None:
        raise ValueError('body_sweep_margin_m must be a number')
    if room_segmentation not in ROOM_SEGMENTATIONS:
        raise ValueError('room_segmentation must be one of ' + ', '.join(ROOM_SEGMENTATIONS))
    if room_scheduler not in ROOM_SCHEDULERS:
        raise ValueError('room_scheduler must be one of ' + ', '.join(ROOM_SCHEDULERS))
    if commitment_switch not in COMMITMENT_SWITCHES:
        raise ValueError('commitment_switch must be one of ' + ', '.join(COMMITMENT_SWITCHES))
    def number(value, name, low):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < low:
            raise ValueError('%s must be a finite number >= %g' % (name, low))
        return float(value)
    result = dict(room_segmentation=room_segmentation, room_scheduler=room_scheduler, commitment_switch=commitment_switch,
                  room_leave_need=number(room_leave_need, 'room_leave_need', 0.),
                  room_focus_gain=number(room_focus_gain, 'room_focus_gain', 0.),
                  room_done_multiplier=number(room_done_multiplier, 'room_done_multiplier', 0.))
    if result['room_focus_gain'] <= 0.:
        raise ValueError('room_focus_gain must be positive')
    if (room_scheduler != 'none' or commitment_switch == 'arrival_v1') and room_segmentation == 'camera_band_v1':
        raise ValueError('room_scheduler and commitment_switch arrival_v1 need persistent room ids: room_segmentation column_stack_v1 or column_stack_v2')
    result['room_stall_s'] = number(room_stall_s, 'room_stall_s', 0.)
    if result['room_stall_s'] <= 0.:
        raise ValueError('room_stall_s must be positive')
    result['room_stall_drop'] = None if room_stall_drop is None else number(room_stall_drop, 'room_stall_drop', 0.)
    result['commitment_grace_s'] = number(commitment_grace_s, 'commitment_grace_s', 0.)
    if commitment_release not in COMMITMENT_RELEASES:
        raise ValueError('commitment_release must be one of ' + ', '.join(COMMITMENT_RELEASES))
    if commitment_release != 'none' and commitment_switch != 'arrival_v1':
        raise ValueError('commitment_release single_clock_v1 releases the arrival_v1 grace: it needs commitment_switch arrival_v1')
    result['commitment_release'] = commitment_release
    if commitment_hold not in COMMITMENT_HOLDS:
        raise ValueError('commitment_hold must be one of ' + ', '.join(COMMITMENT_HOLDS))
    if commitment_hold != 'stop_v1' and commitment_release != 'single_clock_v1':
        raise ValueError('commitment_hold %s ends a single_clock_v1 hold: it needs commitment_release single_clock_v1' % commitment_hold)
    result['commitment_hold'] = commitment_hold
    for name, value in (('frontier_reach_m', frontier_reach_m), ('frontier_focus_m', frontier_focus_m)):
        result[name] = number(value, name, 0.)
        if result[name] <= 0.:
            raise ValueError(name + ' must be positive')
    result.update(admission)
    return result
# commitment_policy replan_v1: a committed goal refused at admission is re-planned before it is
# dropped: the same goal with the clearance-cost search, then up to COMMIT_NEARBY catalog goals within COMMIT_NEARBY_M
# of it, then a hold (no new goal, the vehicle stops) of at most COMMIT_HOLD_S.
COMMIT_NEARBY_M, COMMIT_NEARBY, COMMIT_HOLD_S = 1., 2, 2.
COMMITMENT_POLICIES = ('none', 'replan_v1')
VIEW_SWEEPS = ('none', 'stop_pan_v1', 'travel_sweep_v1')
# Camera yaw along exact routes (planning/route_headings.py): slerp_v1 keeps wp2path's slerp of the
# current and goal views; lookahead_v1 faces the path ahead; gain_lookahead_v1 also turns toward
# unexplored space not yet credited along the route (w_ahead 0.5); observe_safe_v1 (2026-11-05) chooses yaw and
# pitch toward voxels the coverage metric still counts as unobserved (unexplored + surfaces never seen within the
# observed range) while the travel direction stays inside the field of view (route_headings.plan_observe_headings).
ROUTE_HEADINGS = dict(slerp_v1=None, lookahead_v1=1., gain_lookahead_v1=.5, observe_safe_v1=.5)
# joint_path_v1: like compare3_v1 (up to three feasible routes), ranked by the joint gain of the goal
# view and the views on the way, (goal gain + EXPLORE_WEIGHT * path voxels) / (1 + duration): the
# goal gain is R3CON's panoramic utility, explore_weight x visible unexplored voxels + renderability
# deficit, and path voxels are the unexplored voxels the route's headings newly see (union).
GOAL_ADMISSION_POLICIES = ('compare3_v1', 'first_feasible_v1', 'joint_path_v1')
EXPLORE_WEIGHT = 1000.  # R3CON config/planner/confidence_pano.yaml explore_weight
# Admission path search: native_v1 is R3CON's Python A* per candidate; compiled_dijkstra_v1 runs one
# scipy Dijkstra on the same 26-connected traversable graph for all candidates (planning/grid_paths.py).
# compiled_local_v1 (2026-11-05) is compiled_dijkstra_v1 on that graph without the local obstacle ledger's current
# hit cells (_without_local_hits): routes are planned around the surfaces the route check refuses.
PATH_SEARCHES = ('native_v1', 'compiled_dijkstra_v1', 'compiled_local_v1')
# Goal catalog order: gain_v1 (R3CON utility alone); joint_path_v1 re-ranks the top goals by the joint
# gain of their goal view and the views on the way, (gain + EXPLORE_WEIGHT * path voxels) / (1 +
# route duration), routes and headings planned from the catalog's pose in the goal process, so the
# decision admits one route (first_feasible_v1) instead of scoring several.
CATALOG_RANKINGS = ('gain_v1', 'joint_path_v1')
CATALOG_JOINT_TOP = 6


ROUTE_CLEARANCE_M, ROUTE_CLEARANCE_GAIN = .6, 3.


class ClearanceGraph:
    """Read-through view of R3CON's dense free graph with clearance-weighted edges.

    weight * (1 + gain * max(0, c0 - clearance) / c0), clearance = the smaller distance
    of the two cells to the nearest native occupied cell. Weights only grow, so the
    native Euclidean A* heuristic stays admissible; the free graph itself is unchanged.
    """
    def __init__(self, graph, clearance, c0=ROUTE_CLEARANCE_M, gain=ROUTE_CLEARANCE_GAIN):
        self._graph, self._clearance, self._c0, self._gain = graph, clearance, c0, gain

    def __iter__(self):
        return iter(self._graph)

    def __contains__(self, node):
        return node in self._graph

    def __len__(self):
        return len(self._graph)

    def __getitem__(self, node):
        c, c0 = self._clearance, self._c0
        return [(neighbor, weight * (1. + self._gain * max(0., c0 - min(c[node], c[neighbor])) / c0))
                for neighbor, weight in self._graph[node]]


def clearance_grid(occupied, dim, size):
    """Metres from each cell centre to the nearest occupied cell's boundary."""
    from scipy.ndimage import distance_transform_edt
    occupied = np.asarray(occupied, bool).reshape(tuple(int(x) for x in dim))
    size = np.broadcast_to(np.asarray(size, float).reshape(-1), (3,))
    if not occupied.any():
        return np.full(occupied.shape, np.inf)
    return np.maximum(distance_transform_edt(~occupied, sampling=size) - size.min() / 2, 0.)


class GoalUnavailable(ValueError):
    """Expected expiry, dependency invalidation or unqualified supply refusal."""


def _canonical(value):
    return json.dumps(METRICS.serial(value), sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode()


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid goal/action ' + name)
    return float(value)


def ranked_goals(rows, *, static_status='active', eligible_debts=(), by_gain_only=False, class_order=CLASS_ORDER):
    """Pure native gains rank goals; no route/time/feasibility is invented."""
    result = []
    for raw in rows:
        row = dict(raw)
        kind = row.get('priority_class')
        if kind not in CLASS_ORDER:
            raise ValueError('unknown goal priority class')
        if any(key in row for key in ('action', 'feasible', 'full_execution_s', 'native_path_se3')):
            raise ValueError('goal contains executable route authority')
        validate_se3(row['target_pose_c2w_cv'])
        gain = _number(row.get('gain'), 'native gain')
        if gain <= 0 or kind in ('static', 'frontier') and static_status != 'active':
            continue
        if kind == 'debt' and (row.get('anchor_id') not in eligible_debts or row.get('visited') is not True):
            continue
        row['goal_id'] = hashlib.sha256(_canonical(row)).hexdigest()
        result.append(row)
    return sorted(result, key=lambda r: (0 if by_gain_only else class_order[r['priority_class']], -r['gain'],
        int(r['position_id']), int(r['heading_id']), r['goal_id']))


def _score_lifetime(value):
    if type(value) not in (int,float) or not math.isfinite(value) or not 2. <= value <= 8.:
        raise ValueError('goal_score_lifetime_s must be finite numeric within [2,8]')
    return float(value)


def admission_score(row, duration, policy):
    """Score fields of a feasible admission row: gain / (1 + duration), or with joint_path_v1 the
    joint gain of the goal view and the views on the way (path voxels in R3CON's explore units)."""
    score = float(row['gain']) / (1. + duration)
    if policy != 'joint_path_v1':
        return dict(score=score)
    path = int(((row.get('projection') or {}).get('route_heading') or {}).get('credited_voxels', 0))
    return dict(score=(float(row['gain']) + EXPLORE_WEIGHT * path) / (1. + duration),
                goal_only_score=score, path_gain_voxels=path)


def validate_goal_batch(batch, identity, gravity_transform, now_monotonic_s, *, map_policy='exact_map_v1', goal_score_lifetime_s=2.):
    """Validate original lifetime/basis and the explicit map-consumption policy."""
    if not isinstance(batch, Mapping) or batch.get('proposal_grants_action_authority') is not False:
        raise ValueError('missing nonauthoritative goal batch')
    if not isinstance(batch.get('proposal_id'), str) or not batch['proposal_id']:
        raise ValueError('missing proposal identity')
    lifetime=_score_lifetime(goal_score_lifetime_s)
    if lifetime!=2. and map_policy!='historical_score_v1':
        raise ValueError('nondefault goal score lifetime requires historical_score_v1')
    if lifetime!=2. and 'goal_score_lifetime_s' not in batch:
        raise GoalUnavailable('undeclared_goal_score_lifetime')
    if 'goal_score_lifetime_s' in batch and _score_lifetime(batch['goal_score_lifetime_s'])!=lifetime:
        raise GoalUnavailable('goal_score_lifetime_mismatch')
    completed = _number(batch.get('completed_monotonic_s'), 'proposal completion')
    expires = _number(batch.get('expires_monotonic_s'), 'proposal expiry')
    if not completed <= now_monotonic_s < expires <= completed + lifetime:
        raise GoalUnavailable('expired_future_or_extended_goal_batch')
    if (not goal_identity_compatible(batch.get('dependency_identity'), identity, map_policy=map_policy)
            or map_policy == 'exact_map_v1' and _canonical(batch.get('dependency_identity')) != _canonical(identity)):
        raise GoalUnavailable('goal_dependency_identity_changed')
    if not np.array_equal(validate_se3(batch['gravity_transform']), validate_se3(gravity_transform)):
        raise GoalUnavailable('goal_gravity_basis_changed')
    if not batch.get('qualification', {}).get('admitted'):
        raise GoalUnavailable('unqualified_goal_batch')
    goals = batch.get('goals')
    if not isinstance(goals, (list, tuple)) or len(goals) > 48:
        raise ValueError('unbounded_or_missing_goals')
    for goal in goals:
        if any(key in goal for key in ('action', 'feasible', 'full_execution_s')):
            raise ValueError('goal_contains_old_action')
        validate_se3(goal['target_pose_c2w_cv'])
    return goals


# route_start: where a from-rest route starts when its direct chord fails the free check.
ROUTE_STARTS = ('estimate_v0', 'cell_centre_v1')


class GoalActionPlanner(RoomOnlinePolicy):
    """Each instance has one owner and private native planner/evidence wrappers."""

    def _require_body_sweep_switches(self):
        """Recipe-level check, called by the agent constructor on the recipe's options (policy/goal_actions.py):
        admission_escape is a rule of the body_sweep_v1 admission (the execution monitor follows it); in a recipe
        with another local_safety_source it would be a silent no-op, so such a recipe is refused. Not called by this
        planner's own constructor: the option travels with the room options to every planner instance, and the
        goal-catalog planner (policy/goal_actions._compute_goal_job) is built without local_safety_source
        (ledger_v1) by design, so a constructor-side check would fail every goal job. route_repair acts inside the
        same admission and is refused the same way; route_rules gives the route search that admission's test."""
        escape = getattr(self, 'admission_escape', 'none')
        repair = getattr(self, 'route_repair', 'none_v1')
        rules = getattr(self, 'route_rules', 'none_v1')
        if getattr(self, 'local_safety_source', 'ledger_v1') == 'body_sweep_v1':
            return
        if rules != 'none_v1':
            raise ValueError('route_rules %s needs local_safety_source body_sweep_v1' % rules)
        if escape != 'none':
            raise ValueError('admission_escape %s needs local_safety_source body_sweep_v1' % escape)
        if repair != 'none_v1':
            raise ValueError('route_repair %s needs local_safety_source body_sweep_v1' % repair)

    def __init__(self, *args, goal_map_policy='exact_map_v1', pose_source_age_policy='bounded_v1',
                 goal_candidates='room', explore_voxels='all_unexplored', observed_range_m=6., ceiling_estimate='median_v1',
                 sweep_at_stop=False, surface_gap='range_v1', commitment_policy='none',
                 local_safety_scope='route', local_body_clearance='none', local_conflict_response='refuse',
                 local_safety_source='ledger_v1',
                 observe_pitch_policy='band_v1', observe_pause_policy='every_v1', goal_heights='two_v1',
                 low_view_height_m=.5, proposal_fill='outside_v1', admission_candidates=3, max_camera_pitch_deg=35., goal_commitment=False,
                 goal_class_order='static_first_v1', route_clearance='none', frontier_proposals='nearest_v1',
                 goal_taboo='none', camera_pitch_range_deg=None, route_memory='none', near_view='none',
                 goal_proposals='farthest_v1', goal_ranking='gain_v1', global_room_focus='legacy5_v1',
                 goal_admission_policy='compare3_v1', start_allowance_policy='native_v1', goal_score_lifetime_s=2.,
                 view_sweep='none', view_sweep_deg=30., route_heading='slerp_v1', path_search='native_v1',
                 catalog_ranking='gain_v1', uncertified_start='refuse_v0', takeover_turn='moving_v0',
                 route_free_check='graph_v0', route_centring='none', rest_clearance='none', route_start='estimate_v0',
                 room_segmentation='camera_band_v1', room_scheduler='none', room_leave_need=50, room_focus_gain=5.,
                 room_done_multiplier=1., commitment_switch='ratio_v1',
                 body_sweep_margin_m=.05, fast_free_backoff_m=None, command_cap_s=None,
                 room_stall_s=30., room_stall_drop=None, commitment_grace_s=COMMITMENT_GRACE_S,
                 frontier_reach_m=2., frontier_focus_m=1., commitment_release='none', commitment_hold='stop_v1',
                 admission_escape='none', route_repair='none_v1', route_rules='none_v1',
                 **kwargs):
        # room_segmentation / room_scheduler / commitment_switch (2026-11-07; rooms.py, room_planner.ROOM_SCHEDULERS,
        # COMMITMENT_SWITCHES): persistent rooms, the need-driven focus room and arrival-held cross-room commitments;
        # commitment_release (COMMITMENT_RELEASES): when such a commitment whose route is refused is released.
        rooms = validate_room_options(room_segmentation, room_scheduler, room_leave_need, room_focus_gain,
                                      room_done_multiplier, commitment_switch, body_sweep_margin_m, fast_free_backoff_m,
                                      command_cap_s, room_stall_s, room_stall_drop, commitment_grace_s,
                                      frontier_reach_m, frontier_focus_m, commitment_release=commitment_release,
                                      commitment_hold=commitment_hold, admission_escape=admission_escape,
                                      route_repair=route_repair, route_rules=route_rules)
        if rooms['room_scheduler'] != 'none' and (goal_candidates != 'global' or global_room_focus != 'legacy5_v1'):
            raise ValueError('room_scheduler need_v1 / need_v2 replaces the legacy5_v1 room focus of global goal candidates')
        for name, value in rooms.items():     # room options and the body-sweep admission options (validated above)
            setattr(self, name, value)
        if self.route_repair != 'none_v1':
            from raum.planning import route_repair
            route_repair.load()               # the search's compiled parts, before the first decision needs them
        if self.route_rules != 'none_v1':
            from raum.planning import route_rules
            route_rules.load()
        # open_v1: rest positions (goal positions, certified-cut ends) need REST_CLEARANCE_M of native clearance.
        if rest_clearance not in ('none', 'open_v1'):
            raise ValueError('rest_clearance must be none or open_v1')
        self.rest_clearance = rest_clearance
        # clearance_v1: admission routes are centred in observed free space by the native clearance grid
        # (base_planner._centred) after the free-graph smoothing.
        if route_centring not in ('none', 'clearance_v1'):
            raise ValueError('route_centring must be none or clearance_v1')
        self.route_centring = route_centring
        # look_first_v1: a from-rest row refused as no_turn_uncertified is re-timed with its start turn forced
        # and admitted as the look alone when the layer's turn rule allows (room_planner._look_first).
        if uncertified_start not in ('refuse_v0', 'look_first_v1'):
            raise ValueError('uncertified_start must be refuse_v0 or look_first_v1')
        self.uncertified_start = uncertified_start
        # rest_v1: a take-over row whose predicted start is at rest may begin with an in-place turn there
        # (room_planner._takeover_at_rest); moving_v0 refuses it (turn_first_while_moving).
        if takeover_turn not in ('moving_v0', 'rest_v1'):
            raise ValueError('takeover_turn must be moving_v0 or rest_v1')
        self.takeover_turn = takeover_turn
        # clearance_v1: route points outside the dilated free graph pass when observed free with at least the
        # declared planner margin of clearance to native occupied cells (base_planner._positions_free).
        if route_free_check not in ('graph_v0', 'clearance_v1'):
            raise ValueError('route_free_check must be graph_v0 or clearance_v1')
        self.route_free_check = route_free_check
        # cell_centre_v1: a from-rest row whose free check fails is rebuilt once from its
        # start cell's centre (room_planner._cell_centre_start); estimate_v0 keeps the chord from the estimate.
        if route_start not in ROUTE_STARTS:
            raise ValueError('route_start must be one of ' + ', '.join(ROUTE_STARTS))
        self.route_start = route_start
        if goal_admission_policy not in GOAL_ADMISSION_POLICIES:
            raise ValueError('unsupported goal_admission_policy')
        # Angular diversity of the issued routes (planning/routes.py): stop_pan_v1 ends every
        # issued prefix with an in-place +-view_sweep_deg yaw pan, travel_sweep_v1 swings the
        # view +-view_sweep_deg while translating. Goal ranking keeps the plain route cost.
        if view_sweep not in VIEW_SWEEPS:
            raise ValueError('view_sweep must be one of ' + ', '.join(VIEW_SWEEPS))
        if type(view_sweep_deg) not in (int, float) or not 5. <= view_sweep_deg <= 60.:
            raise ValueError('view_sweep_deg must be in [5, 60]')
        self.view_sweep, self.view_sweep_rad = view_sweep, float(np.radians(view_sweep_deg))
        if route_heading not in ROUTE_HEADINGS:
            raise ValueError('route_heading must be one of ' + ', '.join(ROUTE_HEADINGS))
        if route_heading != 'slerp_v1' and view_sweep != 'none':
            raise ValueError('route_heading and view_sweep both set the route yaw; choose one')
        self.route_heading, self._heading_view = route_heading, None
        if path_search not in PATH_SEARCHES:
            raise ValueError('path_search must be one of ' + ', '.join(PATH_SEARCHES))
        if path_search != 'native_v1' and route_clearance != 'none':
            raise ValueError('compiled path search covers the native graph only, not route_clearance')
        self.path_search, self._compiled_graph, self._path_batch, self._admission_traversable = path_search, None, None, None
        # Final JIT revalidation (admit_goals): the first preparation's record, the local-obstacle
        # prepare inputs it ran on, and a one-shot replay of a just-committed local-obstacle result.
        self._admission_prepared = self._local_obstacle_inputs = self._local_obstacle_replay = None
        self._final_jit_reuse = True
        if catalog_ranking not in CATALOG_RANKINGS:
            raise ValueError('catalog_ranking must be one of ' + ', '.join(CATALOG_RANKINGS))
        if catalog_ranking != 'gain_v1' and (route_heading == 'slerp_v1' or path_search == 'native_v1'
                                              or goal_candidates != 'global'):
            raise ValueError('joint_path_v1 catalogs need route headings, compiled paths and global goals')
        self.catalog_ranking = catalog_ranking
        self.goal_admission_policy = goal_admission_policy
        if global_room_focus not in ('legacy5_v1', 'uniform_v1'):
            raise ValueError('unsupported global_room_focus')
        if global_room_focus == 'uniform_v1' and goal_candidates != 'global':
            raise ValueError('uniform_v1 global_room_focus requires global goal candidates')
        self.global_room_focus = global_room_focus
        # recent_target_v1: skip goals within GOAL_TABOO_M of a position already selected
        # GOAL_TABOO_COUNT times in the last GOAL_TABOO_S (unless every candidate is taboo).
        if goal_taboo not in ('none', 'recent_target_v1'):
            raise ValueError('goal_taboo must be none or recent_target_v1')
        self.goal_taboo = goal_taboo
        # far_surface_v1: global goals also earn close views of far-seen surface (room_planner).
        if near_view not in ('none', 'far_surface_v1'):
            raise ValueError('near_view must be none or far_surface_v1')
        self.near_view = near_view
        # map_driven_v1: global goal positions from frontier / far-seen-surface bins (room_planner).
        if goal_proposals not in ('farthest_v1', 'map_driven_v1', 'r3con_local50_v1'):
            raise ValueError('unsupported goal_proposals')
        if goal_proposals == 'r3con_local50_v1' and goal_candidates != 'global':
            raise ValueError('r3con_local50_v1 requires global goal candidates')
        self.goal_proposals = goal_proposals
        # explore_first_v1: rank by R3CON utility while exploration remains (room_planner).
        if goal_ranking not in ('gain_v1', 'explore_first_v1'):
            raise ValueError('goal_ranking must be gain_v1 or explore_first_v1')
        self.goal_ranking = goal_ranking
        if route_memory not in ('none', 'keep_route_v1'):
            raise ValueError('route_memory must be none or keep_route_v1')
        self.route_memory = route_memory
        self._route_memory = None
        # spread_v1: frontier proposals by farthest-point order over the region (room_planner).
        if frontier_proposals not in ('nearest_v1', 'spread_v1'):
            raise ValueError('frontier_proposals must be nearest_v1 or spread_v1')
        self.frontier_proposals = frontier_proposals
        # clearance_cost_v1: admission routes prefer cells away from native occupied
        # space (doorway/corridor centres) instead of hugging jambs and walls.
        if route_clearance not in ('none', 'clearance_cost_v1'):
            raise ValueError('route_clearance must be none or clearance_cost_v1')
        self.route_clearance = route_clearance
        if goal_class_order not in CLASS_ORDERS:
            raise ValueError('goal_class_order must be one of ' + ', '.join(CLASS_ORDERS))
        self.goal_class_order = goal_class_order
        # Keep flying to an admitted goal across decisions (as global goals do).
        if type(goal_commitment) is not bool:
            raise ValueError('goal_commitment must be Boolean')
        self.goal_commitment = goal_commitment
        # Goal heading pitch band; walls need near-level views for frontal coverage.
        if type(max_camera_pitch_deg) not in (int, float) or not 5. <= max_camera_pitch_deg <= 35.:
            raise ValueError('max_camera_pitch_deg must be in [5, 35]')
        self.max_camera_pitch_deg = float(max_camera_pitch_deg)
        # Optional (min, max) heading pitch from the embodiment range; replaces the
        # symmetric band (room_planner goal headings) when set.
        if camera_pitch_range_deg is not None:
            low, high = (float(x) for x in camera_pitch_range_deg)
            if not -self.max_camera_pitch_deg <= low < high <= self.max_camera_pitch_deg:
                raise ValueError('camera_pitch_range_deg must lie within +-max_camera_pitch_deg')
            camera_pitch_range_deg = (low, high)
        self.camera_pitch_range_deg = camera_pitch_range_deg
        # Ranked goals tried per action admission until three are feasible.
        if type(admission_candidates) is not int or not 3 <= admission_candidates <= 16:
            raise ValueError('admission_candidates must be an integer in [3, 16]')
        self.admission_candidates = admission_candidates
        if goal_candidates not in ('room', 'global'):
            raise ValueError('goal_candidates must be room or global')
        self.goal_candidates = goal_candidates
        # all_unexplored: R3CON's explore term; observable_frontier: only unexplored
        # voxels next to observed free space inside the floor..ceiling band.
        # metric_observed_v1: observable_frontier plus occupied voxels never observed within observed_range_m
        # (the coverage metric's range rule), see room_planner._MetricObservedView.
        if explore_voxels not in ('all_unexplored', 'observable_frontier', 'metric_observed_v1'):
            raise ValueError('explore_voxels must be all_unexplored, observable_frontier or metric_observed_v1')
        self.explore_voxels = explore_voxels
        if type(observed_range_m) not in (int, float) or isinstance(observed_range_m, bool) or not 0.5 <= observed_range_m <= 20.:
            raise ValueError('observed_range_m must be a number in [0.5, 20]')
        self.observed_range_m = float(observed_range_m)
        # surface_gap (2026-11-05): range_v1 = an occupied cell is observed once any ray landed in it within the range
        # (A-metric); faces_v1 = per face toward known free space, with the incidence rule (gaussian_occupancy.gap_faces).
        if surface_gap not in ('range_v1', 'faces_v1'):
            raise ValueError('surface_gap must be range_v1 or faces_v1')
        self.surface_gap = surface_gap
        if commitment_policy not in COMMITMENT_POLICIES:
            raise ValueError('commitment_policy must be one of ' + ', '.join(COMMITMENT_POLICIES))
        self.commitment_policy = commitment_policy
        from raum.planning.rooms import CEILING_POLICIES, CEILING_POLICY
        if ceiling_estimate not in CEILING_POLICIES:
            raise ValueError('ceiling_estimate must be one of %s' % (CEILING_POLICIES,))
        self.ceiling_estimate = ceiling_estimate
        CEILING_POLICY['policy'] = ceiling_estimate   # this process's planner; the goal process sets its own
        if type(sweep_at_stop) is not bool:
            raise ValueError('sweep_at_stop must be Boolean')
        self.sweep_at_stop = sweep_at_stop   # direction B: the camera's own cell joins the global candidates
        # route: local obstacle hits are checked along the whole smoothed route;
        # executed_prefix: only along the timed samples this command executes.
        if local_safety_scope not in ('route', 'executed_prefix'):
            raise ValueError('local_safety_scope must be route or executed_prefix')
        self.local_safety_scope = local_safety_scope
        # dilate_v1 (reactive_v1, 2026-11-05): local depth hits are tested against the body's clearance (route
        # cells dilated by one cell), not only the centre line.
        if local_body_clearance not in ('none', 'dilate_v1', 'dilate_native_v1'):
            raise ValueError('local_body_clearance must be none, dilate_v1 or dilate_native_v1')
        self.local_body_clearance = local_body_clearance
        # truncate_v1 (reactive_v1): a locally refused route is cut to its longest checked prefix instead.
        if local_conflict_response not in ('refuse', 'truncate_v1'):
            raise ValueError('local_conflict_response must be refuse or truncate_v1')
        self.local_conflict_response = local_conflict_response
        # Reactive-layer S3: frame_bank_v1 admits the executed prefix in the per-frame MoGe-2 bank (room_planner
        # _frame_bank_route); frame_bank_shadow_v1 records it beside the ledger's decision.
        if local_safety_source not in ('ledger_v1', 'frame_bank_v1', 'frame_bank_shadow_v1', 'body_sweep_v1'):
            raise ValueError('local_safety_source must be ledger_v1, frame_bank_v1, frame_bank_shadow_v1 or body_sweep_v1')
        self.local_safety_source = local_safety_source
        from raum.planning.route_headings import OBSERVE_PITCH_POLICIES
        if observe_pitch_policy not in OBSERVE_PITCH_POLICIES:
            raise ValueError('observe_pitch_policy must be one of ' + ', '.join(OBSERVE_PITCH_POLICIES))
        self.observe_pitch_policy = observe_pitch_policy
        from raum.planning.route_headings import OBSERVE_PAUSE_POLICIES
        if observe_pause_policy not in OBSERVE_PAUSE_POLICIES:
            raise ValueError('observe_pause_policy must be one of ' + ', '.join(OBSERVE_PAUSE_POLICIES))
        self.observe_pause_policy = observe_pause_policy
        from raum.planning.room_planner import GOAL_HEIGHT_POLICIES
        if goal_heights not in GOAL_HEIGHT_POLICIES:
            raise ValueError('goal_heights must be one of ' + ', '.join(GOAL_HEIGHT_POLICIES))
        self.goal_heights = goal_heights
        if not (isinstance(low_view_height_m, (int, float)) and np.isfinite(low_view_height_m) and 0. < low_view_height_m <= 2.):
            raise ValueError('low_view_height_m must be a finite height in (0, 2] m above the estimated floor')
        self.low_view_height_m = float(low_view_height_m)
        from raum.planning.room_planner import PROPOSAL_FILLS
        if proposal_fill not in PROPOSAL_FILLS:
            raise ValueError('proposal_fill must be one of ' + ', '.join(PROPOSAL_FILLS))
        self.proposal_fill = proposal_fill
        if goal_map_policy not in GOAL_MAP_POLICIES:
            raise ValueError('unknown goal map policy')
        self.goal_map_policy = goal_map_policy
        self.goal_score_lifetime_s=_score_lifetime(goal_score_lifetime_s)
        if self.goal_score_lifetime_s!=2. and goal_map_policy!='historical_score_v1':
            raise ValueError('nondefault goal score lifetime requires historical_score_v1')
        if pose_source_age_policy not in ('bounded_v1', 'no_upper_bound_v1'):
            raise ValueError('unknown pose source age policy')
        self.pose_source_age_policy = pose_source_age_policy
        kwargs.setdefault('room_runtime_policy', 'causal_room_runtime_v1')
        kwargs.setdefault('max_execution_prefix_s', .5)
        kwargs.setdefault('local_obstacle_safety', True)
        if kwargs['room_runtime_policy'] != 'causal_room_runtime_v1' or kwargs['local_obstacle_safety'] is not True:
            raise ValueError('goal/action variant requires causal local obstacle safety')
        if not 0 < float(kwargs['max_execution_prefix_s']) <= 8.:
            raise ValueError('goal/action prefix must be at most 8 s')
        if start_allowance_policy != 'native_v1':
            kwargs['start_allowance_policy']=start_allowance_policy
        super().__init__(*args, **kwargs)
        self._goal_stage_context = None
        if self.room_segmentation != 'camera_band_v1':
            from raum.planning.rooms import RoomLedger
            self._room_ledger = RoomLedger()  # persistent room ids for the whole flight (rolled back per catalog)

    def _check_recovery_deadline(self, phase):
        context = getattr(self, '_goal_stage_context', None)
        if context is None:
            return super()._check_recovery_deadline(phase)
        point = getattr(self, '_yield_point', None)
        if point is not None and context.get('context_kind') == 'goal_proposal':
            # Goal catalog check point: give way to a pending planner-process decision.
            point('catalog', context['_effective_deadline_monotonic_s'])
        check = context.get('cancel_check')
        if check is not None:
            check()
        now = time.monotonic()
        if now >= context['_effective_deadline_monotonic_s']:
            raise TimeoutError('goal/action deadline exhausted during ' + phase)
        goal_expires = context.get('_goal_expires_monotonic_s')
        if goal_expires is not None and now >= goal_expires:
            raise GoalUnavailable('expired_goal_batch_during_' + phase)

    def _local_now(self):
        context = getattr(self, '_goal_stage_context', None)
        if context is None:
            return super()._local_now()
        self._local_safety_clock_scope = 'actual_runtime_monotonic_epoch'
        return time.monotonic() - context['epoch_monotonic_s']

    def _bind_stage(self, snapshot, evidence, accepted, pin, now, context, *, slow):
        if not isinstance(context, Mapping) or not context.get('dependency_identity'):
            raise ValueError('missing goal/action dependency identity')
        epoch = _number(context.get('epoch_monotonic_s'), 'actual epoch')
        deadline = _number(context.get('deadline_monotonic_s'), 'original deadline')
        if context.get('episode_id') != snapshot.metadata['episode_id']:
            raise ValueError('goal/action episode mismatch')
        if slow:
            if context.get('context_kind') != 'goal_proposal':
                raise ValueError('goal job requires explicit goal_proposal context')
            started = _number(context.get('started_monotonic_s'), 'job start')
            if not epoch <= started <= time.monotonic() or deadline > started + 8.:
                raise ValueError('goal job exceeds independent computation cap (goal_job_deadline_s <= 8 s)')
            if deadline > context.get('episode_deadline_monotonic_s', deadline):
                raise ValueError('goal job exceeds episode deadline')
            effective = deadline
        else:
            reference = _number(context.get('reference_time_s'), 'original reference')
            submitted = _number(context.get('submitted_monotonic_s'), 'original submission')
            effective = min(deadline, epoch + reference + 1.9, submitted + 1.9)
            if getattr(self, 'pose_source_age_policy', 'bounded_v1') == 'no_upper_bound_v1':
                effective = min(deadline, submitted+1.9)
            if abs(_number(context.get('action_deadline_monotonic_s'), 'action deadline') - effective) > 1e-8:
                raise ValueError('action deadline differs from original request authority')
            anchor = pin.pose_context['anchor']
            if (reference != pin.pose_context['time_s']
                    or context.get('anchor_id') != anchor['controller_anchor_id']
                    or context.get('motion_generation') != anchor['motion_generation']):
                raise ValueError('action request changed original authenticated pose anchor')
        self._goal_stage_context = dict(context, _effective_deadline_monotonic_s=effective)
        self._check_recovery_deadline('stage_binding')
        self._evidence = evidence
        self.accept_composite_revision(pin, accepted, now,
            context.get('completed_policy_commands', []), surface_snapshot=snapshot)
        # Qualification checks the actual pin/source times, never the job start.
        reason = self._qualification()
        if reason:
            if reason in ('native_original_pose_time_unqualified', 'missing_causal_source_support'):
                raise _LocalObstacleRejected(reason)
            raise ValueError('goal/action integrity qualification:' + reason)
        self._ensure_planner()
        self._check_recovery_deadline('native_planner_ready')

    def goal_catalog(self, snapshot, evidence, accepted, pin, now, job_context):
        """Commit real evidence only after a completed bounded native goal job."""
        started = time.monotonic()
        if getattr(self, '_pending_goal_policy', None) is not None:
            raise RuntimeError('previous goal policy transaction is not finalized')
        saved = {name: copy.deepcopy(getattr(self, name)) for name in POLICY_FIELDS}
        self._catalog_phases = METRICS.PhaseRecorder(self._check_recovery_deadline)
        try:
            self._bind_stage(snapshot, evidence, accepted, pin, now, job_context, slow=True)
            # Only the parent's authenticated terminal lifecycle can attach this
            # choice. Insertion and consumption roll back with the whole job.
            for command in job_context.get('completed_policy_commands', []):
                choice = command.get('_goal_choice')
                if (command.get('policy_credit_eligible') is not False
                        and choice is not None and choice.get('policy_credit_eligible') is not False
                        and command.get('completed') is True
                        and command.get('action_id') and command.get('source_ref')
                        and _number(command.get('terminal_boundary_s'), 'completion') <= now):
                    self._choice_history[_number(command.get('source_start_s'), 'command source')] = copy.deepcopy(choice)
            receipt, arrays, anchors = self._catalog_impl(goal_proposal=True)
            if receipt['qualification']['admitted'] is not True:
                for name, value in saved.items():
                    setattr(self, name, value)
            else:
                state = receipt['room_choice']['receipt']
                eligible = [r['anchor_id'] for r in state.get('debt', {}).get('debts', []) if r.get('eligible')]
                by_gain = getattr(self, 'goal_candidates', 'room') == 'global'
                receipt['goals'] = ranked_goals(receipt['goals'],
                    static_status='active' if by_gain else state.get('current_static_status', 'active'),
                    eligible_debts=eligible, by_gain_only=by_gain,
                    class_order=CLASS_ORDERS[getattr(self, 'goal_class_order', 'static_first_v1')])
                if getattr(self, 'room_scheduler', 'none') == 'need_v2':
                    # room_scheduler need_v2 (room_planner.ROOM_SCHEDULERS): the focus rows first, each part in its order.
                    receipt['goals'] = focus_rows_first(receipt['goals'])
                if getattr(self, 'catalog_ranking', 'gain_v1') == 'joint_path_v1':
                    receipt['goals'], receipt['catalog_joint_ranking'] = self._joint_rank_goals(receipt['goals'])
                if getattr(self, 'goal_proposals', 'farthest_v1') == 'r3con_local50_v1':
                    ranked = receipt['goals']
                    receipt['candidate_handoff'] = dict(internal_count=len(ranked),
                        queried_positions=receipt['native_query_count'], published_count=min(48,len(ranked)),
                        omitted_count=max(0,len(ranked)-48), omitted_rows=copy.deepcopy(ranked[48:]),
                        policy='rank_all_then_top48_original_worker_capacity')
                    receipt['goals'] = ranked[:48]
            self._check_recovery_deadline('goal_publication')
            receipt.update(runtime_phases=self._catalog_phases.receipt(),
                pose_source_age_policy=getattr(self, 'pose_source_age_policy', 'bounded_v1'),
                source_age_upper_bound_enforced=getattr(self, 'pose_source_age_policy', 'bounded_v1') != 'no_upper_bound_v1',
                dependency_identity=METRICS.serial(job_context['dependency_identity']),
                local_obstacle_safety=copy.deepcopy(self._local_safety_receipt),
                proposal_grants_action_authority=False,
                gravity_transform=validate_se3(evidence.gravity_transform).tolist(),
                context_kind='goal_proposal', wall_s=time.monotonic() - started)
            receipt.setdefault('goals', [])
            if job_context.get('defer_policy_commit') is True and receipt['qualification']['admitted'] is True:
                # The worker still must serialize, bound and atomically publish
                # this result. Its same-owner finalizer commits or rolls back.
                self._pending_goal_policy = saved
            return receipt, arrays, anchors
        except _LocalObstacleRejected as error:
            for name, value in saved.items():
                setattr(self, name, value)
            receipt, arrays, anchors = self._unqualified('goal_supply:' + str(error), started)
            receipt.update(schema='goal_action_split_proposal_catalog_v1', goals=[],
                pose_source_age_policy=getattr(self, 'pose_source_age_policy', 'bounded_v1'),
                source_age_upper_bound_enforced=getattr(self, 'pose_source_age_policy', 'bounded_v1') != 'no_upper_bound_v1',
                proposal_grants_action_authority=False,
                dependency_identity=METRICS.serial(job_context['dependency_identity']),
                gravity_transform=validate_se3(evidence.gravity_transform).tolist(),
                runtime_phases=self._catalog_phases.receipt(),
                local_obstacle_safety=copy.deepcopy(self._local_safety_receipt),
                context_kind='goal_proposal')
            return receipt, arrays, anchors
        except BaseException:
            for name, value in saved.items():
                setattr(self, name, value)
            raise
        finally:
            self._goal_stage_context = None

    def _joint_rank_goals(self, goals):
        """joint_path_v1: the top CATALOG_JOINT_TOP goals re-ordered by (gain + EXPLORE_WEIGHT * path
        voxels) / (1 + route duration) from the catalog's pose; one compiled search, then each goal's
        route and headings as admission would plan them. Unreachable goals follow the scored ones;
        the rest keep their order. Goals carry their catalog_* fields (never an action)."""
        started = time.monotonic()
        head = [dict(goal) for goal in goals[:CATALOG_JOINT_TOP]]
        if len(head) < 2:
            return goals, dict(policy='joint_path_v1', scored=0, wall_s=time.monotonic() - started)
        current = validate_se3(self._evidence.current_pose)
        targets = [validate_se3(goal['target_pose_c2w_cv']) for goal in head]
        paths, lengths = self._catalog_phases.call('catalog_joint_paths', self._compiled_paths, current,
                                                   [target[:3, 3] for target in targets])
        scored, unscored = [], []
        for goal, target, cells, length in zip(head, targets, paths, lengths):
            self._check_recovery_deadline('catalog_joint_route')
            if not cells or not np.isfinite(length):
                unscored.append(goal)
                continue
            route = self._native_route(current, target[:3, :3], np.asarray(cells))
            _, heading = self._plan_headings(route, getattr(self, 'max_execution_prefix_s', 2.))
            duration = route_duration(current, route, self.motion) + self._extra_route_s(heading)
            voxels = int(heading.get('credited_voxels', 0))
            goal.update(catalog_path_voxels=voxels, catalog_route_s=round(float(duration), 3),
                        catalog_joint_score=float((float(goal['gain']) + EXPLORE_WEIGHT * voxels) / (1. + duration)))
            scored.append(goal)
        focus_first = getattr(self, 'room_scheduler', 'none') == 'need_v2'   # focus rows first (need_v2), then the score
        scored.sort(key=lambda goal: (not (focus_first and goal.get('room_focus')), -goal['catalog_joint_score'], goal['goal_id']))
        return scored + unscored + list(goals[CATALOG_JOINT_TOP:]), dict(
            policy='joint_path_v1', scored=len(scored), unreachable=len(unscored),
            order=[goal['goal_id'] for goal in scored + unscored], wall_s=time.monotonic() - started)

    def finish_goal_catalog(self, *, commit):
        """Finalize on the slow owner after the worker's publication decision."""
        if type(commit) is not bool:
            raise ValueError('goal policy finalization requires a boolean')
        saved = getattr(self, '_pending_goal_policy', None)
        if saved is not None and not commit:
            for name, value in saved.items():
                setattr(self, name, value)
        self._pending_goal_policy = None

    def _prepare_local_obstacles(self, header, current, robot_space, native_occupied):
        """The room planner's local-obstacle prepare, with its inputs and output recorded for the
        final JIT revalidation (admit_goals): the final check re-runs it on the same inputs, and
        when that run committed a changed ledger, the full re-preparation that follows consumes
        that one result (replay) instead of committing the same observation a second time."""
        replay = getattr(self, '_local_obstacle_replay', None)
        if replay is not None:
            self._local_obstacle_replay = None
            (held_header, held_current, held_robot, held_occupied), clipped = replay
            if (held_header is header and np.array_equal(held_current, current)
                    and (held_robot is robot_space or np.array_equal(held_robot, robot_space))
                    and (held_occupied is native_occupied or np.array_equal(held_occupied, native_occupied))):
                # Every side effect of that run (receipt, header, start prior, annotation) stands.
                self._local_prepared_context = (id(self._context), id(self._evidence))
                self._local_obstacle_replayed = True
                return clipped
            self._local_obstacle_replayed = False
        clipped = super()._prepare_local_obstacles(header, current, robot_space, native_occupied)
        self._local_obstacle_inputs = ((header, current, robot_space, native_occupied), clipped)
        return clipped

    def _revalidate_admission(self, topology, *, cross_map=False):
        """The final JIT check of admit_goals: everything the first preparation depended on that
        can change within one decision is compared (the evidence and context objects, the current
        pose, the start-prior identity, and the local-obstacle ledger after it ingests the final
        observation on the recorded inputs). Unchanged: the first preparation's navigation,
        ownership and path batch stand (deterministic code on identical inputs; the native map
        is immutable within a decision). Otherwise the previous full re-preparation runs, with the
        local-obstacle result just committed replayed into it. Returns (current, ownership, check)."""
        check = dict(reused=False)
        prepared = getattr(self, '_admission_prepared', None)
        if not getattr(self, '_final_jit_reuse', True):
            check['reason'] = 'disabled'
            return (*self._prepare_admission(topology, cross_map=cross_map), check)
        if prepared is None or prepared['local'] is None or not self.local_obstacle_safety:
            check['reason'] = 'no_prepared_record'
            return (*self._prepare_admission(topology, cross_map=cross_map), check)
        (header, current0, robot0, occupied0), clipped0 = prepared['local']
        current = validate_se3(self._evidence.current_pose)
        context = (id(self._context), id(self._evidence))
        check.update(context=context == prepared['context'] and self._local_prepared_context == context,
            current_pose=bool(np.array_equal(current, prepared['current']) and np.array_equal(current, current0)),
            start_prior_identity=self._start_prior_identity() == prepared['prior_identity'])
        if not (check['context'] and check['current_pose'] and check['start_prior_identity']):
            check['reason'] = 'identity_changed'
            return (*self._prepare_admission(topology, cross_map=cross_map), check)
        ledger = self._local_obstacle_ledger
        # Stage 1: the same local-obstacle prepare the previous code ran inside its second native
        # prepare (observation ingest, age checks, allowance clipping, start prior), on the recorded
        # inputs; its refusals are raised exactly as before.
        clipped = self._catalog_phases.call(prepared['local_phase'], self._prepare_local_obstacles,
                                            header, current0, robot0, occupied0)
        state = ledger.snapshot()
        sequence = state[3]['commit_sequence']
        check.update(local_obstacle_commit_sequence=[prepared['commit_sequence'], sequence],
            local_hit_ids_unchanged=bool(state[1] is prepared['ledger_state'] and sequence == prepared['commit_sequence']
                                         and np.array_equal(ledger.cell_ids, prepared['cell_ids'])),
            allowance_unchanged=bool(np.array_equal(clipped, clipped0)))
        if check['local_hit_ids_unchanged'] and check['allowance_unchanged']:
            check.update(reused=True, native_prepare_rerun=False,
                compared=['context', 'evidence', 'current_pose', 'start_prior_identity',
                          'local_obstacle_ledger_state', 'local_obstacle_commit_sequence',
                          'local_hit_ids', 'clipped_allowance'])
            return prepared['current'], prepared['ownership'], check
        check['reason'] = 'local_obstacles_changed'
        self._local_obstacle_replay = ((header, current0, robot0, occupied0), clipped)
        self._local_obstacle_replayed = None
        try:
            current, ownership = self._prepare_admission(topology, cross_map=cross_map)
        finally:
            self._local_obstacle_replay = None
        check.update(native_prepare_rerun=True, local_obstacle_replayed=self._local_obstacle_replayed)
        return current, ownership, check

    def _prepare_admission(self, topology, *, cross_map=False):
        """Rebuild request-private navigation after every new local tuple."""
        current = validate_se3(self._evidence.current_pose)
        phase = self._catalog_phases.call
        # Do not reuse the previous local ledger's allowance or graph. Native
        # prepare clips the allowance with the provider's independently stamped
        # current tuple before rebuilding/consuming request navigation.
        self._local_prepared_context = None
        self._local_obstacle_inputs = self._admission_prepared = None
        data = phase('admission_native_prepare', self._native.prepare, self, current)
        local_phase = 'local_obstacle_prepare'
        if self._local_prepared_context != (id(self._context), id(self._evidence)):
            header, _, _ = self._grid_cache.geometry(data)
            data = dict(data)
            local_phase = 'admission_local_obstacle_prepare'
            data['robot_space'] = phase(local_phase, self._prepare_local_obstacles,
                header, current, data['robot_space'], data['occupied'])
        self._note_traversable(data)
        self._path_batch = None
        nav = phase('admission_navigation', observed_navigation, data, self._grid_cache)
        prior = self._validated_start_prior(nav['grid_header'], current)
        if prior is not None:
            nav.update(start_prior=prior, start_prior_identity=self._start_prior_identity(),
                local_hit_ids=tuple(map(int, self._local_obstacle_ledger.cell_ids)))
        nav['check_cancel'] = self._check_recovery_deadline
        if getattr(self, 'neighbor_policy', 'original_v1') in ('canonical_native_v1', 'canonical_keys_v1'):
            from raum.planning.grid_setup import canonical_native_neighbors
            nav['neighbor_parser'] = lambda graph, key, lookup: canonical_native_neighbors(
                graph, key, lookup, nav['keys'], _native_neighbors)
        ownership = phase('admission_ownership', current_place_ownership, nav, current)
        if not cross_map:
            ownership = bind_place_ownership(ownership, topology)
        if not ownership['admitted']:
            raise _LocalObstacleRejected('current_place_ownership_unqualified:' + ownership['reason'])
        if cross_map:
            # Current observed geometry is authoritative. A historical region
            # label cannot establish identity in this different immutable map.
            from raum.planning.navigation_cache import prepared_components
            adjacency = nav['catalog_adjacency']
            cached = prepared_components(nav, adjacency)
            if cached is None:
                components = REGIONS._components(adjacency.nodes, adjacency.neighbors, self._check_recovery_deadline)
                component_of = {key: i for i, cells in enumerate(components) for key in cells}
            else:
                _, component_of = cached
            self._goal_current_navigation = nav, component_of
        if self.local_obstacle_safety and self._local_obstacle_inputs is not None:
            state = self._local_obstacle_ledger.snapshot()
            self._admission_prepared = dict(current=current, ownership=ownership,
                context=(id(self._context), id(self._evidence)), prior_identity=self._start_prior_identity(),
                ledger_state=state[1], commit_sequence=state[3]['commit_sequence'],
                cell_ids=self._local_obstacle_ledger.cell_ids, local=self._local_obstacle_inputs,
                local_phase=local_phase)
        return current, ownership

    def _admission_route(self, goal, current, ownership, *, cross_map=False):
        kind = goal['priority_class']
        membership = None
        if cross_map:
            target = validate_se3(goal['target_pose_c2w_cv'])
            nav, component_of = self._goal_current_navigation
            cell = REGIONS._key(np.floor((target[:3, 3] - nav['origin']) / nav['size']))
            entry = tuple(ownership['ownership_entry_cell'])
            index = nav['lookup'].get(cell)
            margin = index is not None and bool(nav['margin'][index])
            connected = (margin and component_of.get(cell) is not None
                and component_of.get(cell) == component_of.get(entry))
            membership = dict(target_key=list(cell), current_observed_margin=margin,
                target_component=component_of.get(cell), entry_component=component_of.get(entry),
                admitted=bool(connected), grants_historical_region_identity=False)
            if not connected:
                return dict(goal, feasible=False, current_target_membership=membership,
                    rejection='historical_goal_target_not_current_observed_margin' if not margin else
                        'historical_goal_target_not_current_component')
        else:
            region = ownership['region_ids'][0]
            if getattr(self, 'goal_candidates', 'room') == 'global':
                pass  # global goals rank by gain only; their class is not an ownership claim
            elif ((kind in ('static', 'frontier') and goal['region_id'] != region)
                    or kind == 'discovery' and goal['region_id'] == region):
                return dict(goal, feasible=False, rejection='goal_class_current_ownership_changed')
            target = validate_se3(goal['target_pose_c2w_cv'])
        search = (self._clearance_paths if getattr(self, 'route_clearance', 'none') == 'clearance_cost_v1'
                  else self._compiled_paths if getattr(self, 'path_search', 'native_v1') != 'native_v1'
                  else lambda current, xyz: self._native.paths(self, current, xyz))
        batch = getattr(self, '_path_batch', None)
        if batch is not None and goal.get('goal_id') in batch:
            paths, lengths = batch[goal['goal_id']]  # one search served every candidate of this admission
        else:
            paths, lengths = self._catalog_phases.call('admission_paths', search, current, target[None, :3, 3])
            if goal.get('goal_id') is not None:
                # This preparation's search for this goal: the final JIT check reuses it when the
                # preparation is unchanged (_prepare_admission discards the batch otherwise).
                if batch is None:
                    batch = self._path_batch = {}
                batch[goal['goal_id']] = (paths, lengths)
        path = paths[0] if np.isfinite(lengths[0]) else np.empty((0, 3))
        rules, held = None, {}
        if getattr(self, 'route_rules', 'none_v1') != 'none_v1' and search == self._compiled_paths:
            # route_rules check_v1: the found route is tested with the sweep's own test before it is timed
            path, rules, held = self._catalog_phases.call('admission_route_rules', self._route_rules_row,
                                                          goal, current, target, path)
        original_prefix = self.max_execution_prefix_s
        # The host creates the lease later; the launcher keeps the prefix 0.5 s inside
        # its TTL. The independently finite episode may be shorter. Keep delivery
        # reserve and never promise a prefix extending past that original episode end.
        episode_remaining = self._goal_stage_context['deadline_monotonic_s'] - time.monotonic() - .1
        if episode_remaining <= 0:
            raise GoalUnavailable('no_episode_execution_lease')
        self.max_execution_prefix_s = min(original_prefix, episode_remaining)
        for name, value in held.items():      # route_rules check_v1: where this row's route starts, its corner cuts
            setattr(self, name, value)
        try:
            row = self._catalog_phases.call('admission_route', self.route, target, path,
                goal['position_id'], goal['heading_id'])
        finally:
            self.max_execution_prefix_s = original_prefix
            for name in held:
                setattr(self, name, None)
        if rules is not None:
            row['route_rules'] = rules
        row.update({key: copy.deepcopy(goal[key]) for key in
            ('goal_id', 'region_id', 'priority_class', 'gain', 'E', 'G', 'QG',
             'proposal_provenance', 'gain_semantics', 'anchor_id', 'room') if key in goal})
        if membership is not None:
            row['current_target_membership'] = membership
        if row.get('feasible'):
            duration = _number(row.get('full_execution_s'), 'actual route duration')
            if not row.get('action') or duration <= 0:
                row.update(feasible=False, rejection='missing_executable_native_route')
            else:
                row.update(admission_score(row, duration, getattr(self, 'goal_admission_policy', 'compare3_v1')))
        return row

    def _compiled_paths(self, current, xyz):
        """search_goal's output from one scipy Dijkstra on this request's traversable graph; R3CON's
        own search when the compiled graph does not match the installed native graph."""
        from raum.planning.grid_paths import GridShortestPaths
        from raum.planning.metrics import as_array
        voxel = self._evidence.voxel_map
        mask = self._admission_traversable
        dim = tuple(int(v) for v in as_array(voxel.dim))
        if mask is None or mask.size != int(np.prod(dim)):
            return self._native.paths(self, current, xyz)
        # The graph is compiled once per margin (map/ledger state); the request's robot allowance
        # cells outside the margin (the vehicle's own cells) are inserted per request
        # (GridShortestPaths.with_cells): the matrix is the one compiling margin | robot builds.
        parts = getattr(self, '_admission_traversable_parts', None)
        margin, robot = (parts[1], parts[2]) if parts is not None and parts[0] is mask else (mask, None)
        graph = voxel.graph
        key = (dim, hashlib.blake2b(np.packbits(margin).tobytes(), digest_size=16).digest())
        if self._compiled_graph is None or self._compiled_graph[0] != key:
            self._compiled_graph = (key, GridShortestPaths(margin.reshape(dim), graph.directions, graph.direction_distances))
            self._compiled_request = None
        extra = np.flatnonzero(robot & ~margin) if robot is not None else np.empty(0, np.int64)
        request_key = (key, extra.tobytes())
        cached = getattr(self, '_compiled_request', None)
        if cached is None or cached[0] != request_key:
            compiled = self._compiled_graph[1].with_cells(extra)
            nodes = int((compiled.matrix.getnnz(axis=1) > 0).sum())
            if nodes != len(graph.dense_graph):  # not the native graph: never search a different one
                self._catalog_phases.annotations['compiled_path_graph_mismatch'] = dict(
                    native_nodes=len(graph.dense_graph), compiled_nodes=nodes)
                return self._native.paths(self, current, xyz)
            self._compiled_request = cached = (request_key, compiled)
        size, lower = as_array(voxel.size), as_array(voxel.bbox)[0]
        cell = lambda point: tuple(int(v) for v in np.floor((np.asarray(point) - lower) / size))  # search_goal's
        start, compiled = cell(current[:3, 3]), cached[1]
        if getattr(self, 'path_search', 'native_v1') == 'compiled_local_v1':
            compiled = self._without_local_hits(compiled, request_key, start, dim, lower, size)
        if getattr(self, 'route_rules', 'none_v1') != 'none_v1':
            rules = self._route_rules_search(compiled, current, start, cell)
            if rules is not None:
                return rules.search([cell(point) for point in xyz])
        return compiled.search(start, [cell(point) for point in xyz])

    def _route_rules_start(self, current):
        """Where the command of this decision will start: the predicted take-over pose of continuous motion, else
        the anchor pose (routes.timed_route_components)."""
        timed = getattr(self, 'timed_motion', None)
        start = None if timed is None else timed.get('start')
        return (current if start is None else validate_se3(start))[:3, 3].astype(float)

    def _route_rules_search(self, compiled, current, anchor_cell, cell):
        """route_rules check_v1: this decision's route search under the check's rules (planning/route_rules.Search),
        built once per route graph, evidence-grid revision and command start. None where the body sweep does not
        run (another local_safety_source, no evidence grid yet, the goal catalog's planner): the search is today's."""
        import torch
        from raum.planning import route_rules
        from raum.planning.evidence_feed import BODY_SWEEP_FLOOR_M
        from raum.planning.metrics import as_array
        from raum.planning.room_planner import align_evidence_feed, body_sweep_radius
        grid = getattr(self, 'evidence_grid', None)
        if (getattr(self, 'local_safety_source', 'ledger_v1') != 'body_sweep_v1' or not self.local_obstacle_safety
                or grid is None):
            self._route_rules_state = None
            return None
        align_evidence_feed(self, current)                  # the grid this decision's sweeps will read
        radius, _ = body_sweep_radius(self)
        start = self._route_rules_start(current)
        key = (id(compiled), id(grid), grid.revision, radius, start.tobytes(), tuple(anchor_cell))
        state = getattr(self, '_route_rules_state', None)
        if state is None or state.key != key:
            voxel = self._evidence.voxel_map
            own = tuple(int(v) for v in np.asarray(as_array(voxel.xyz_2_index(torch.as_tensor(
                start[None], dtype=torch.float32, device=self.device)))).astype(int).reshape(-1, 3)[0])

            def leg_free(points):                           # the route's free check of a first leg (base_planner)
                self._route_start_cell = own
                try:
                    return self._positions_free(points)
                finally:
                    self._route_start_cell = None
            state = route_rules.Search(
                compiled, anchor_cell, cell(start), start,
                lambda cells: np.asarray(as_array(voxel.index_2_xyz(cells)), float), leg_free, grid, radius,
                BODY_SWEEP_FLOOR_M, getattr(self, 'admission_escape', 'none'),
                prefer_clearance=self.route_rules == 'check_v2')
            state.key, state.own_cell = key, own
            self._route_rules_state = state
        return state

    def _route_rules_route(self, state, current, target, cells, rounds):
        """The points of the route the admission would hand to timing for these cells (base_planner._native_route
        from the command's start, with ``rounds`` corner cuts), the start first; None when it holds no motion."""
        from raum.planning.base_planner import CandidateNoMotion
        self._route_start_position, self._route_start_cell, self._route_smooth_rounds = state.start_xyz, state.own_cell, rounds
        try:
            route = self._native_route(current, target[:3, :3], np.asarray(cells))
        except CandidateNoMotion:
            return None
        except ValueError as error:
            if str(error) != 'native path interpolation returned no motion':
                raise
            return None
        finally:
            self._route_start_position = self._route_start_cell = self._route_smooth_rounds = None
        positions = np.asarray([np.asarray(matrix)[:3, 3] for matrix in route], float)
        if len(positions) > 1 and np.linalg.norm(positions[0] - state.start_xyz) < 1e-6:
            # the route's first pose is the start in single precision; the command starts at the start itself (a
            # start inside the swept radius must not seem to move 1e-8 m closer before it leaves)
            positions = positions[1:]
        return np.vstack((state.start_xyz, positions))

    def _route_rules_row(self, goal, current, target, path):
        """route_rules check_v1 for one row: ``(path, receipt, held)``. The route of ``path`` is built as it will be
        handed to timing and tested with the admission's own test (route_rules.polyline_failures: the body sweep's
        test of a polyline) and the route's free check; while a stretch fails, its graph edges are closed and the
        search runs again (route_rules.MAX_SEARCHES per row, DECISION_WALL_S of re-searching per decision). A goal
        whose own cell fails the test passes up to that cell (the sweep of the timed command cuts there, as today);
        a goal the rules leave without a route keeps today's path and route (``fallback``). ``held``: the planner
        fields that make route() build the tested route (its start, its corner cuts). Receipt: usable / total graph
        cells, the first leg (the start's neighbouring cells, usable ones, those whose leg passed; first_leg_replaced:
        at least one neighbouring cell was refused as a first leg), searches of this row, outcome, wall times."""
        from raum.planning import route_rules
        from raum.planning.room_planner import align_evidence_feed
        started = time.monotonic()
        grid = getattr(self, 'evidence_grid', None)
        if (grid is None or getattr(self, 'local_safety_source', 'ledger_v1') != 'body_sweep_v1'
                or not self.local_obstacle_safety):
            return path, None, {}                           # no body sweep here: the row is today's
        align_evidence_feed(self, current)                  # the grid this row's sweep will read
        state = getattr(self, '_route_rules_state', None)
        start = self._route_rules_start(current)
        if state is None or state.grid is not grid or state.revision != grid.revision or not np.array_equal(state.start_xyz, start):
            # no search of this decision under the rules yet (a row searched alone), or the evidence moved on since
            paths, lengths = self._compiled_paths(current, target[None, :3, 3])
            state = getattr(self, '_route_rules_state', None)
            if state is None:
                return path, None, {}
            path = paths[0] if np.isfinite(lengths[0]) else np.empty((0, 3))
            self._route_rules_keep(goal, path, lengths[0])
        cells = [tuple(int(v) for v in cell) for cell in np.asarray(path).reshape(-1, 3)]
        leg = state.first_leg
        receipt = dict(policy=self.route_rules, **state.counts(), searches=1, outcome=None, smooth_rounds=None,
                       first_leg=dict(leg, start='anchor' if np.array_equal(start, current[:3, 3]) else 'predicted'),
                       first_leg_replaced=bool(leg['passed'] < leg['neighbours']), closed_edges=0,
                       filter_s=state.filter_s, centres_s=state.centres_s, first_leg_s=state.first_s)
        held = {}

        def done(outcome, rounds=None):
            receipt.update(outcome=outcome, smooth_rounds=rounds, closed_edges=int(state.closed_edges),
                           wall_s=time.monotonic() - started)
            if state.room is not None and cells and cells[-1] not in state.fallback:
                # check_v2: the bands of the clearance preference and how much of this route lies in them
                receipt['clearance'] = state.clearance_receipt(
                    [tuple(int(v) for v in cell) for cell in np.asarray(path).reshape(-1, 3)])
            return path, receipt, held
        if not cells:
            return done('no_route')
        if cells[-1] in state.fallback:
            return done('fallback_unfiltered')
        if cells[0] != state.start_cell or min(state.compiled._node(cell) for cell in cells) < 0:
            return done('not_this_search')                # a path of another search: built and swept as today
        held.update(_route_start_position=state.start_xyz, _route_start_cell=state.own_cell, _route_smooth_rounds=None)
        if len(cells) < 2:
            return done('single_cell')
        goal_cell = cells[-1]
        for attempt in range(route_rules.MAX_SEARCHES):
            waypoints = np.vstack((state.start_xyz, state.centres[[state.compiled._node(c) for c in cells[1:]]]))
            exempt = {len(cells) - 2} if state.goal_fails(goal_cell) else set()
            legs = set()
            for rounds in route_rules.SMOOTH_ROUNDS:
                points = self._route_rules_route(state, current, target, cells, rounds)
                if points is None:
                    return done('no_motion')              # route() reports it, as today
                failing = route_rules.polyline_failures(grid, points, state.radius, state.escape, state.floor_m)
                self._route_start_cell = state.own_cell
                try:
                    if not self._positions_free(points[1:]):
                        at = points[1 + int(self._route_free_failure)][None]
                        failing = at if failing is None else np.vstack((failing, at))
                finally:
                    self._route_start_cell = None
                legs = set() if failing is None else set(int(v) for v in route_rules.legs_of(failing, waypoints))
                if not legs - exempt:
                    held['_route_smooth_rounds'] = rounds
                    return done('passed' if not legs else 'passed_to_goal_cell', rounds)
            if attempt + 1 == route_rules.MAX_SEARCHES:
                return done('searches_exhausted')
            if getattr(self, '_route_rules_spent_s', 0.) > route_rules.DECISION_WALL_S:
                return done('decision_budget')
            again = time.monotonic()
            state.close_legs(cells, legs - exempt)
            paths, lengths = state.search([goal_cell])
            self._route_rules_spent_s = getattr(self, '_route_rules_spent_s', 0.) + time.monotonic() - again
            receipt['searches'] += 1
            path = paths[0] if np.isfinite(lengths[0]) else np.empty((0, 3))
            self._route_rules_keep(goal, path, lengths[0])
            cells = [tuple(int(v) for v in cell) for cell in np.asarray(path).reshape(-1, 3)]
            if not cells:
                held.clear()
                return done('no_route')
            if goal_cell in state.fallback:
                held.clear()
                return done('fallback_unfiltered')
        return done('searches_exhausted')

    def _route_rules_keep(self, goal, path, length):
        """This decision's path of the goal after a search under the rules: the final check of the selected row
        reuses it (as _admission_route keeps a row's own search)."""
        batch = getattr(self, '_path_batch', None)
        if goal.get('goal_id') is not None and batch is not None:
            batch[goal['goal_id']] = ([path], [length])

    def _without_local_hits(self, compiled, request_key, start, dim, lower, size):
        """compiled_local_v1 (2026-11-05): the request graph without the local obstacle ledger's current hit cells
        (the recent depth surfaces check_route refuses on a route's cells), the vehicle's own cell kept. The default
        search plans on the native map alone, so a surface the latest depth sees but the native graph still treats
        as free refused every route through it, decision after decision (M10b-escape apartment_1, 138-210 s: every
        row of 53 consecutive decisions recent_local_hit_route_supercover, 23 escapes; the hits were real surfaces).
        A ledger on another grid leaves the graph unchanged (annotated); check_route still refuses either way."""
        ledger = getattr(self, '_local_obstacle_ledger', None)
        grid = None if ledger is None else ledger.grid
        note = self._catalog_phases.annotations['local_hit_search'] = dict(
            policy='compiled_local_v1', hit_cells=0, excluded=0, grid_match=None)
        if grid is None or not len(ledger.cell_ids):
            return compiled
        note['grid_match'] = bool(np.array_equal(grid[2], np.asarray(dim)) and np.allclose(grid[0], lower, atol=1e-4)
                                  and np.allclose(grid[1], size, atol=1e-6))
        if not note['grid_match']:
            return compiled
        hits = np.asarray(ledger.cell_ids, np.int64)
        if all(0 <= s < d for s, d in zip(start, dim)):
            hits = hits[hits != np.ravel_multi_index(start, dim)]
        key = (request_key, hits.tobytes())
        cached = getattr(self, '_local_hit_request', None)
        if cached is None or cached[0] != key:
            cached = self._local_hit_request = (key, compiled.without_cells(hits))
        note.update(hit_cells=int(len(ledger.cell_ids)), excluded=cached[1].excluded)
        return cached[1]

    def _room_fields_active(self):
        return (getattr(self, 'commitment_switch', 'ratio_v1') != 'ratio_v1'
                or getattr(self, 'room_scheduler', 'none') != 'none')

    def _same_place_goal(self, committed, candidates):
        """arrival_v1: the catalog goal at the committed goal's place (within GOAL_REACHED_M / 2 in the planner frame)
        in the same persistent room (when both rooms are known), nearest first; None when the catalog has none."""
        anchor = np.asarray(committed['target_pose_c2w_cv'], float)[:3, 3]
        room = committed.get('room')
        best = None
        for goal in candidates:
            distance = float(np.linalg.norm(np.asarray(goal['target_pose_c2w_cv'], float)[:3, 3] - anchor))
            if distance > GOAL_REACHED_M / 2:
                continue
            other = goal.get('room')
            if room not in (None, 0) and other not in (None, 0) and int(room) != int(other):
                continue
            if best is None or distance < best[0]:
                best = (distance, goal)
        return None if best is None else best[1]

    def _commitment_grace(self, committed, goals):
        """arrival_v1: the committed goal's own route was refused this admission (no feasible row, replan_v1 exhausted
        or absent). While its persistent room differs from the current room the commitment is kept, with no new goal,
        for up to commitment_grace_s since the first refusal (the door-approach refusals that released 21-27 cross-room
        goals per flight were transient). None under ratio_v1; ``held`` False releases as before."""
        if getattr(self, 'commitment_switch', 'ratio_v1') != 'arrival_v1':
            return None
        rooms = self._commitment_held(committed, goals)
        now = time.monotonic()
        if not rooms['held']:
            self._commit_grace_started = None
            return dict(policy='arrival_v1', held=False, reason='same_or_unknown_room', **{k: rooms[k] for k in ('kept_room', 'current_room')})
        started = getattr(self, '_commit_grace_started', None)
        if started is None:
            started = self._commit_grace_started = now
        grace = float(getattr(self, 'commitment_grace_s', COMMITMENT_GRACE_S))
        held = now - started < grace
        if not held:
            self._commit_grace_started = None
        return dict(policy='arrival_v1', held=held, reason='route_refused', elapsed_s=round(now - started, 3),
                    grace_s=grace, kept_room=rooms['kept_room'], current_room=rooms['current_room'])

    # ---- commitment_release single_clock_v1 (COMMITMENT_RELEASES; replaces _commitment_grace when on) ----
    def _release_clock_refusal(self, now):
        """The commitment's release clock after a refused admission of its goal: started at the first one, never
        restarted by it; the admitted run (feasible_since) ends."""
        clock = getattr(self, '_commit_release_clock', None)
        if clock is None:
            clock = self._commit_release_clock = dict(started=now, refusals=0, feasible_since=None)
        clock['refusals'] += 1
        clock['feasible_since'] = None
        return clock

    def _release_commitment(self):
        """The commitment ends on a single_clock_v1 release: no committed goal, no clock, no replan_v1 hold left."""
        self._committed_goal = None
        self._commit_release_clock = None
        self._commit_hold_started = None

    def _commitment_release_refused(self, committed, goals, hold):
        """single_clock_v1: the committed goal's own route was refused at this admission (no feasible row, replan_v1
        exhausted or absent; ``hold`` is replan_v1's). ``held`` True keeps the commitment with no new goal this decision;
        False releases it here and the admission proceeds to the feasible candidates."""
        now = time.monotonic()
        clock = self._release_clock_refusal(now)
        grace = float(getattr(self, 'commitment_grace_s', COMMITMENT_GRACE_S))
        elapsed = now - clock['started']
        rooms = self._commitment_held(committed, goals) or {}
        if elapsed >= grace:
            held, reason = False, 'clock_expired'          # whatever the replan_v1 hold says
        elif rooms.get('held'):
            held, reason = True, 'within_grace'            # arrival_v1: the goal's room is not the current one
        elif hold:
            held, reason = True, 'replan_hold'
        else:
            held, reason = False, 'same_or_unknown_room'
        receipt = dict(policy='single_clock_v1', stage='admission', held=held, reason=reason,
                       elapsed_s=round(elapsed, 3), grace_s=grace, refusals=clock['refusals'], replan_hold=bool(hold),
                       kept_room=rooms.get('kept_room'), current_room=rooms.get('current_room'),
                       goal_id=committed.get('goal_id'))
        if not held:
            self._release_commitment()
        return receipt

    def _commitment_release_final(self, committed, continuing, admitted):
        """single_clock_v1 after the final check: ``continuing`` the selected row was the committed goal's (kept or its
        replan_v1 row), ``admitted`` it passed the final check. The kept goal's final refusal is a refused admission
        (the clock starts or runs; at commitment_grace_s it releases the commitment, nothing admitted this decision);
        consecutive admissions of it reset the clock once they span commitment_grace_s; another goal admitted is a new
        commitment (no clock). None without a commitment or a clock."""
        now = time.monotonic()
        clock = getattr(self, '_commit_release_clock', None)
        grace = float(getattr(self, 'commitment_grace_s', COMMITMENT_GRACE_S))
        base = dict(policy='single_clock_v1', stage='final_check', grace_s=grace)
        if not continuing:
            if admitted:
                self._commit_release_clock = None
                return None if committed is None and clock is None else dict(
                    base, held=False, reason='replaced', clock_reset=clock is not None)
            return None if clock is None else dict(base, held=True, reason='unchanged',
                                                   elapsed_s=round(now - clock['started'], 3), refusals=clock['refusals'])
        if not admitted:
            clock = self._release_clock_refusal(now)
            elapsed = now - clock['started']
            held = elapsed < grace
            receipt = dict(base, held=held, reason='final_check_refused' if held else 'clock_expired',
                           elapsed_s=round(elapsed, 3), refusals=clock['refusals'], goal_id=committed.get('goal_id'))
            if not held:
                self._release_commitment()
            return receipt
        if clock is None:
            return dict(base, held=True, reason='admitted', clock_running=False)
        if clock['feasible_since'] is None:
            clock['feasible_since'] = now
        admitted_s = now - clock['feasible_since']
        reset = admitted_s >= grace
        receipt = dict(base, held=True, reason='admitted', clock_running=True, elapsed_s=round(now - clock['started'], 3),
                       admitted_s=round(admitted_s, 3), refusals=clock['refusals'], clock_reset=reset)
        if reset:
            self._commit_release_clock = None
        return receipt

    def _count_room_refusals(self, goals, rows=None):
        """Per persistent room, the admission rows refused since the room's need last decreased (need_v1 receipt
        `refused_rows`; the catalog's `room_scheduler.need` arrives with the goal batch). Only with room fields on."""
        if not self._room_fields_active():
            return None
        counts = getattr(self, '_room_refused_rows', None)
        if counts is None:
            counts = self._room_refused_rows = {}
        need = ((goals.get('room_scheduler') or {}).get('need') or {}) if isinstance(goals, Mapping) else {}
        seen = getattr(self, '_room_need_seen', None) or {}
        for room, value in need.items():
            if room in seen and value < seen[room]:
                counts.pop(int(room), None)
        if need:
            self._room_need_seen = dict(need)
        if rows is not None:
            for row in rows:
                room = row.get('room')
                if room not in (None, 0) and not row.get('feasible') and not row.get('final_jit_revalidation'):
                    counts[int(room)] = counts.get(int(room), 0) + 1
        return {str(room): int(count) for room, count in sorted(counts.items())}

    def _commitment_held(self, kept, goals):
        """commitment_switch arrival_v1: the kept (committed) goal is held against the GOAL_SWITCH_RATIO replacement
        while its persistent room differs from the catalog's current room (the vehicle is on its way there). None
        under ratio_v1 (no receipt field); the rooms come from the goal batch (row ``room``, proposal_slate.rooms)."""
        policy = getattr(self, 'commitment_switch', 'ratio_v1')
        if policy == 'reached_v1':
            # the committed goal is never traded for a better-scoring candidate; it is released only by arrival,
            # the refusal memory, replan_v1 exhaustion or a contact (one flight: the 1.5 x switch plus the in-room gain
            # bias dropped cross-room goals whenever the route left the current room; no room model needed here)
            return dict(policy='reached_v1', held=True)
        if policy != 'arrival_v1':
            return None
        kept_room = kept.get('room')
        current_room = ((goals.get('proposal_slate') or {}).get('rooms') or {}).get('current_room')
        known = kept_room not in (None, 0) and current_room not in (None, 0)
        return dict(policy='arrival_v1', kept_room=kept_room, current_room=current_room,
                    held=bool(known and int(kept_room) != int(current_room)))

    def _replan_committed(self, committed, catalog_goals, candidates, rows, current, ownership):
        """commitment_policy replan_v1: the committed goal was refused at this admission (in the
        flights, the local obstacle check: a smoothed route grazing a door jamb). Before the commitment is dropped:
        1) the same goal again with the clearance-cost search (a route centred in free space); 2) up to COMMIT_NEARBY
        catalog goals within COMMIT_NEARBY_M of it, the same way; 3) otherwise hold (no new goal, the vehicle stops)
        for at most COMMIT_HOLD_S since the first refusal, then release. Every attempt is an ordinary admission route
        (local obstacle check included): nothing is admitted that the default check would refuse on the same route."""
        anchor = np.asarray(committed['target_pose_c2w_cv'], float)[:3, 3]
        nearby = [goal for goal in catalog_goals if goal['goal_id'] != committed['goal_id']
                  and np.linalg.norm(np.asarray(goal['target_pose_c2w_cv'], float)[:3, 3] - anchor) <= COMMIT_NEARBY_M]
        receipt = dict(policy='replan_v1', attempts=[], hold=False)
        previous, batch = getattr(self, 'route_clearance', 'none'), getattr(self, '_path_batch', None)
        try:
            self.route_clearance = 'clearance_cost_v1'
            for goal in [committed] + nearby[:COMMIT_NEARBY]:
                if batch is not None:
                    batch.pop(goal.get('goal_id'), None)  # search again, with clearance
                row = self._admission_route(goal, current, ownership)
                row['row_id'] = str(len(rows))
                rows.append(row)
                receipt['attempts'].append(dict(goal_id=goal['goal_id'], same_goal=goal is committed,
                                                feasible=bool(row.get('feasible')), rejection=row.get('rejection')))
                if row.get('feasible'):
                    row['commitment_replan'] = 'same_goal_clearance' if goal is committed else 'nearby_goal_clearance'
                    if all(g['goal_id'] != goal['goal_id'] for g in candidates):
                        candidates.append(goal)
                    self._commit_hold_started = None
                    return row, receipt
        finally:
            self.route_clearance = previous
        now = time.monotonic()
        started = getattr(self, '_commit_hold_started', None)
        if started is None:
            started = self._commit_hold_started = now
        receipt.update(hold=now - started < COMMIT_HOLD_S, hold_elapsed_s=round(now - started, 3))
        if not receipt['hold']:
            self._commit_hold_started = None
        return None, receipt

    def _clearance_paths(self, current, xyz):
        """The native goal search on a clearance-weighted view of its own free graph.
        Returned lengths are weighted costs; admission uses only their finiteness."""
        import hashlib as _hashlib
        from types import SimpleNamespace
        from raum.planning.metrics import as_array
        voxel = self._evidence.voxel_map
        dim, size = as_array(voxel.dim), as_array(voxel.size)
        occupied = as_array(voxel.occ_mask).astype(bool)
        key = _hashlib.sha1(np.packbits(occupied).tobytes()).hexdigest()
        cached = getattr(self, '_clearance_cache', None)
        if cached is None or cached[0] != key:
            cached = self._clearance_cache = (key, clearance_grid(occupied, dim, size))
        view = SimpleNamespace(size=voxel.size, dim=voxel.dim, bbox=voxel.bbox, voxel_centers=voxel.voxel_centers,
            graph=SimpleNamespace(dense_graph=ClearanceGraph(voxel.graph.dense_graph, cached[1])))
        return self._planner.path_planner.search_goal(current[:3, 3], xyz, view)

    def remember_route(self, row):
        """keep_route_v1: the selected row's target and native cells (with their positions)."""
        if getattr(self, 'route_memory', 'none') == 'none' or not row.get('native_path_cells'):
            return
        from raum.planning.metrics import as_array
        cells = np.asarray(row['native_path_cells'])
        self._route_memory = dict(target=np.asarray(row['target_pose_c2w_cv'])[:3, 3], cells=cells,
                                  xyz=as_array(self._evidence.voxel_map.index_2_xyz(cells)).astype(float))

    def _note_traversable(self, data):
        """The request graph is the 26-connected graph of margin | robot_space (navigation_cache.
        request_navigation, navigation.update_native_graph): the compiled search's graph."""
        if getattr(self, 'path_search', 'native_v1') != 'native_v1':
            margin, robot = np.asarray(data['margin'], bool), np.asarray(data['robot_space'], bool)
            self._admission_traversable = margin | robot
            self._admission_traversable_parts = (self._admission_traversable, margin, robot)

    def _heading_inputs(self):
        """Voxel view (cached per map object), camera field of view and declared pitch range."""
        from raum.planning.route_headings import VoxelView, observed_view
        voxel_map = self._evidence.voxel_map
        if self._heading_view is None or self._heading_view[0] is not voxel_map:
            if getattr(self, 'route_heading', 'slerp_v1') == 'observe_safe_v1':
                view = observed_view(voxel_map, float(getattr(self, 'observed_range_m', 6.)), getattr(self, 'surface_gap', 'range_v1'))
            else:
                view = VoxelView.from_voxel_map(voxel_map)
            self._heading_view = (voxel_map, view)
        k = np.asarray(self._evidence.intrinsics_px, float)
        fx, fy = (k[0, 0], k[1, 1]) if k.shape == (3, 3) else (k[0], k[1])  # 3x3 K or fx, fy, cx, cy
        h, w = (float(v) for v in self._evidence.resolution)
        # The declared embodiment pitch range lives on the agent (its attitude guard); catalog planners
        # have the planning band in degrees.
        pitch = getattr(getattr(self, 'goal_agent', None), 'pitch_range_rad', None)
        if pitch is None and getattr(self, 'camera_pitch_range_deg', None) is not None:
            pitch = tuple(np.radians(self.camera_pitch_range_deg))
        return self._heading_view[1], 2. * math.atan(w / (2. * fx)), 2. * math.atan(h / (2. * fy)), pitch

    def _timed_route(self, current, route, timed):
        """Continuous motion with a route heading policy: the yaw
        along the route is optimised as for exact routes over the timed horizon, then the shaped route is
        time-parameterised keeping those headings (no forward-facing override); the catalog ranking reads
        the same route_heading receipt. slerp_v1 is the plain timed route as before."""
        heading = getattr(self, 'route_heading', 'slerp_v1')
        if heading == 'slerp_v1' or not getattr(self, '_route_heading_active', True):
            return super()._timed_route(current, route, timed)
        start = timed.get('start')
        if start is not None and getattr(self, 'route_heading', 'slerp_v1') == 'observe_safe_v1':
            # Continuous motion: plan the views from the predicted take-over pose (the camera state the command
            # starts from), on the route after its point nearest to it, as timed_route_components joins it.
            start = np.asarray(start, dtype=float)
            positions = np.asarray([np.asarray(m, float)[:3, 3] for m in route])
            nearest = int(np.argmin(np.linalg.norm(positions - start[:3, 3], axis=1)))
            route = [start] + [np.asarray(m, float) for m in route[nearest + 1:]]
            if len(route) < 2:
                route = [start, start]
        moving = start is not None and float(timed.get('v0', 0.) or 0.) > 1e-3
        shaped, receipt = self._plan_headings(route, timed.get('horizon_s'), start_at_rest=not moving)
        receipt['policy'] = heading
        matrices, action, projection, duration = super()._timed_route(current, shaped, dict(timed, forward_facing=False))
        return matrices, action, dict(projection, route_heading=receipt), duration + self._extra_route_s(receipt)

    def _plan_headings(self, route, prefix_s, *, start_at_rest=True):
        """The route heading policy's (shaped route, receipt) over prefix_s of travel."""
        from raum.planning.route_headings import plan_observe_headings, plan_route_headings
        heading = getattr(self, 'route_heading', 'gain_lookahead_v1')
        view, hfov, vfov, pitch = self._heading_inputs()
        if heading == 'observe_safe_v1':
            return plan_observe_headings(route, view, self.motion, hfov_rad=hfov, vfov_rad=vfov, w_ahead=ROUTE_HEADINGS[heading],
                                         prefix_s=prefix_s, pitch_range=pitch, start_at_rest=start_at_rest,
                                         pitch_policy=getattr(self, 'observe_pitch_policy', 'band_v1'),
                                         pause_policy=getattr(self, 'observe_pause_policy', 'every_v1'))
        return plan_route_headings(route, view, self.motion, hfov_rad=hfov, vfov_rad=vfov,
                                   w_ahead=ROUTE_HEADINGS[heading] or .5, prefix_s=prefix_s, pitch_range=pitch)

    @staticmethod
    def _extra_route_s(receipt):
        """Seconds a heading plan adds to the route: look-around pauses and an in-place turn before departure."""
        return float(receipt.get('pause_s_total', 0.)) + float(receipt.get('start_turn_s', 0.))

    def _exact_route(self, current, route):
        sweep = getattr(self, 'view_sweep', 'none')
        prefix = getattr(self, 'max_execution_prefix_s', 2.)
        heading = getattr(self, 'route_heading', 'slerp_v1')
        if heading != 'slerp_v1' and getattr(self, '_route_heading_active', True):
            shaped, receipt = self._plan_headings(route, prefix)
            matrices, action, projection, _ = exact_route_components(current, shaped, self.motion, prefix)
            receipt['policy'] = heading
            return (matrices, action, dict(projection, route_heading=receipt),
                    route_duration(current, route, self.motion) + self._extra_route_s(receipt))
        if sweep == 'stop_pan_v1':
            return stop_pan_components(current, route, self.motion, prefix, self.view_sweep_rad)
        if sweep == 'travel_sweep_v1':
            matrices, action, projection, _ = exact_route_components(
                current, travel_sweep(route, self.view_sweep_rad), self.motion, prefix)
            projection = dict(projection, view_sweep=dict(policy=sweep, amplitude_rad=self.view_sweep_rad,
                                                          wavelength_m=TRAVEL_SWEEP_WAVELENGTH_M))
            return matrices, action, projection, route_duration(current, route, self.motion)
        return super()._exact_route(current, route)

    def route(self, target, cells, position_id, heading_id):
        memory = self._route_memory if getattr(self, 'route_memory', 'none') == 'keep_route_v1' else None
        if memory is None or len(cells) == 0 or \
                np.linalg.norm(validate_se3(target)[:3, 3] - memory['target']) > ROUTE_KEEP_TARGET_M:
            return super().route(target, cells, position_id, heading_id)
        from raum.planning.metrics import as_array
        voxel = self._evidence.voxel_map
        xyz = as_array(voxel.index_2_xyz(memory['cells'])).astype(float)
        new = as_array(voxel.index_2_xyz(np.asarray(as_array(cells)))).astype(float)
        if xyz.shape != memory['xyz'].shape or not np.allclose(xyz, memory['xyz'], atol=1e-5):
            return dict(super().route(target, cells, position_id, heading_id), route_memory='grid_changed')
        here = validate_se3(self._evidence.current_pose)[:3, 3]
        start = int(np.argmin(np.linalg.norm(xyz - here, axis=1)))
        kept = memory['cells'][start:]
        length = lambda points, first: float(np.linalg.norm(np.diff(np.vstack((first, points)), axis=0), axis=1).sum())
        if len(kept) < 2 or length(xyz[start:], here) > ROUTE_KEEP_RATIO * length(new, here) + ROUTE_KEEP_SLACK_M:
            return dict(super().route(target, cells, position_id, heading_id), route_memory='replaced_longer')
        row = super().route(target, kept, position_id, heading_id)
        if row['feasible']:
            return dict(row, route_memory='kept')
        return dict(super().route(target, cells, position_id, heading_id), route_memory='replaced_infeasible',
                    route_memory_rejection=row['rejection'])

    def admit_goals(self, snapshot, evidence, accepted, pin, now, request, goals):
        """At most three paths, then final JIT supply/graph/selected-route check."""
        started = time.monotonic()
        self._catalog_phases = METRICS.PhaseRecorder(self._check_recovery_deadline)
        rows, arrays, anchors = [], {}, {}
        if getattr(self, 'route_repair', 'none_v1') != 'none_v1':
            # route_repair: this decision's budget (route_repair.DECISION_WALL_S) and its searches, so the final
            # check of the selected row finds the detour its candidate attempt searched
            self._route_repair_spent_s, self._route_repair_cache = 0., {}
        if getattr(self, 'route_rules', 'none_v1') != 'none_v1':
            # route_rules: this decision's search state and its re-search budget (route_rules.DECISION_WALL_S)
            self._route_rules_state, self._route_rules_spent_s = None, 0.
        map_policy = getattr(self, 'goal_map_policy', 'exact_map_v1')
        lifetime=getattr(self,'goal_score_lifetime_s',2.)
        lifetime_options=({'goal_score_lifetime_s':lifetime} if lifetime!=2. else {})
        lineage = dict(goal_map_policy=map_policy,
            pose_source_age_policy=getattr(self, 'pose_source_age_policy', 'bounded_v1'),
            source_age_upper_bound_enforced=getattr(self, 'pose_source_age_policy', 'bounded_v1') != 'no_upper_bound_v1',
            goal_dependency_identity=METRICS.serial(goals.get('dependency_identity')),
            admission_dependency_identity=METRICS.serial(request['dependency_identity']))
        if lifetime!=2.:lineage['goal_score_lifetime_s']=lifetime
        first_feasible = getattr(self, 'goal_admission_policy', 'compare3_v1') == 'first_feasible_v1'
        if first_feasible:
            lineage['goal_admission_policy'] = 'first_feasible_v1'
        try:
            self._bind_stage(snapshot, evidence, accepted, pin, now, request, slow=False)
            candidates = validate_goal_batch(goals, request['dependency_identity'],
                evidence.gravity_transform, time.monotonic(), map_policy=map_policy, **lifetime_options)
            cross_map = _canonical(goals['dependency_identity']) != _canonical(request['dependency_identity'])
            lineage.update(policy_credit_eligible=not cross_map,
                gain_scope='historical_native_gain' if cross_map else 'same_map_native_gain')
            if cross_map:
                # Goal expiry is an ordinary unavailable proposal. Preserve the
                # original action/cancellation timeout classification separately.
                self._goal_stage_context['_goal_expires_monotonic_s'] = goals['expires_monotonic_s']
            current, ownership = self._prepare_admission(goals['topology'], **({'cross_map': True} if cross_map else {}))
            by_score = getattr(self, 'goal_candidates', 'room') == 'global'
            commit = by_score or getattr(self, 'goal_commitment', False)
            committed = getattr(self, '_committed_goal', None) if commit else None
            release_clock = getattr(self, 'commitment_release', 'none') == 'single_clock_v1'
            if committed is not None and np.linalg.norm(
                    current[:3, 3] - np.asarray(committed['target_pose_c2w_cv'])[:3, 3]) < GOAL_REACHED_M:
                committed = self._committed_goal = None
            if committed is None:
                self._commit_hold_started = None
                self._commit_grace_started = None
                if release_clock:
                    self._commit_release_clock = None   # no commitment, no release clock
            elif getattr(self, 'commitment_switch', 'ratio_v1') == 'arrival_v1':
                # arrival_v1: a re-proposed goal at the committed goal's place (same persistent room) is the same
                # commitment; the commitment follows the fresh row (its gain, room and goal_id), so the catalog's
                # own re-proposal keeps the hold instead of competing with a stale copy.
                same = self._same_place_goal(committed, candidates)
                if same is not None and same['goal_id'] != committed['goal_id']:
                    lineage['commitment_identity'] = dict(policy='arrival_v1', previous_goal_id=committed['goal_id'],
                        goal_id=same['goal_id'], room=same.get('room'), distance_m=round(float(np.linalg.norm(
                            np.asarray(same['target_pose_c2w_cv'], float)[:3, 3]
                            - np.asarray(committed['target_pose_c2w_cv'], float)[:3, 3])), 4))
                    committed = self._committed_goal = copy.deepcopy(same)
            refusal_basis = None
            if getattr(self, 'goal_refusal_memory', 'none') == 'recent_refusal_v1':
                from raum.planning.goal_refusals import make_basis, filter_refused_goals
                metadata = snapshot.metadata
                refusal_basis = make_basis(request.get('episode_id'), metadata.get('estimator_instance_id'),
                    metadata.get('estimator_gauge_generation'), evidence.gravity_transform)
                with self._catalog_phases.phase('goal_refusal_memory'):
                    candidates, committed, refusal_receipt = filter_refused_goals(
                        candidates, committed, getattr(self, '_goal_refusal_records', ()), refusal_basis,
                        current, time.monotonic()-request['epoch_monotonic_s'])
                if refusal_receipt['committed_withheld']:
                    self._committed_goal = None
                lineage['goal_refusal_memory'] = refusal_receipt
            if getattr(self, 'goal_set_aside', 'none') == 'own_end_v1':
                # goal_set_aside own_end_v1 (planning/own_ends.py): goals the method's own plan ends repeatedly did not
                # reach from here are withheld, the committed goal too; the host's records travel with the decision.
                from raum.planning.own_ends import make_basis as own_end_basis, filter_set_aside_goals
                metadata = snapshot.metadata
                own_basis = own_end_basis(request.get('episode_id'), metadata.get('estimator_instance_id'),
                    metadata.get('estimator_gauge_generation'), evidence.gravity_transform)
                with self._catalog_phases.phase('goal_set_aside'):
                    candidates, committed, set_aside_receipt = filter_set_aside_goals(
                        candidates, committed, getattr(self, '_goal_own_end_records', ()), own_basis,
                        current, time.monotonic()-request['epoch_monotonic_s'])
                if set_aside_receipt['committed_withheld']:
                    self._committed_goal = None
                lineage['goal_set_aside'] = set_aside_receipt
            limit = getattr(self, 'admission_candidates', 3)
            if getattr(self, 'goal_taboo', 'none') == 'recent_target_v1':
                now_s = time.monotonic()
                history = [(t, p) for t, p in getattr(self, '_target_history', []) if now_s - t < GOAL_TABOO_S]
                self._target_history = history
                def taboo(goal):
                    xyz = np.asarray(goal['target_pose_c2w_cv'], float)[:3, 3]
                    return sum(np.linalg.norm(xyz - p) < GOAL_TABOO_M for _, p in history) >= GOAL_TABOO_COUNT
                kept = [goal for goal in candidates if not taboo(goal)]
                lineage['goal_taboo_skipped'] = len(candidates) - len(kept)
                if kept:
                    candidates = kept
            catalog_goals = list(candidates)  # the whole ranked catalog (replan_v1 looks for goals near the committed one)
            candidates = candidates[:limit] + ([committed] if committed is not None and all(
                goal['goal_id'] != committed['goal_id'] for goal in candidates[:limit]) else [])
            # Route headings cost CPU time inside the decision deadline: candidate attempts need them
            # only when they are scored (joint_path_v1); the final re-validated route always has them.
            self._route_heading_active = getattr(self, 'goal_admission_policy', 'compare3_v1') == 'joint_path_v1'
            if getattr(self, 'path_search', 'native_v1') != 'native_v1' and candidates:
                targets = [np.asarray(goal['target_pose_c2w_cv'], float)[:3, 3] for goal in candidates]
                paths, lengths = self._catalog_phases.call('admission_paths', self._compiled_paths, current, targets)
                self._path_batch = {goal['goal_id']: ([path], [length])
                                    for goal, path, length in zip(candidates, paths, lengths)}
            for goal in candidates:
                if first_feasible:
                    is_committed = committed is not None and goal['goal_id'] == committed['goal_id']
                    if not is_committed and any(row.get('feasible') for row in rows):
                        continue
                elif goal is not committed and sum(1 for row in rows if row.get('feasible')) >= 3:
                    continue  # Original object/order behavior remains the default.
                self._check_recovery_deadline('fast_candidate_entry')
                row = self._admission_route(goal, current, ownership, **({'cross_map': True} if cross_map else {}))
                if cross_map:
                    row.update(copy.deepcopy(lineage))
                row['row_id'] = str(len(rows))
                rows.append(row)
            viable = [row for row in rows if row.get('feasible')]
            selected = None if not viable else min(viable, key=lambda row: (
                0 if by_score else CLASS_ORDERS[getattr(self, 'goal_class_order', 'static_first_v1')][row['priority_class']],
                -row['score'], row['goal_id']))
            if committed is not None:
                # Like R3CON, keep flying to the chosen goal until reached: equal
                # gains otherwise flip the goal (and the heading) every replan.
                kept = next((row for row in viable if row['goal_id'] == committed['goal_id']), None)
                hold = False
                if kept is None and getattr(self, 'commitment_policy', 'none') == 'replan_v1' and not cross_map:
                    kept, replan = self._replan_committed(committed, catalog_goals, candidates, rows, current, ownership)
                    lineage['commitment_replan'] = replan
                    hold = replan['hold']
                if kept is None and release_clock:
                    # single_clock_v1: one release clock per commitment; at commitment_grace_s it releases whatever
                    # the replan_v1 hold says, and the admission proceeds to the feasible candidates
                    released = self._commitment_release_refused(committed, goals, hold)
                    lineage['commitment_release'] = released
                    policy = getattr(self, 'commitment_hold', 'stop_v1')
                    if (released['held'] and selected is not None
                            and (policy == 'feasible_first_v1' or policy == 'feasible_first_same_room_v1'
                                 and released['reason'] == 'replan_hold')):
                        # feasible_first_v1: the hold never stops the vehicle while another row is feasible;
                        # feasible_first_same_room_v1: only the replan_v1 hold (the cross-room grace stays)
                        released.update(held=False, held_reason=released['reason'], reason='feasible_alternative',
                                        alternative_goal_id=selected['goal_id'])
                        self._release_commitment()
                        committed = None
                    if released['held']:
                        selected = None  # keep the commitment; no new goal this decision (the vehicle stops)
                elif kept is None:
                    grace = self._commitment_grace(committed, goals)
                    if grace is not None:
                        lineage['commitment_grace'] = grace
                    if hold or grace is not None and grace['held']:
                        selected = None  # keep the commitment; no new goal this decision (the vehicle stops)
                    else:
                        self._committed_goal = None
                else:
                    self._commit_grace_started = None
                    held = self._commitment_held(kept, goals)
                    if held is not None:
                        lineage['commitment_switch'] = held
                    if (selected is None or held is not None and held['held']
                            or selected['score'] < GOAL_SWITCH_RATIO * kept['score']):
                        selected = kept
            jit = None
            if selected is not None:
                # New hits may invalidate a formerly safe allowance/graph: the final observation
                # is ingested again and, when the allowance or ledger changed, allowance and graph
                # are built again and the selected path recomputed (_revalidate_admission). The
                # entire smoothed prefix is rechecked; no prior route receipt is carried forward.
                before = copy.deepcopy(self._local_safety_receipt)
                current, ownership, jit = self._revalidate_admission(goals['topology'], **({'cross_map': True} if cross_map else {}))
                target = next(g for g in candidates if g['goal_id'] == selected['goal_id'])
                self._route_heading_active = True
                clearance = getattr(self, 'route_clearance', 'none')
                if selected.get('commitment_replan'):
                    self.route_clearance = 'clearance_cost_v1'  # the re-planned route, not the refused default one
                try:
                    final = self._admission_route(target, current, ownership, **({'cross_map': True} if cross_map else {}))
                finally:
                    self.route_clearance = clearance
                if selected.get('commitment_replan'):
                    final['commitment_replan'] = selected['commitment_replan']
                final.update(row_id=selected['row_id'], final_jit_revalidation=True,
                    initial_local_obstacle_safety=before)
                if cross_map:
                    final.update(copy.deepcopy(lineage))
                rows[int(selected['row_id'])] = final
                continuing = release_clock and committed is not None and selected is kept
                selected = final if final.get('feasible') else None
                if commit and selected is not None:
                    self._committed_goal = copy.deepcopy(target)
                if release_clock:
                    note = self._commitment_release_final(committed, continuing, selected is not None)
                    if note is not None and 'commitment_release' not in lineage:
                        lineage['commitment_release'] = note
                if selected is not None and getattr(self, 'goal_taboo', 'none') == 'recent_target_v1':
                    self._target_history = getattr(self, '_target_history', []) + [
                        (time.monotonic(), np.asarray(target['target_pose_c2w_cv'], float)[:3, 3])]
                if selected is not None and refusal_basis is not None:
                    selected['refusal_memory_basis'] = dict(basis=list(refusal_basis),
                        start_pose=current.tolist(), target_pose=np.asarray(target['target_pose_c2w_cv']).tolist(),
                        dependency_identity=METRICS.serial(request['dependency_identity']),
                        source_ref={key: METRICS.serial(request.get(key)) for key in
                                    ('anchor_id', 'reference_time_s', 'state_ref')},
                        gravity_transform=validate_se3(evidence.gravity_transform).tolist())
            validate_goal_batch(goals, request['dependency_identity'], evidence.gravity_transform,
                time.monotonic(), map_policy=map_policy, **lifetime_options)
            self._check_recovery_deadline('fresh_action_publication')
            refused = self._count_room_refusals(goals, rows)
            if refused is not None:
                lineage['room_refusals'] = refused
            choice = None if selected is None else int(selected['row_id'])
            receipt = dict(schema='goal_action_split_admission_v1', rows=rows,
                qualification=dict(admitted=True, semantic_room_qualification=False),
                room_choice=dict(selected_row=choice, selected_class=None if selected is None else
                    selected['priority_class'], requested_phase=None if selected is None else selected['priority_class']),
                proposal_id=goals['proposal_id'], ownership_diagnostics=ownership,
                dependency_identity=METRICS.serial(request['dependency_identity']),
                position_count=len(rows), route_count=len(rows), native_query_count=0,
                selection_policy=('top3_class_then_gain_over_1_plus_actual_duration_v1' if limit == 3 else
                                  'first3_feasible_of_top%d_class_then_gain_over_1_plus_actual_duration_v1' % limit),
                request_id=request['request_id'], original_anchor_id=request['anchor_id'],
                original_reference_time_s=request['reference_time_s'],
                original_action_deadline_monotonic_s=request['action_deadline_monotonic_s'],
                local_obstacle_safety=copy.deepcopy(self._local_safety_receipt),
                final_jit_prepare_reused=None if jit is None else jit['reused'], final_jit_prepare_check=jit,
                runtime_phases=self._catalog_phases.receipt(), wall_s=time.monotonic() - started,
                **lineage)
            if getattr(self, 'goal_admission_policy', 'compare3_v1') == 'joint_path_v1':
                receipt.update(selection_policy='top3_feasible_class_then_joint_goal_and_path_gain_over_1_plus_duration_v1')
            if first_feasible:
                receipt.update(selection_policy='first_feasible_ranked_with_committed_ratio_and_full_final_jit_v1',
                    candidate_attempt_count=len(rows), comparison_feasible_count=len(viable),
                    final_jit_attempted=bool(viable))
            return METRICS.serial(receipt), arrays, anchors
        except (GoalUnavailable, _LocalObstacleRejected) as error:
            receipt, arrays, anchors = self._unqualified('goal_admission:' + str(error), started)
            receipt.update(schema='goal_action_split_admission_v1',
                attempted_rows=METRICS.serial(rows), runtime_phases=self._catalog_phases.receipt(),
                local_obstacle_safety=copy.deepcopy(self._local_safety_receipt), **lineage)
            return receipt, arrays, anchors
        finally:
            self._goal_stage_context = None
            self._goal_current_navigation = None
            self._route_heading_active = True
            self._path_batch = None
            self._admission_prepared = self._local_obstacle_inputs = self._local_obstacle_replay = None
