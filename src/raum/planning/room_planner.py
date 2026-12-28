"""Sensor-only room acquisition using native R3CON queries and executable routes.

CPU-safe imports. ``NativeBoundary`` is the actual device boundary; a substitute
may be injected only for CPU contract tests. This module never opens evaluator
catalogs or simulator services. Native deficit is observed remaining need, not
calibrated expected marginal improvement; that distinction is logged explicitly.
"""
import copy
from dataclasses import replace
import json
from collections import deque
import math
import time
from types import SimpleNamespace

import numpy as np
from raum.planning.operational_volume import (
    normalize_planning_volume, is_default_planning_volume, within_planning_volume)

import raum.planning.regions as REGIONS
import raum.policy.room_priority as POLICY
import raum.planning.metrics as METRICS
import raum.planning.navigation as NAVIGATION
from raum.planning.rooms import assign_nearest_rooms, room_floor_ceiling, segment_rooms, segment_rooms_policy
from raum.planning.evidence import validate_se3
from raum.planning.base_planner import RaumAgent, CandidateNoMotion, relative_truncated_action, route_execution_time
from raum.planning.metrics import as_array
from raum.planning.routes import exact_route_components, timed_route_components


def _cells(array):
    a = np.asarray(array)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or np.any(a != np.floor(a)):
        raise ValueError("native cell keys must be finite integer Nx3")
    return REGIONS.validated_keys(a)


def _finite(value):
    if type(value) in (int,float,bool):
        try:return math.isfinite(value) and value >= 0
        except OverflowError:pass
    if isinstance(value,np.floating) and value.dtype.itemsize<=8:
        return math.isfinite(value) and value >= 0
    return isinstance(value, (int, float, np.number)) and np.isfinite(value) and value >= 0


def _cell_id(key):
    return ":".join(str(value) for value in key)



MAX_CAMERA_PITCH_DEG = 35.  # planner frame is gravity-aligned, z up
ROOM_CANDIDATES = 8  # of 12 global candidates sampled inside the current room
ROOM_FOCUS = 5.  # current-room goals win unless an outside goal has 5x the utility
# room_scheduler need_v1 (2026-11-07, apartment_1 d0 coverage analysis: every flight left one room 5-10 points short,
# entered last while the vehicle loitered in rooms already >= 0.95 observed). Per persistent room (rooms.RoomLedger)
# the remaining need is the number of remaining-need voxels (the explore view's unexplored mask) whose floor-plan
# column the room owns. The focus room is the current room while its need >= room_leave_need, otherwise the room
# with the largest need / (1 + travel s); it changes only when the candidate's need exceeds ROOM_SWITCH_HYSTERESIS x
# the focus room's. Candidates in the focus room get room_focus_gain (today's ROOM_FOCUS by default), candidates in
# rooms with need < room_leave_need get room_done_multiplier, others 1.
# need_v2 (from the receipts of two flights on apartment_1): the scheduler decides where, R3CON's utility
# decides which view there. need_v1's focus gain (x5) lost to the catalog ranking's division by route duration: at 255 s
# of one flight the living room's rows (gain 49 k, 22.5 s away) scored 2977 against 5338 for a row of a finished room 6.6 s
# away, the room was focused for 36 s without a goal there and was then stall-released for not progressing. need_v2
# (1) ranks the focus rows (focus room, or the frontier cluster's rows) first in the catalog, ordered among themselves
# by the catalog score, all other rows after them, so admission (first feasible) flies to the focus whenever one of its
# rows is feasible; (2) starts a focus room's stall clock when the vehicle is in the room, or after twice the room's
# travel time at focus start if it never arrives (ROOM_ARRIVAL_ALLOWANCE). Rows record room_focus.
ROOM_SCHEDULERS = ('none', 'need_v1', 'need_v2')
ROOM_ARRIVAL_ALLOWANCE = 2.  # need_v2: x the focus room's travel s before its stall clock starts without arrival
# Progress-based release (a flight on apartment_1 at D0: room 1's need fell 1504 -> 73 by 98 s and sat at 58-73 for 190 s,
# never under room_leave_need, because the residual need was unreachable): a focus room whose need has not fallen by
# room_stall_drop (default max(10 % of its need at focus start, 20 voxels)) within room_stall_s of decisions is
# treated as done for scheduling (stall_release event) until its need grows by that drop again.
ROOM_SCHEDULER_DEFAULTS = dict(room_leave_need=50, room_focus_gain=ROOM_FOCUS, room_done_multiplier=1.,
                               room_stall_s=30., room_stall_drop=None)
ROOM_SWITCH_HYSTERESIS, ROOM_TRAVEL_SPEED_M_S = 1.5, .5
ROOM_STALL_DROP_FRACTION, ROOM_STALL_DROP_MIN = .1, 20.
# Frontier focus (a flight on apartment_1 at D0: the third room never had a ledger room until 253 s, seen only through an
# opening; from 160 s every known room was done and the focus stayed None for 26 catalogs while the planner polished
# the known rooms): with no room candidate the focus is the frontier cluster (nav frontier columns, 8-connected)
# with the most unexplored voxels within frontier_reach_m of its columns outside the done rooms, per (1 + travel s);
# candidates within frontier_focus_m of the cluster carry room_focus_gain.
FRONTIER_FOCUS_DEFAULTS = dict(frontier_reach_m=2., frontier_focus_m=1.)


def global_goal_gain(raw_utility, near_reward, in_current_room, map_driven, focus='legacy5_v1'):
    """Only the named current-room multiplier changes; native utility is untouched."""
    if focus not in ('legacy5_v1', 'uniform_v1'):
        raise ValueError('unsupported global_room_focus')
    multiplier = ROOM_FOCUS if focus == 'legacy5_v1' and in_current_room and not map_driven else 1.
    return float((raw_utility + near_reward) * multiplier), float(multiplier)

# near_view far_surface_v1: a surface point seen only from farther than NEAR_CLEAR_M (native
# renderability min observation distance) owes a close view; a global goal earns NEAR_WEIGHT per
# such point it sees within NEAR_CLEAR_M in its heading's FOV, so ~200 points match a typical
# goal utility (3e7-5e7; at R3CON's explore weight 1000 the term was 0.2% of the gain).
# The debt clears as soon as the point has been observed from within NEAR_CLEAR_M.
NEAR_CLEAR_M, NEAR_WEIGHT = 1.5, 2e5
# explore_first_v1: while a catalog position still sees EXPLORE_FIRST_MIN_VOXELS unexplored voxels
# (R3CON's explore count; 16 m^3 at 0.2 m), goals rank by R3CON's utility alone and the near-view
# reward (which otherwise outweighed whole unexplored rooms) is only used once exploration is done.
EXPLORE_FIRST_MIN_VOXELS = 2000
# goal_proposals map_driven_v1 (map_proposals): frontier and near-view bins and slots.
MAP_CLUSTER_M, MAP_FRONTIER_SLOTS, MAP_NEAR_SLOTS, NEAR_STANDOFF_M = 1., 5, 4, (.6, 1.4)
MIN_FLOOR_CLEARANCE_M, MIN_CEILING_CLEARANCE_M = .3, .3  # goal heights stay inside the room
LOW_VIEW_HEIGHT_M = .5  # low goal views (under tables), above the estimated floor
# goal_heights band_v1 (the in-room candidates must reach the heights between the estimated floor
# and ceiling, not only the current height and floor + 0.5 m, which ratchets the flight down to table-top height):
# the second view of every other floor-plan position is a high view HIGH_VIEW_BELOW_M under the usable band's top.
GOAL_HEIGHT_POLICIES = ('two_v1', 'band_v1')
HIGH_VIEW_BELOW_M = .2


def room_column_heights(k, current_z, floor, ceiling, policy='two_v1', low_view_m=LOW_VIEW_HEIGHT_M):
    """Target heights of the k-th chosen floor-plan position in the current room: the current height, then the low
    view (two_v1; band_v1: odd k), or the high view just below the usable band's top (band_v1: even k). The low
    view sits ``low_view_m`` above the estimated floor (the room's 10th height percentile of occupied cells; one flight
    on apartment_1 estimated it 0.08 m below the real floor, so the 0.5 m low view put the body 0.42 m above the
    floor, inside the body sweep's 0.5 m floor clearance: option low_view_height_m)."""
    if policy not in GOAL_HEIGHT_POLICIES:
        raise ValueError('goal_heights must be one of ' + ', '.join(GOAL_HEIGHT_POLICIES))
    low = floor + float(low_view_m)
    if policy == 'two_v1' or k % 2:
        return (current_z, low)
    return (current_z, max(low, ceiling - MIN_CEILING_CLEARANCE_M - HIGH_VIEW_BELOW_M))

# local_conflict_response truncate_v1 (reactive_v1): the prefixes tried for a locally refused route.
TRUNCATE_BACKOFF_M, TRUNCATE_MIN_M = .2, .3


def _frame_bank_compact(result):
    """The JSON receipt of one frame-bank certification (no sample arrays)."""
    keep = ('kind', 'admitted', 'reason', 'd_cert_m', 'prefix_m', 'max_progress_m', 'turn_end_s', 'first_state',
            'first_index', 'receipt', 'pin')
    return {key: result.get(key) for key in keep if key in result}
TRUNCATABLE_LOCAL_REASONS = ('native_occupied_route_supercover', 'recent_local_hit_route_supercover',
                             'native_occupied_body_clearance', 'recent_local_hit_body_clearance')

class _LocalObstacleRejected(ValueError):
    """A required local planning constraint is unavailable or conflicts."""


def restrict_start_allowance(robot_space, grid_header, current, policy='native_v1'):
    """Restrict controller allowance only; observed/free/occupied arrays are untouched."""
    if policy == 'native_v1':
        return robot_space, None
    if policy != 'current_cell_v1':
        raise ValueError('unsupported start_allowance_policy')
    mask=np.asarray(robot_space)
    origin,size,dim=NAVIGATION.LocalObstacleLedger._grid(grid_header)
    if mask.dtype!=np.bool_ or mask.ndim!=1 or mask.size!=math.prod(map(int,dim)):
        raise ValueError('start allowance requires a complete aligned Boolean mask')
    cell=np.floor((validate_se3(current)[:3,3]-origin)/size).astype(np.int64)
    result=np.zeros_like(mask)
    if np.all(cell>=0) and np.all(cell<dim):
        index=int((cell[0]*dim[1]+cell[1])*dim[2]+cell[2])
        result[index]=mask[index]
    return result,dict(policy=policy,current_camera_key=cell.tolist(),native_allowance_count=int(mask.sum()),
                       restricted_allowance_count=int(result.sum()),observed_masks_mutated=False)


class NativeBoundary:
    """Unchanged native query, heading, graph search and orientation calls."""
    def prepare(self, owner, current):
        import torch
        evidence, planner = owner._evidence, owner._planner
        planner.pose = torch.as_tensor(current, dtype=torch.float32).cpu()
        # Robot-space allowance is native controller input only. The extraction
        # below excludes these allowances from region and completion evidence.
        voxel = evidence.voxel_map
        recorder = owner._catalog_phases
        robot_space = recorder.call('native_prepare_robot_space', planner.get_robot_space, voxel)
        prepared = getattr(evidence, 'navigation_cache', None)
        if prepared is not None:
            from raum.planning.navigation_cache import validate_bundle, request_navigation, navigation_data
            context = owner._context
            metadata = context['metadata']
            identity = (metadata['episode_id'], metadata['estimator_instance_id'],
                metadata['estimator_gauge_generation'], context['revision'], context['manifest_sha256'])
            validate_bundle(prepared, identity)
            clipped = as_array(robot_space)
            if getattr(owner, 'local_obstacle_safety', False):
                clipped = recorder.call('local_obstacle_prepare', owner._prepare_local_obstacles,
                    prepared.header, current, clipped, prepared.masks['occupied'])
            request = recorder.call('native_prepare_cached_navigation', request_navigation,
                prepared, voxel, clipped, source_identity=identity,
                check=owner._check_recovery_deadline if owner.room_runtime_policy == 'causal_room_runtime_v1' else None)
            result = navigation_data(request)
            voxel.graph.dense_graph = result['graph']
            result.update(sphere=as_array(planner.fibonaccisphere.points), fov=as_array(planner.fibonaccisphere.fov_mask))
            if getattr(owner, 'local_obstacle_safety', False):
                result['local_obstacle_safety'] = copy.deepcopy(owner._local_safety_receipt)
            recorder.annotations['prepared_gaussian_navigation'] = True
            return result
        key_table = None
        header = None
        with recorder.phase('native_prepare_header_validation'):
            # Reuse only these current-call copies, never observed graph/masks.
            # The exact actual content is still checked on every catalog.
            geometry = dict(keys=as_array(voxel.voxel_indices), centers=as_array(voxel.voxel_centers),
                origin=as_array(voxel.bbox)[0], size=as_array(voxel.size))
            if getattr(owner,'neighbor_policy','original_v1') == 'canonical_keys_v1':
                from raum.planning.graph_keys import matches_header, prepare_graph_key_table
                header,header_hit,header_digest = owner._grid_cache.geometry(geometry)
                key_table = getattr(owner,'_graph_key_table',None)
                hit = matches_header(key_table,header)
                if not hit:key_table=prepare_graph_key_table(header)
                owner._graph_key_table=key_table
                recorder.annotations['native_key_table_hit']=bool(hit)
                recorder.annotations['native_prepare_header']=dict(hit=header_hit,
                    content_sha256=header_digest, cell_count=len(header['keys']))
            else:
                recorder.annotations['native_key_table_hit']=False
        occupied_cpu = None
        if getattr(owner, 'local_obstacle_safety', False):
            with recorder.phase('local_obstacle_prepare'):
                if header is None:
                    header, _, _ = owner._grid_cache.geometry(geometry)
                occupied_cpu = as_array(voxel.occ_mask)
                clipped = owner._prepare_local_obstacles(header, current, as_array(robot_space), occupied_cpu)
                robot_space = torch.as_tensor(clipped, dtype=robot_space.dtype, device=robot_space.device)
        margin=None
        if (getattr(owner,'neighbor_policy','original_v1')=='canonical_keys_v1'
                and NAVIGATION.native_margin_reuse_supported(voxel)):
            margin=recorder.call('native_prepare_margin',lambda:voxel.free_mask_w_margin)
        recorder.annotations['native_margin_reused_within_prepare']=margin is not None
        captures=[]
        capture=captures.append if getattr(owner,'neighbor_policy','original_v1')=='canonical_keys_v1' else None
        free_cpu=unexplored_cpu=observed_margin=None
        if capture is not None and margin is not None:
            free_cpu,unexplored_cpu=as_array(voxel.free_mask),as_array(voxel.unexplored_mask)
            observed_margin=as_array(margin)&free_cpu&~unexplored_cpu
        accelerated = recorder.call('native_prepare_graph_update', NAVIGATION.update_native_graph, voxel, robot_space,
            owner._check_recovery_deadline if owner.room_runtime_policy == "causal_room_runtime_v1" else None,
            key_table=key_table,margin_mask=margin,adjacency_capture=capture,observed_margin_mask=observed_margin)
        recorder.annotations["exact_initial_native_graph_v1"] = accelerated
        with recorder.phase('native_prepare_mask_copy'):
            result = dict(**geometry, free=as_array(voxel.free_mask) if free_cpu is None else free_cpu,
                    margin=as_array(voxel.free_mask_w_margin if margin is None else margin),
                    occupied=as_array(voxel.occ_mask) if occupied_cpu is None else occupied_cpu,
                    unexplored=as_array(voxel.unexplored_mask) if unexplored_cpu is None else unexplored_cpu,
                    robot_space=as_array(robot_space),
                    frontier=as_array(voxel.frontier_mask), graph=voxel.graph.dense_graph,
                    sphere=as_array(planner.fibonaccisphere.points),
                    fov=as_array(planner.fibonaccisphere.fov_mask),
                    adjacency_proof=captures[0] if captures else None,
                    native_graph_exact26_v1=_exact_native_graph(voxel, accelerated))
            if getattr(owner, 'local_obstacle_safety', False):
                result['local_obstacle_safety'] = copy.deepcopy(owner._local_safety_receipt)
            return result

    def query(self, owner, poses):
        import torch
        return owner.query_positions(torch.as_tensor(poses, dtype=torch.float32))

    def paths(self, owner, current, xyz):
        return owner._planner.path_planner.search_goal(current[:3, 3], xyz, owner._evidence.voxel_map)

    def native_heading(self, owner, output, index, sphere):
        rotation, _, _ = owner._planner.view_choose(output["metric"][index], output["visible"][index],
                                                   output["ray"][index], output["ray_voxel"][index])
        return int(np.argmax(sphere @ as_array(rotation)[:, 2]))

    def rotation(self, owner, direction):
        import torch
        from utils.operations import vec_to_rot
        return as_array(vec_to_rot(torch.as_tensor(direction, dtype=torch.float32, device=owner._evidence.device)))


def observed_navigation(data, grid_cache=None):
    """Validate aligned native masks and exclude unknown/controller-prior cells."""
    if '_prepared_navigation' in data:
        from raum.planning.navigation_cache import consume_navigation
        result = consume_navigation(data['_prepared_navigation'], data)
        # navigation_cache.request_navigation: rows of every margin | robot cell over the
        # 26-neighbourhood of that planning mask (loop-speed C1 provenance).
        result['native_graph_exact26_v1'] = True
        return result
    header,hit,digest=(NAVIGATION.GridCache() if grid_cache is None else grid_cache).geometry(data)
    keys,centers,origin,size,lookup=(header[key] for key in ("keys","centers","origin","size","lookup"))
    masks = {}
    for key in ("free", "margin", "occupied", "unexplored", "frontier"):
        value = np.asarray(data[key])
        if value.shape != (len(keys),) or value.dtype != np.bool_:
            raise ValueError("native mask must be aligned boolean: " + key)
        masks[key] = value
    raw = masks["free"] & ~masks["unexplored"]
    occupied = masks["occupied"] & ~masks["unexplored"]
    if np.any(raw & occupied) or np.any(masks["margin"] & ~masks["free"]):
        raise ValueError("contradictory native occupancy masks")
    graph = data["graph"]
    margin = raw & masks["margin"]
    candidates = np.flatnonzero(margin)
    margin[candidates] = [keys[i] in graph for i in candidates]
    robot = data.get("robot_space")
    if robot is not None:
        robot = np.asarray(robot)
        if robot.shape != (len(keys),) or robot.dtype != np.bool_:
            raise ValueError("native robot_space must be aligned boolean")
    prior = sum(not margin[index] for key in graph if (index := lookup.get(key)) is not None)
    return dict(keys=keys, keys_numeric=header["keys_numeric"], lookup=lookup, centers=centers, raw=raw, occupied=occupied, margin=margin,
                robot_space=robot, unexplored=masks["unexplored"], occupied_all=masks["occupied"],
                frontier=masks["frontier"] & margin, origin=origin, size=size,
                graph=graph, robot_prior_or_unknown_count=prior,
                grid_header=header,adjacency_proof=data.get('adjacency_proof'),
                geometry_cache=dict(hit=hit,content_sha256=digest),
                native_graph_exact26_v1=data.get('native_graph_exact26_v1') is True)


def _exact_native_graph(voxel, accelerated):
    """True when this prepare's graph is the 26-neighbourhood graph of margin | robot_space.

    The initial build by navigation.initial_native_edges[_prepared] is exact by
    construction. The native incremental update is exact when the held published
    VoxelMap.update_graph (planning mask = free_mask_w_margin + robot_space) and
    VoxelGrpah (add/remove rows over that mask) bindings are the unchanged ones.
    """
    if accelerated:
        return True
    kind = type(voxel)
    if kind.__module__ != 'mapping.voxel_map' or kind.__name__ != 'VoxelMap' or 'update_graph' in vars(voxel):
        return False
    update = kind.__dict__.get('update_graph')
    margin = kind.__dict__.get('free_mask_w_margin')
    graph = voxel.graph
    return bool(isinstance(margin, property) and getattr(voxel.update_graph, '__func__', None) is update
        and NAVIGATION._held_margin_binding(update, 'update_graph')
        and NAVIGATION._held_margin_binding(margin.fget, 'free_mask_w_margin')
        and not any(name in vars(graph) for name in ('update_graph', '_add_edges_bulk', '_remove_edges_bulk'))
        and getattr(graph.update_graph, '__func__', None) is type(graph).__dict__.get('update_graph')
        and NAVIGATION._held_margin_binding(type(graph).__dict__.get('update_graph'), 'graph_update_graph')
        and NAVIGATION._published(graph))


def _columns_in(columns, members):
    """Per row of ``columns`` (n, 2 integer column keys): whether the same row occurs in ``members`` (m, 2). Equal to
    ``(columns[:, None, :] == members[None, :, :]).all(axis=2).any(axis=1)`` without the n x m table (that broadcast
    took a third of the goal catalog's time on the 3DGS interiors in a py-spy profile)."""
    columns = np.asarray(columns, np.int64).reshape(-1, 2)
    members = np.asarray(members, np.int64).reshape(-1, 2)
    if not len(columns) or not len(members):
        return np.zeros(len(columns), bool)
    low = min(int(columns[:, 1].min()), int(members[:, 1].min()))
    span = max(int(columns[:, 1].max()), int(members[:, 1].max())) - low + 1
    return np.isin(columns[:, 0] * span + (columns[:, 1] - low), members[:, 0] * span + (members[:, 1] - low))


def region_cell_index(topology):
    """{cell key: region_id} over ``topology['regions']``; built once per catalog and shared."""
    return {tuple(cell): region["region_id"] for region in topology["regions"] for cell in region["cells"]}


def _camera_cell(nav, current):
    return REGIONS._key(np.floor((current[:3, 3] - nav["origin"]) / nav["size"]))


def _passable(nav):
    robot = nav["robot_space"] if nav.get("robot_space") is not None else np.zeros(len(nav["margin"]), bool)
    return nav["margin"] | (robot & ~nav["occupied_all"])


def _reachable_cells(nav, current):
    """Boolean mask (per nav cell) of the keys ``_reachable_keys`` returns.

    With ``native_graph_exact26_v1`` provenance the graph is the 26-neighbourhood graph of
    a planning mask that contains every passable cell, so the breadth-first search over
    passable cells equals the 26-connected component of the passable grid holding the
    camera cell (camera outside the graph: the camera cell alone; camera in the graph but
    not passable: the camera plus the components of its passable neighbours). Without
    that provenance (hand-built graphs) the original search is used.
    """
    lookup = nav["lookup"]
    mask = np.zeros(len(nav["margin"]), bool)
    if not nav.get("native_graph_exact26_v1"):
        rows = [lookup[key] for key in _reachable_keys(nav, current) if key in lookup]
        mask[rows] = True
        return mask
    from scipy import ndimage
    camera = _camera_cell(nav, current)
    index = lookup.get(camera)
    if index is None:
        return mask
    mask[index] = True
    if camera not in nav["graph"]:
        return mask
    passable = _passable(nav)
    keys = np.asarray(nav["keys_numeric"], np.int64).reshape(-1, 3)
    local = keys - keys.min(axis=0)
    grid = np.zeros(tuple(local.max(axis=0) + 1), bool)
    grid[local[:, 0], local[:, 1], local[:, 2]] = passable
    labels, _ = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    at_keys = labels[local[:, 0], local[:, 1], local[:, 2]]
    if passable[index]:
        return mask | (at_keys == at_keys[index])
    cell = local[index]
    low, high = np.maximum(cell - 1, 0), np.minimum(cell + 2, grid.shape)
    block = labels[low[0]:high[0], low[1]:high[1], low[2]:high[2]]
    components = np.unique(block[block > 0])
    if len(components):
        mask |= np.isin(at_keys, components)
    return mask


def _command_cap_index(timed_world, cap_s):
    """Index of the first timed sample later than ``cap_s`` into the command (None without a cap, without timed
    samples, or when the command is shorter). The admission then cuts the command there like any other violation:
    the platform scores the whole nominal command at submission against the frozen proxy and the actors' true
    future, and 42 % of a flight benchmark's refusals had their first contact beyond 2.5 s (the hand-over horizon,
    after which the route is re-planned anyway)."""
    if cap_s is None or not timed_world:
        return None
    cap = float(cap_s)
    # the cap counts from the first translating sample: the lead-in turn in place (30 deg/s cap: a 90 deg turn is
    # 3 s) carries no path risk, and counting it refused 788-910 rows per flight (two apartment_1 flights:
    # 19 m paths, every long command cut to its turn)
    start = None
    p0 = np.asarray(timed_world[0].get('c2w', np.eye(4)), float)[:3, 3]
    for i, sample in enumerate(timed_world):
        if start is None:
            p = np.asarray(sample.get('c2w', np.eye(4)), float)[:3, 3]
            if i > 0 and float(np.linalg.norm(p - p0)) > .01:
                start = float(timed_world[i - 1].get('t', 0.))
            else:
                continue
        if float(sample.get('t', 0.)) - start > cap:
            return i if i > 0 else None
    return None


def _floor_first_violation(grid, pts, floor_m, tolerance_m=.02):
    """Index of the first command sample whose body centre is less than ``floor_m`` above the floor the evidence
    grid has seen under it (``grid.floor_below``: the body's own column), None when every sample keeps the
    clearance. Escape rule: when the start sample itself is too low (the body descended before the floor under it
    was observed: one flight on apartment_1 sat 0.38 m above the floor for 140 s with every row failing at sample 0),
    later samples pass while their clearance is not worse than the start's (within ``tolerance_m``); a sample that
    gets closer to the floor than the start fails. The occupancy sweep still applies to every sample."""
    where = np.flatnonzero(floor_rule_fails(grid, pts, floor_m, tolerance_m))
    return int(where[0]) if len(where) else None


def floor_rule_fails(grid, pts, floor_m, tolerance_m=.02, start=None):
    """Per point of ``pts``: it breaks the floor rule of a command whose start sample is ``start`` (None: the first
    point, which then never fails). The rule of _floor_first_violation, point by point and in one pass over the grid
    (EvidenceGrid.floor_below_many, column_observed_many): the body sweep reads the first failing sample of a
    command, route_rules check_v1 the cells of the route graph against the command's start."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    fails = np.zeros(len(pts), bool)
    if len(pts) == 0:
        return fails
    later = np.ones(len(pts), bool)
    tops = grid.floor_below_many(pts)
    if start is None:
        origin, top0, later[0] = pts[0], tops[0], False
    else:
        origin = np.asarray(start, np.float64).reshape(3)
        top0 = grid.floor_below_many(origin[None])[0]
    seen = ~np.isnan(tops)
    clearance = pts[:, 2] - np.where(seen, tops, 0.)
    low = seen & (clearance < floor_m) & later
    if np.isnan(top0) or float(origin[2]) - float(top0) >= floor_m:
        fails |= low                              # the start keeps the clearance: every lower sample fails
    else:
        # escape: the start sample itself is too low; a later sample fails when it gets closer to the floor
        fails |= low & (clearance < (float(origin[2]) - float(top0)) - tolerance_m)
    # no floor seen in the column: a sample that descends below the start by more than a cell must at
    # least have the space under it observed (every layer of the floor_m below it free or occupied);
    # one flight descended to 0.38 m above a floor nobody had looked at
    unseen = ~seen & later & (pts[:, 2] < float(origin[2]) - grid.size)
    if unseen.any():
        fails[unseen] = ~grid.column_observed_many(pts[unseen], floor_m)
    return fails


def body_sweep_radius(owner):
    """``(radius, margin)`` of an admission planner's body sweep: the declared body radius plus contact (0.155 m
    when the evidence carries none) plus its margin (option body_sweep_margin_m, BODY_SWEEP_MARGIN_M). One function
    for the sweep of the timed command and for route_rules check_v1's test of the route graph and the found route."""
    from raum.planning.evidence_feed import BODY_SWEEP_MARGIN_M
    declared = getattr(owner._evidence, 'safety_margin_m', None)     # the declared body radius + contact
    margin = float(getattr(owner, 'body_sweep_margin_m', BODY_SWEEP_MARGIN_M))   # option body_sweep_margin_m
    return float(.155 if declared is None else declared) + margin, margin


def align_evidence_feed(owner, current):
    """The body sweep's alignment of the evidence feed to the decision's anchor (the fast lane's waiting frames
    enter the grid): done before a command is swept, and by route_rules check_v1 before the route graph is tested,
    so both read the same grid."""
    feed, view = getattr(owner, '_evidence_feed', None), getattr(owner, '_reactive_view', None)
    if feed is not None and view is not None and getattr(owner, '_reactive_anchor_id', None) is not None:
        try:
            feed.align(current, view.anchor(owner._reactive_anchor_id).T_odo_camera)
        except Exception as error:        # no anchor pinned: the fast lane waits; the sweep uses what the grid has
            feed.counts['align_failed:' + type(error).__name__] += 1


def body_sweep_first(grid, pts, radius, escape, floor_m):
    """The body sweep's test of a polyline's points, ``(first, leaving, floor_fail)``: the first point whose body
    sphere meets an occupied cell (EvidenceGrid.sweep; under admission_escape leave_v1 sweep_leaving with its
    receipt ``leaving``), and the first point before it that breaks the floor rule (_floor_first_violation). The
    sweep of the timed command (_body_sweep_route) and route_rules check_v1's test of a found route are this one
    function."""
    leaving = None
    if escape == 'leave_v1':
        # admission_escape leave_v1: a command whose start sample already lies inside the swept radius may
        # leave it (EvidenceGrid.sweep_leaving); a start the flown sweep passes is swept as flown
        first, leaving = grid.sweep_leaving(pts, radius)
    else:
        first = grid.sweep(pts, radius)
    floor_fail = _floor_first_violation(grid, pts if first is None else pts[:first], floor_m)
    return first, leaving, floor_fail


def _supported_below(keys, heights, occupied, indices, z):
    """Per selected cell: an occupied cell lies lower in its floor-plan column.

    ``np.minimum.at`` over the occupied cells gives the same column minimum as a
    dictionary loop; the comparison is the same ``lowest < z`` (inf when none).
    """
    columns = keys[:, :2]
    lo = columns.min(axis=0)
    lowest = np.full(tuple(columns.max(axis=0) - lo + 1), np.inf)
    rows = np.flatnonzero(occupied)
    np.minimum.at(lowest, (columns[rows, 0] - lo[0], columns[rows, 1] - lo[1]), heights[rows])
    return lowest[columns[indices, 0] - lo[0], columns[indices, 1] - lo[1]] < z


def _native_neighbors(graph, key, valid_keys):
    result = []
    for raw in graph[key]:
        if len(raw) == 2 and ((isinstance(raw[0],(tuple,list)) and len(raw[0])==3) or getattr(raw[0],"shape",None)==(3,)):
            target, weight = raw
            if not _finite(weight) or weight <= 0:
                raise ValueError("invalid native ownership edge weight")
        else:
            target = raw
        target = REGIONS._key(target)
        if target not in valid_keys or target not in graph or target == key:
            raise ValueError("invalid native ownership graph endpoint")
        result.append(target)
    return sorted(set(result))


def current_place_ownership(nav, current):
    """Associate ownership through the exact native robot allowance, never free it.

    Search only nonoccupied allowance cells, stopping each branch at its first
    observed margin-safe entrance. Uniqueness applies to premerge native free
    connected components, so a provisional merged region ID cannot hide ambiguity.
    ``bind_place_ownership`` subsequently checks inferred-region uniqueness.
    """
    camera = REGIONS._key(np.floor((validate_se3(current)[:3, 3] - nav["origin"]) / nav["size"]))
    lookup, graph = nav["lookup"] if "lookup" in nav else {key: i for i, key in enumerate(nav["keys"])}, nav["graph"]
    robot = nav["robot_space"]
    receipt = dict(schema="current_place_association_v1", admitted=False,
        actual_camera_cell=list(camera), actual_camera_cell_state=None,
        native_robot_space_available=robot is not None,
        allowance_keys=[] if robot is None else [list(nav["keys"][i]) for i in np.flatnonzero(robot)],
        entry_keys=[], graph_paths=[], component_ids=[], region_ids=[],
        component_unique=False, region_unique=False, ownership_entry_cell=None,
        masks_mutated=False, allowance_is_observation=False, reason=None)
    def reject(reason):
        receipt["reason"] = reason
        return receipt
    if camera not in lookup:
        return reject("camera_outside_native_grid")
    index = lookup[camera]
    start_prior = nav.get('start_prior')
    local_hits = frozenset(nav.get('local_hit_ids', ()))
    if start_prior is not None:
        if type(start_prior) is not NAVIGATION.CurrentStartPrior:
            return reject('invalid_current_start_prior')
        try:
            start_prior.validate(nav['grid_header'], current,
                                 nav['start_prior_identity'])
        except (ValueError, KeyError, TypeError) as error:
            return reject('invalid_current_start_prior:' + str(error))
        if start_prior.cell != camera:
            return reject('current_start_prior_root_mismatch')
        receipt['current_start_prior'] = start_prior.receipt()
    prior_root = start_prior is not None and (nav['occupied_all'][index] or index in local_hits)
    receipt["actual_camera_cell_state"] = dict(observed_free=bool(nav["raw"][index]),
        observed_margin_free=bool(nav["margin"][index]), occupied=bool(nav["occupied_all"][index]),
        unexplored=bool(nav["unexplored"][index]), native_graph_member=camera in graph,
        native_robot_allowance=False if robot is None else bool(robot[index]))
    if nav["occupied_all"][index] and start_prior is None:
        return reject("occupied_camera_cell_cannot_use_allowance")
    if index in local_hits and start_prior is None:
        return reject('local_hit_camera_cell_cannot_use_allowance')
    if camera not in graph:
        return reject("camera_absent_native_graph")
    try:
        neighbors = nav.get('neighbor_parser', _native_neighbors)
        shared = NAVIGATION.catalog_adjacency(nav,neighbors,nav.get("check_cancel"))
        free,adjacency = shared.nodes,shared.neighbors
        check=nav.get('check_cancel')
        from raum.planning.navigation_cache import prepared_components
        cached = prepared_components(nav, shared)
        if cached is None:
            components = REGIONS._components(free, adjacency,check)
            component_of={}
            for component,cells in enumerate(components):
                for i,key in enumerate(cells):
                    if check is not None and i%256==0:check('room_ownership_component_index')
                    component_of[key]=component
        else:
            components, component_of = cached
        receipt["observed_component_count"] = len(components)
        if nav["margin"][index] and not prior_root:
            paths = {camera: [camera]}
            receipt["association_mode"] = "direct_observed_cell"
        else:
            if robot is None:
                return reject("native_robot_allowance_missing")
            if not robot[index]:
                return reject("camera_outside_native_robot_allowance")
            paths, visited = {}, {camera}
            queue = deque([(camera, [camera])])
            traversed=0
            while queue:
                if check is not None and traversed%256==0:check('room_ownership_allowance_bfs')
                traversed+=1
                node, path = queue.popleft()
                for neighbor in neighbors(graph, node, lookup):
                    n = lookup[neighbor]
                    if neighbor in visited or nav["occupied_all"][n] or n in local_hits:
                        continue
                    visited.add(neighbor)
                    if nav["margin"][n]:
                        paths[neighbor] = path + [neighbor]
                        continue  # First observed entrance terminates this branch.
                    if robot[n]:
                        queue.append((neighbor, path + [neighbor]))
            receipt["association_mode"] = "native_robot_allowance_ownership_only"
            if prior_root:
                receipt['association_mode'] = 'current_start_prior_ownership_only'
        entries = sorted(paths)
        receipt["entry_keys"] = [list(key) for key in entries]
        receipt["graph_paths"] = [[list(key) for key in paths[entry]] for entry in entries]
        receipt["component_ids"] = sorted({component_of[key] for key in entries})
        if not entries:
            return reject("no_observed_margin_free_entrance")
        receipt["component_unique"] = len(receipt["component_ids"]) == 1
        if not receipt["component_unique"]:
            # Several unmerged components are reachable: own the nearest entrance.
            # A stationary camera would otherwise never gather the evidence that merges them.
            shortest = min(len(paths[key]) for key in entries)
            entries = [key for key in entries if len(paths[key]) == shortest]
            if len({component_of[key] for key in entries}) != 1:
                return reject("ambiguous_premerge_observed_components")
            receipt["association_mode"] += "_nearest_component"
        receipt["ownership_entry_cell"] = list(entries[0])
        receipt["admitted"], receipt["reason"] = True, "unique_component_pending_region_identity"
        return receipt
    except (TypeError, ValueError) as error:
        return reject("invalid_ownership_graph:" + str(error))


def bind_place_ownership(receipt, topology, region_of=None):
    """Finish ownership admission without changing any topology or cell evidence."""
    result = copy.deepcopy(receipt)
    if not result["admitted"]:
        return result
    regions = region_cell_index(topology) if region_of is None else region_of
    entries = [tuple(key) for key in result["entry_keys"]]
    result["region_ids"] = sorted({regions[key] for key in entries if key in regions})
    result["region_unique"] = len(result["region_ids"]) == 1 and all(key in regions for key in entries)
    if not result["region_unique"] or topology["frozen"]:
        result["admitted"], result["reason"] = False, "ambiguous_or_missing_inferred_region"
    else:
        result["reason"] = "verified_ownership_only"
    return result


def accepted_support(accepted, points, frames, check_cancel=None):
    """Validate accepted source/pixel operands and reduce current-map reliability.

    Point indices apply only to this exact immutable map. Persistent identities
    are reconstructed separately from stable accepted source/pixel aliases.
    """
    names = ("point_index", "source_id", "time_s", "pixel_xy", "observed", "static_weight")
    arrays = {key: np.asarray(accepted["accepted_" + key]) for key in names}
    ids = arrays["point_index"]
    count = len(ids)
    if count == 0 or ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(points)):
        raise ValueError("accepted native support is missing or references wrong map")
    if any(arrays[key].shape != (count,) for key in names if key != "pixel_xy") or arrays["pixel_xy"].shape != (count, 2):
        raise ValueError("accepted operand shape mismatch")
    pixels = arrays["pixel_xy"]
    if pixels.dtype.kind not in "iu" or arrays["observed"].dtype != np.bool_:
        raise ValueError("accepted pixels/observed flags invalid")
    source = arrays["source_id"].astype(str)
    arrays["source_id"] = source
    seen, groups, source_times, alias_points = {}, {}, {}, {}
    rgb_support = {sid: frame.rgb_supported for sid, frame in frames.items()}
    # Same source/pixel checks and np.isclose tolerance, batched by immutable
    # source instead of invoking NumPy's scalar reducer for every operand.
    unique_sources, inverse = np.unique(source, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    offsets = np.empty(len(unique_sources) + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(np.bincount(inverse), out=offsets[1:])
    del inverse
    for group, sid in enumerate(unique_sources):
        if check_cancel is not None:
            check_cancel("room_accepted_support_source")
        locations = order[offsets[group]:offsets[group + 1]]
        frame = frames.get(str(sid))
        if frame is None or not np.isfinite(arrays["time_s"][locations]).all() or np.any(arrays["time_s"][locations] < 0) or np.any(np.abs(arrays["time_s"][locations] - frame.time_s) > 1e-8):
            raise ValueError("accepted source provenance/time mismatch")
        xy = pixels[locations]
        if np.any(xy < 0) or np.any(xy[:, 0] >= frame.depth.shape[1]) or np.any(xy[:, 1] >= frame.depth.shape[0]) or np.any(arrays["observed"][locations] != bool(frame.uncertainty_observed)):
            raise ValueError("accepted pixel/observed flag disagrees with immutable source")
        depth = frame.depth[xy[:, 1], xy[:, 0]]
        if np.any(~np.isfinite(depth) | (depth <= 0)) or not rgb_support[str(sid)][xy[:, 1], xy[:, 0]].all() or frame.depth_valid is not None and not frame.depth_valid[xy[:, 1], xy[:, 0]].all():
            raise ValueError("accepted native support on unknown ray")
        observed = arrays["observed"][locations]
        if np.any(observed & ~np.isclose(arrays["static_weight"][locations], frame.static_weight[xy[:, 1], xy[:, 0]], atol=1e-7)):
            raise ValueError("accepted weight differs from immutable source pixel")
    del locations, order, offsets, unique_sources
    times, flags, weights = arrays["time_s"], arrays["observed"], arrays["static_weight"]
    for start in range(0, count, 1024):
        first_point = ids[start]
        if check_cancel is not None:
            check_cancel("room_accepted_support_operands")
        stop = min(start + 1024, count)
        point_ids = ids[start:stop].tolist()
        source_ids = source[start:stop].tolist()
        pixel_rows = pixels[start:stop].tolist()
        time_values = times[start:stop].tolist() if times.dtype.kind in "bifu" else times[start:stop]
        flag_values = flags[start:stop].tolist() if flags.dtype.kind in "bifu" else flags[start:stop]
        weight_values = weights[start:stop].tolist() if weights.dtype.kind in "bifu" else weights[start:stop]
        point_ids[0] = int(first_point)
        for point, sid, pixel_row, stamp_value, flag, weight in zip(point_ids, source_ids, pixel_rows, time_values, flag_values, weight_values):
            xy, stamp = tuple(pixel_row), float(stamp_value)
            key = (point, sid)
            value = (xy, stamp, bool(flag), float(weight))
            previous = seen.get(key)
            if previous is not None and (previous[:3] != value[:3] or value[2] and previous[3] != value[3]):
                raise ValueError("conflicting duplicate accepted source/pixel support")
            if previous is None:
                seen[key] = value
                observations = groups.get(point)
                if observations is None:
                    observations = []
                    groups[point] = observations
                observations.append((sid, xy, stamp, value[2]))
            source_times[sid] = stamp
            alias_points.setdefault((sid, *xy), set()).add(point)
    q, known, selected, observed = METRICS.reliability(len(points), ids, source,
        arrays["time_s"], arrays["observed"], arrays["static_weight"])
    return dict(q=q, known=known, selected_count=selected, observed_count=observed,
                groups=groups, source_times=source_times, alias_points=alias_points)


def _reachable_keys(nav, current):
    """Native free-graph cells connected to the camera cell (as global_proposals).

    Original breadth-first search through the native neighbour parser; the reference
    for ``_reachable_cells`` and the path used without exact-26 graph provenance."""
    lookup, graph = nav["lookup"], nav["graph"]
    neighbors = nav.get("neighbor_parser", _native_neighbors)
    camera = _camera_cell(nav, current)
    passable = _passable(nav)
    seen, queue = {camera}, deque([camera] if camera in graph else [])
    while queue:
        for neighbor in neighbors(graph, queue.popleft(), lookup):
            if neighbor not in seen and passable[lookup[neighbor]]:
                seen.add(neighbor)
                queue.append(neighbor)
    return seen


def _reachable_usable(nav, topology, current, region_of=None, min_clearance_m=None, rooms_policy=None):
    """Observed free cells reachable from the camera in the native free graph, their room
    labels, the current room's floor/ceiling and the cells usable as goal positions.
    ``min_clearance_m`` (rest_clearance open_v1): a goal position needs this much clearance to the nearest
    native occupied cell boundary (the vehicle comes to rest there; a rest next to an obstacle cannot certify
    its next step). ``rooms_policy`` (room_segmentation column_stack_v1): ``dict(segmentation=, ledger=)``; the
    room labels are then the ledger's persistent room ids. None keeps the camera-band segmentation."""
    regions = region_cell_index(topology) if region_of is None else region_of
    current_id = topology["current_region_id"]
    indices = np.flatnonzero(_reachable_cells(nav, current) & nav["margin"])
    if not len(indices):
        return None
    if rooms_policy is None:
        room_of_cell, rooms = segment_rooms(nav, current[2, 3])
    else:
        room_of_cell, rooms = segment_rooms_policy(nav, current[2, 3], rooms_policy['segmentation'],
                                                   rooms_policy.get('ledger'))
    room = room_of_cell[indices]
    assigned = None
    if rooms_policy is not None:
        # In flights 33-67 % of the slate rows per catalog had no room (cells outside the projected band's labels,
        # e.g. door columns): take the nearest labelled column within NEAREST_ROOM_M (rows record room_assignment).
        keys2d = np.asarray(nav["keys_numeric"], int)[indices, :2]
        room, assigned = assign_nearest_rooms(room, keys2d, float(np.asarray(nav["size"], float).reshape(-1)[0]))
        rooms['nearest_assigned_cells'] = int(assigned.sum())
    centers = nav["centers"][indices]
    labelled = np.flatnonzero(room)
    current_room = 0 if not len(labelled) else int(room[labelled[np.argmin(
        np.linalg.norm(centers[labelled] - current[:3, 3], axis=1))]])
    _dump_navigation(nav, current, room_of_cell)

    inside = room == current_room if current_room else np.zeros(len(room), bool)
    floor, ceiling = room_floor_ceiling(nav, room_of_cell == current_room if current_room else room_of_cell > 0,
                                        current[2, 3])
    usable = (centers[:, 2] >= floor + MIN_FLOOR_CLEARANCE_M) & (centers[:, 2] <= ceiling - MIN_CEILING_CLEARANCE_M)
    # Indoor goals need observed support (floor or furniture) below them: free
    # space beyond an opening of the scene or a window has none.
    keys = np.asarray(nav["keys_numeric"], int)
    occupied = nav["occupied_all"] & (nav["centers"][:, 2] >= floor - .5)
    usable &= _supported_below(keys, nav["centers"][:, 2], occupied, indices, centers[:, 2])
    if min_clearance_m is not None:
        usable &= _cell_clearance(nav, indices) >= float(min_clearance_m)
    return dict(regions=regions, current_id=current_id, indices=indices, centers=centers, room=room,
                inside=inside, usable=usable, rooms=rooms, current_room=current_room, floor=floor, ceiling=ceiling,
                **({} if rooms_policy is None else {'room_cells': dict(indices=indices, room=room, usable=usable), 'room_assigned': assigned}))


def _room_assignment(base, j):
    """Row field for a nearest-column room assignment (only when the base carries the mask and the cell was assigned)."""
    assigned = base.get('room_assigned')
    return {'room_assignment': 'nearest'} if assigned is not None and assigned[j] else {}


def _cell_clearance(nav, indices):
    """Metres from the given cells' centres to the nearest native occupied cell boundary (3-D distance transform
    over the navigation grid; occupied = nav['occupied_all'])."""
    from scipy.ndimage import distance_transform_edt
    keys = np.asarray(nav["keys_numeric"], int)
    size = np.broadcast_to(np.asarray(nav["size"], float).reshape(-1), (3,))
    lo = keys.min(axis=0) - 1
    shape = tuple(keys.max(axis=0) - lo + 2)
    occupied = np.zeros(shape, bool)
    occupied[tuple((keys[np.asarray(nav["occupied_all"], bool)] - lo).T)] = True
    if not occupied.any():
        return np.full(len(indices), np.inf)
    grid = np.maximum(distance_transform_edt(~occupied, sampling=size) - size.min() / 2, 0.)
    return grid[tuple((keys[indices] - lo).T)]


def _farthest(points, mask, limit, origin):
    distance = np.where(mask, np.linalg.norm(points - origin, axis=1), -1.)
    picked = []
    while len(picked) < limit and distance.max(initial=-1.) > .3:
        j = int(np.argmax(distance))
        picked.append(j)
        distance = np.where(mask, np.minimum(distance, np.linalg.norm(points - points[j], axis=1)), -1.)
    return picked


def _proposal_rows(nav, base, picked, provenance):
    rows = []
    for j, origin in zip(picked, provenance):
        key = nav["keys"][base["indices"][j]]
        region = base["regions"].get(tuple(key), base["current_id"])
        rows.append(dict(row_id="proposal_" + _cell_id(key), position_id=_cell_id(key), region_id=region,
            priority_class="static" if region == base["current_id"] else "discovery", eligible=True,
            visited=False, xyz=base["centers"][j].tolist(), voxel_key=list(key), room=int(base["room"][j]),
            in_current_room=bool(base["inside"][j]), map_driven=origin != "global_farthest_point",
            proposal_provenance=origin, slate_slot_reason="global", **_room_assignment(base, j)))
    return rows


def map_proposals(nav, topology, current, debt_points, count=12, region_of=None, min_clearance_m=None, rooms_policy=None):
    """map_driven_v1: goal positions where the current map holds information, at any height.

    Frontier views: usable reachable frontier cells (observed free next to unexplored),
    binned at MAP_CLUSTER_M, largest bins first, the cell nearest each bin centroid.
    Near views: surface points seen only from beyond NEAR_CLEAR_M, binned likewise; per
    bin the usable cell whose distance to the bin centroid is closest to 1 m (0.6-1.4 m).
    The remaining slots are 3D farthest-point samples over usable cells. Positions keep
    the observed floor/ceiling and support rules; no fixed heights or room quotas.
    """
    base = _reachable_usable(nav, topology, current, region_of, min_clearance_m=min_clearance_m, rooms_policy=rooms_policy)
    if base is None:
        return dict(rows=[])
    centers, usable = base["centers"], base["usable"]
    frontier = usable & np.asarray(nav["frontier"])[base["indices"]]
    picked, provenance = [], []

    def bins(points):
        keys = np.floor(points / MAP_CLUSTER_M).astype(int)
        groups = {}
        for i, key in enumerate(map(tuple, keys)):
            groups.setdefault(key, []).append(i)
        return sorted(groups.values(), key=len, reverse=True)
    for members in bins(centers[frontier])[:MAP_FRONTIER_SLOTS]:
        cells = np.flatnonzero(frontier)[members]
        j = int(cells[np.argmin(np.linalg.norm(centers[cells] - centers[cells].mean(axis=0), axis=1))])
        if j not in picked:
            picked.append(j); provenance.append("map_frontier")
    debt = np.asarray(debt_points, float).reshape(-1, 3)
    for members in (bins(debt) if len(debt) else [])[:MAP_NEAR_SLOTS]:
        centroid = debt[members].mean(axis=0)
        distance = np.linalg.norm(centers - centroid, axis=1)
        ok = usable & (distance >= NEAR_STANDOFF_M[0]) & (distance <= NEAR_STANDOFF_M[1])
        if ok.any():
            j = int(np.flatnonzero(ok)[np.argmin(np.abs(distance[ok] - 1.))])
            if j not in picked:
                picked.append(j); provenance.append("map_near_view")
    mask = usable.copy()
    mask[picked] = False
    for j in _farthest(centers, mask, count - len(picked), current[:3, 3]):
        picked.append(j); provenance.append("map_spread")
    rows = _proposal_rows(nav, base, picked[:count], provenance[:count])
    return dict(rows=rows, rooms=dict(base["rooms"], current_room=base["current_room"], floor_z=base["floor"],
                                      ceiling_z=base["ceiling"]),
                map_proposals=dict(frontier_cells=int(frontier.sum()), debt_points=int(len(debt)),
                                   counts={k: provenance.count(k) for k in set(provenance)}),
                **({'_room_cells': base['room_cells']} if 'room_cells' in base else {}))


# proposal_fill (stability benchmark): outside_v1 fills the global slate's remaining slots with 3-D farthest
# points over usable cells outside the current room only; any_v1 then tops the slate up to `count` with 3-D farthest
# points over all usable reachable cells, spread from the camera and the rows already picked. On the GS interiors
# column_stack_v2 put nearly every reachable column into the current room: the outside pool was empty, the slates held
# 0.2-10.5 rows per catalog against 12.0 for an earlier recipe, and one flight on interior_0044 had 82 empty catalogs
# in a row.
PROPOSAL_FILLS = ('outside_v1', 'any_v1')


def global_proposals(nav, topology, current, count=12, region_of=None, include_current=False, heights_policy='two_v1',
                     low_view_m=LOW_VIEW_HEIGHT_M,
                     min_clearance_m=None, rooms_policy=None, fill='outside_v1'):
    """R3CON-style global candidates: farthest-point samples over observed free cells
    reachable from the camera in the native free graph. include_current (sweep_at_stop, direction B):
    the camera's own cell is a candidate too, so a rotation-only view from where the vehicle already is
    competes on the same panoramic utility per second as travelling goals."""
    base = _reachable_usable(nav, topology, current, region_of, min_clearance_m=min_clearance_m, rooms_policy=rooms_policy)
    if base is None:
        return dict(rows=[], counts=dict(reachable=0))
    regions, current_id, indices, centers = base["regions"], base["current_id"], base["indices"], base["centers"]
    room, inside, usable, rooms = base["room"], base["inside"], base["usable"], base["rooms"]
    current_room, floor, ceiling = base["current_room"], base["floor"], base["ceiling"]
    band = (centers[:, 2] >= floor + MIN_FLOOR_CLEARANCE_M) & (centers[:, 2] <= ceiling - MIN_CEILING_CLEARANCE_M)
    # Slate diagnostics (empty slates on the GS interiors): what each filter leaves.
    counts = dict(reachable=int(len(indices)), band=int(band.sum()), usable=int(usable.sum()), inside=int(inside.sum()),
                  usable_inside=int((usable & inside).sum()), camera_z=round(float(current[2, 3]), 3),
                  floor_z=round(float(floor), 3), ceiling_z=round(float(ceiling), 3), clearance_filter=min_clearance_m is not None)

    def farthest(points, mask, limit, origin):
        distance = np.where(mask, np.linalg.norm(points - origin, axis=1), -1.)
        picked = []
        while len(picked) < limit and distance.max() > .3:
            j = int(np.argmax(distance))
            picked.append(j)
            distance = np.where(mask, np.minimum(distance, np.linalg.norm(points - points[j], axis=1)), -1.)
        return picked
    # Current room: spread over the floor plan, then one view at flight height and
    # one low view (under tables) per chosen floor-plan position.
    picked = []
    for k, j in enumerate(farthest(centers[:, :2], inside & usable, ROOM_CANDIDATES // 2, current[:2, 3])):
        column = np.flatnonzero(inside & usable & np.all(np.abs(centers[:, :2] - centers[j, :2]) < 1e-6, axis=1))
        for height in room_column_heights(k, current[2, 3], floor, ceiling, heights_policy, low_view_m):
            best = int(column[np.argmin(np.abs(centers[column, 2] - height))])
            if best not in picked and abs(centers[best, 2] - height) <= .3:
                picked.append(best)
    # include_current reserves one of the `count` slots (the native room capacity contract) for the camera cell.
    picked_inside = len(picked)
    picked += farthest(centers, ~inside & usable, count - len(picked) - (1 if include_current else 0), current[:3, 3])
    counts.update(picked_inside=picked_inside, picked_outside=len(picked) - picked_inside)
    provenance = {j: "global_farthest_point" for j in picked}
    if fill not in PROPOSAL_FILLS:
        raise ValueError('proposal_fill must be one of ' + ', '.join(PROPOSAL_FILLS))
    room_left = count - len(picked) - (1 if include_current else 0)
    if fill == 'any_v1' and room_left > 0:
        pool = usable.copy()
        pool[picked] = False
        anchors = np.vstack([current[:3, 3][None, :]] + ([centers[picked]] if picked else []))
        distance = np.where(pool, np.min(np.linalg.norm(centers[:, None, :] - anchors[None, :, :], axis=2), axis=1), -1.)
        while room_left > 0 and distance.max() > .3:
            j = int(np.argmax(distance))
            picked.append(j)
            provenance[j] = "global_farthest_point_fill"
            room_left -= 1
            distance = np.where(pool, np.minimum(distance, np.linalg.norm(centers - centers[j], axis=1)), -1.)
            distance[j] = -1.
    counts['picked_fill'] = sum(1 for j in picked if provenance.get(j) == 'global_farthest_point_fill')
    if include_current:
        here = int(np.argmin(np.linalg.norm(centers - current[:3, 3], axis=1)))
        if np.linalg.norm(centers[here] - current[:3, 3]) <= .35 and here not in picked:
            picked.append(here)
            provenance[here] = "current_position_sweep"
    rows = []
    for j in picked:
        key = nav["keys"][indices[j]]
        region = regions.get(tuple(key), current_id)
        rows.append(dict(row_id="proposal_" + _cell_id(key), position_id=_cell_id(key), region_id=region,
            priority_class="static" if region == current_id else "discovery", eligible=True,
            visited=False, xyz=centers[j].tolist(), voxel_key=list(key), room=int(room[j]),
            in_current_room=bool(inside[j]),
            proposal_provenance=provenance[j], slate_slot_reason="global", **_room_assignment(base, j)))
    return dict(rows=rows, rooms=dict(rooms, current_room=current_room, floor_z=floor, ceiling_z=ceiling), counts=counts,
                **({'_room_cells': base['room_cells']} if 'room_cells' in base else {}))


def r3con_local_proposals(nav, topology, current, rng, count=50, radius=2., region_of=None, rooms_policy=None):
    """With-replacement local sampling from our reachable supported safety graph."""
    base = _reachable_usable(nav, topology, current, region_of, rooms_policy=rooms_policy)
    sampling = dict(policy='r3con_local50_v1', requested_count=count, radius_m=radius,
                    eligible_count=0, sampled_count=0, unique_count=0, duplicate_count=0,
                    rng_semantics='numpy_choice_with_replacement; planner-seeded stream')
    if base is None:
        return dict(rows=[], sampling=sampling)
    centers, indices = base['centers'], base['indices']
    eligible = np.flatnonzero(base['usable'] &
        (np.linalg.norm(centers-current[:3, 3], axis=1) <= radius))
    sampling['eligible_count'] = len(eligible)
    if not len(eligible):
        return dict(rows=[], sampling=sampling)
    picked = rng.choice(eligible, size=count, replace=True)
    rows = []
    for slot, j in enumerate(picked):
        key = nav['keys'][indices[j]]
        region = base['regions'].get(tuple(key), base['current_id'])
        rows.append(dict(row_id='local_slot_%02d' % slot, position_id='local_slot_%02d' % slot,
            region_id=region, priority_class='static' if region == base['current_id'] else 'discovery',
            eligible=True, visited=False, xyz=centers[j].tolist(), voxel_key=list(key),
            room=int(base['room'][j]), in_current_room=bool(base['inside'][j]),
            proposal_provenance='r3con_local50_v1', slate_slot_reason='local_with_replacement', **_room_assignment(base, j)))
    sampling.update(sampled_count=len(rows), unique_count=len(set(map(int, picked))),
                    duplicate_count=len(rows)-len(set(map(int, picked))))
    return dict(rows=rows, sampling=sampling)


def _dump_navigation(nav, current, room_of_cell, every_s=5.):
    """Optional development dump of the planning grid (RAUM_DUMP_NAV=dir)."""
    import os
    folder = os.environ.get("RAUM_DUMP_NAV")
    if not folder or time.monotonic() - _dump_navigation.last < every_s:
        return
    _dump_navigation.last = time.monotonic()
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, f"nav-{time.monotonic():.1f}.npz"), keys=nav["keys_numeric"],
        centers=nav["centers"], margin=nav["margin"], occupied=nav["occupied_all"],
        unexplored=nav["unexplored"], camera=current, size=nav["size"], room=room_of_cell)
_dump_navigation.last = -1e9


def reserve_proposals(nav, topology, current, anchor_points=(), debts=(), visited=(), frontier_spread=False):
    """Deterministic class-specific free-cell proposals before native utilities.

    Prefer bounded local positions near reliable anchors, and native local
    frontier cells. Diversity is in full xyz. No semantic scene boundaries or
    original random-fifty sampling supplies the within-place reservation.
    """
    regions = {region["region_id"]: {tuple(cell) for cell in region["cells"]} for region in topology["regions"]}
    current_id = topology["current_region_id"]
    lookup = nav["lookup"] if "lookup" in nav else {key: i for i, key in enumerate(nav["keys"])}
    current_cells = regions.get(current_id, set())
    used, proposals = set(), []
    anchors = np.asarray(anchor_points, float).reshape(-1, 3)

    reachable = _reachable_cells(nav, current) if frontier_spread and "graph" in nav else None

    def add(kind, cells, region, extra=None, limit=12):
        candidates = [lookup[key] for key in cells if key in lookup and nav["margin"][lookup[key]] and key not in used]
        if kind == "frontier" and reachable is not None:
            # Spread reservations reach across the region; keep only cells connected to
            # the camera in the native free graph (unreachable ones would fill the slots).
            candidates = [index for index in candidates if reachable[index]]
        if not candidates:
            return
        positions = nav["centers"][candidates]
        # Class-specific geometric seeds precede native query; they are not gain.
        if kind == "static" and len(anchors):
            seed = anchors.mean(axis=0)
        elif extra and "anchor_xyz" in extra:
            seed = np.asarray(extra["anchor_xyz"], float)
        else:
            seed = current[:3, 3]
        distance = np.linalg.norm(positions - seed, axis=1)
        order = sorted(range(len(candidates)), key=lambda j: (distance[j], nav["keys"][candidates[j]]))
        if kind == "frontier" and frontier_spread and len(order) > 1:
            # Farthest-point order over the region's frontier cells (seeded at the nearest
            # one) instead of nearest-first: proposals span the whole frontier.
            remaining, spread = order[1:], [order[0]]
            gap = np.linalg.norm(positions - positions[order[0]], axis=1)
            while remaining and len(spread) < 4 * limit:
                best = max(remaining, key=lambda j: (gap[j], tuple(-k for k in nav["keys"][candidates[j]])))
                spread.append(best); remaining.remove(best)
                gap = np.minimum(gap, np.linalg.norm(positions - positions[best], axis=1))
            order = spread + remaining
        picked = []
        for j in order:
            index = candidates[j]
            xyz = nav["centers"][index]
            if np.linalg.norm(xyz - current[:3, 3]) <= 1e-6:
                continue
            if picked and min(np.linalg.norm(xyz - point) for point in picked) < .3:
                continue
            key = nav["keys"][index]
            used.add(key)
            picked.append(xyz)
            proposals.append(dict(row_id="proposal_" + _cell_id(key), position_id=_cell_id(key),
                region_id=region, priority_class=kind, eligible=True, visited=region in visited,
                xyz=xyz.tolist(), voxel_key=list(key), proposal_provenance="observed_native_graph_" + kind,
                **({} if extra is None else extra)))
            if len(picked) >= limit:
                break
    # Eight local reservations must not be consumed by earlier global proposals.
    add("static", {key for key in current_cells if not nav["frontier"][lookup[key]]}, current_id, limit=4)
    add("frontier", {key for key in current_cells if nav["frontier"][lookup[key]]}, current_id, limit=4)
    for debt in sorted(debts, key=lambda value: (str(value["region_id"]), value["anchor_id"])):
        if debt["region_id"] in visited and debt.get("support_present", False):
            add("debt", regions.get(debt["region_id"], set()), debt["region_id"],
                dict(anchor_id=debt["anchor_id"], anchor_xyz=debt["xyz"]), limit=2)
    if topology["topology_stable"]:
        for region, cells in sorted(regions.items()):
            if region not in visited and region != current_id:
                add("discovery", cells, region, limit=2)
    # Priority filling: keep extra local proposals available for unused slots.
    add("static", current_cells, current_id, limit=12)
    add("frontier", {key for key in current_cells if nav["frontier"][lookup[key]]}, current_id, limit=12)
    return POLICY.candidate_slate(proposals, current_id, ordered=frontier_spread)


def observable_unexplored(voxel_map, camera_z):
    """Unexplored voxels a camera could still observe: 6-adjacent to observed free
    space and within the estimated floor..ceiling band (as ``room_floor_ceiling``).
    Space below the estimated floor, above the ceiling or behind walls, reached by
    rays through gaps in the estimated surfaces, is never observed and otherwise
    holds a goal's utility indefinitely (2026-10-22 goal-utility audit)."""
    import torch
    from scipy import ndimage
    dim = tuple(int(x) for x in voxel_map.dim)
    unexplored = voxel_map.unexplored_mask
    free = as_array(voxel_map.free_mask).reshape(dim)
    near_free = ndimage.binary_dilation(free, structure=ndimage.generate_binary_structure(3, 1)).reshape(-1)
    z = as_array(voxel_map.voxel_centers[:, 2])
    occupied_z = z[as_array(voxel_map.occ_mask).reshape(-1)]
    below, above = occupied_z[occupied_z < camera_z], occupied_z[occupied_z > camera_z]
    from raum.planning.rooms import CEILING_POLICY
    floor = float(np.percentile(below, 10)) if len(below) else camera_z - 1.
    ceiling = float(np.percentile(above, 90 if CEILING_POLICY['policy'] == 'p90_v1' else 50)) if len(above) else camera_z + 1.
    size = float(z[1] - z[0])  # linear index x*Y*Z + y*Z + z: consecutive voxels step in z
    band = (z >= floor - size) & (z <= ceiling + size)
    keep = as_array(unexplored).reshape(-1) & near_free & band
    mask = torch.as_tensor(keep, device=unexplored.device)
    return mask, dict(policy='observable_frontier', unexplored=int(as_array(unexplored).sum()),
                      observable=int(keep.sum()), floor_z=floor, ceiling_z=ceiling)


class _MetricObservedView:
    """metric_observed_v1: R3CON's explore term counts, besides the
    (frontier-narrowed) unexplored voxels, the occupied voxels no executed frame has observed from within
    max_range_m (the coverage metric's own range rule; VoxelMap.observed_range from the Gaussian occupancy
    build). Those surface voxels count as visible from a candidate only within max_range_m and with an
    on-surface depth tolerance (they lie at the panoramic depth); unexplored voxels keep R3CON's rule.
    The shared map is never modified."""
    def __init__(self, voxel_map, unexplored_mask, max_range_m=6., surface_tolerance_m=.3, surface_gap='range_v1',
                 min_cos=.1):
        import torch
        self._map, self.voxel_centers = voxel_map, voxel_map.voxel_centers
        observed = getattr(voxel_map, 'observed_range', None)
        occupied = as_array(voxel_map.occ_mask).reshape(-1)
        gaps = getattr(voxel_map, 'gap_faces', None) if surface_gap == 'faces_v1' else None
        if gaps is not None:
            # faces_v1: a surface cell is a target while one of its faces toward known free space is unobserved
            # (range and incidence rules per face); it counts as visible only from outside such a face.
            gap_bits = as_array(gaps).reshape(-1).astype(np.uint8)
            surface = occupied & (gap_bits != 0)
        elif observed is None:
            gap_bits, surface = None, np.zeros_like(occupied)
        else:
            gap_bits, surface = None, occupied & ~(as_array(observed).reshape(-1) <= max_range_m)
        unexplored = as_array(unexplored_mask).reshape(-1)
        combined = unexplored | surface
        self.unexplored_mask = torch.as_tensor(combined, device=voxel_map.unexplored_mask.device)
        self._surface = torch.as_tensor(surface[combined], device=voxel_map.unexplored_mask.device)
        self._gap_bits = (None if gap_bits is None
                          else torch.as_tensor(gap_bits[combined].astype(np.int64), device=voxel_map.unexplored_mask.device))
        self._max_range, self._tolerance, self._min_cos = float(max_range_m), float(surface_tolerance_m), float(min_cos)
        self.receipt = dict(policy='metric_observed_v1', max_range_m=max_range_m, surface_tolerance_m=surface_tolerance_m,
                            unexplored=int(unexplored.sum()), surface_unobserved=int(surface.sum()),
                            occupied=int(occupied.sum()), observed_range_available=observed is not None,
                            surface_gap=surface_gap if gaps is not None else 'range_v1')

    def cal_visible_mask_pano(self, t_list, depth):
        import math
        import torch
        h, w = depth[0].shape
        M = t_list.shape[0]
        vox_cam = self.voxel_centers[self.unexplored_mask].unsqueeze(0) - t_list.unsqueeze(1)
        dist = torch.norm(vox_cam, dim=2)
        vox_dir = vox_cam / (dist.unsqueeze(-1) + 1e-8)
        x, z, y = vox_cam[..., 0], vox_cam[..., 2], vox_cam[..., 1]
        theta = torch.atan2(x, z)
        phi = torch.atan2(y, torch.sqrt(x * x + z * z))
        weight = 1 / math.pi
        u = (((theta * weight + 1.0) * w - 1.0) * 0.5).clamp(0, w - 1)
        v = (((phi * 2 * weight + 1.0) * h - 1.0) * 0.5).clamp(0, h - 1)
        depth_val = depth[torch.arange(M, device=depth.device)[:, None], v.long(), u.long()]
        surface = self._surface[None, :]
        near = (dist <= depth_val + self._tolerance) & (dist <= self._max_range)
        if self._gap_bits is not None:
            # faces_v1: seen from outside an unobserved gap face (incidence cosine >= min_cos toward the camera)
            from raum.planning.gaussian_occupancy import FACE_NORMALS
            normals = torch.tensor(FACE_NORMALS, dtype=vox_dir.dtype, device=vox_dir.device)
            toward = (-vox_dir) @ normals.T                                             # (M, n, 6)
            bits = ((self._gap_bits[:, None] >> torch.arange(6, device=vox_dir.device)[None, :]) & 1).bool()  # (n, 6)
            near = near & ((toward >= self._min_cos) & bits[None]).any(dim=-1)
        visible = torch.where(surface, near, dist <= depth_val)
        return visible, vox_dir


class _ExploreView:
    """The voxel map as R3CON's panoramic visibility reads it, with a narrowed
    unexplored set; the shared map itself is never modified."""
    def __init__(self, voxel_map, unexplored_mask):
        self._map, self.unexplored_mask, self.voxel_centers = voxel_map, unexplored_mask, voxel_map.voxel_centers

    def cal_visible_mask_pano(self, t_list, depth):
        return type(self._map).cal_visible_mask_pano(self, t_list, depth)



def _takeover_at_rest(owner, timed, projection):
    """takeover_turn rest_v1 (planning strategy, 2026-11-07): a take-over row whose predicted start is at rest (v0 = 0:
    the take-over point is the end of the running route; L1a-02 / L1g-01: all such rows) may begin with an in-place
    turn there. moving_v0 (historical) refuses every take-over row's in-place turn."""
    return (getattr(owner, 'takeover_turn', 'moving_v0') == 'rest_v1' and timed is not None
            and timed.get('start') is not None and float((projection or {}).get('v0') or 0.) <= 1e-6)

class RoomOnlinePolicy(RaumAgent):
    def _explore_view(self):
        """The voxel map as the panoramic utility reads it under explore_voxels (sets ``_explore_receipt``). The room
        scheduler (need_v1) builds it before the native query and caches it for this evidence; otherwise it is built
        here exactly as before."""
        evidence = self._evidence
        voxel_map = evidence.voxel_map
        cached = getattr(self, '_explore_view_cache', None)
        if cached is not None and cached[0] == (id(evidence), id(voxel_map)):
            self._explore_receipt = cached[2]
            return cached[1]
        explore_policy = getattr(self, 'explore_voxels', 'all_unexplored')
        if explore_policy == 'observable_frontier':
            mask, self._explore_receipt = observable_unexplored(voxel_map, float(validate_se3(evidence.current_pose)[2, 3]))
            voxel_map = _ExploreView(voxel_map, mask)
        elif explore_policy == 'metric_observed_v1':
            mask, frontier_receipt = observable_unexplored(voxel_map, float(validate_se3(evidence.current_pose)[2, 3]))
            voxel_map = _MetricObservedView(voxel_map, mask, max_range_m=float(getattr(self, 'observed_range_m', 6.)),
                                            surface_gap=getattr(self, 'surface_gap', 'range_v1'))
            self._explore_receipt = dict(voxel_map.receipt, frontier=frontier_receipt)
        return voxel_map

    def query_positions(self, poses):
        import torch
        records, evidence, planner = [], self._evidence, self._planner
        voxel_map = self._explore_view()
        self._last_explore_view = voxel_map  # the remaining-need mask the utility counted (room_scheduler need_v1)
        original = evidence.metric_map.query
        def query(data):
            self._check_recovery_deadline('native_query')
            value = original(data)
            fields = METRICS.query_components(evidence.metric_map, data)
            valid = torch.isfinite(value) & torch.isfinite(fields['recomposed_query'])
            if not bool(valid.all()) or not torch.allclose(value, fields['recomposed_query'], atol=2e-6, rtol=2e-5):
                raise ValueError('native query nonfinite or recomposition failed')
            records.append(dict(point_index=as_array(data['hidden_points']),
                ray_history_direction=as_array(data['normaliz_ray_points']), distance=as_array(data['dist_points']),
                query_valid=as_array(valid), **{k: as_array(v) for k, v in fields.items()}))
            return value
        evidence.metric_map.query = query
        try:
            shim = SimpleNamespace(resolution=evidence.resolution, intrinsic=evidence.intrinsic,
                                   depth_range=[0., 5.], has_missing_surface=False)
            out = planner.cal_utility(None, voxel_map, poses.clone(), shim,
                                      evidence.sampler, evidence.hash_map, evidence.metric_map)
            # Receipt-only split of the utility (2026-11-05): which visible explore entries are unobserved surfaces.
            surface_entries = getattr(voxel_map, '_surface', None)
            self._utility_surface_entries = None if surface_entries is None else as_array(surface_entries).astype(bool)
            self._utility_explore_weight = float(getattr(planner, 'explore_weight', 1000.))
            self._sync()
        finally:
            evidence.metric_map.query = original
        if len(records) != len(poses):
            raise ValueError('native position/query count mismatch')
        for i, record in enumerate(records):
            record['point_bin'] = as_array(planner.fibonaccisphere.query(out['ray'][i])[0]).astype(np.int64)
            record['unexplored_bin'] = as_array(planner.fibonaccisphere.query(out['ray_voxel'][i][out['visible'][i]])[0]).astype(np.int64)
        return records, out

    def route(self, target, cells, position_id, heading_id):
        current = validate_se3(self._evidence.current_pose)
        target = validate_se3(target)
        cells = as_array(cells)
        row = dict(position_id=int(position_id), heading_id=int(heading_id),
                   target_pose_c2w_cv=target.tolist(), current_pose_c2w_cv=current.tolist(),
                   native_path_cells=cells.tolist(), feasible=False, action=None,
                   full_execution_s=None, projection=None, rejection=None)
        if len(cells) == 0:
            row['rejection'] = 'native graph unreachable'
            return row
        if cells.ndim != 2 or cells.shape[1] != 3 or not np.isfinite(cells).all() or np.any(cells != np.floor(cells)):
            raise ValueError('native path must be finite integer Nx3')
        try:
            prior = self._validated_start_prior(self._local_safety_header, current)
            route = self._native_route(current, target[:3, :3], cells)
            timed = getattr(self, "timed_motion", None)
            if timed is None:
                matrices, action, projection, duration = self._exact_route(current, route)
            else:
                matrices, action, projection, duration = self._timed_route(current, route, timed)
            free = bool(self._route_is_free(matrices))

            def local_check(matrices, projection):
                local = None
                if self._local_safety_header is None or self._local_safety_native_occupied is None:
                    local = dict(admitted=False, reason='local_route_missing_prepared_constraint')
                else:
                    with self._catalog_phases.phase('local_obstacle_route_supercover'):
                        points = np.vstack((current[:3, 3], matrices[:, :3, 3]))
                        route_prior, takeover_prior = prior, None
                        if (getattr(self, 'local_safety_scope', 'route') == 'executed_prefix'
                                and projection is not None and projection.get('timed_world')):
                            # Receding horizon: this command executes only its timed prefix;
                            # the rest of the route is rechecked at the next replan with a
                            # fresher observation (far hits smeared into a doorway blocked
                            # every route through it, radius02).
                            executed = np.asarray([sample['c2w'] for sample in projection['timed_world']])[:, :3, 3]
                            points = np.vstack((current[:3, 3], executed))
                            if projection.get('predicted_start') and prior is not None:
                                # Continuous motion (2026-11-05 D2): the timed route starts at the predicted
                                # take-over pose on the executing plan; the chord from the older anchor to it is
                                # never flown (it cut corners: native_occupied / recent-hit rejections) and the
                                # samples may re-enter the anchor cell (current_start_prior_route_recontact).
                                # The take-over cell takes the start-cell permission instead, as the anchor cell
                                # does for a stationary route.
                                try:
                                    takeover_prior = NAVIGATION.make_current_start_prior(self._local_safety_header,
                                        np.asarray(projection['timed_world'][0]['c2w'], dtype=float), self._start_prior_identity())
                                except ValueError as error:
                                    takeover_prior = str(error)  # outside the grid: the chord check stands
                                else:
                                    points, route_prior = executed, takeover_prior
                        stop = self._active_stop_cells() if getattr(self, 'stop_memory', 'none') != 'none' else None
                        local = self._local_obstacle_ledger.check_route(points,
                            self._local_safety_native_occupied, self._local_safety_header, self._local_now(),
                            self._check_recovery_deadline if self.room_runtime_policy == 'causal_room_runtime_v1' else None,
                            **({'start_prior':route_prior} if route_prior is not None else {}),
                            **({'stop_cells': stop} if stop is not None else {}),
                            **({'body_cells':1} if getattr(self, 'local_body_clearance', 'none') == 'dilate_v1' else
                               {'body_cells':1, 'body_local':False} if getattr(self, 'local_body_clearance', 'none') == 'dilate_native_v1' else {}))
                        if takeover_prior is not None:
                            local['takeover_start_prior'] = (takeover_prior if isinstance(takeover_prior, str)
                                                             else dict(takeover_prior.receipt(), applied=local.get('admitted') is not None))
                return local
            def checks(route, matrices, action, projection, duration, free):
                # the local safety checks of one route (body sweep with its cut, frame bank, ledger truncation)
                truncation = None
                source = getattr(self, 'local_safety_source', 'ledger_v1')
                local = (local_check(matrices, projection) if self.local_obstacle_safety and source not in ('frame_bank_v1', 'body_sweep_v1')
                         else None)
                if source == 'body_sweep_v1' and self.local_obstacle_safety:
                    # evidence grid (2026-11-08): the body sphere swept along the whole issued command against the
                    # single evidence grid, the floor rule, truncation at the first violation
                    bs = self._body_sweep_route(current, route, timed, matrices, action, projection, duration, free)
                    local = bs['local']
                    if free and local['admitted']:
                        matrices, action, projection, duration = bs['matrices'], bs['action'], bs['projection'], bs['duration']
                elif source != 'ledger_v1' and self.local_obstacle_safety:
                    if free:
                        fb = self._frame_bank_route(current, route, timed, matrices, action, projection, duration,
                                                    act=source == 'frame_bank_v1')
                    else:
                        fb = dict(local=dict(admitted=False, reason='native smoothed route leaves free graph',
                                             frame_bank=dict(policy=source, skipped='route_not_free')))
                    if source == 'frame_bank_v1':
                        local = fb['local']
                        if free and fb['local']['admitted']:
                            matrices, action, projection, duration = (fb['matrices'], fb['action'], fb['projection'],
                                                                      fb['duration'])
                    elif local is not None:
                        local = dict(local, frame_bank_shadow=fb['local'])
                if (local is not None and free and not local['admitted'] and source == 'ledger_v1'
                        and getattr(self, 'local_conflict_response', 'refuse') == 'truncate_v1'
                        and local.get('reason') in TRUNCATABLE_LOCAL_REASONS):
                    truncated = self._truncate_route(current, route, timed, local_check, local)
                    truncation = truncated[-1] if truncated is not None else dict(policy='truncate_v1', admitted=False)
                    if truncated is not None:
                        matrices, action, projection, duration, local, _ = truncated
                return matrices, action, projection, duration, local, truncation
            matrices, action, projection, duration, local, truncation = checks(route, matrices, action, projection,
                                                                               duration, free)
            failure = getattr(self, '_route_free_failure', None)
            if getattr(self, 'route_start', 'estimate_v0') == 'cell_centre_v1':
                anchored = self._cell_centre_start(current, target, cells, timed, free, failure, checks)
                row['route_start'] = anchored.pop('receipt')
                if anchored:
                    free, failure = True, anchored['failure']
                    matrices, action, projection, duration, local, truncation = anchored['result']
            if truncation is not None:
                row['local_conflict_truncation'] = truncation
            if self.local_obstacle_safety:
                row['local_obstacle_safety'] = local
            row.update(native_path_se3=matrices.tolist(), full_execution_s=duration,
                       action=action.to_dict(), projection=projection, feasible=free and (local is None or local['admitted']),
                       route_free_failure_index=failure,
                       rejection='native smoothed route leaves free graph' if not free else
                           local['reason'] if local is not None and not local['admitted'] else None)
        except CandidateNoMotion as error:
            row['rejection'] = error.reason
        except ValueError as error:
            if str(error) != 'native path interpolation returned no motion':
                raise
            row['rejection'] = 'native_interpolation_empty'
        return row

    def _cell_centre_start(self, current, target, cells, timed, free, failure, checks):
        """route_start cell_centre_v1 (a flight on apartment_1 at D0 stalled from 75 to 246 s): the
        native route starts at the off-centre estimate and draws a chord to the second path cell's centre; resting a
        few cm from a cell face with a diagonal first step, the chord clips a face neighbour that is free but off the
        dilated free graph, so the free check rejects every goal with that first step. A row whose free check fails,
        that starts from rest and whose first path cell is the camera's (on-graph) current cell is rebuilt once as
        current -> centre(cells[0]) -> centre(cells[1]) -> ..., re-timed, and put through the unchanged free check and
        local checks (``checks``: the body sweep with its cut, the frame bank or the ledger); it replaces the row only
        when both pass. Own pose and own graph only. Returns {'receipt': ...}, plus the rebuilt route, its free-check
        failure index and its checks' result when applied."""
        receipt = dict(policy='cell_centre_v1', applied=False, direct_failure_index=None if free else failure,
                       anchored_free=None, anchored_sweep=None)
        if free:
            return dict(receipt=dict(receipt, skipped='direct_free'))
        why = self._route_start_ineligible(current, cells, timed)
        if why is not None:
            return dict(receipt=dict(receipt, skipped=why))
        try:
            route = self._native_route(current, target[:3, :3], cells, start_cell_centre=True)
            if timed is None:
                matrices, action, projection, duration = self._exact_route(current, route)
            else:
                matrices, action, projection, duration = self._timed_route(current, route, timed)
        except CandidateNoMotion as error:
            self._route_free_failure = failure
            return dict(receipt=dict(receipt, skipped='anchored_' + error.reason))
        except ValueError as error:
            if str(error) != 'native path interpolation returned no motion':
                raise
            self._route_free_failure = failure
            return dict(receipt=dict(receipt, skipped='anchored_native_interpolation_empty'))
        receipt['anchored_free'] = bool(self._route_is_free(matrices))
        if not receipt['anchored_free']:
            receipt['anchored_failure_index'] = getattr(self, '_route_free_failure', None)
            self._route_free_failure = failure
            return dict(receipt=receipt)
        result = checks(route, matrices, action, projection, duration, True)
        local = result[4]
        if local is not None:
            sweep = (local.get('body_sweep') or {})
            receipt['anchored_sweep'] = dict(admitted=bool(local['admitted']), reason=local.get('reason'),
                                             first_clear_m=(sweep.get('first') or {}).get('clear_m'),
                                             cut=None if 'cut' not in sweep else bool(sweep['cut'].get('admitted')))
            if not local['admitted']:
                self._route_free_failure = failure
                return dict(receipt=receipt)
        receipt['applied'] = True
        return dict(receipt=receipt, route=route, failure=getattr(self, '_route_free_failure', None), result=result)

    def _truncate_route(self, current, route, timed, local_check, refused):
        """local_conflict_response truncate_v1 (reactive_v1, 2026-11-05): a route the local check refuses is cut short
        of its first conflict instead: the route poses up to TRUNCATE_BACKOFF_M before the first pose within 1.5 cells
        of a reported conflict cell, then half and a quarter of that, each at least TRUNCATE_MIN_M long and accepted
        only if it passes the free-graph and local checks again (conflicts beyond the 16 reported ones are caught by
        the re-check). The vehicle flies the prefix and stops at its end unless the next decision re-plans first."""
        origin, size, dim = NAVIGATION.LocalObstacleLedger._grid(self._local_safety_header)
        ids = [int(i) for i in list(refused.get('conflict_cell_ids') or []) + list(refused.get('body_conflict_cell_ids') or [])]
        xyz = np.vstack((current[:3, 3], np.asarray([np.asarray(m)[:3, 3] for m in route])))
        along = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))[1:]
        reach = along[-1]
        if ids:
            centres = np.asarray(origin) + (np.stack(np.unravel_index(ids, tuple(int(v) for v in dim)), 1) + .5) * np.asarray(size)
            near = np.linalg.norm(xyz[1:, None, :] - centres[None], axis=2).min(axis=1) <= 1.5 * float(np.max(size))
            if near.any():
                reach = along[int(np.argmax(near))]
        tried = []
        for length in (reach - TRUNCATE_BACKOFF_M, .5 * (reach - TRUNCATE_BACKOFF_M), .25 * (reach - TRUNCATE_BACKOFF_M)):
            if length < TRUNCATE_MIN_M:
                break
            count = int(np.searchsorted(along, length, side='right'))
            if count < 2 or count >= len(route) or count in tried:
                continue
            tried.append(count)
            try:
                if timed is None:
                    matrices, action, projection, duration = self._exact_route(current, route[:count])
                else:
                    matrices, action, projection, duration = self._timed_route(current, route[:count], timed)
            except CandidateNoMotion:
                continue
            if not self._route_is_free(matrices):
                continue
            local = local_check(matrices, projection)
            if local is not None and local['admitted']:
                return matrices, action, projection, duration, local, dict(policy='truncate_v1', admitted=True,
                    route_poses=count, of_poses=len(route), length_m=float(along[count - 1]),
                    first_conflict_m=float(reach), route_m=float(along[-1]), tried=tried)
        return None

    def _body_sweep_route(self, current, route, timed, matrices, action, projection, duration, free):   # noqa: C901
        """local_safety_source body_sweep_v1 (evidence grid, 2026-11-08): every sample of the issued command (the
        timed trajectory, i.e. what the platform will pre-fly) must keep the body radius plus BODY_SWEEP_MARGIN_M
        clear of occupied evidence cells and BODY_SWEEP_FLOOR_M above the floor seen under it. A route that fails
        is cut short of its first violation (the prefixes of _frame_bank_cut's lengths, re-timed and re-swept)
        and refused when no prefix of at least the admission floor passes. Without a grid (no evidence yet) the row
        is refused as evidence_grid_unavailable: nothing is admitted on no evidence. With route_repair local_v1 a
        route blocked part-way is also tried with its blocked span replaced by a detour on the grid's own cells
        (_route_repair); that command stands when it passes further than the cut, and the receipt gains route_repair."""
        from raum.planning.evidence_feed import BODY_SWEEP_MARGIN_M, BODY_SWEEP_FLOOR_M
        from raum.planning.evidence_grid import FLOOR_RADIUS_M, SURFACE_BACKOFF
        grid = getattr(self, 'evidence_grid', None)
        out = dict(matrices=matrices, action=action, projection=projection, duration=duration)
        started = time.monotonic()
        if grid is None:
            out['local'] = dict(admitted=False, reason='evidence_grid_unavailable',
                                body_sweep=dict(policy='body_sweep_v1', wall_s=0.))
            return out
        radius, margin = body_sweep_radius(self)
        cap_s = getattr(self, 'command_cap_s', None)                    # option command_cap_s (None = no cap)
        align_evidence_feed(self, current)
        escape = getattr(self, 'admission_escape', 'none')

        def check(proj, mats):
            tw = (proj or {}).get('timed_world') or []
            pts = (np.asarray([np.asarray(s['c2w'], float)[:3, 3] for s in tw]) if tw
                   else np.vstack((current[:3, 3], np.asarray(mats)[:, :3, 3])))
            first, leaving, floor_fail = body_sweep_first(grid, pts, radius, escape, BODY_SWEEP_FLOOR_M)
            cap_fail = _command_cap_index(tw, cap_s)
            candidates = [(i, r) for i, r in ((first, 'body_sweep_occupied'), (floor_fail, 'body_sweep_floor'),
                                              (cap_fail, 'command_cap')) if i is not None]
            idx, reason = min(candidates) if candidates else (None, None)
            along = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))) if len(pts) > 1 else np.zeros(1)
            result = dict(admitted=idx is None, reason=reason, samples=int(len(pts)), first_index=idx,
                          clear_m=float(along[-1] if idx is None else along[max(idx - 1, 0)]))
            if leaving is not None:
                result['leave'] = leaving
            return result

        first = check(projection, matrices)
        receipt = dict(policy='body_sweep_v1', radius_m=radius, floor_m=BODY_SWEEP_FLOOR_M,
                       floor_radius_m=FLOOR_RADIUS_M, surface_backoff_cells=SURFACE_BACKOFF, first=first,
                       grid=grid.counts())
        if margin != BODY_SWEEP_MARGIN_M:
            receipt['margin_m'] = margin
        if cap_s is not None:
            receipt['command_cap_s'] = float(cap_s)
        result = first
        cut = None
        if not first['admitted'] and free and timed is not None and first['clear_m'] >= .2:
            # cut the command short of the violation: the lengths _frame_bank_cut tries, each re-timed and re-swept
            def certify(proj):
                res = check(proj, None)
                return dict(res, kind='translate' if res['admitted'] else 'refuse', max_progress_m=None)
            cut = self._frame_bank_cut(current, route, timed, projection, max(first['clear_m'] - .05, .2), certify)
            receipt['cut'] = cut[2] if cut is not None else dict(admitted=False)
            if cut is not None:
                out.update(cut[0])
                result = dict(cut[1], admitted=True, reason=None)
        if getattr(self, 'route_repair', 'none_v1') != 'none_v1':
            # route_repair local_v1 (planning/route_repair.py): the blocked span of the route is replaced by a detour
            # on the evidence grid's own cells; the spliced command is issued only when it passes further than the
            # plain cut above (whose result stands otherwise, receipt included)
            receipt['route_repair'], command, repaired = self._route_repair(
                grid, radius, current, route, timed, projection, first, cut, free, check)
            if command is not None:
                out.update(command)
                result = repaired
        receipt['wall_s'] = time.monotonic() - started
        out['local'] = dict(admitted=bool(result['admitted']), reason=None if result['admitted'] else result['reason'],
                            body_sweep=receipt)
        return out

    def _route_repair(self, grid, radius, current, route, timed, projection, first, plain, free, check):   # noqa: C901
        """route_repair local_v1 (planning/route_repair.py) for one swept row:
        ``(receipt, command, result)``. ``first`` is the sweep of the route's own command, ``plain`` the plain cut
        of it (_frame_bank_cut's tuple, None when the row was not cut), ``check`` the sweep itself.

        A row whose command is first blocked part-way (an occupied cell within the swept radius, or the floor rule;
        not at its start: the leave rule and the cut's 0.2 m admission floor keep today's result) keeps its goal and
        its route. The blocked span is replaced by a detour searched on the evidence grid's own cells, the spliced
        route is timed by the functions the plain cut uses (_timed_route: timing, headings, the planner's capped
        rates), passes the same free check, and its whole command is swept by the same ``check`` (and cut by the same
        _frame_bank_cut when it is blocked again further on). ``command`` (matrices, action, projection, duration)
        and ``result`` are returned only when that command is admitted for longer than the plain cut's, or reaches
        the goal (a spliced command that is blocked again counts only when its cut ends on the route again, behind
        the rejoin); otherwise both are None and the row keeps the plain result. The receipt (every swept row carries
        one): attempted, the block's reason, violation_index / violation_m (command sample, route distance),
        replaced_m, detour_m, nodes_expanded, wall_s and outcome, one of route_repair.OUTCOMES:
        not_blocked (also the command cap), at_start, no_rejoin, no_path, over_limit (``limit``: nodes, length,
        row_time, decision_time), not_better (``detail`` says why), repaired. A decision's rows share one budget
        (route_repair.DECISION_WALL_S, charged with each attempted row's whole repair time): once it is spent no new
        search starts; a detour already searched in the decision (the final check of the selected row) is reused.
        Own grid and own route only."""
        from raum.planning import route_repair as REPAIR
        from raum.planning.evidence_feed import BODY_SWEEP_FLOOR_M
        started = time.monotonic()
        receipt = REPAIR.new_receipt(getattr(self, 'route_repair', 'none_v1'), first)
        free_failure = getattr(self, '_route_free_failure', None)

        def done(outcome, command=None, result=None, **extra):
            receipt.update(outcome=outcome, wall_s=time.monotonic() - started, **extra)
            self._route_free_failure = free_failure     # the row's own free-check index, not the spliced route's
            if receipt['attempted']:
                # the decision's budget (route_repair.DECISION_WALL_S) is charged with everything the repair added
                self._route_repair_spent_s = float(getattr(self, '_route_repair_spent_s', 0.)) + receipt['wall_s']
            return receipt, command, result

        if first['admitted'] or first['reason'] not in ('body_sweep_occupied', 'body_sweep_floor'):
            return done('not_blocked')                  # clear, or cut by the command cap (no block)
        if not free or timed is None:
            # the plain cut's own conditions: a route off the free graph is refused whatever is swept
            return done('not_better', detail='route_not_free' if not free else 'untimed_route')
        if first['first_index'] == 0 or first['clear_m'] < .2:
            return done('at_start')
        samples = np.asarray([np.asarray(s['c2w'], float)[:3, 3] for s in projection['timed_world']])
        route_xyz = np.asarray([np.asarray(m, float)[:3, 3] for m in route])
        span = REPAIR.find_span(grid, route_xyz, samples, first['first_index'], radius, BODY_SWEEP_FLOOR_M)
        receipt['violation_m'] = span['violation_m']
        if span['outcome'] is not None:
            return done(span['outcome'], attempted=span['outcome'] != 'at_start')
        receipt.update(attempted=True, replaced_m=span['replaced_m'], a_m=span['a_m'], b_m=span['b_m'])
        spent = float(getattr(self, '_route_repair_spent_s', 0.))
        cache = getattr(self, '_route_repair_cache', None)
        cell = lambda p: tuple(int(v) for v in np.floor((p - grid.origin.cpu().numpy()) / grid.size))
        key = (id(grid), grid.revision, round(radius, 4), cell(span['a']), cell(span['b']),
               round(span['a_m'], 4), round(span['b_m'], 4), round(span['start_m'], 3), round(span['start_z'], 3))
        found = None if cache is None else cache.get(key)
        receipt['cached'] = found is not None
        if found is None:
            if spent >= REPAIR.DECISION_WALL_S:
                return done('over_limit', limit='decision_time', decision_spent_s=spent)
            search_started = time.monotonic()
            found = REPAIR.detour(grid, span, radius, BODY_SWEEP_FLOOR_M, started=search_started)
            found['search_s'] = time.monotonic() - search_started
            if cache is not None:
                cache[key] = found
        receipt.update(detour_m=found['detour_m'], nodes=found['nodes'], nodes_expanded=found['nodes_expanded'],
                       search_s=found['search_s'], max_m=found['max_m'], box_cells=found.get('box_cells'))
        if found['outcome'] is not None:
            return done(found['outcome'], **({'limit': found['limit']} if 'limit' in found else {}))
        receipt.update(leave_m=found['leave_m'], rejoin_m=found['rejoin_m'], flown_m=found['flown_m'])
        spliced, rejoin = REPAIR.splice(route, span, found['points'], found['leave_m'], found['rejoin_m'])
        try:
            m, a, p, d = self._timed_route(current, spliced, timed)
        except CandidateNoMotion:
            return done('not_better', detail='spliced_route_no_motion')
        if not self._route_is_free(m):
            return done('not_better', detail='spliced_route_not_free')
        swept = check(p, None)
        receipt['sweep'] = swept
        command, result = dict(matrices=m, action=a, projection=p, duration=d), swept
        if not swept['admitted']:
            # blocked again further on: the spliced route's own cut, by the plain cut's lengths and re-sweep
            def certify(proj):
                res = check(proj, None)
                return dict(res, kind='translate' if res['admitted'] else 'refuse', max_progress_m=None)
            again = (self._frame_bank_cut(current, spliced, timed, p, max(swept['clear_m'] - .05, .2), certify)
                     if swept['clear_m'] >= .2 else None)
            receipt['cut'] = again[2] if again is not None else dict(admitted=False)
            if again is None:
                return done('not_better', detail='spliced_command_refused')
            command, result = again[0], dict(again[1], admitted=True, reason=None)
        issued = lambda projection: float(projection['issued_execution_estimate_s'])
        plain_s = None if plain is None else issued(plain[0]['projection'])
        reaches_goal, rejoined = REPAIR.command_end(command['projection'], spliced, rejoin)
        receipt.update(plain_s=plain_s, repaired_s=issued(command['projection']), reaches_goal=reaches_goal,
                       rejoined=rejoined)
        if not swept['admitted'] and not rejoined:
            # blocked again before the route is rejoined: the command would end beside the block, off the route
            return done('not_better', detail='blocked_again_before_the_rejoin')
        if not (plain_s is None or receipt['repaired_s'] > plain_s + 1e-6 or reaches_goal):
            return done('not_better', detail='not_further_than_the_plain_cut')
        return done('repaired', command, result)

    def _frame_bank_route(self, current, route, timed, matrices, action, projection, duration, *, act=True):
        """Reactive-layer S3 admission of one row (moge-reactive DESIGN 6.1-6.3): the executed prefix certified in
        the decision's pinned MoGe-2 bank (reactive/planner_bridge.certify_row). translate: the row stands when the
        whole prefix is certified, else the route is cut so that the re-timed command ends at rest inside d_cert
        (re-certified once per tried length); turn_first: the command is the in-place start turn alone (from rest
        only; a moving take-over row is refused and the executing command ends at rest); refuse otherwise. With
        ``act`` False (shadow) only the first certification is recorded."""
        from raum.reactive.planner_bridge import certify_row
        view = getattr(self, '_reactive_view', None)
        anchor_id = getattr(self, '_reactive_anchor_id', None)
        executing = getattr(self, '_reactive_executing', None)
        started = time.monotonic()

        def certify(proj):
            if view is None or anchor_id is None:
                return dict(kind='refuse', admitted=False, reason='layer_unavailable', d_cert_m=0.,
                            pin=getattr(self, '_reactive_pin_receipt', None))
            return certify_row(view, anchor_id=anchor_id, current_c2w_cv=current, projection=proj,
                               executing=executing)

        first = certify(projection)
        out = dict(matrices=matrices, action=action, projection=projection, duration=duration)
        receipt = dict(policy=getattr(self, 'local_safety_source', 'frame_bank_v1'), first=_frame_bank_compact(first),
                       predicted_start=bool((projection or {}).get('predicted_start')))
        result = first
        if act and first.get('kind') == 'translate' and first.get('max_progress_m') is not None:
            cut = self._frame_bank_cut(current, route, timed, projection, float(first['max_progress_m']), certify)
            receipt['cut'] = cut[2] if cut is not None else dict(admitted=False)
            if cut is None:
                result = dict(first, kind='refuse', admitted=False, reason='cut_not_certified')
            else:
                out.update(cut[0])
                result = cut[1]
        elif act and first.get('kind') == 'turn_first':
            turn = self._frame_bank_turn_only(current, timed, projection, first.get('turn_end_s'))
            receipt['turn_only'] = None if turn is None else dict(duration_s=float(turn['duration']))
            if turn is None:
                result = dict(first, kind='refuse', admitted=False,
                              reason='turn_first_while_moving' if (projection or {}).get('predicted_start')
                              else 'turn_only_unavailable')
            else:
                out.update(turn)
        elif (act and first.get('kind') == 'refuse'
              and first.get('reason') in ('no_turn_uncertified', 'uncertified_unobservable')
              and timed is not None
              and (not (projection or {}).get('predicted_start') or _takeover_at_rest(self, timed, projection))
              and getattr(self, 'uncertified_start', 'refuse_v0') == 'look_first_v1'):
            # look_first_v1 (planning strategy, 2026-11-07): a row from rest whose start is uncertified and whose
            # heading error lies under the 45 deg lag limit has no in-place turn, so it was refused (L1f-01: 300
            # rows; the camera's half field of view is 37.6 deg, so starts 38-45 deg off begin outside the image).
            # The same route is re-timed with the start turn forced (lag 0) and certified again: the command is
            # then the look alone, and the next decision certifies the translation from the turned view.
            command, certification, receipt['look_first'] = self._look_first(current, route, timed, certify)
            if command is not None:
                out.update(command)
                result = certification
        admitted = bool(result.get('admitted'))
        local = dict(admitted=admitted, reason=None if admitted else (result.get('reason') or 'uncertified'),
                     frame_bank=dict(receipt, kind=result.get('kind'), d_cert_m=result.get('d_cert_m'),
                                     wall_s=time.monotonic() - started))
        if admitted and result.get('admitted_samples_odo') is not None:
            local['reactive_admission'] = dict(samples_odo=np.asarray(result['admitted_samples_odo'], float).tolist(),
                                               certified_m=float(result.get('certified_m') or 0.),
                                               instance=result.get('instance'))
        out['local'] = local
        return out

    def _rest_clearance_m(self):
        """rest_clearance open_v1: the clearance a rest position needs (goal positions, cut ends); None otherwise."""
        from raum.planning.base_planner import REST_CLEARANCE_M
        return REST_CLEARANCE_M if getattr(self, 'rest_clearance', 'none') == 'open_v1' else None

    def _rooms_policy(self):
        """room_segmentation: None under camera_band_v1 (``segment_rooms`` as today); otherwise the policy and the
        persistent room ledger (created by GoalActionPlanner.__init__; here for planners built without it)."""
        segmentation = getattr(self, 'room_segmentation', 'camera_band_v1')
        if segmentation == 'camera_band_v1':
            return None
        if getattr(self, '_room_ledger', None) is None:
            from raum.planning.rooms import RoomLedger
            self._room_ledger = RoomLedger()
        return dict(segmentation=segmentation, ledger=self._room_ledger)

    def _room_need(self, nav):
        """need_v1: persistent room id per remaining-need voxel (the explore view's mask: R3CON's unexplored voxels,
        narrowed by explore_voxels; metric_observed_v1 adds the never-observed surface voxels) by floor-plan column."""
        # The scheduler runs before the native query: the explore view the utility will count is built here and
        # cached for this evidence (query_positions reuses it); planners without one keep the raw voxel map.
        view = self._explore_view()
        self._explore_view_cache = ((id(self._evidence), id(self._evidence.voxel_map)), view,
                                    getattr(self, '_explore_receipt', None))
        self._last_explore_view = view
        mask = view.unexplored_mask
        if isinstance(mask, np.ndarray):
            selected = np.asarray(view.voxel_centers)[np.asarray(mask, bool).reshape(-1)]
        else:  # torch: copy only the selected centres to the CPU
            selected = as_array(view.voxel_centers[mask.reshape(-1).bool()])
        selected = np.asarray(selected, float).reshape(-1, 3)
        origin = np.asarray(nav['origin'], float).reshape(-1)[:3]
        size = np.broadcast_to(np.asarray(nav['size'], float).reshape(-1), (3,))
        ijk = np.floor((selected - origin) / size).astype(int)
        return (self._room_ledger.room_of_columns(ijk[:, :2]) if len(ijk) else np.zeros(0, int)), ijk

    @staticmethod
    def _frontier_clusters(nav, need_ijk, room_of_voxel, done, reach_m, band=None):
        """Frontier clusters: the nav frontier cells' 2-D columns, 8-connected on the room grid. A cluster's
        ``unexplored`` is the number of remaining-need voxels (``need_ijk``, outside the done rooms' columns) a
        6-connected flood from its frontier cells reaches within ``reach_m`` (steps x cell size) through observed free
        voxels or unexplored voxels 6-adjacent to observed free space (the observable shell), inside the estimated
        floor..ceiling ``band`` (z range): deep unknown space has no free neighbour, so a flood cannot cross a sealed
        wall into the unknown beyond it (one flight: a phantom cluster at the living room's east end counted 112 voxels
        outside the sealed wall for 27 s). Need voxels are counted where touched, occupied ones are not crossed.
        Empty without a frontier mask."""
        frontier = nav.get('frontier')
        if frontier is None or not np.any(frontier):
            return []
        from scipy import ndimage
        keys = np.asarray(nav['keys_numeric'], int)
        origin = np.asarray(nav['origin'], float).reshape(-1)[:2]
        size3 = np.broadcast_to(np.asarray(nav['size'], float).reshape(-1), (3,))
        size = size3[:2]
        frontier = np.asarray(frontier, bool)
        dim = keys.max(axis=0) + 1
        occupied = np.asarray(nav['occupied_all'], bool)
        observed_free = np.asarray(nav['raw'], bool) if nav.get('raw') is not None else np.asarray(nav['margin'], bool)
        unexplored = (np.asarray(nav['unexplored'], bool) if nav.get('unexplored') is not None
                      else ~(observed_free | occupied))
        free_dense = np.zeros(tuple(dim), bool)
        free_dense[tuple(keys.T)] = observed_free & ~occupied
        near_free = ndimage.binary_dilation(free_dense, structure=ndimage.generate_binary_structure(3, 1))
        passable = np.zeros(tuple(dim), bool)
        passable[tuple(keys.T)] = ~occupied & (observed_free | unexplored)
        passable &= free_dense | near_free            # free, or unexplored but observable (next to free)
        in_band = np.ones(tuple(dim), bool)
        if band is not None and band[0] is not None and band[1] is not None:
            z = np.asarray(nav['origin'], float).reshape(-1)[2] + (np.arange(dim[2]) + .5) * size3[2]
            in_band[:, :, ~((z >= band[0]) & (z <= band[1]))] = False
            passable &= in_band
        need = np.zeros(tuple(dim), bool)
        if len(need_ijk):
            keep = np.all((need_ijk >= 0) & (need_ijk < dim), axis=1)
            if len(done):
                keep &= ~np.isin(room_of_voxel, sorted(done))
            need[tuple(need_ijk[keep].T)] = True
            need &= in_band
            # Counted only where observable: on the flood's own path (free / observable shell) or an occupied
            # surface voxel next to observed free space; a need voxel one layer deeper is not.
            occupied_dense = np.zeros(tuple(dim), bool)
            occupied_dense[tuple(keys.T)] = occupied
            need &= passable | (occupied_dense & near_free)
        columns = np.unique(keys[frontier, :2], axis=0)
        lo = columns.min(axis=0)
        image = np.zeros(tuple(columns.max(axis=0) - lo + 1), bool)
        image[tuple((columns - lo).T)] = True
        labels, count = ndimage.label(image, structure=np.ones((3, 3)))
        column_label = np.zeros(tuple(dim[:2]), int)
        column_label[tuple(columns.T)] = labels[tuple((columns - lo).T)]
        frontier_keys = keys[frontier]
        key_label = column_label[frontier_keys[:, 0], frontier_keys[:, 1]]
        steps = max(1, int(np.floor(reach_m / float(size3.min()))))
        offsets = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
        clusters = []
        for label in range(1, count + 1):
            cells = np.argwhere(labels == label) + lo
            seeds = frontier_keys[key_label == label]
            low, high = np.maximum(seeds.min(axis=0) - steps, 0), np.minimum(seeds.max(axis=0) + steps + 1, dim)
            visited = np.zeros(tuple(high - low), bool)
            layer = seeds - low
            visited[tuple(layer.T)] = True
            reached = 0
            for _ in range(steps):
                if not len(layer):
                    break
                neighbours = (layer[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
                inside = np.all((neighbours >= 0) & (neighbours < (high - low)), axis=1)
                neighbours = neighbours[inside]
                fresh = ~visited[tuple(neighbours.T)]
                neighbours = np.unique(neighbours[fresh], axis=0)
                if not len(neighbours):
                    break
                visited[tuple(neighbours.T)] = True
                absolute = neighbours + low
                reached += int(need[tuple(absolute.T)].sum())
                layer = neighbours[passable[tuple(absolute.T)]]   # occupied voxels are counted but not crossed
            centres = origin + (cells + .5) * size
            clusters.append(dict(cells=cells, centres=centres, centre=centres.mean(axis=0), unexplored=reached,
                                 frontier_cells=seeds))
        return clusters

    def _room_schedule(self, nav, rooms, room_cells, current, proposals=()):
        """room_scheduler need_v1 (see ROOM_SCHEDULERS): per-room need, the focus room with hysteresis (persisted in
        ``_room_focus``, rolled back with the catalog) and the gain multiplier of a proposal; returns
        ``dict(multiplier=callable, receipt=dict, frontier_proposal=dict | None)``. ``proposals`` are the slate rows
        (a frontier focus with no row within frontier_focus_m of its frontier cells asks for its own row)."""
        ledger = self._room_ledger
        leave = float(getattr(self, 'room_leave_need', ROOM_SCHEDULER_DEFAULTS['room_leave_need']))
        focus_gain = float(getattr(self, 'room_focus_gain', ROOM_SCHEDULER_DEFAULTS['room_focus_gain']))
        done_multiplier = float(getattr(self, 'room_done_multiplier', ROOM_SCHEDULER_DEFAULTS['room_done_multiplier']))
        state = self._room_focus if isinstance(self._room_focus, dict) else dict(focus=None, events=[])
        ids = sorted(ledger.columns) if ledger is not None else []
        room_of_voxel, need_ijk = (self._room_need(nav) if ledger is not None
                                   else (np.zeros(0, int), np.zeros((0, 3), int)))
        need = {room: int(np.count_nonzero(room_of_voxel == room)) for room in ids}
        current_room = int((rooms or {}).get('current_room') or 0)
        now = (self._context or {}).get('now')
        stall_s = float(getattr(self, 'room_stall_s', ROOM_SCHEDULER_DEFAULTS['room_stall_s']))
        stall_drop = getattr(self, 'room_stall_drop', None)
        stalled = {int(room): info for room, info in dict(state.get('stalled', {})).items()}
        for room in list(stalled):  # a stalled room re-opens when its need grew by the drop again (new area seen)
            if room not in need or need[room] > stalled[room]['need'] + stalled[room]['drop']:
                stalled.pop(room)
        done = {room for room in ids if need[room] < leave} | set(stalled)
        reach_m = float(getattr(self, 'frontier_reach_m', FRONTIER_FOCUS_DEFAULTS['frontier_reach_m']))
        focus_m = float(getattr(self, 'frontier_focus_m', FRONTIER_FOCUS_DEFAULTS['frontier_focus_m']))
        band = ((rooms or {}).get('floor_z'), (rooms or {}).get('ceiling_z'))   # the planner's own floor/ceiling estimate
        clusters = (self._frontier_clusters(nav, need_ijk, room_of_voxel, done, reach_m, band=band)
                    if ledger is not None else [])
        # Travel time: the room's (cluster's) reachable cell nearest the camera, compiled path length (path_search
        # other than native_v1) or the straight-line distance, at ROOM_TRAVEL_SPEED_M_S.
        representative = {}
        if room_cells is not None:
            cells, room_of_cell = np.asarray(room_cells['indices'], int), np.asarray(room_cells['room'], int)
            xyz_all = nav['centers'][cells]
            for room in ids:
                members = cells[room_of_cell == room]
                if len(members):
                    xyz = nav['centers'][members]
                    representative[room] = xyz[np.argmin(np.linalg.norm(xyz - current[:3, 3], axis=1))]
            if clusters and len(cells):
                keys2d = np.asarray(nav['keys_numeric'], int)[cells, :2]
                # Goal-usable cells only (a flight on apartment_1: the reachable cell nearest the cluster centre was
                # the lowest cell of its column, z = 0, and the frontier_focus row was refused by body_sweep_floor in
                # every catalog of the phase); all reachable cells stand in when none is usable.
                usable = np.asarray(room_cells['usable'], bool) if room_cells.get('usable') is not None else np.ones(len(cells), bool)
                for index, cluster in enumerate(clusters):
                    member = _columns_in(keys2d, cluster['cells'])
                    inside = np.flatnonzero(member & usable)
                    if not len(inside):
                        inside = np.flatnonzero(member)
                    if len(inside):  # the cluster's own reachable cell nearest the camera
                        pick = inside[np.argmin(np.linalg.norm(xyz_all[inside] - current[:3, 3], axis=1))]
                    else:  # the usable reachable cell nearest the cluster's frontier cells
                        pool = np.flatnonzero(usable) if usable.any() else np.arange(len(cells))
                        gaps = np.min(np.linalg.norm(xyz_all[pool, None, :2] - cluster['centres'][None, :, :], axis=2), axis=1)
                        pick = int(pool[np.argmin(gaps)])
                    representative[('frontier', index)] = xyz_all[pick]
                    cluster['reachable'] = dict(index=int(cells[pick]), xyz=xyz_all[pick], room=int(room_of_cell[pick]),
                                                usable=bool(usable[pick]),
                                                gap_m=round(float(np.min(np.linalg.norm(cluster['centres'] - xyz_all[pick, :2], axis=1))), 3))
        distances = {room: float(np.linalg.norm(point - current[:3, 3])) for room, point in representative.items()}
        travel_source, path_error = 'straight_line', None
        compiled = getattr(self, '_compiled_paths', None)
        if (compiled is not None and getattr(self, 'path_search', 'native_v1') != 'native_v1' and representative
                and getattr(self, '_admission_traversable', None) is not None):
            order = list(representative)
            try:
                _, lengths = compiled(current, np.asarray([representative[room] for room in order], float))
                for room, length in zip(order, np.asarray(lengths, float).reshape(-1)):
                    if np.isfinite(length):
                        distances[room] = float(length)
                travel_source = 'compiled_paths'
            except (ValueError, KeyError, IndexError, TypeError) as error:  # recorded; straight-line distances stand
                path_error = type(error).__name__ + ': ' + str(error)
        travel = {room: distances[room] / ROOM_TRAVEL_SPEED_M_S for room in distances if not isinstance(room, tuple)}
        for index, cluster in enumerate(clusters):
            cluster['travel_s'] = distances.get(('frontier', index), 0.) / ROOM_TRAVEL_SPEED_M_S
        events = list(state.get('events', ()))
        previous = state.get('focus')

        def select(done):
            if current_room and need.get(current_room, 0) >= leave and current_room not in done:
                desired = current_room
            else:
                open_rooms = [room for room in travel if room not in done]
                desired = max(open_rooms, key=lambda room: need[room] / (1. + travel[room])) if open_rooms else None
            focus = previous
            if previous is None or previous not in need or previous in done:
                focus = desired
            elif desired is not None and desired != previous and need[desired] > ROOM_SWITCH_HYSTERESIS * need[previous]:
                focus = desired
            return focus
        focus = select(done)
        # Progress tracker of the focus room: the need must fall by `drop` within stall_s of decisions.
        tracker = state.get('tracker') if (state.get('tracker') or {}).get('room') == focus else None   # tracker may be None
        stall_release = None
        from_arrival = getattr(self, 'room_scheduler', 'need_v1') == 'need_v2'

        def new_tracker(room):
            drop = float(stall_drop) if stall_drop is not None else max(ROOM_STALL_DROP_FRACTION * need[room], ROOM_STALL_DROP_MIN)
            made = dict(room=room, start_need=need[room], anchor_need=need[room], anchor_now=float(now), drop=drop)
            if from_arrival:   # need_v2: the clock starts on arrival, or after ROOM_ARRIVAL_ALLOWANCE x the travel time
                made.update(arrived=current_room == room, focus_since=float(now),
                            arrival_allowance_s=round(ROOM_ARRIVAL_ALLOWANCE * float(travel.get(room, 0.)), 3))
            return made
        if focus is not None and now is not None:
            if tracker is None:
                tracker = new_tracker(focus)
            elif from_arrival and not tracker.get('arrived', True):
                if current_room == focus or float(now) - tracker['focus_since'] > tracker['arrival_allowance_s']:
                    tracker.update(arrived=True, arrived_now=float(now), anchor_need=need[focus], anchor_now=float(now))
            elif need[focus] <= tracker['anchor_need'] - tracker['drop']:
                tracker.update(anchor_need=need[focus], anchor_now=float(now))
            elif float(now) - tracker['anchor_now'] > stall_s:
                stalled[focus] = dict(now=float(now), need=need[focus], drop=tracker['drop'])
                stall_release = dict(event='stall_release', room=focus, need=need[focus], anchor_need=tracker['anchor_need'],
                                     stalled_s=round(float(now) - tracker['anchor_now'], 2), current_room=current_room, now=now)
                events.append(stall_release)
                done = done | {focus}
                focus = select(done)
                tracker = None if focus is None else new_tracker(focus)
        if focus != previous:
            events.append(dict(previous=previous, focus=focus, need_previous=need.get(previous), need_focus=need.get(focus),
                               current_room=current_room, now=now))
        # Frontier focus: only while no room is a candidate. The previous cluster (matched by centre within
        # frontier_focus_m) keeps the focus unless another cluster holds ROOM_SWITCH_HYSTERESIS x its unexplored voxels.
        # A focus cluster whose count has not fallen by ROOM_STALL_DROP_FRACTION within room_stall_s is released
        # (stalled until its count grows); the gain lands on proposals within frontier_focus_m of its frontier cells,
        # and a cluster with no such proposal asks for its own row (its nearest reachable cell, frontier_proposal).
        frontier, previous_frontier = None, state.get('frontier') if focus is None else None
        frontier_cells_xy, frontier_tracker, frontier_release, frontier_proposal = None, None, None, None

        def matching(entry, pool):
            near = [c for c in pool if np.linalg.norm(c['centre'] - np.asarray(entry['centre'])) <= focus_m]
            return max(near, key=lambda c: c['unexplored']) if near else None
        stalled_frontiers = []
        for entry in state.get('stalled_frontiers', ()):
            match = matching(entry, clusters)
            if match is not None and match['unexplored'] <= entry['count']:
                stalled_frontiers.append(dict(entry))
                match['stalled'] = True
        if focus is None:
            scored = [c for c in clusters if c['unexplored'] > 0 and not c.get('stalled')]

            def choose(pool):
                best = max(pool, key=lambda c: c['unexplored'] / (1. + c['travel_s']))
                kept = matching(previous_frontier, pool) if previous_frontier is not None else None
                if kept is None or best is kept or best['unexplored'] > ROOM_SWITCH_HYSTERESIS * kept['unexplored']:
                    return best, kept
                return kept, kept
            chosen = None
            if scored:
                chosen, kept = choose(scored)
                frontier_tracker = state.get('frontier_tracker') if chosen is kept and kept is not None else None
                if frontier_tracker is None or now is None:
                    frontier_tracker = None if now is None else dict(anchor_count=chosen['unexplored'], anchor_now=float(now))
                elif chosen['unexplored'] <= frontier_tracker['anchor_count'] * (1. - ROOM_STALL_DROP_FRACTION):
                    frontier_tracker.update(anchor_count=chosen['unexplored'], anchor_now=float(now))
                elif float(now) - frontier_tracker['anchor_now'] > stall_s:
                    stalled_frontiers.append(dict(centre=[float(v) for v in chosen['centre']], count=chosen['unexplored'], now=float(now)))
                    frontier_release = dict(event='frontier_stall_release', centre=[round(float(v), 3) for v in chosen['centre']],
                                            unexplored_voxels=chosen['unexplored'], anchor_count=frontier_tracker['anchor_count'],
                                            stalled_s=round(float(now) - frontier_tracker['anchor_now'], 2), now=now)
                    events.append(frontier_release)
                    scored = [c for c in scored if c is not chosen]
                    chosen = choose(scored)[0] if scored else None
                    frontier_tracker = None if chosen is None else dict(anchor_count=chosen['unexplored'], anchor_now=float(now))
            if chosen is not None:
                frontier = dict(cluster_cells=int(len(chosen['cells'])), frontier_cells=int(len(chosen['frontier_cells'])),
                                unexplored_voxels=int(chosen['unexplored']), travel_s=round(float(chosen['travel_s']), 2),
                                centre=[round(float(v), 3) for v in chosen['centre']],
                                **({'reach_gap_m': chosen['reachable']['gap_m'], 'reach_usable': chosen['reachable']['usable']}
                                   if chosen.get('reachable') else {}))
                frontier_cells_xy = chosen['centres']
                if previous_frontier is None or matching(previous_frontier, [chosen]) is None:
                    events.append(dict(event='frontier_focus', previous=None if previous_frontier is None else previous_frontier['centre'],
                                       frontier=frontier, current_room=current_room, now=now))
                near_rows = [p for p in proposals if p.get('xyz') is not None and np.min(np.linalg.norm(
                    frontier_cells_xy - np.asarray(p['xyz'], float)[:2], axis=1)) <= focus_m]
                if not near_rows and chosen.get('reachable') is not None:
                    frontier_proposal = dict(chosen['reachable'], xyz=[float(v) for v in chosen['reachable']['xyz']])
        focus_kind = 'room' if focus is not None else 'frontier' if frontier is not None else 'none'
        self._room_focus = dict(focus=focus, events=events[-20:], tracker=tracker, stalled=stalled, frontier=frontier,
                                frontier_tracker=frontier_tracker, stalled_frontiers=stalled_frontiers)

        def in_focus(proposal):
            """need_v2: the proposal belongs to the focus (the focus room, or the frontier cluster's own or nearby rows)."""
            if proposal.get('map_driven'):
                return False
            if frontier is not None:
                return proposal.get('proposal_provenance') == 'frontier_focus' or (proposal.get('xyz') is not None and float(np.min(
                    np.linalg.norm(frontier_cells_xy - np.asarray(proposal['xyz'], float)[:2], axis=1))) <= focus_m)
            return focus is not None and int(proposal.get('room') or 0) == focus

        def multiplier(proposal):
            room = int(proposal.get('room') or 0)
            if proposal.get('map_driven'):
                return 1.
            if frontier is not None and proposal.get('proposal_provenance') == 'frontier_focus':
                # The cluster's own row (a flight on apartment_1: it stood 4 m from the frontier cells, outside
                # frontier_focus_m, and ranked 8-9 of 12 without the gain).
                return focus_gain
            if frontier is not None and proposal.get('xyz') is not None and np.min(np.linalg.norm(
                    frontier_cells_xy - np.asarray(proposal['xyz'], float)[:2], axis=1)) <= focus_m:
                return focus_gain
            if not room:
                return 1.
            if room == focus:
                return focus_gain
            if room in done:
                return done_multiplier
            return 1.
        refused = getattr(self, '_room_refused_rows', None) or {}
        receipt = dict(policy=getattr(self, 'room_scheduler', 'need_v1'),
            parameters=dict(room_leave_need=leave, room_focus_gain=focus_gain, room_done_multiplier=done_multiplier,
                            hysteresis=ROOM_SWITCH_HYSTERESIS, travel_speed_m_s=ROOM_TRAVEL_SPEED_M_S,
                            room_stall_s=stall_s, room_stall_drop=stall_drop, frontier_reach_m=reach_m, frontier_focus_m=focus_m),
            focus_room=focus, focus_kind=focus_kind, frontier=frontier, frontier_clusters=len(clusters),
            frontier_stall_release=frontier_release, stalled_frontiers=stalled_frontiers,
            frontier_progress=frontier_tracker, previous_focus=previous, current_room=current_room,
            need={str(room): need[room] for room in ids}, done_rooms=sorted(done),
            stalled_rooms={str(room): info for room, info in stalled.items()}, stall_release=stall_release,
            progress=None if tracker is None else dict(tracker),
            refused_rows={str(room): int(count) for room, count in refused.items()},
            travel_s={str(room): round(travel[room], 2) for room in travel},
            score={str(room): round(need[room] / (1. + travel[room]), 3) for room in travel},
            need_source=getattr(self, 'explore_voxels', 'all_unexplored'), need_voxels=int(len(room_of_voxel)),
            unassigned_need_voxels=int(np.count_nonzero(room_of_voxel == 0)),
            travel_source=travel_source, switch_events=self._room_focus['events'])
        if path_error is not None:
            receipt['travel_path_error'] = path_error
        return dict(multiplier=multiplier, in_focus=in_focus, receipt=receipt, focus=focus, need=need, done=done,
                    frontier_proposal=frontier_proposal)

    def _frontier_proposal_row(self, nav, topology, region_of, extra, rooms):
        """The frontier focus cluster's own slate row (its nearest reachable cell), provenance frontier_focus."""
        key = nav['keys'][extra['index']]
        region = region_of.get(tuple(key), topology['current_region_id'])
        current_room = int((rooms or {}).get('current_room') or 0)
        return dict(row_id='proposal_' + _cell_id(key), position_id=_cell_id(key), region_id=region,
                    priority_class='static' if region == topology['current_region_id'] else 'discovery', eligible=True,
                    visited=False, xyz=list(extra['xyz']), voxel_key=list(key), room=int(extra['room']),
                    in_current_room=bool(extra['room']) and int(extra['room']) == current_room, map_driven=False,
                    proposal_provenance='frontier_focus', slate_slot_reason='frontier_focus')

    def _frame_bank_cut(self, current, route, timed, projection, d_cert, certify):
        """The route cut so the re-timed command ends at rest inside the certified distance: lengths d_cert, 3/4
        and 1/2 of it beyond the take-over join (>= the 0.2 m admission floor), each re-certified."""
        floor = .2
        xyz = np.vstack((current[:3, 3], np.asarray([np.asarray(m)[:3, 3] for m in route])))
        along = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))[1:]
        join = 0.
        tw = (projection or {}).get('timed_world') or []
        if (projection or {}).get('predicted_start') and tw:
            start = np.asarray(tw[0]['c2w'], float)[:3, 3]
            join = float(along[int(np.argmin(np.linalg.norm(xyz[1:] - start, axis=1)))])
        tried = []
        arc_row = timed is not None and bool((projection or {}).get('arc_turn_m'))
        lengths = [d_cert, .75 * d_cert, .5 * d_cert]
        if getattr(self, 'rest_clearance', 'none') == 'open_v1':
            # open_v1 (planning strategy, 2026-11-07): the cut ends where the restart is certifiable: candidate
            # lengths whose end point has >= REST_CLEARANCE_M of native clearance come first (longest first), the
            # others after (L1i: the uncertified starts at rest are lateral crescent cells whose surrounding
            # directions all hold a surface nearer than the cell plus the margin, i.e. a rest next to an obstacle)
            from raum.planning.base_planner import REST_CLEARANCE_M

            def end_clearance(length):
                s = join + length
                k = int(np.clip(np.searchsorted(along, s), 1, len(along) - 1))
                f = (s - along[k - 1]) / max(along[k] - along[k - 1], 1e-9)
                end = xyz[k] + np.clip(f, 0., 1.) * (xyz[k + 1] - xyz[k])
                c = self._point_clearance(end)
                return -1. if c is None else c
            open_ends = [l for l in lengths if end_clearance(l) >= REST_CLEARANCE_M]
            lengths = open_ends + [l for l in lengths if l not in open_ends]
        for length in lengths:
            if length < floor:
                break
            if arc_row:
                # arc_v1: the arc is not among the route points; cut the timed trajectory by progress instead
                key = round(float(length), 3)
                if key in tried:
                    continue
                tried.append(key)
                try:
                    m, a, p, d = self._timed_route(current, route, dict(timed, max_progress_m=float(length)))
                except CandidateNoMotion:
                    continue
                if not self._route_is_free(m):
                    continue
                res = certify(p)
                if res.get('admitted') and res.get('kind') == 'translate' and res.get('max_progress_m') is None:
                    return (dict(matrices=m, action=a, projection=p, duration=d), res,
                            dict(admitted=True, route_poses=len(route), of_poses=len(route), length_m=float(length),
                                 join_m=join, d_cert_m=d_cert, tried=tried, by_progress=True))
                continue
            count = int(np.searchsorted(along, join + length, side='right'))
            if count < 1 or count >= len(route) or count in tried:
                continue
            tried.append(count)
            try:
                if timed is None:
                    m, a, p, d = self._exact_route(current, route[:count])
                else:
                    m, a, p, d = self._timed_route(current, route[:count], timed)
            except CandidateNoMotion:
                continue
            if not self._route_is_free(m):
                continue
            res = certify(p)
            if res.get('admitted') and res.get('kind') == 'translate' and res.get('max_progress_m') is None:
                return (dict(matrices=m, action=a, projection=p, duration=d), res,
                        dict(admitted=True, route_poses=count, of_poses=len(route), length_m=float(along[count - 1]),
                             join_m=join, d_cert_m=d_cert, tried=tried))
        return None

    def _look_first(self, current, route, timed, certify):
        """uncertified_start look_first_v1: the route re-timed with its start turn forced (start_turn_lag_rad 0),
        certified again; ``(command, certification, receipt)`` with the turn-only command and the certification
        when the layer admits it as turn_first (its own turn rule: angle >= turn_first_min_deg, the turn-end view
        covers the translation, no mover at the body), else ``(None, None, receipt)`` with the stage that failed."""
        band = getattr(self, 'camera_pitch_range_deg', None)
        if band is None:
            limit = float(getattr(self, 'max_camera_pitch_deg', 35.))
            band = (-limit, limit)
        try:
            m, a, p, d = self._timed_route(current, route, dict(timed, start_turn_lag_rad=0.,
                                                                start_turn_pitch_range_rad=tuple(np.radians(band))))
        except CandidateNoMotion as error:
            return None, None, dict(stage='retime', reason=error.reason)
        if p.get('turn_end_s') is None:
            return None, None, dict(stage='retime', reason='no_start_turn')
        if not self._route_is_free(m):
            return None, None, dict(stage='route_free', reason='native smoothed route leaves free graph')
        res = certify(p)
        if res.get('kind') != 'turn_first' or not res.get('admitted'):
            return None, None, dict(_frame_bank_compact(res), stage='certify')
        turn = self._frame_bank_turn_only(current, timed, p, res.get('turn_end_s'))
        if turn is None:
            return None, None, dict(_frame_bank_compact(res), stage='turn_only')
        turn['projection'] = dict(turn['projection'], look_first=True)
        return turn, res, dict(_frame_bank_compact(res), stage='admitted', duration_s=float(turn['duration']))

    def _frame_bank_turn_only(self, current, timed, projection, turn_end_s):
        """Turn first (DESIGN 6.3): the in-place start turn as its own command, from rest (the vehicle is at the
        anchor). The turn itself was checked by certify_row's turn rule (pure rotation, no mover at the body)."""
        from raum.planning.routes import timed_route_components
        tw = (projection or {}).get('timed_world') or []
        if turn_end_s is None or not tw:
            return None
        predicted = bool((projection or {}).get('predicted_start'))
        if predicted and not _takeover_at_rest(self, timed, projection):
            return None
        sample = next((s for s in tw if float(s['t']) >= float(turn_end_s) - 1e-9), tw[-1])
        target = np.eye(4)
        target[:3, :3] = np.asarray(sample['c2w'], float)[:3, :3]
        kwargs = {key: timed[key] for key in ('v0', 'horizon_s', 'accel', 'max_speed', 'whole_turn')
                  if timed is not None and key in timed}
        if predicted:
            # takeover_turn rest_v1: the turn at the take-over point, where the running route ends at rest; the
            # route is [start, target] so timed_route_components joins after the start itself
            start = np.asarray(timed['start'], float)
            target[:3, 3] = start[:3, 3]
            route, kwargs = [start, target], dict(kwargs, start=timed['start'], v0=0.)
        else:
            target[:3, 3] = np.asarray(current, float)[:3, 3]
            route = [target]
        try:
            m, a, p, d = timed_route_components(current, route, self.motion, **kwargs)
        except (CandidateNoMotion, ValueError):
            return None
        return dict(matrices=m, action=a, projection=p, duration=d)

    def _note_traversable(self, data):
        """Hook for the prepared navigation data (GoalActionPlanner: compiled path search)."""

    def _exact_route(self, current, route):
        """Issued prefix and full cost of a route (GoalActionPlanner adds view sweeps)."""
        return exact_route_components(current, route, self.motion, getattr(self, "max_execution_prefix_s", 2.))

    def _timed_route(self, current, route, timed):
        """Continuous motion: the timed trajectory from the predicted take-over state (GoalActionPlanner
        adds the route heading policy)."""
        return timed_route_components(current, route, self.motion,
            **{key: timed[key] for key in ('start', 'v0', 'horizon_s', 'accel', 'forward_facing', 'max_speed', 'whole_turn',
                                           'arc_turn_radius_m', 'max_progress_m', 'start_turn_lag_rad',
                                           'start_turn_pitch_range_rad') if key in timed})


    def __init__(self, *args, native_boundary=None, room_runtime_policy="strict_v1", max_execution_prefix_s=2.,
                 neighbor_policy='original_v1', local_obstacle_safety=False, current_start_prior=False,
                 local_observation_max_age_s=2., local_hit_confirmation='single_v1', local_hit_retirement='footprint_v1',
                 planning_volume_m=None,
                 start_allowance_policy='native_v1', stop_memory='none', **kwargs):
        self.planning_volume_m = normalize_planning_volume(planning_volume_m)
        from raum.planning.stop_memory import STOP_MEMORY_POLICIES
        if stop_memory not in STOP_MEMORY_POLICIES or stop_memory != 'none' and local_obstacle_safety is not True:
            raise ValueError('stop_memory must be none or ahead_v1 (with local obstacle safety)')
        # stop_memory ahead_v1: the route check also refuses the active platform-stop cells (planning/stop_memory.py);
        # the admitting owner sets _stop_memory_context (records, gauge, gravity, time) for each decision.
        self.stop_memory = stop_memory
        self._stop_memory_context = self._stop_memory_cache = None
        if start_allowance_policy not in ('native_v1','current_cell_v1'):
            raise ValueError('unsupported start_allowance_policy')
        if start_allowance_policy!='native_v1' and local_obstacle_safety is not True:
            raise ValueError('current_cell_v1 requires existing local obstacle safety')
        self.start_allowance_policy=start_allowance_policy
        if type(local_obstacle_safety) is not bool:
            raise ValueError('local_obstacle_safety must be a boolean')
        if type(current_start_prior) is not bool or current_start_prior and not local_obstacle_safety:
            raise ValueError('current_start_prior must be a boolean and requires local_obstacle_safety')
        super().__init__(*args, **kwargs)
        self._room_init(native_boundary, room_runtime_policy, max_execution_prefix_s, local_obstacle_safety,
                        current_start_prior)
        if local_obstacle_safety and (local_observation_max_age_s != 2. or local_hit_confirmation != 'single_v1'
                                      or local_hit_retirement != 'footprint_v1'):
            # The estimator publishes a keyframe every ~1.3 s with ~1.3 s processing lag:
            # at 2 s only 57% of admissions had a usable observation (median age 1.86 s).
            self._local_obstacle_ledger = NAVIGATION.LocalObstacleLedger(
                max_age_s=local_observation_max_age_s, confirmation=local_hit_confirmation,
                **({'retirement': local_hit_retirement} if local_hit_retirement != 'footprint_v1' else {}))
        if neighbor_policy not in ('original_v1','canonical_native_v1','canonical_keys_v1'):
            raise ValueError('unsupported native neighbor policy')
        self.neighbor_policy = neighbor_policy

    def _room_init(self, native_boundary=None, room_runtime_policy="strict_v1", max_execution_prefix_s=2., local_obstacle_safety=False,
                   current_start_prior=False):
        if type(local_obstacle_safety) is not bool:
            raise ValueError("local_obstacle_safety must be a boolean")
        self.local_obstacle_safety = local_obstacle_safety
        if type(current_start_prior) is not bool or current_start_prior and not local_obstacle_safety:
            raise ValueError('current_start_prior must be a boolean and requires local_obstacle_safety')
        self.current_start_prior = current_start_prior
        self._current_start_prior = self._current_start_prior_context = None
        self._local_obstacle_ledger = NAVIGATION.LocalObstacleLedger() if local_obstacle_safety else None
        self._local_safety_clock = self._local_prepared_context = None
        self._local_safety_clock_scope = 'unbound_context_clock'
        self._local_safety_header = self._local_safety_native_occupied = None
        self._local_safety_receipt = None
        if room_runtime_policy not in ("strict_v1", "causal_room_runtime_v1"):
            raise ValueError("unknown room runtime policy")
        if type(max_execution_prefix_s) not in (int, float) or not math.isfinite(max_execution_prefix_s) or not 0 < max_execution_prefix_s <= 8.:
            raise ValueError("room execution prefix must be in (0,8] seconds")
        self.room_runtime_policy = room_runtime_policy
        self.max_execution_prefix_s = float(max_execution_prefix_s)
        self._native = NativeBoundary() if native_boundary is None else native_boundary
        self._regions, self._scheduler = REGIONS.RegionTracker(), POLICY.RoomPriorityScheduler()
        self._context = None
        self._anchor_state, self._aliases = {}, {}
        self._seen_observation_sources, self._consumed_commands = set(), set()
        self._source_history, self._choice_history = {}, {}
        self._last_gravity_transform = None
        self._applied_identity_resets = set()
        self._revision_quarantine = []
        # room_segmentation column_stack_v1 / room_scheduler need_v1 (GoalActionPlanner options): the persistent
        # room ledger and the focus-room state; both roll back with the other policy fields (POLICY_FIELDS).
        self._room_ledger = None
        self._room_focus = None
        self._grid_cache = NAVIGATION.GridCache()

    def _active_stop_cells(self):
        """stop_memory ahead_v1: the active platform-stop cells on the local safety grid. Computed once per decision
        from the admitting owner's _stop_memory_context (records, gauge, gravity, time) and the grid header, so every
        row of one admission checks the same set; no context means no records."""
        from raum.planning.stop_memory import active_stop_cells
        context, header, cache = self._stop_memory_context, self._local_safety_header, self._stop_memory_cache
        if cache is not None and cache[0] is context and cache[1] is header:
            return cache[2]
        if context is None:
            cells, receipt = np.empty(0, np.int64), dict(policy=self.stop_memory, active_records=0,
                                                         reason='no_stop_memory_context')
        else:
            origin, size, dim = NAVIGATION.LocalObstacleLedger._grid(header)
            cells, receipt = active_stop_cells(context['records'], context['gauge'], context['gravity'],
                                               context['now_s'], origin, size, dim)
        self._stop_memory_cache = (context, header, cells, receipt)
        return cells

    def _local_now(self):
        if self._context is None or not _finite(self._context.get('now')):
            raise _LocalObstacleRejected('missing_local_context_clock')
        decision = getattr(self, '_act_deadline_context', None)
        if decision is not None:
            reference = decision.get('reference_monotonic_s')
            measurement = decision.get('reference_time_s')
            if not _finite(reference) or not _finite(measurement) or reference < measurement:
                raise _LocalObstacleRejected('invalid_local_runtime_epoch')
            self._local_safety_clock_scope = 'actual_runtime_monotonic_epoch'
            return time.monotonic() - (float(reference)-float(measurement))
        context_now = float(self._context['now'])
        self._local_safety_clock_scope = 'offline_context_clock_pair'
        clock = self._local_safety_clock
        if clock is None or clock[0] != id(self._context):
            clock = self._local_safety_clock = (id(self._context), context_now, time.monotonic())
        elapsed = time.monotonic() - clock[2]
        if not math.isfinite(elapsed) or elapsed < 0:
            raise _LocalObstacleRejected('regressed_local_consumption_clock')
        return clock[1] + elapsed

    def _prepare_local_obstacles(self, header, current, robot_space, native_occupied):
        """Bind owned causal evidence; commit safety independently of ROI policy."""
        self._current_start_prior = self._current_start_prior_context = None
        start_receipt=None
        if getattr(self,'start_allowance_policy','native_v1')!='native_v1':
            robot_space,start_receipt=restrict_start_allowance(robot_space,header,current,self.start_allowance_policy)
        check = self._check_recovery_deadline if self.room_runtime_policy == 'causal_room_runtime_v1' else None
        provider = getattr(self, 'local_observation_provider', None)
        raw = (provider(self._evidence) if provider is not None
               else getattr(self._evidence, 'raw_obstacles', None))
        episode = (self._context or {}).get('metadata', {}).get('episode_id')
        if raw is None or not isinstance(episode, str) or not episode:
            observation = None
        else:
            observation = dict(raw)
            if 'episode_id' in observation and observation['episode_id'] != episode:
                raise _LocalObstacleRejected('local_source_episode_mismatch')
            observation.update(episode_id=episode, gravity_transform=validate_se3(self._evidence.gravity_transform))
        ledger = self._local_obstacle_ledger
        self._local_safety_receipt = dict(provider=copy.deepcopy(raw.get('provider')) if raw is not None else None)
        updated = ledger.update(observation, header, self._local_now(), check)
        self._local_safety_receipt.update(update=updated,
            independent_safety_observation_commit=True, catalog_policy_rollback_affects_safety=False,
            consumption_clock_scope=self._local_safety_clock_scope)
        if not updated['admitted']:
            raise _LocalObstacleRejected(updated['reason'])
        if self.current_start_prior:
            if not np.array_equal(validate_se3(current), validate_se3(self._evidence.current_pose)):
                raise _LocalObstacleRejected('current_start_prior_pose_differs_from_evidence')
            try:
                self._current_start_prior = NAVIGATION.make_current_start_prior(
                    header, current, self._start_prior_identity())
            except ValueError as error:
                # frame-bank recipes refuse the decision (hover) instead of failing the episode when the estimate
                # leaves the planning grid; ledger_v1 keeps its original behaviour
                if getattr(self, 'local_safety_source', 'ledger_v1') == 'ledger_v1':
                    raise
                raise _LocalObstacleRejected(str(error)) from None
            self._current_start_prior_context = (id(self._context), id(self._evidence))
        prior = self._validated_start_prior(header, current)
        clipped, filtered = ledger.filter_allowance(robot_space, native_occupied, header, self._local_now(), check,
            **({'start_prior':prior} if prior is not None else {}))
        self._local_safety_receipt['allowance'] = filtered
        if start_receipt is not None:
            _,_,dim=ledger._grid(header)
            keys=[list(map(int,np.unravel_index(int(i),tuple(dim)))) for i in np.flatnonzero(clipped)]
            start_receipt.update(effective_allowance_count=len(keys),effective_allowance_keys=keys,
                effective_allowance_identity=dict(policy=self.start_allowance_policy,
                    current_camera_key=start_receipt['current_camera_key'],effective_allowance_keys=keys))
            self._local_safety_receipt['start_allowance']=start_receipt
            sink=getattr(self,'_start_allowance_sink',None)
            if sink is not None:
                sink(dict(event='start_allowance',role=getattr(self,'_start_allowance_role','planner'),**start_receipt))
        self._local_safety_header, self._local_safety_native_occupied = header, native_occupied
        origin, size, dim = ledger._grid(header)
        cell = np.floor((validate_se3(current)[:3, 3]-origin)/size).astype(np.int64)
        reason = None
        if np.any(cell < 0) or np.any(cell >= dim):
            reason = 'local_current_camera_outside_grid'
        else:
            identity = int((cell[0]*dim[1]+cell[1])*dim[2]+cell[2])
            if native_occupied[identity] and prior is None:
                reason = 'local_current_camera_native_occupied'
            elif np.isin(identity, ledger.cell_ids) and prior is None:
                reason = 'local_current_camera_recent_hit'
        if reason or not filtered['admitted']:
            self._local_safety_receipt['current_camera_rejection'] = reason or filtered['reason']
            raise _LocalObstacleRejected(reason or filtered['reason'])
        self._local_prepared_context = (id(self._context), id(self._evidence))
        if getattr(self, '_catalog_phases', None) is not None:
            self._catalog_phases.annotations['local_obstacle_safety'] = copy.deepcopy(self._local_safety_receipt)
        return clipped

    def _start_prior_identity(self):
        context = self._context
        m = context['metadata']
        pose = context.get('pose_context')
        source = None
        if pose is not None:
            anchor = pose['anchor']
            source = tuple(pose[name] for name in ('kind','source_id','source_index','time_s',
                'host_revision','native_revision','native_manifest_sha256','geometry_signature')) + (
                anchor['controller_anchor_id'],anchor['measurement_time_s'],anchor['motion_generation'])
            if pose['kind'] == 'frontend_native':
                ref = pose['frontend_commit_reference']
                source += (pose['geometry_native_revision'], pose['pose_commit_revision'],
                    pose['target_joint_revision'], ref['path'], ref['sha256'], ref['commit_revision'])
        return (m['episode_id'],m['estimator_instance_id'],m['estimator_gauge_generation'],
                context['revision'],context['manifest_sha256'],source)

    def _validated_start_prior(self, header, current=None):
        if not self.current_start_prior:
            return None
        prior = self._current_start_prior
        if (type(prior) is not NAVIGATION.CurrentStartPrior
                or self._current_start_prior_context != (id(self._context),id(self._evidence))):
            raise _LocalObstacleRejected('missing_or_changed_current_start_prior_context')
        pose = self._evidence.current_pose if current is None else current
        prior.validate(header,pose,self._start_prior_identity())
        prior.validate(header,self._evidence.current_pose,self._start_prior_identity())
        return prior

    def accept_revision(self, snapshot, accepted, now, completed_policy_commands):
        """Own immutable accepted arrays and controller completion metadata only."""
        # Validated JointSnapshot metadata is recursively frozen MappingProxy,
        # with tuple/numpy payloads; deepcopy cannot pickle those mappings.
        local_entry = time.monotonic()
        metadata = METRICS.serial(snapshot.metadata)
        self._context = dict(metadata=metadata, revision=int(snapshot.revision), now=float(now),
                             manifest_sha256=getattr(snapshot, "manifest_sha256", None),
                             accepted={key: np.array(value, copy=True) for key, value in accepted.items()
                                       if key.startswith("accepted_")},
                             commands=copy.deepcopy(completed_policy_commands))
        self._current_start_prior = self._current_start_prior_context = None
        if self.local_obstacle_safety:
            self._local_safety_clock = (id(self._context), float(now), local_entry)
            self._local_prepared_context = None

    def accept_composite_revision(self, pin, accepted, now, completed_policy_commands, *, surface_snapshot=None):
        """Keep native visual metadata; add a separately authenticated pose only."""
        from raum.perception.current_pose import is_validated_composite
        if not is_validated_composite(pin):
            raise ValueError("room policy requires an independently validated composite pin")
        snapshot, pose_context = pin.geometry_snapshot, pin.pose_context
        if (pose_context['native_revision'] != snapshot.revision
                or pose_context['native_manifest_path'] != snapshot.manifest_path
                or pose_context['native_manifest_sha256'] != snapshot.manifest_sha256
                or pose_context['geometry_signature'] != snapshot.geometry_signature
                or pose_context['host_revision'] != pin.host_revision):
            raise ValueError("room pose/native context mismatch")
        if pose_context['kind'] == 'frontend_native':
            ref = pose_context['frontend_commit_reference']
            if (pose_context['geometry_native_revision'] != snapshot.revision
                    or type(pose_context['pose_commit_revision']) is not int
                    or pose_context['pose_commit_revision'] <= 0
                    or pose_context['pose_commit_revision'] != ref['commit_revision']
                    or type(pose_context['target_joint_revision']) is not int
                    or pose_context['target_joint_revision'] <= snapshot.revision):
                raise ValueError('room frontend pose/geometry commit identity mismatch')
        if surface_snapshot is not None:
            from raum.planning.gaussian_map import gauge_identity
            if gauge_identity(surface_snapshot) != gauge_identity(snapshot):
                raise ValueError('surface/request coordinate generation mismatch')
            snapshot = surface_snapshot
        RoomOnlinePolicy.accept_revision(self, snapshot, accepted, now, completed_policy_commands)
        self._context['pose_context'] = pose_context
        if surface_snapshot is not None:
            self._context['source_references'] = dict(surface_native_revision=snapshot.revision,
                request_native_revision=pin.geometry_snapshot.revision,
                request_host_revision=pin.host_revision, map_geometry_is_previous_revision=True)

    def info(self):
        info = super().info()
        bounds = getattr(self, 'planning_volume_m', None)
        if is_default_planning_volume(bounds):
            return info
        prior = 'configured_operational_volume_m:' + json.dumps(bounds, separators=(',', ':'))
        return replace(info, required_priors=[prior if p == 'configured_operational_volume_20x20x8m' else p
                                             for p in info.required_priors])

    def _unqualified(self, reason, started, *, diagnostics=None, arrays=None):
        context = {} if self._context is None else self._context
        if self.room_runtime_policy == "strict_v1":
            self._scheduler.update(dict(source_time_s=context.get("metadata", {}).get("current_pose_time_s"),
                                        charged_time_s=context.get("now"), finite=False), [])
        receipt = dict(selected=None, selected_class=None, reason=reason, frozen=True,
                       regions=self._scheduler.snapshot(), debt=self._scheduler.ledger.snapshot(frozen=True))
        result = dict(schema="room_priority_native_bounded12_v1", rows=[], position_count=0, route_count=0,
                    native_query_count=0, q_used=True, room_choice=dict(selected_row=None,
                    selected_class=None, requested_phase=None, receipt=receipt),
                    qualification=dict(admitted=False, reason=reason),
                    ownership_diagnostics={} if diagnostics is None else diagnostics,
                    wall_s=time.monotonic() - started)
        if not is_default_planning_volume(getattr(self, 'planning_volume_m', None)):
            result['planning_volume_m'] = normalize_planning_volume(self.planning_volume_m)
        return result, {} if arrays is None else arrays, {}

    def _qualification(self):
        if self._context is None:
            return "missing_accepted_revision"
        context, evidence = self._context, self._evidence
        m, now = context["metadata"], context["now"]
        if (not _finite(now) or context["revision"] <= 0 or not m.get("metric_initialized", False)
            or not m.get("finite_state_status", False) or not _finite(m.get("inertial_ba_steps"))
            or m["inertial_ba_steps"] <= 0 or m.get("valid_depth_pixel_count", 0) <= 0):
            return "native_metric_state_unqualified"
        pose_context = context.get('pose_context')
        stamp = m.get("current_pose_time_s") if pose_context is None else pose_context.get('time_s')
        relaxed_pose = getattr(self, 'pose_source_age_policy', 'bounded_v1') == 'no_upper_bound_v1'
        if not _finite(stamp) or now < stamp or (not relaxed_pose and now-stamp > 2.):
            return "native_original_pose_time_unqualified"
        watermark = m.get("input_watermark_s")
        if pose_context is None:
            if not _finite(watermark) or not stamp <= watermark <= now:
                return "native_input_watermark_unqualified"
        else:
            received = pose_context.get('received_input_watermark_s')
            native_stamp = m.get('current_pose_time_s')
            if (not _finite(watermark) or not _finite(received) or not _finite(native_stamp)
                    or not stamp <= received <= now or not native_stamp <= watermark <= received):
                return "native_input_watermark_unqualified"
        if not evidence.frames or not context["accepted"]:
            return "missing_causal_source_support"
        if m.get("gauge_valid") is False:
            return "gauge_invalid"
        try:
            validate_se3(evidence.current_pose)
            transform = validate_se3(evidence.gravity_transform)
            if pose_context is not None:
                expected = transform @ validate_se3(pose_context['T_world_camera'])
                if (pose_context['kind'] not in ('retained_native', 'imu_prediction', 'frontend_native')
                        or not np.array_equal(evidence.current_pose, expected)
                        or evidence.current_pose_time_s != pose_context['time_s']):
                    return "composite_pose_view_mismatch"
            points = as_array(evidence.hash_map.points)
            if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
                return "nonfinite_or_empty_native_map"
            if self._last_gravity_transform is not None and not np.allclose(transform, self._last_gravity_transform, atol=1e-4):
                return "unresolved_gravity_gauge_revision"
            k = np.asarray(evidence.intrinsics_px, float)
            if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
                return "invalid_causal_intrinsics"
            if any(not _finite(frame.time_s) or frame.time_s > watermark for frame in evidence.frames.values()):
                return "future_or_invalid_causal_source"
        except (TypeError, ValueError):
            return "invalid_full_estimated_geometry"
        return None

    def _associate(self, points, support, nav, topology, region_of=None):
        validated_poses = {} if self.room_runtime_policy == "causal_room_runtime_v1" else None
        if region_of is None:
            region_of = region_cell_index(topology)
        graph_indices = np.flatnonzero(nav["margin"])
        free_xyz = nav["centers"][graph_indices]
        current_ids, supported_ids, point_ids, registration, ambiguous = [], [], {}, [], 0
        candidate_points = [point for point, observations in support["groups"].items()
                            if (support["known"][point] and support["q"][point] >= .7)
                            or any((sid, *xy) in self._aliases for sid, xy, _, _ in observations)]
        alias_candidates = {}
        for point in candidate_points:
            for sid, xy, _, _ in support["groups"][point]:
                old_id = self._aliases.get((sid, *xy))
                if old_id is not None:
                    alias_candidates.setdefault(old_id, set()).add(point)
        # Unique spatial association is bidirectional: two current candidates
        # within .05m of one old anchor invalidate that association for both.
        spatial_bins = {}
        for point in candidate_points:
            cell = tuple(np.floor(points[point] / .05).astype(int))
            spatial_bins.setdefault(cell, []).append(point)
        spatial_candidates = {}
        for aid, old in self._anchor_state.items():
            xyz = np.asarray(old["xyz"])
            key = np.floor(xyz / .05).astype(int)
            neighbors = []
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    for z in (-1, 0, 1):
                        neighbors.extend(spatial_bins.get(tuple(key + [x, y, z]), []))
            spatial_candidates[aid] = {point for point in neighbors if np.linalg.norm(points[point] - xyz) <= .05}
        # Bound geometric association before its nearest-cell/spatial searches.
        # Existing source/pixel cohorts get first access to the fixed 512 ledger.
        candidate_points = sorted(candidate_points, key=lambda point: (
            not any((sid, *xy) in self._aliases for sid, xy, _, _ in support["groups"][int(point)]),
            points[point].tolist(), int(point)))
        association_budget = 512
        for point in candidate_points:
            if self.room_runtime_policy == "causal_room_runtime_v1" and association_budget % 32 == 0:
                self._check_recovery_deadline("room_association_operands")
            if association_budget <= 0:
                break
            observations = sorted(support["groups"][int(point)], key=lambda row: (row[2], row[0], row[1]))
            aliases = [(sid, *xy) for sid, xy, _, _ in observations]
            if len(self._anchor_state) >= 512 and not any(alias in self._aliases for alias in aliases):
                continue
            association_budget -= 1
            if any(len(support["alias_points"][alias]) != 1 for alias in aliases):
                ambiguous += 1
                if self.room_runtime_policy == "causal_room_runtime_v1":
                    self._revision_quarantine.append(dict(reason="nonunique_source_pixel", point_index=int(point),
                        anchor_ids=sorted({self._aliases[alias] for alias in aliases if alias in self._aliases})))
                continue
            matches = {self._aliases[alias] for alias in aliases if alias in self._aliases}
            if not matches:
                spatial = [aid for aid, value in self._anchor_state.items()
                           if np.linalg.norm(np.asarray(value["xyz"]) - points[point]) <= .05]
                matches = set(spatial)
            if len(matches) > 1:
                ambiguous += 1
                if self.room_runtime_policy == "causal_room_runtime_v1":
                    self._revision_quarantine.append(dict(anchor_ids=sorted(matches), reason="conflicting_persistent_aliases", point_index=int(point)))
                continue
            if matches and any(len(alias_candidates.get(aid, set())) > 1 or len(spatial_candidates.get(aid, set())) > 1 for aid in matches):
                ambiguous += 1
                if self.room_runtime_policy == "causal_room_runtime_v1":
                    self._revision_quarantine.append(dict(anchor_ids=sorted(matches), reason="nonunique_point_association", point_index=int(point)))
                continue
            coherent = None
            if self.room_runtime_policy == "causal_room_runtime_v1":
                coherent = self._revision_support(point, points, support, observations, next(iter(matches)) if matches else None,
                    _validated_poses=validated_poses)
                if not coherent["passed"]:
                    self._revision_quarantine.append(coherent)
                    ambiguous += 1
                    continue
            if len(free_xyz) == 0:
                continue
            distances = np.linalg.norm(free_xyz - points[point], axis=1)
            nearest = float(distances.min())
            near_regions = {region_of.get(nav["keys"][graph_indices[i]]) for i in np.flatnonzero(distances <= nearest + .05)} - {None}
            if nearest > 1.2 or len(near_regions) != 1:
                ambiguous += 1
                if self.room_runtime_policy == "causal_room_runtime_v1" and matches:
                    self._revision_quarantine.append(dict(reason="unavailable_unique_region", point_index=int(point),anchor_ids=sorted(matches)))
                continue
            region = next(iter(near_regions))
            if matches:
                aid = next(iter(matches))
                old = self._anchor_state[aid]
                if self.room_runtime_policy == "strict_v1" and np.linalg.norm(np.asarray(old["xyz"]) - points[point]) > .05:
                    raise ValueError("unresolved_source_anchor_gauge_shift")
                if old["region_id"] != region:
                    # Split/merge debt is retained in its old denominator, not moved.
                    ambiguous += 1
                    if self.room_runtime_policy == "causal_room_runtime_v1":
                        self._revision_quarantine.append(dict(reason="region_identity_changed", point_index=int(point),anchor_id=aid))
                    continue
                if coherent is not None:
                    # Identity, establishment and debt histories are unchanged.
                    old["revision_geometry"] = dict(self._bounded_revision_receipt(coherent), previous_xyz=list(old["xyz"]),
                        revision=int(self._context["revision"]), establishment_preserved=True)
                    old["xyz"] = points[point].tolist()
            else:
                if len(self._anchor_state) >= 512:
                    continue
                sid, xy, stamp, _ = observations[0]
                establishment = max(max(row[2] for row in observations[-3:]),
                                    self._context["metadata"]["input_watermark_s"],
                                    self._context["metadata"]["current_pose_time_s"],
                                    self._context["now"])
                aid = f"{sid}:pixel:{xy[0]}:{xy[1]}"
                if aid in self._anchor_state:
                    ambiguous += 1
                    continue
                self._anchor_state[aid] = dict(anchor_id=aid, anchor_source_id=sid, pixel_xy=list(xy),
                    anchor_source_time_s=stamp, source_time_s=establishment,
                    establishment_time_s=establishment, established_revision=self._context["revision"],
                    region_id=region, xyz=points[point].tolist())
            supported_ids.append(aid)
            point_ids[int(point)] = aid
            for alias in aliases:
                self._aliases[alias] = aid
            if not support["known"][point] or support["q"][point] < .7:
                continue  # Previously static background still supports debt rays.
            current_ids.append(aid)
            self._anchor_state[aid]["last_reliable_q"] = float(support["q"][point])
            selected = observations[-3:]
            registered = dict(self._anchor_state[aid], observed=True, q=float(support["q"][point]),
                              reliability_source_ids=[sid for sid, _, _, observed in selected if observed])
            registration.append(registered)
        return dict(current_ids=current_ids, supported_ids=supported_ids, point_ids=point_ids,
                    anchors=registration, ambiguous_count=ambiguous)

    def _revision_support(self, point, points, support, observations, aid, *, _validated_poses=None):
        """Unique current multisource geometry; no transform inferred from drift."""
        origin = None if aid is None else self._anchor_state[aid]
        result = dict(anchor_id=aid, point_index=int(point), passed=False, reason=None,
            revision=int(self._context["revision"]), residual_threshold_m=.05,
            current_xyz=points[point].tolist(), previous_xyz=None if origin is None else list(origin["xyz"]),
            manifest_sha256=self._context.get("manifest_sha256"), source_pixels=[])
        def reject(reason):
            result["reason"] = reason
            result.update(branch_unavailable=True, debt_closure_allowed=False)
            return result
        if origin is not None and not any(sid == origin["anchor_source_id"] and tuple(xy) == tuple(origin["pixel_xy"]) for sid, xy, _, _ in observations):
            return reject("original_source_pixel_missing")
        if not support["known"][point] or support["q"][point] < .7:
            return reject("unknown_or_unreliable_revision_support")
        k = np.asarray(self._evidence.intrinsics_px, float)
        backprojections = []
        for sid, xy, stamp, observed in observations:
            if not observed:
                continue
            frame = self._evidence.frames[sid]
            if not np.isfinite(frame.static_weight[xy[1], xy[0]]) or frame.static_weight[xy[1], xy[0]] < .7:
                continue
            if len(support["alias_points"][(sid, *xy)]) != 1:
                return reject("nonunique_source_pixel")
            if _validated_poses is None:
                pose = validate_se3(frame.pose_c2w_cv)
            elif sid in _validated_poses:
                pose = _validated_poses[sid]
            else:
                pose = validate_se3(frame.pose_c2w_cv)
                _validated_poses[sid] = pose
            z = float(frame.depth[xy[1], xy[0]])
            camera = np.linalg.solve(k, np.array([xy[0], xy[1], 1.])) * z
            xyz = pose[:3, :3] @ camera + pose[:3, 3]
            result["source_pixels"].append(dict(source_id=sid, pixel_xy=list(xy), time_s=stamp,
                backprojected_xyz=xyz.tolist(), point_residual_m=float(np.linalg.norm(xyz-points[point])),
                pose_c2w_cv=pose.tolist(), depth_camera_z_m=z, intrinsics_px=k.tolist(),
                payload_revision=frame.payload_revision))
            backprojections.append(xyz)
        if len({row["source_id"] for row in result["source_pixels"]}) < 2:
            return reject("fewer_than_two_reliable_sources")
        if origin is not None and not any(row["source_id"] == origin["anchor_source_id"] and row["pixel_xy"] == origin["pixel_xy"] for row in result["source_pixels"]):
            return reject("original_source_pixel_not_reliable")
        residuals = [row["point_residual_m"] for row in result["source_pixels"]]
        xyz = np.asarray(backprojections)
        pairwise = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        result.update(max_point_residual_m=max(residuals), max_pairwise_residual_m=float(pairwise.max()))
        if max(residuals) > .05 or pairwise.max() > .05:
            return reject("incoherent_revision_backprojections")
        result.update(passed=True, reason="unique_multisource_coherent_revision", global_gauge_transport=False,
            branch_unavailable=False, establishes_new_visibility=False)
        return result

    @staticmethod
    def _bounded_revision_receipt(receipt):
        result = dict(receipt)
        rows = receipt.get("source_pixels", [])
        result.update(source_pixel_count=len(rows), source_pixels=rows[:8],
            source_pixel_receipt_truncated=len(rows)>8)
        if receipt.get("passed") is not True:
            result.update(branch_unavailable=True, debt_closure_allowed=False)
        return result

    def _observations(self, association, support):
        new_sources = set(support["source_times"]) - self._seen_observation_sources
        observations = []
        evidence, k = self._evidence, np.asarray(self._evidence.intrinsics_px, float)
        for sid in sorted(new_sources, key=lambda value: (support["source_times"][value], value)):
            if self.room_runtime_policy == "causal_room_runtime_v1":
                self._check_recovery_deadline("room_observation_source")
            frame = evidence.frames[sid]
            rgb_supported = frame.rgb_supported
            pose = validate_se3(frame.pose_c2w_cv)
            inverse = np.linalg.inv(pose)
            for aid in association["supported_ids"]:
                anchor = self._anchor_state[aid]
                if (self._context["revision"] <= anchor["established_revision"]
                    or frame.time_s <= anchor["establishment_time_s"]):
                    continue  # Historical foreground predates reliable admission.
                camera = inverse[:3, :3] @ np.asarray(anchor["xyz"]) + inverse[:3, 3]
                if camera[2] <= 0:
                    continue
                pixel = k @ camera
                x, y = np.rint(pixel[:2] / pixel[2]).astype(int)
                if not 0 <= x < frame.depth.shape[1] or not 0 <= y < frame.depth.shape[0]:
                    continue
                depth = float(frame.depth[y, x])
                valid = (math.isfinite(depth) and depth > 0 and bool(rgb_supported[y, x])
                         and (frame.depth_valid is None or bool(frame.depth_valid[y, x])))
                if not valid:
                    continue
                matched = self._aliases.get((sid, int(x), int(y))) == aid and abs(depth - camera[2]) <= .05
                observations.append(dict(anchor_id=aid, source_id=sid, source_time_s=float(frame.time_s),
                    valid_depth=True, pose_valid=True, projection_valid=True, predicted_depth_m=float(camera[2]),
                    observed_depth_m=depth, background_match=matched, background_visible=matched,
                    observed=bool(frame.uncertainty_observed), q=float(frame.static_weight[y, x])
                    if frame.uncertainty_observed and np.isfinite(frame.static_weight[y, x]) else None,
                    alternative_unblocked=False))
        return observations, new_sources

    def _completed(self, source_times, now):
        fresh = set(source_times) - set(self._source_history)
        assigned, actions, attempts = set(), [], []
        for command in sorted(self._context["commands"], key=lambda row: (row.get("terminal_boundary_s", math.inf), str(row.get("action_id")))):
            aid, boundary, start = str(command.get("action_id", "")), command.get("terminal_boundary_s"), command.get("source_start_s")
            if (not aid or aid in self._consumed_commands or not command.get("completed", False)
                or not _finite(boundary) or boundary > now or not _finite(start) or start > boundary):
                continue
            if command.get('policy_credit_eligible') is False:
                # Historical goals grant motion intent, not current region or
                # debt identity. Consume before reserving a fresh observation.
                self._consumed_commands.add(aid)
                continue
            joined = sorted((sid for sid in fresh - assigned if source_times[sid] > boundary),
                            key=lambda sid: (source_times[sid], sid))
            if not joined:
                continue
            joined = joined[:1]
            assigned.update(joined)
            self._consumed_commands.add(aid)
            choice = self._choice_history.get(float(start))
            if (choice and choice["priority_class"] in ("static", "frontier")
                and choice["region_id"] == command.get("region_id")):
                actions.append(dict(action_id=aid, region_id=command.get("region_id"), completed=True, new_source_ids=joined))
            if choice and choice["priority_class"] == "debt":
                attempts.append(dict(anchor_id=choice["anchor_id"], action_id=aid, completed=True,
                                     success=False, charged_duration_s=float(boundary - start)))
        return actions, attempts

    def catalog(self):
        """Only a completed on-time opt-in catalog can commit policy evidence."""
        started = time.monotonic()
        repaired = self.room_runtime_policy == "causal_room_runtime_v1"
        fields = ("_regions", "_scheduler", "_anchor_state", "_aliases", "_seen_observation_sources",
                  "_consumed_commands", "_source_history", "_choice_history", "_last_gravity_transform",
                  "_applied_identity_resets", "_revision_quarantine")
        saved = None
        backup_wall = restore_wall = 0.
        recorder = METRICS.PhaseRecorder(self._check_recovery_deadline if repaired else None)
        self._catalog_phases = recorder
        def restore():
            nonlocal restore_wall
            began = time.monotonic()
            if saved is not None:
                for key, value in saved.items():
                    setattr(self, key, value)
            restore_wall += time.monotonic() - began
        try:
            if repaired:
                self._check_recovery_deadline("room_catalog_transaction_entry")
                began = time.monotonic()
                saved = {key: copy.deepcopy(getattr(self, key)) for key in fields}
                backup_wall = time.monotonic() - began
                self._check_recovery_deadline("room_catalog_backup_completed")
            result = self._catalog_impl()
            quarantine = [self._bounded_revision_receipt(row) for row in self._revision_quarantine]
            if repaired:
                self._check_recovery_deadline("room_catalog_transaction_commit")
                if result[0]["qualification"]["admitted"] is not True:
                    restore()
                    result = self._unqualified(result[0]["qualification"]["reason"], started,
                        diagnostics=result[0].get("ownership_diagnostics"), arrays=result[1])
            if self.local_obstacle_safety:
                result[0]['local_obstacle_safety'] = copy.deepcopy(self._local_safety_receipt)
            result[0]["runtime_phases"] = recorder.receipt()
            result[0]["room_runtime_policy"] = self.room_runtime_policy
            result[0]["catalog_transaction_committed"] = bool(result[0]["qualification"]["admitted"])
            result[0]["source_pixel_revision"] = dict(policy="source_pixel_revision_v1" if repaired else "strict_v1",
                residual_threshold_m=.05, quarantined=quarantine[:64], quarantine_count=len(quarantine),
                quarantine_receipt_truncated=len(quarantine)>64)
            if repaired:
                self._check_recovery_deadline("room_catalog_receipt_completed")
            result[0]["transaction_overhead"] = dict(backup_wall_s=backup_wall, restore_wall_s=restore_wall)
            result[0]["full_catalog_wall_s"] = time.monotonic() - started
            return result
        except BaseException:
            quarantine = [self._bounded_revision_receipt(row) for row in self._revision_quarantine]
            restore()
            self._last_catalog_cancel_receipt = dict(phases=recorder.receipt(), policy=self.room_runtime_policy,
                state_rolled_back=repaired, catalog_committed=False,
                quarantined=quarantine[:64], quarantine_count=len(quarantine),
                transaction_overhead=dict(backup_wall_s=backup_wall, restore_wall_s=restore_wall),
                full_catalog_wall_s=time.monotonic() - started)
            if self.local_obstacle_safety:
                self._last_catalog_cancel_receipt['local_obstacle_safety'] = copy.deepcopy(self._local_safety_receipt)
            raise

    def _catalog_impl(self, *, goal_proposal=False):
        started = time.monotonic()
        phase = self._catalog_phases.call
        self._revision_quarantine = []
        reason = self._qualification()
        if reason:
            return self._unqualified(reason, started)
        evidence, context = self._evidence, self._context
        current = validate_se3(evidence.current_pose)
        volume = normalize_planning_volume(getattr(self, 'planning_volume_m', None))
        if not is_default_planning_volume(volume):
            actual = getattr(getattr(evidence, 'voxel_map', None), 'bbox', None)
            if hasattr(actual, 'detach'):
                actual = actual.detach().cpu().numpy()
            if (actual is None or np.asarray(actual).shape != (2, 3)
                    or not np.array_equal(np.asarray(actual, dtype=np.float32), np.asarray(volume, dtype=np.float32))):
                return self._unqualified('planning_volume_actual_grid_mismatch', started)
        if not within_planning_volume(current[:3, 3], volume):
            return self._unqualified("estimated_pose_outside_declared_operational_prior", started)
        try:
            data = phase("native_prepare", self._native.prepare, self, current)
            if self.local_obstacle_safety and self._local_prepared_context != (id(context), id(evidence)):
                # Injected CPU boundaries still consume this same owner contract.
                header, _, _ = self._grid_cache.geometry(data)
                data = dict(data)
                data['robot_space'] = phase('local_obstacle_prepare', self._prepare_local_obstacles,
                    header, current, data['robot_space'], data['occupied'])
                data['local_obstacle_safety'] = copy.deepcopy(self._local_safety_receipt)
            self._note_traversable(data)
        except _LocalObstacleRejected as error:
            return self._unqualified('local_obstacle_safety:' + str(error), started,
                diagnostics=self._local_safety_receipt)
        ownership, nav_arrays = None, {}
        try:
            nav = phase("navigation", observed_navigation, data, self._grid_cache)
            prior = self._validated_start_prior(nav['grid_header'], current)
            if prior is not None:
                nav['start_prior'] = prior
                nav['start_prior_identity'] = self._start_prior_identity()
                nav['local_hit_ids'] = tuple(map(int,self._local_obstacle_ledger.cell_ids))
            nav["check_cancel"] = self._check_recovery_deadline if self.room_runtime_policy == "causal_room_runtime_v1" else None
            if getattr(self, 'neighbor_policy', 'original_v1') in ('canonical_native_v1','canonical_keys_v1'):
                from raum.planning.grid_setup import canonical_native_neighbors
                original_parser = lambda graph,key,lookup: canonical_native_neighbors(
                    graph,key,lookup,nav['keys'],_native_neighbors)
                if self.neighbor_policy == 'canonical_keys_v1':
                    from raum.planning.graph_keys import prepared_key_neighbors
                    nav['neighbor_parser'] = lambda graph,key,lookup: prepared_key_neighbors(
                        graph,key,lookup,nav['keys'],getattr(self,'_graph_key_table',None),original_parser)
                else:
                    nav['neighbor_parser'] = original_parser
            self._catalog_phases.annotations["immutable_grid"] = nav["geometry_cache"]
            nav_arrays = dict(native_voxel_keys=nav["keys_numeric"],
                native_voxel_centers=nav["centers"], native_voxel_origin=nav["origin"], native_voxel_size=nav["size"],
                native_raw_observed_free=nav["raw"], native_observed_margin_free=nav["margin"],
                native_occupied=nav["occupied_all"], native_unexplored=nav["unexplored"],
                current_pose_c2w_cv=current.copy())
            if nav["robot_space"] is not None:
                nav_arrays["native_robot_space"] = nav["robot_space"]
            ownership = phase("ownership", current_place_ownership, nav, current)
            if not ownership["admitted"]:
                return self._unqualified("current_place_ownership_unqualified:" + ownership["reason"], started,
                                         diagnostics=ownership, arrays=nav_arrays)
            points = as_array(evidence.hash_map.points)
            support = phase("accepted_support", accepted_support, context["accepted"], points, evidence.frames,
                self._check_recovery_deadline if self.room_runtime_policy == "causal_room_runtime_v1" else None)
            source_ids = sorted(support["source_times"])
            topology = phase("regions", self._regions.update, keys=nav["keys"], known_free=nav["margin"], source_ids=source_ids,
                revision_id=context["revision"], source_time_s=context["metadata"]["current_pose_time_s"],
                current_pose=current, current_cell=ownership["ownership_entry_cell"],
                voxel_origin=nav["origin"], voxel_size=nav["size"], graph=nav["graph"],
                validated_adjacency=nav["catalog_adjacency"],
                check=nav.get('check_cancel'),
                known_boundary_keys=[nav["keys"][i] for i in np.flatnonzero(nav["occupied"])],
                observed_free_keys=[nav["keys"][i] for i in np.flatnonzero(nav["raw"])])
            region_of = region_cell_index(topology)  # shared by ownership, association and proposals
            ownership = bind_place_ownership(ownership, topology, region_of)
            if not ownership["admitted"]:
                return self._unqualified("current_place_ownership_unqualified:" + ownership["reason"], started,
                                         diagnostics=ownership, arrays=nav_arrays)
            if topology["frozen"] or topology["current_region_id"] is None:
                return self._unqualified("native_region_or_current_cell_unqualified:" + topology["reason"], started,
                                         diagnostics=ownership, arrays=nav_arrays)
            association = phase("association", self._associate, points, support, nav, topology, region_of)
        except (KeyError, TypeError, ValueError) as error:
            return self._unqualified("causal_geometry_contract:" + str(error), started,
                                     diagnostics=ownership, arrays=nav_arrays)
        observations, new_observation_sources = phase("observations", self._observations, association, support)
        provisional_debts = {item["anchor_id"] for item in self._scheduler.ledger.snapshot()["debts"] if item["status"] != "closed"}
        provisional_debts |= {obs["anchor_id"] for obs in observations if obs["predicted_depth_m"] - obs["observed_depth_m"] > max(.1, .05 * obs["predicted_depth_m"])}
        visited = set(self._scheduler.regions) | {topology["current_region_id"]}
        debts = [dict(self._anchor_state[aid], support_present=aid in association["supported_ids"])
                 for aid in sorted(provisional_debts)]
        local_anchors = [self._anchor_state[aid]["xyz"] for aid in association["current_ids"]
                         if self._anchor_state[aid]["region_id"] == topology["current_region_id"]]
        local50 = getattr(self, 'goal_proposals', 'farthest_v1') == 'r3con_local50_v1'
        rooms_policy = self._rooms_policy()
        rooms_kwargs = {} if rooms_policy is None else {'rooms_policy': rooms_policy}
        if local50:
            if not goal_proposal or getattr(self, 'goal_candidates', 'room') != 'global':
                raise ValueError('r3con_local50_v1 requires global goal-only proposals')
            slate = phase('proposals', r3con_local_proposals, nav, topology, current, np.random, region_of=region_of,
                          **rooms_kwargs)
            slate['sampling']['seed'] = int(self.seed)
        elif getattr(self, "goal_candidates", "room") == "global" and getattr(self, "goal_proposals", "farthest_v1") == "map_driven_v1":
            min_dists = as_array(self._evidence.metric_map.min_dists).astype(float).reshape(-1)
            debt = points[np.isfinite(min_dists) & (min_dists > NEAR_CLEAR_M)] if len(points) == len(min_dists) else points[:0]
            slate = phase("proposals", map_proposals, nav, topology, current, debt, region_of=region_of,
                          min_clearance_m=self._rest_clearance_m(), **rooms_kwargs)
        elif getattr(self, "goal_candidates", "room") == "global":
            slate = phase("proposals", global_proposals, nav, topology, current, region_of=region_of,
                          include_current=bool(getattr(self, 'sweep_at_stop', False)),
                          heights_policy=getattr(self, 'goal_heights', 'two_v1'),
                          low_view_m=getattr(self, 'low_view_height_m', LOW_VIEW_HEIGHT_M),
                          min_clearance_m=self._rest_clearance_m(), fill=getattr(self, 'proposal_fill', 'outside_v1'),
                          **rooms_kwargs)
        else:
            slate = phase("proposals", reserve_proposals, nav, topology, current, local_anchors, debts, visited,
                          frontier_spread=getattr(self, "frontier_proposals", "nearest_v1") == "spread_v1")
        room_cells = slate.pop('_room_cells', None)  # reachable cells' persistent rooms (room_scheduler need_v1)
        proposals = slate["rows"]
        scheduler = None
        if getattr(self, 'room_scheduler', 'none') in ('need_v1', 'need_v2') and len(proposals):
            scheduler = phase('room_scheduler', self._room_schedule, nav, slate.get('rooms'), room_cells, current, proposals)
            extra = scheduler.get('frontier_proposal')
            if extra is not None and not any(row['voxel_key'] == list(nav['keys'][extra['index']]) for row in proposals):
                # The frontier focus has no slate row within reach of its cells: its nearest reachable cell joins the
                # slate (replacing the last farthest-point row at the native capacity) so the planner can go there.
                row = self._frontier_proposal_row(nav, topology, region_of, extra, slate.get('rooms'))
                replaced = None
                if len(proposals) >= 12:
                    replaced = proposals[-1]['row_id']
                    proposals[-1] = row
                else:
                    proposals.append(row)
                scheduler['receipt']['frontier_proposal'] = dict(row_id=row['row_id'], xyz=row['xyz'], room=row['room'],
                                                                 replaced_row_id=replaced, gap_m=extra.get('gap_m'), usable=extra.get('usable'))
        xyz = np.asarray([row["xyz"] for row in proposals], float).reshape(-1, 3)
        arrays = dict(position_xyz=xyz, map_points=points, q=support["q"], q_known=support["known"],
                      q_selected_observation_count=support["selected_count"], q_observed_count=support["observed_count"],
                      native_observed_margin_keys=nav['keys_numeric'][nav['margin']])
        arrays.update(nav_arrays)
        rows, query_count, alternatives = [], 0, set()
        if len(xyz):
            self._check_recovery_deadline("room_native_positions")
            poses = np.repeat(np.eye(4)[None], len(xyz), axis=0)
            poses[:, :3, 3] = xyz
            records, output = phase("query", self._native.query, self, poses)
            query_count = len(xyz)
            if len(records) != len(xyz):
                raise ValueError("native room query/position population mismatch")
            room_rows = (getattr(self, 'room_scheduler', 'none') != 'none'
                         or getattr(self, 'commitment_switch', 'ratio_v1') != 'ratio_v1')
            if not goal_proposal:
                paths, lengths = phase("paths", self._native.paths, self, current, xyz)
            sphere, fov = np.asarray(data["sphere"], float), np.asarray(data["fov"])
            # R3CON panoramic utility: explore_weight x visible unexplored voxels
            # + sum of (1 - renderability) over visible Gaussians.
            utility = as_array(output["utility"]).astype(float).reshape(-1)
            visible_entries = as_array(output["visible"]).reshape(len(xyz), -1)
            explore_counts = visible_entries.sum(axis=1)
            # Receipt-only (2026-11-05): utility = explore_weight x visible explore entries + renderability deficit.
            surface_entries = getattr(self, '_utility_surface_entries', None)
            surface_counts = (visible_entries[:, surface_entries].sum(axis=1)
                              if surface_entries is not None and surface_entries.shape[0] == visible_entries.shape[1]
                              else np.zeros(len(xyz), dtype=np.int64))
            explore_weight = float(getattr(self, '_utility_explore_weight', 1000.))
            explore_first = (getattr(self, "goal_ranking", "gain_v1") == "explore_first_v1"
                             and explore_counts.max(initial=0) >= EXPLORE_FIRST_MIN_VOXELS)
            if (sphere.ndim != 2 or sphere.shape[1] != 3 or not np.isfinite(sphere).all()
                or not np.allclose(np.linalg.norm(sphere, axis=1), 1, atol=1e-5)):
                raise ValueError("native heading sphere invalid")
            current_static = np.zeros(len(points), bool)
            for point, aid in association["point_ids"].items():
                current_static[point] = (aid in association["current_ids"] and
                                         self._anchor_state[aid]["region_id"] == topology["current_region_id"])
            reliable = support["known"] & (support["q"] >= .7) & current_static
            local_q = np.where(reliable, support["q"], 0.)
            near_view = getattr(self, "near_view", "none") == "far_surface_v1" and not explore_first
            if near_view:
                min_dists = as_array(self._evidence.metric_map.min_dists).astype(float).reshape(-1)
                fov_counts = np.asarray(fov, float).T  # bins x headings
            for index, proposal in enumerate(proposals):
                self._check_recovery_deadline("room_native_heading_slate")
                with self._catalog_phases.phase("headings"):
                    record = records[index]
                    fields = METRICS.angular_fields(len(sphere), record["point_index"], record["point_bin"],
                        record["geometric_deficit"], record["geometry_known"], record["unexplored_bin"],
                        local_q, reliable, record["query_valid"])
                    means = {key: METRICS.fov_means(fields[key], fov) for key in ("E", "G", "QG")}
                    native = self._native.native_heading(self, output, index, sphere)
                    global_goals = getattr(self, "goal_candidates", "room") == "global"
                    if global_goals:
                        # Heading fallback only: renderability deficit plus unexplored
                        # directions (disjoint bins). The goal gain is R3CON's utility.
                        class_gain = means["G"] + means["E"]
                    else:
                        class_gain = means["QG"] if proposal["priority_class"] == "static" else means["E"]
                    debt_bins = np.zeros(len(sphere))
                    if proposal["priority_class"] == "debt":
                        aid = proposal["anchor_id"]
                        for offset, point in enumerate(record["point_index"]):
                            if (association["point_ids"].get(int(point)) == aid and record["geometry_known"][offset]
                                and record["query_valid"][offset]):
                                debt_bins[int(record["point_bin"][offset])] = float(record["geometric_deficit"][offset]) * self._anchor_state[aid]["last_reliable_q"]
                        class_gain = METRICS.fov_means(debt_bins, fov)
                    # Only realistic camera pitch: near-vertical views of ceiling/floor have
                    # too little texture and made the visual-inertial estimate drift.
                    elevation = np.degrees(np.arcsin(np.clip(sphere[:, 2], -1, 1)))
                    band = getattr(self, 'camera_pitch_range_deg', None)
                    if band is None:
                        level = np.abs(elevation) <= getattr(self, 'max_camera_pitch_deg', MAX_CAMERA_PITCH_DEG)
                    else:  # the embodiment's camera pitch range (pitch_range_v2)
                        level = (elevation >= band[0]) & (elevation <= band[1])
                    best = lambda gain: int(np.argmax(np.where(level, gain, -np.inf)))
                    near = None
                    if global_goals and near_view:
                        points = np.asarray(record["point_index"], int)
                        far = ((min_dists[points] > NEAR_CLEAR_M) & (np.asarray(record["distance"]) <= NEAR_CLEAR_M)
                               & np.asarray(record["query_valid"], bool))
                        near = np.bincount(np.asarray(record["point_bin"], int)[far], minlength=len(sphere)) @ fov_counts
                    if global_goals and near is not None and NEAR_WEIGHT * near[level].max(initial=0.) > utility[index]:
                        headings = [best(near)]  # face the far-seen surface this goal can see up close
                    elif global_goals:
                        headings = [int(native) if level[int(native)] else best(class_gain)]
                    else:
                        headings = list(dict.fromkeys([best(class_gain), best(means["E"]), best(means["G"])]
                                                      + ([int(native)] if level[int(native)] else [])))
                    for key, value in record.items():
                        arrays[f"position_{index:02d}_{key}"] = value
                for heading in headings:
                    with self._catalog_phases.phase("goal_targets" if goal_proposal else "routes"):
                        target = np.eye(4)
                        target[:3, 3], target[:3, :3] = xyz[index], self._native.rotation(self, sphere[heading])
                        if goal_proposal:
                            # A map goal has no route feasibility, execution cost,
                            # camera-frame command or movement authority.
                            route = dict(position_id=index, heading_id=heading,
                                target_pose_c2w_cv=target.tolist())
                        else:
                            path = paths[index] if np.isfinite(lengths[index]) else np.empty((0, 3))
                            route = self.route(target, path, index, heading)
                        route.update(utility_split=dict(explore_voxels=int(explore_counts[index]),
                                                        surface_voxels=int(surface_counts[index]),
                                                        exploit=round(float(utility[index] - explore_weight * explore_counts[index]), 3),
                                                        explore_weight=explore_weight))
                        # Room focus: today's ROOM_FOCUS for current-room goals; room_scheduler need_v1 replaces it with
                        # the focus-room / finished-room multipliers (_room_schedule). map_driven proposals keep 1.
                        room_multiplier = (scheduler['multiplier'](proposal) if scheduler is not None
                                           else (ROOM_FOCUS if proposal.get("in_current_room") and not proposal.get("map_driven") else 1.))
                        route.update(row_id=str(len(rows)), region_id=proposal["region_id"],
                            priority_class=proposal["priority_class"], eligible=True, visited=proposal.get("visited", False),
                            gain=float((utility[index] + (NEAR_WEIGHT * near[heading] if near is not None else 0.))
                                       * room_multiplier
                                       if global_goals
                                       else class_gain[heading]), E=float(means["E"][heading]), G=float(means["G"][heading]),
                            QG=float(means["QG"][heading]), proposal_provenance=proposal["proposal_provenance"],
                            slate_slot_reason=proposal["slate_slot_reason"], gain_semantics="r3con_panoramic_utility_room_focus" if global_goals else "observed_remaining_native_deficit" if proposal["priority_class"] in ("static", "debt") else "native_unseen_angular_frontier_fraction")
                        if global_goals and getattr(self, 'global_room_focus', 'legacy5_v1') == 'uniform_v1':
                            route['gain'], multiplier = global_goal_gain(utility[index],
                                NEAR_WEIGHT * near[heading] if near is not None else 0.,
                                proposal.get('in_current_room'), proposal.get('map_driven'), 'uniform_v1')
                            route.update(global_room_focus='uniform_v1', room_gain_multiplier=multiplier,
                                raw_unfocused_utility=float(utility[index]),
                                gain_semantics='r3con_panoramic_utility_uniform_room_focus')
                        if "anchor_id" in proposal:
                            route["anchor_id"] = proposal["anchor_id"]
                        if room_rows and 'room' in proposal:  # persistent room id (commitment_switch arrival_v1)
                            route['room'] = int(proposal['room'])
                            if scheduler is not None:
                                route['room_gain_multiplier'] = float(room_multiplier)
                                if getattr(self, 'room_scheduler', 'none') == 'need_v2':
                                    route['room_focus'] = bool(scheduler['in_focus'](proposal))
                        if near is not None:
                            route["near_view_points"] = int(near[heading])
                        if getattr(self, "goal_ranking", "gain_v1") != "gain_v1":
                            route.update(explore_voxels=int(explore_counts[index]),
                                         ranking_phase="explore" if explore_first else "detail")
                        # Feasible native path still needs a finite command and full
                        # route estimate; route() normally enforces these invariants.
                        if route.get("feasible") and (not route.get("action") or not _finite(route.get("full_execution_s"))):
                            route.update(feasible=False, rejection="missing_executable_native_route")
                        if (proposal["priority_class"] == "debt" and route.get("feasible")
                            and route["gain"] > 0.):
                            alternatives.add(proposal["anchor_id"])
                        rows.append(route)
        if len(proposals) > (50 if local50 else 12) or len(rows) > (50 if local50 else 48):
            raise ValueError("native room capacity contract exceeded")
        for observation in observations:
            if observation["anchor_id"] in alternatives:
                observation["alternative_unblocked"] = True
        actions, attempts = self._completed(support["source_times"], context["now"])
        current_id = topology["current_region_id"]
        local_region = next(region for region in topology["regions"] if region["region_id"] == current_id)
        identity_reset = local_region["identity_reset"] and current_id not in self._applied_identity_resets
        local_cells = {tuple(cell) for cell in local_region["cells"]}
        reliable_cell_ids = set()
        for aid in association["current_ids"]:
            anchor = self._anchor_state[aid]
            if anchor["region_id"] == current_id:
                cell = tuple(np.floor((np.asarray(anchor["xyz"]) - nav["origin"]) / nav["size"]).astype(int))
                reliable_cell_ids.add(_cell_id(cell))
        frontier_positive = any(nav['frontier'][nav['lookup'][key]] for key in local_cells if key in nav['lookup'])
        key_lookup = nav["lookup"]
        unknown_boundary = any((REGIONS._neighbor(key, offset) not in key_lookup
                                or bool(np.asarray(data["unexplored"])[key_lookup[REGIONS._neighbor(key, offset)]]))
                               for key in local_cells for offset in REGIONS.OFFSETS)
        event = dict(current_region_id=current_id, revision_id=context["revision"], source_ids=source_ids,
            source_time_s=context["metadata"]["current_pose_time_s"], charged_time_s=context["now"],
            finite=True, metric_qualified=True, gauge_valid=True, geometry_valid=True,
            stable_identity=not identity_reset, identity_reset=identity_reset,
            topology_unknown=topology["topology_unknown"], reliable_anchor_ids=[aid for aid in association["current_ids"]
                if self._anchor_state[aid]["region_id"] == current_id], reliable_cells=sorted(reliable_cell_ids),
            frontier_positive=frontier_positive, unknown_boundary=unknown_boundary, completed_local_actions=actions,
            anchors=association["anchors"], debt_observations=observations, debt_attempts=attempts)
        # Proposal jobs retain genuine source/command evidence, while an empty
        # action population cannot create route-qualified saturation or debt
        # alternative credit. Actual action selection belongs to fresh admission.
        decision = phase("scheduler", self._scheduler.update, event, [] if goal_proposal else rows)
        self._applied_identity_resets.add(current_id)
        selected = decision["selected"]
        selected_index = None if selected is None else int(selected["row_id"])
        if selected is not None:
            self._choice_history[context["now"]] = copy.deepcopy(selected)
        self._seen_observation_sources.update(new_observation_sources)
        self._source_history.update(support["source_times"])
        self._last_gravity_transform = validate_se3(evidence.gravity_transform).copy()
        receipt = dict(schema="room_priority_native_bounded12_v1", rows=rows, position_count=len(proposals),
            route_count=len(rows), native_query_count=query_count, q_used=True, topology=topology,
            ownership_diagnostics=ownership,
            proposal_slate=slate, source_inventory=source_ids, robot_prior_or_unknown_count=nav["robot_prior_or_unknown_count"],
            reliability_counts=dict(reliable=int(np.sum(support["known"] & (support["q"] >= .7))),
                unreliable=int(np.sum(support["known"] & (support["q"] <= .3))),
                unknown=int(np.sum(~support["known"])), uncertain=int(np.sum(support["known"] & (support["q"] > .3) & (support["q"] < .7)))),
            anchor_association_ambiguous=association["ambiguous_count"], qualified_local_completed_actions=actions,
            gain_contract="gain field is normalized remaining native need; expected marginal improvement uncalibrated",
            explore_voxels=getattr(self, '_explore_receipt', None),
            qualification=dict(admitted=True, semantic_room_qualification=False),
            room_choice=dict(selected_row=selected_index, selected_class=decision["selected_class"],
                             requested_phase=decision["selected_class"], receipt=decision), wall_s=time.monotonic() - started)
        anchors = dict(anchor_id=np.asarray(association["current_ids"], dtype=str),
                       anchor_xyz=np.asarray([self._anchor_state[aid]["xyz"] for aid in association["current_ids"]]).reshape(-1, 3))
        if goal_proposal:
            receipt.update(schema='goal_action_split_proposal_catalog_v1', goals=rows,
                rows=[], route_count=0, proposal_ranking='class_then_native_gain_v1',
                proposal_grants_action_authority=False,
                target_frame='estimated_gravity_aligned_map',
                gravity_transform=validate_se3(evidence.gravity_transform).tolist())
        if not is_default_planning_volume(volume):
            receipt['planning_volume_m'] = volume
        if scheduler is not None:
            receipt['room_scheduler'] = scheduler['receipt']
        return METRICS.serial(receipt), arrays, anchors
