"""Local route repair of the body-sweep admission (option route_repair).

The Act loop plans a route to each ranked goal on the Think loop's voxel model (0.2 m) and sweeps the timed command
on the evidence grid (0.1 m: body radius plus margin, floor rule). The two disagree: more than half of the candidate
routes of recorded flights are first blocked part-way, and a blocked route was only ever cut short of the block or
refused. ``local_v1`` keeps the goal and the route and replaces the blocked span:

1. A is the route point at least ``BACK_M`` before the first violation that is itself clear; B is the first later
   point of the same route from which the route is clear for ``REJOIN_CLEAR_M``, searched within ``LOOKAHEAD_M`` of
   route beyond the violation (``find_span``). Clear is the sweep's own test (``points_clear``: the cell outside the
   occupied cells dilated by the swept radius, the floor rule), without the sweep's start rules.
2. A detour from A to B is searched on the grid's own cells inside a box around the replaced span (``detour``):
   a cell is traversable when it holds free evidence, lies outside the dilated occupied cells and every point of it
   keeps the floor rule (``traversable``); unknown cells are never traversable. The search is one compiled Dijkstra
   on the 26-connected cells of the box (scipy, as the admission's own path search in planning/grid_paths.py),
   bounded by a node limit, a wall-time limit and a length limit. Cells with a neighbour that is not traversable
   cost double, so the detour keeps a cell of distance where there is room. The cell path is shortened by
   line-of-sight tests on the same cells and its corners are cut, so the result is no staircase; the same tests let
   it leave the route up to LEAVE_SLIDE_M before A and rejoin it up to REJOIN_SLIDE_M after B, because B lies at the
   very edge of the dilated cells and a detour ending exactly there turns back along their face.
3. The caller (planning/room_planner.py, ``_route_repair``) splices route[..leave] + detour + route[rejoin..]
   (``splice``), times it with the functions the plain cut uses, sweeps the whole command again and issues it only
   when it passes further than the plain cut.

Only the method's own grid and route are read. ``local_continuous_v1`` is ``local_v1`` in the admission; its in-flight
part lives on the host (policy/goal_actions.py: a monitor conflict far enough ahead is answered by planning in the
same decision instead of a brake).
"""
from __future__ import annotations

import math
import time

import numpy as np

ROUTE_REPAIRS = ('none_v1', 'local_v1', 'local_continuous_v1')
OUTCOMES = ('not_blocked', 'at_start', 'no_rejoin', 'no_path', 'over_limit', 'not_better', 'repaired')
BACK_M = .3                  # A lies at least this far before the first violation
REJOIN_CLEAR_M = .3          # the route is clear for this stretch from B on
LOOKAHEAD_M = 3.             # B is looked for within this route length beyond the violation
LEAVE_SLIDE_M = .5           # the detour may leave the route up to this far before A, when a straight line allows
REJOIN_SLIDE_M = .5          # ... and rejoin it up to this far after B
BOX_HORIZONTAL_M = 1.5       # the search box: the replaced span's bounding box grown by this much horizontally
BOX_VERTICAL_M = .6          # ... and by this much up and down
LENGTH_FACTOR = 2.           # a detour is at most max(LENGTH_FACTOR x replaced length,
LENGTH_EXTRA_M = 2.          #                         replaced length + LENGTH_EXTRA_M) long
MAX_NODES = 40000            # cells one search may hold (measured: about 0.5 ms per thousand cells, 20 ms at the limit)
ROW_WALL_S = .03             # search stage of one row: past this at a stage boundary the row falls back
DECISION_WALL_S = .1         # repairs of one decision in total (search, re-timing, re-sweep): then no search starts
WALK_STEP_M = .05            # the route is tested at these arc lengths (half a cell)
SIGHT_STEP_CELLS = .2        # line-of-sight samples every fifth of a cell
NEAR_COST = 1.               # a step that touches a cell with a neighbour no detour may use counts (1 + this) times
ROUND_CORNERS = 2            # corner cuts of the shortened detour that stay on the same cells (base planner: 2)
REACH_GOAL_M = .05           # a command whose last sample lies this near the route's last pose reaches the goal

# the 13 half directions of the 26-neighbourhood (the graph is symmetric) and their step lengths in cells
_OFFSETS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                     if (dx, dy, dz) > (0, 0, 0)])
_STEPS = np.linalg.norm(_OFFSETS, axis=1)


def load():
    """Import the search's compiled parts (scipy's sparse graph and ndimage modules). A planner built with the option
    calls this once, so the first repair of a flight does not pay about 70 ms of imports inside a 30 ms limit."""
    from scipy import ndimage  # noqa: F401
    from scipy.sparse import csr_matrix  # noqa: F401
    from scipy.sparse.csgraph import dijkstra  # noqa: F401
    from scipy.spatial.transform import Rotation, Slerp  # noqa: F401


def new_receipt(policy, first):
    """The row's route_repair receipt before anything was tried; every swept row carries these keys."""
    return dict(policy=policy, attempted=False, outcome=None, reason=first.get('reason'),
                violation_index=first.get('first_index'), violation_m=None, replaced_m=None, detour_m=None,
                nodes_expanded=None, wall_s=0.)


# ---------------------------------------------------------------------------------------------- polylines
def arc_lengths(xyz):
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    return np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))


def point_at(xyz, arc, s):
    """The polyline's point at arc length ``s`` (clipped to its ends)."""
    s = float(np.clip(s, 0., arc[-1]))
    k = int(np.clip(np.searchsorted(arc, s, side='right') - 1, 0, len(arc) - 2))
    span = float(arc[k + 1] - arc[k])
    return xyz[k] + (0. if span <= 0. else (s - arc[k]) / span) * (xyz[k + 1] - xyz[k])


def project(xyz, arc, point, low=0., high=None):
    """Arc length of the polyline point nearest to ``point`` among the segments that meet [low, high]."""
    high = float(arc[-1]) if high is None else float(high)
    a, d = xyz[:-1], np.diff(xyz, axis=0)
    t = np.clip(np.einsum('ij,ij->i', point - a, d) / np.maximum(np.einsum('ij,ij->i', d, d), 1e-18), 0., 1.)
    gap = np.linalg.norm(a + t[:, None] * d - point, axis=1)
    keep = (arc[1:] >= low - 1e-9) & (arc[:-1] <= high + 1e-9)
    if keep.any():
        gap = np.where(keep, gap, np.inf)
    k = int(np.argmin(gap))
    return float(arc[k] + t[k] * (arc[k + 1] - arc[k]))


def resample(vertices, step_m):
    """The polyline with points at most ``step_m`` apart: every vertex is kept (the dense polyline is the very one
    the line-of-sight tests passed; equal spacing over the whole length would cut its corners) and each segment is
    divided evenly."""
    vertices = np.asarray(vertices, float).reshape(-1, 3)
    out = []
    for a, b in zip(vertices[:-1], vertices[1:]):
        pieces = max(int(math.ceil(float(np.linalg.norm(b - a)) / step_m - 1e-9)), 1)
        out.extend(a + (b - a) * (k / pieces) for k in range(pieces))
    out.append(vertices[-1])
    return np.array(out)


# ---------------------------------------------------------------------------------------------- the sweep's test
def points_clear(grid, points, radius_m, floor_m, start_z):
    """Per point the body sweep's own test, without its start rules: the point's cell lies in the grid and outside
    the occupied cells dilated by ``radius_m`` (EvidenceGrid.sweep), and the floor rule holds (room_planner.
    _floor_first_violation: at least ``floor_m`` above the highest occupied cell of the body's column below it; with
    no floor seen there, a point more than a cell below the command's start ``start_z`` needs the space under it
    observed). The start rules (admission_escape leave_v1, a start that is itself too low) are the sweep's alone:
    a repair never starts or ends inside them."""
    import torch
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(pts):
        return np.zeros(0, bool)
    linear, inside = grid.cells(torch.as_tensor(pts, device=grid.device))
    clear = (inside & ~grid.blocked(radius_m)[linear]).cpu().numpy()
    for i in np.flatnonzero(clear):
        p = pts[i]
        top = grid.floor_below(p)
        if top is None:
            clear[i] = not (float(p[2]) < start_z - grid.size and not grid.column_observed(p, floor_m))
        else:
            clear[i] = float(p[2]) - top >= floor_m
    return clear


def find_span(grid, route_xyz, samples, first_index, radius_m, floor_m):
    """The span of the route a repair replaces, for a command (``samples``: its swept positions) whose sample
    ``first_index`` is the sweep's first violation. The route is tested at fixed arc lengths (multiples of
    WALK_STEP_M from its first pose, and its last pose), so the span does not depend on where the command's own 0.1 s
    samples fall. Returns a dict: ``outcome`` None with ``a_m`` / ``a`` / ``b_m`` / ``b`` (arc length and point of A
    and B), or ``at_start`` (no clear route point at least BACK_M before the violation on the command's own part of
    the route) / ``no_rejoin`` (the route is not clear again for REJOIN_CLEAR_M within LOOKAHEAD_M)."""
    route_xyz = np.asarray(route_xyz, float).reshape(-1, 3)
    samples = np.asarray(samples, float).reshape(-1, 3)
    arc = arc_lengths(route_xyz)
    start_z = float(samples[0][2])
    out = dict(outcome=None, start_z=start_z, arc=arc, route_xyz=route_xyz, violation_m=None)
    if len(route_xyz) < 2 or not 0 < first_index < len(samples):
        return dict(out, outcome='at_start')
    travelled = arc_lengths(samples)
    start_m = out['start_m'] = project(route_xyz, arc, samples[0])
    low, high = max(start_m - WALK_STEP_M, 0.), min(float(arc[-1]), start_m + float(travelled[first_index]) + .5)
    hit_m = project(route_xyz, arc, samples[first_index], low, high)
    passed_m = project(route_xyz, arc, samples[first_index - 1], low, high)
    reach = hit_m + 3 * WALK_STEP_M + LOOKAHEAD_M + REJOIN_CLEAR_M
    first_k = int(math.ceil(start_m / WALK_STEP_M - 1e-9))
    last_k = int(math.floor(min(float(arc[-1]), reach) / WALK_STEP_M + 1e-9))
    stations = [k * WALK_STEP_M for k in range(first_k, last_k + 1)]
    ended = float(arc[-1]) <= reach
    if ended and (not stations or float(arc[-1]) - stations[-1] > 1e-6):
        stations.append(float(arc[-1]))                      # the goal itself
    stations = np.asarray(stations, float)
    if not len(stations):
        return dict(out, outcome='at_start')
    points = np.array([point_at(route_xyz, arc, s) for s in stations])
    clear = points_clear(grid, points, radius_m, floor_m, start_z)
    # the violation on the route: the first tested point after the last passing sample that fails the test (the
    # sample's own arc length when the tested points around it pass: a violation off the route, at the take-over join)
    failing = np.flatnonzero(~clear & (stations > passed_m - 1e-9) & (stations <= hit_m + 2 * WALK_STEP_M))
    v = int(failing[0]) if len(failing) else int(np.searchsorted(stations, hit_m - 1e-9))
    if v >= len(stations):
        return dict(out, outcome='no_rejoin', violation_m=float(hit_m))
    violation_m = float(stations[v])
    out['violation_m'] = violation_m
    before = np.flatnonzero(clear & (stations <= violation_m - BACK_M + 1e-9))
    if not len(before):
        return dict(out, outcome='at_start')
    a = int(before[-1])
    for k in range(v + 1, len(stations)):
        if stations[k] > violation_m + LOOKAHEAD_M + 1e-9:
            break
        end = int(np.searchsorted(stations, stations[k] + REJOIN_CLEAR_M + 1e-9, side='right'))
        # the whole stretch was tested, or the route ends inside it (then it is clear up to the goal)
        if clear[k:end].all() and (ended or stations[-1] >= stations[k] + REJOIN_CLEAR_M - 1e-9):
            return dict(out, a_m=float(stations[a]), a=points[a], b_m=float(stations[k]), b=points[k],
                        replaced_m=float(stations[k] - stations[a]))
    return dict(out, outcome='no_rejoin')


# ---------------------------------------------------------------------------------------------- the lattice
def search_box(grid, span_xyz):
    """Index box [i0, i1) of the grid around the replaced span: its bounding box grown by BOX_HORIZONTAL_M in x and
    y and BOX_VERTICAL_M in z, clipped to the grid."""
    span_xyz = np.asarray(span_xyz, float).reshape(-1, 3)
    grow = np.array([BOX_HORIZONTAL_M, BOX_HORIZONTAL_M, BOX_VERTICAL_M])
    origin = grid.origin.cpu().numpy()
    dim = np.array([int(d) for d in grid.dim])
    i0 = np.clip(np.floor((span_xyz.min(axis=0) - grow - origin) / grid.size).astype(int), 0, dim)
    i1 = np.clip(np.floor((span_xyz.max(axis=0) + grow - origin) / grid.size).astype(int) + 1, 0, dim)
    return i0, i1


def _columns(mask, reach):
    """Per cell: any True cell in its (2 reach + 1)^2 columns of the same layer (the body's own column)."""
    out = np.zeros_like(mask)
    nx, ny = mask.shape[:2]
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            out[max(dx, 0):nx + min(dx, 0), max(dy, 0):ny + min(dy, 0)] |= \
                mask[max(-dx, 0):nx + min(-dx, 0), max(-dy, 0):ny + min(-dy, 0)]
    return out


def _below(mask, layers):
    """Per cell: the number of True cells among the ``layers`` layers directly below it in its own column."""
    counts = np.concatenate((np.zeros(mask.shape[:2] + (1,), np.int32), np.cumsum(mask, axis=2, dtype=np.int32)), axis=2)
    k = np.arange(mask.shape[2])
    return counts[:, :, k] - counts[:, :, np.maximum(k - layers, 0)]


def traversable(grid, i0, i1, radius_m, floor_m, start_z):
    """The cells of the index box [i0, i1) a detour may use, as a bool array. A cell is traversable when it holds
    free evidence, lies outside the occupied cells dilated by ``radius_m`` (EvidenceGrid.blocked) and every point
    of it passes the floor rule of ``points_clear`` (so a polyline through traversable cells passes the sweep
    wherever its samples fall): no occupied cell of the body's column in the layers within ``floor_m`` below the
    cell's lowest point; with no floor seen under it (EvidenceGrid.floor_below's reach), a cell that reaches more
    than a cell below ``start_z`` needs every layer of the ``floor_m`` below it observed. Unknown cells are never
    traversable. Only the box (and the layers below it that the floor rule reads) leaves the grid's device."""
    from raum.planning.evidence_grid import FLOOR_RADIUS_M
    size = grid.size
    dim = [int(d) for d in grid.dim]
    column = int(math.ceil(FLOOR_RADIUS_M / size))               # floor_below / column_observed: their expressions
    drop = int(math.ceil(3. / size))
    observed_layers = int(math.ceil(floor_m / size))
    floor_layers = int(math.ceil(floor_m / size - 1e-9))         # layers whose top lies within floor_m of the cell
    e0 = [max(int(i0[0]) - column, 0), max(int(i0[1]) - column, 0), max(int(i0[2]) - drop, 0)]
    e1 = [min(int(i1[0]) + column, dim[0]), min(int(i1[1]) + column, dim[1]), int(i1[2])]
    occupied, free, known, blocked = grid.box_state(e0, e1, radius_m)
    occupied_column, known_column = _columns(occupied, column), _columns(known, column)
    too_low = _below(occupied_column, floor_layers) > 0
    floor_seen = _below(occupied_column, drop) > 0
    layer = e0[2] + np.arange(e1[2] - e0[2])                     # the grid's z index of each layer of the crop
    observed = (_below(known_column, observed_layers) == observed_layers) & (layer - observed_layers >= 0)[None, None, :]
    descends = (float(grid.origin[2]) + layer * size < start_z - size)[None, None, :]
    floor_ok = np.where(floor_seen, ~too_low, ~(descends & ~observed))
    inner = (slice(int(i0[0]) - e0[0], int(i1[0]) - e0[0]), slice(int(i0[1]) - e0[1], int(i1[1]) - e0[1]),
             slice(int(i0[2]) - e0[2], int(i1[2]) - e0[2]))
    return free[inner] & ~blocked[inner] & floor_ok[inner]


def shortest_path(mask, cost, start, goal, size_m, max_cost_m):
    """Shortest 26-connected path over the True cells of ``mask`` (index triples of the box) from ``start`` to
    ``goal`` by one compiled Dijkstra; a step between two cells costs its Euclidean length times the larger of the
    two cells' ``cost``. ``(cells or None, nodes settled)``; cells farther than ``max_cost_m`` are not expanded."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    padded = np.zeros(tuple(n + 2 for n in mask.shape), bool)
    padded[1:-1, 1:-1, 1:-1] = mask
    strides = np.array([padded.shape[1] * padded.shape[2], padded.shape[2], 1])
    cells = np.flatnonzero(padded)
    node_of = np.full(padded.size, -1, np.int32)
    node_of[cells] = np.arange(len(cells), dtype=np.int32)
    node = lambda cell: int(node_of[int((np.asarray(cell) + 1) @ strides)])
    source, target = node(start), node(goal)
    if source < 0 or target < 0:
        return None, 0
    neighbour = node_of[cells[:, None] + (_OFFSETS @ strides)[None, :]]
    rows, direction = np.nonzero(neighbour >= 0)
    columns = neighbour[rows, direction]
    weight = np.pad(cost, 1).ravel()[cells]
    graph = csr_matrix((_STEPS[direction] * size_m * np.maximum(weight[rows], weight[columns]), (rows, columns)),
                       shape=(len(cells), len(cells)))
    distance, predecessor = dijkstra(graph, directed=False, indices=source, return_predecessors=True,
                                     limit=float(max_cost_m))
    settled = int(np.isfinite(distance).sum())
    if not np.isfinite(distance[target]):
        return None, settled
    chain = [target]
    while chain[-1] != source:
        chain.append(int(predecessor[chain[-1]]))
    chain.reverse()
    return np.stack(np.unravel_index(cells[chain], padded.shape), axis=1) - 1, settled


def visible(mask, origin, i0, size_m, start, targets):
    """Per target: every sample (each SIGHT_STEP_CELLS of a cell) of the straight segment start -> target lies in a
    True cell of the box mask."""
    targets = np.asarray(targets, float).reshape(-1, 3)
    start = np.asarray(start, float)
    counts = np.maximum(np.ceil(np.linalg.norm(targets - start, axis=1) / (SIGHT_STEP_CELLS * size_m)).astype(int), 1) + 1
    first = np.concatenate(([0], np.cumsum(counts)[:-1]))
    owner = np.repeat(np.arange(len(targets)), counts)
    fraction = (np.arange(int(counts.sum())) - first[owner]) / (counts[owner] - 1)
    points = start + fraction[:, None] * (targets[owner] - start)
    index = np.floor((points - origin) / size_m).astype(np.int64) - np.asarray(i0)
    inside = np.all((index >= 0) & (index < mask.shape), axis=1)
    ok = np.zeros(len(points), bool)
    ok[inside] = mask[index[inside, 0], index[inside, 1], index[inside, 2]]
    return np.logical_and.reduceat(ok, first)


def shortcut(vertices, sight):
    """The polyline with every vertex dropped that the one before it sees past (greedy, farthest first)."""
    out, i = [vertices[0]], 0
    while i < len(vertices) - 1:
        seen = np.flatnonzero(sight(vertices[i], vertices[i + 1:]))
        i += 1 + (int(seen[-1]) if len(seen) else 0)
        out.append(vertices[i])
    return np.array(out)


def cut_corners(vertices, sight, rounds=ROUND_CORNERS):
    """Up to ``rounds`` Chaikin corner cuts (the base planner's smoothing of its A* polyline), each kept only when
    every segment of the cut polyline stays on the cells ``sight`` admits; the end points stay."""
    for _ in range(rounds):
        if len(vertices) < 3:
            break
        cut = [vertices[0]]
        for a, b in zip(vertices[:-1], vertices[1:]):
            cut += [.75 * a + .25 * b, .25 * a + .75 * b]
        cut = np.array(cut + [vertices[-1]])
        if not all(bool(sight(a, b[None])[0]) for a, b in zip(cut[:-1], cut[1:])):
            break
        vertices = cut
    return vertices


def detour(grid, span, radius_m, floor_m, started=None):
    """The detour around the blocked span of ``span`` (find_span) on the grid's cells. Returns a dict: ``outcome``
    None with ``detour_m`` (the length from A to B, which the length limit ``max_m`` bounds), ``points`` (the polyline
    that replaces the route between the arc lengths ``leave_m`` <= A and ``rejoin_m`` >= B) and ``flown_m`` (its
    length); or ``no_path`` (B is not reachable from A through traversable cells of the box) / ``over_limit`` with
    ``limit`` nodes, length or row_time. Always ``nodes`` (cells in the searched graph) and ``nodes_expanded`` (cells
    the search settled). ``started``: the search stage's start on the monotonic clock (default now); the stage falls
    back once it has taken longer than ROW_WALL_S at one of its boundaries (the compiled search itself is bounded by
    the node limit, not interrupted)."""
    from scipy import ndimage
    started = time.monotonic() if started is None else started
    late = lambda: time.monotonic() - started > ROW_WALL_S
    out = dict(outcome=None, nodes=0, nodes_expanded=0, detour_m=None)
    a, b = np.asarray(span['a'], float), np.asarray(span['b'], float)
    max_m = max(LENGTH_FACTOR * span['replaced_m'], span['replaced_m'] + LENGTH_EXTRA_M)
    out['max_m'] = float(max_m)
    arc, route_xyz = span['arc'], span['route_xyz']
    between = route_xyz[(arc > span['a_m']) & (arc < span['b_m'])]
    i0, i1 = search_box(grid, np.vstack((a, between, b)))
    out['box_cells'] = [int(v) for v in (i1 - i0)]
    mask = traversable(grid, i0, i1, radius_m, floor_m, span['start_z'])
    origin, size = grid.origin.cpu().numpy(), grid.size
    cell = lambda p: tuple(int(v) for v in np.floor((p - origin) / size).astype(int) - i0)
    cell_a, cell_b = cell(a), cell(b)
    if any(not all(0 <= v < n for v, n in zip(c, mask.shape)) for c in (cell_a, cell_b)):
        return dict(out, outcome='no_path')
    mask[cell_a] = mask[cell_b] = True          # A and B are points of the route that pass the sweep's test themselves
    # only cells a detour within the length limit can use: |c - A| + |c - B| <= limit (a cell diagonal of slack)
    axes = [origin[k] + (i0[k] + np.arange(mask.shape[k]) + .5) * size for k in range(3)]
    reach = sum(np.sqrt((axes[0][:, None, None] - p[0]) ** 2 + (axes[1][None, :, None] - p[1]) ** 2
                        + (axes[2][None, None, :] - p[2]) ** 2) for p in (a, b)) <= max_m + math.sqrt(3.) * size
    searched = mask & reach
    out['nodes'] = int(searched.sum())
    if out['nodes'] > MAX_NODES:
        return dict(out, outcome='over_limit', limit='nodes')
    if late():
        return dict(out, outcome='over_limit', limit='row_time')
    # cells with a neighbour a detour may not use (dilated occupied, unknown, too low over a surface, the box's
    # edge): passable, at a cost, so that the detour keeps a cell of distance wherever there is room
    near = mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3), bool))
    path, out['nodes_expanded'] = shortest_path(searched, 1. + NEAR_COST * near, cell_a, cell_b, size,
                                                max_m * (1. + NEAR_COST))
    if path is None:
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
        if labels[cell_a] == labels[cell_b]:
            return dict(out, outcome='over_limit', limit='length')     # reachable, only by a longer way
        return dict(out, outcome='no_path')
    if late():
        return dict(out, outcome='over_limit', limit='row_time')
    # Shortened on the cells whose 26 neighbours are all traversable, and on the path's own cells where it had no
    # such choice (a narrow passage). A straight segment whose samples (every fifth of a cell) lie in such cells
    # crosses, between two samples, only cells next to them: traversable ones, so the sweep passes wherever the
    # command's own samples fall on it.
    comfortable = mask & ~near
    comfortable[path[:, 0], path[:, 1], path[:, 2]] = True
    sight = lambda start, targets: visible(comfortable, origin, i0, size, start, targets)
    vertices = shortcut(np.vstack((a, origin + (path + i0 + .5) * size, b)), sight)
    out['detour_m'] = float(arc_lengths(vertices)[-1])
    if out['detour_m'] > max_m:
        return dict(out, outcome='over_limit', limit='length')
    # Leave and rejoin by line of sight: B lies at the edge of the dilated cells, so a detour that ends exactly there
    # turns back along their face. The route's own points up to LEAVE_SLIDE_M before A (never before the command's
    # start) and up to REJOIN_SLIDE_M after B join the polyline, and the same shortening drops A and B when a
    # straight line on the same cells passes them.
    step = WALK_STEP_M
    low = max(span['start_m'], span['a_m'] - LEAVE_SLIDE_M)
    before = [span['a_m'] - k * step for k in range(int((span['a_m'] - low) / step + 1e-9), 0, -1)]
    high = min(float(arc[-1]), span['b_m'] + REJOIN_SLIDE_M)
    after = [span['b_m'] + k * step for k in range(1, int((high - span['b_m']) / step + 1e-9) + 1)]
    if high >= float(arc[-1]) - 1e-9 and float(arc[-1]) - (after[-1] if after else span['b_m']) > 1e-6:
        after.append(float(arc[-1]))                             # the goal itself
    line = np.vstack([point_at(route_xyz, arc, s) for s in before] + [vertices]
                     + [point_at(route_xyz, arc, s) for s in after])
    line = cut_corners(shortcut(line, sight), sight)
    out.update(leave_m=float(before[0] if before else span['a_m']), rejoin_m=float(after[-1] if after else span['b_m']),
               flown_m=float(arc_lengths(line)[-1]))
    if late():
        return dict(out, outcome='over_limit', limit='row_time')
    return dict(out, points=line)


# ---------------------------------------------------------------------------------------------- the spliced route
def splice(route, span, points, leave_m, rejoin_m):
    """route[..leave] + the detour polyline ``points`` + route[rejoin..] as SE(3) matrices in the route's own
    spacing. The detour's poses take the rotation between the route's poses where it leaves and where it rejoins
    (slerp over the detour's length): the timed route's heading policy sets the yaw along the path afterwards,
    exactly as on the route's own poses. The first and last point are the route's own poses where they coincide with
    one (the goal pose is never replaced). Returns the poses and the index of the pose at which the route is rejoined."""
    from scipy.spatial.transform import Rotation, Slerp
    arc, route_xyz = span['arc'], span['route_xyz']
    head = int(np.searchsorted(arc, leave_m + 1e-6, side='right'))         # route poses up to and including the leave
    tail = int(np.searchsorted(arc, rejoin_m - 1e-6, side='left'))         # route poses from the rejoin on
    steps = np.diff(arc)
    step = float(np.clip(np.median(steps[steps > 1e-9]) if (steps > 1e-9).any() else WALK_STEP_M, .02, .1))
    dense = resample(points, step)
    along = arc_lengths(dense)
    first = np.asarray(route[max(head - 1, 0)], float)[:3, :3]
    last = np.asarray(route[min(tail, len(route) - 1)], float)[:3, :3]
    rotations = Slerp([0., 1.], Rotation.from_matrix(np.stack((first, last))))(along / max(along[-1], 1e-9)).as_matrix()
    middle = []
    for position, rotation in zip(dense, rotations):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, position
        middle.append(pose)
    if head > 0 and np.linalg.norm(route_xyz[head - 1] - dense[0]) <= 1e-6:
        middle = middle[1:]
    if tail < len(route) and np.linalg.norm(route_xyz[tail] - dense[-1]) <= 1e-6:
        middle = middle[:-1]
        rejoin = head + len(middle)                              # the route's own pose there
    else:
        rejoin = head + len(middle) - 1                          # the detour's last pose
    return [np.asarray(m, float) for m in route[:head]] + middle + [np.asarray(m, float) for m in route[tail:]], rejoin


def command_end(projection, spliced, rejoin):
    """``(reaches_goal, rejoined)`` of a timed command on the spliced route: its last sample lies at the route's
    last pose (within REACH_GOAL_M); it lies at or beyond the pose at which the route is rejoined."""
    samples = (projection or {}).get('timed_world') or []
    if not samples:
        return False, False
    end = np.asarray(samples[-1]['c2w'], float)[:3, 3]
    xyz = np.asarray([np.asarray(m, float)[:3, 3] for m in spliced])
    arc = arc_lengths(xyz)
    reaches = bool(np.linalg.norm(end - xyz[-1]) <= REACH_GOAL_M)
    rejoined = len(xyz) < 2 or project(xyz, arc, end) >= float(arc[min(rejoin, len(arc) - 1)]) - 1e-3
    return reaches, bool(rejoined or reaches)
