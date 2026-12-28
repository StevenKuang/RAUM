"""route_rules check_v1 ("one rule for the search and the check").

The body-radius-plus-margin computation and the check's rules must be the same for the route
search and for the check. The admission searched a route on the 0.2 m free-voxel graph (that graph's own margin, no
floor rule) and then swept the timed command on the 0.1 m evidence grid (body radius + margin, floor rule): the search
proposed what the check refused, most often within 0.2 m of the start.

Under check_v1 the admission's route search (planning/goal_actions.py, _compiled_paths and _admission_route) applies
the body sweep's own test before a route is timed:

1. a cell of the route graph is usable only if the sweep's point test passes at its centre: ``EvidenceGrid.hit_at``
   (the lookup ``sweep`` itself makes in ``blocked(radius)``) and ``room_planner.floor_rule_fails`` (the function
   ``_floor_first_violation`` reads), with the sweep's radius (``room_planner.body_sweep_radius``) and floor height;
2. the route starts where the command will start (the predicted take-over pose) and its first leg goes to a
   neighbouring usable cell whose leg passes ``room_planner.body_sweep_first`` (the sweep's test of a polyline) and
   the route's free check;
3. the found route, as it is handed to timing, is tested with ``body_sweep_first`` at TEST_STEP_M; the graph edges of
   a failing stretch are closed and the search runs again, at most MAX_SEARCHES times per row and within
   DECISION_WALL_S of re-searching per decision.

A goal whose own cell fails the test keeps today's meaning: its cell stays reachable (as the route's last cell only)
and the sweep of the timed command cuts the route short of it. A goal with no route under the rules keeps the route
of the unfiltered graph (today's route, from the anchor): a passage the 0.2 m cells cannot represent under the rule
is approached as before, and the sweep, its cut and route_repair act on it as before. Nothing here reads anything
but the planner's own evidence grid and route graph.

This module holds no rule of its own: the tests are the sweep's functions; here are the graph with closable edges,
the points at which a polyline is tested, and the search state of one admission."""
import time

import numpy as np

ROUTE_RULES = ('none_v1', 'check_v1', 'check_v2')
TEST_STEP_M = .005       # spacing of the points at which a first leg and a found route are tested (1/20 of a cell:
                         # a command sample between two tested points lies in a cell one of them was tested in)
MAX_SEARCHES = 4         # searches of one row: the first, and up to three after closing the edges of a failing stretch
DECISION_WALL_S = .15    # re-searching within one decision stops after this much wall time (rows keep their last route)
SMOOTH_ROUNDS = (2, 0)   # corner cuts of the route handed to timing: as flown, then none (the graph's own edges)
# check_v2 = check_v1 plus a clearance preference in the search (2026-11-15, after check_v1's D0 flights: once search
# and check share one rule the shortest route rides the rule's limit, exactly body radius + margin from the evidence;
# interior_0044: the platform refused 32 of 92 proposals). Which cells are usable is unchanged (the check's own
# test). A step into a usable cell counts NEAR_COST times its length when a blocked cell lies within NEAR_CELLS
# evidence cells of the cell (EvidenceGrid.cells_from_blocked: per axis, beyond the swept radius), MID_COST times
# within MID_CELLS, once beyond. Two bands because the 0.2 m graph has one row per two evidence cells: the first is
# the row that rides the limit, the second the next row; from 0.4 m beyond the swept radius a step costs its length.
# The costs are finite, so a narrow place (a 0.6 m doorway: its only row, three cells at NEAR_COST, about 1.8 m of
# extra cost) is still passed when it is the way; a detour is taken only when it is shorter than that.
NEAR_CELLS, MID_CELLS = 1, 3
NEAR_COST, MID_COST = 4., 2.


def load():
    """Import the search's compiled parts (the first use otherwise pays for them inside a decision)."""
    from scipy.sparse import csr_matrix  # noqa: F401
    from scipy.sparse.csgraph import dijkstra  # noqa: F401


def densify(points, step=TEST_STEP_M):
    """The polyline's points with every vertex kept and points at most ``step`` apart added between them."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    if len(points) < 2:
        return points.copy()
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step - 1e-9)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def point_fails(grid, points, radius, floor_m, start):
    """Per point: the body sweep's point test fails there for a command that starts at ``start`` (the body sphere
    meets an occupied cell or leaves the grid: EvidenceGrid.hit_at; or the floor rule: floor_rule_fails)."""
    from raum.planning.room_planner import floor_rule_fails
    points = np.asarray(points, np.float64).reshape(-1, 3)
    return grid.hit_at(points, radius).cpu().numpy() | floor_rule_fails(grid, points, floor_m, start=start)


def polyline_failures(grid, points, radius, escape, floor_m):
    """The admission's own test of a polyline that starts at the command's start: None when
    ``room_planner.body_sweep_first`` passes every point of it at TEST_STEP_M; otherwise the points that fail (the
    sweep's first failing point and every later point the point test fails), for the caller to close their edges."""
    from raum.planning.room_planner import body_sweep_first
    pts = densify(points)
    first, _, floor_fail = body_sweep_first(grid, pts, radius, escape, floor_m)
    found = [i for i in (first, floor_fail) if i is not None]
    if not found:
        return None
    index = min(found)
    fails = point_fails(grid, pts, radius, floor_m, pts[0])
    fails[:index] = False                 # before the sweep's first failure nothing fails (a start that leaves its margin)
    fails[index] = True
    return pts[fails]


def legs_of(points, waypoints):
    """Per point the leg of the polyline ``waypoints`` it lies nearest to (leg j joins waypoint j and j + 1)."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    waypoints = np.asarray(waypoints, np.float64).reshape(-1, 3)
    a, d = waypoints[:-1], np.diff(waypoints, axis=0)
    t = np.einsum('pld,ld->pl', points[:, None] - a[None], d) / np.maximum(np.einsum('ld,ld->l', d, d), 1e-12)
    nearest = a[None] + np.clip(t, 0., 1.)[..., None] * d[None]
    return np.argmin(np.linalg.norm(nearest - points[:, None], axis=2), axis=1)


class Graph:
    """A compiled route graph (grid_paths.GridShortestPaths) whose edges can be closed: a closed edge keeps its place
    in the matrix with an infinite length, so closing rebuilds nothing and the nodes stay the compiled graph's."""

    def __init__(self, compiled, node_cost=None):
        from scipy.sparse import csr_matrix
        matrix = compiled.matrix
        # node_cost (check_v2): the length of every edge counts node_cost[its end] times
        self.compiled, self.base = compiled, matrix.data if node_cost is None else matrix.data * node_cost[matrix.indices]
        self.indptr, self.indices = matrix.indptr, matrix.indices
        self.data = self.base.copy()
        self.matrix = csr_matrix((self.data, self.indices, self.indptr), shape=matrix.shape)
        self.data = self.matrix.data                       # the array the search reads
        self.searches, self._found = 0, None

    def neighbours(self, node):
        return self.indices[self.indptr[node]:self.indptr[node + 1]]

    def _entry(self, a, b):
        lo, hi = int(self.indptr[a]), int(self.indptr[a + 1])
        where = np.flatnonzero(self.indices[lo:hi] == b)
        return None if len(where) == 0 else lo + int(where[0])

    def close_into(self, closed):
        """No edge enters a node of the bool mask ``closed``."""
        self.data[closed[self.indices]] = np.inf
        self._found = None

    def set_edge(self, a, b, length):
        """The directed edge a -> b gets ``length`` (inf closes it; None restores the compiled graph's)."""
        k = self._entry(a, b)
        if k is not None:
            self.data[k] = self.base[k] if length is None else length
            self._found = None

    def close_out(self, node):
        self.data[self.indptr[node]:self.indptr[node + 1]] = np.inf
        self._found = None

    def paths(self, start, goals):
        """Per goal node the shortest chain of nodes from ``start`` (None when unreachable) and its length; one
        Dijkstra per state of the graph serves every goal."""
        from scipy.sparse.csgraph import dijkstra
        if self._found is None or self._found[0] != start:
            distance, predecessor = dijkstra(self.matrix, directed=True, indices=start, return_predecessors=True)
            self._found = (start, distance, predecessor)
            self.searches += 1
        _, distance, predecessor = self._found
        out = []
        for goal in goals:
            if goal < 0 or not np.isfinite(distance[goal]):
                out.append((None, float('inf')))
                continue
            chain = [int(goal)]
            while chain[-1] != start:
                chain.append(int(predecessor[chain[-1]]))
            out.append((chain[::-1], float(distance[goal])))
        return out


class Search:
    """The route search of one admission under the check's rules: the usable cells of the route graph, the tested
    first legs from the command's start, and the edges closed since by failing routes.

    ``compiled``: the request's route graph (today's search runs on it from ``anchor_cell``); ``start_xyz`` /
    ``start_cell``: where the command will start; ``centres_of(cells)``: the cells' centres as the route uses them;
    ``leg_free(points)``: the route's free check of a first leg's points."""

    def __init__(self, compiled, anchor_cell, start_cell, start_xyz, centres_of, leg_free, grid, radius, floor_m, escape,
                 prefer_clearance=False):
        started = time.monotonic()
        self.unfiltered, self.anchor_cell = compiled, tuple(int(v) for v in anchor_cell)
        self.start_cell, self.start_xyz = tuple(int(v) for v in start_cell), np.asarray(start_xyz, np.float64).reshape(3)
        self.grid, self.radius, self.floor_m, self.escape = grid, float(radius), float(floor_m), escape
        self.revision = grid.revision
        shape = compiled.shape
        inside = all(0 <= c < n for c, n in zip(self.start_cell, shape))
        self.compiled = compiled.with_cells([np.ravel_multi_index(self.start_cell, shape)]) if inside else compiled
        self.start = self.compiled._node(self.start_cell)
        looked_up = time.monotonic()
        self.centres = getattr(self.compiled, 'rule_centres', None)     # once per compiled graph (a map state)
        if self.centres is None:
            self.centres = self.compiled.rule_centres = np.asarray(
                centres_of(np.stack(np.unravel_index(self.compiled.node_cell, shape), axis=1)), np.float64).reshape(-1, 3)
        self.centres_s = time.monotonic() - looked_up                   # part of filter_s; ~0 when the graph is known
        # 1. the node filter: the sweep's point test at every cell centre, in one pass
        self.usable = ~point_fails(grid, self.centres, self.radius, self.floor_m, self.start_xyz)
        self.cost = self.room = None
        if prefer_clearance:           # check_v2: the search's cost of a cell by its room beyond the swept radius
            self.room = grid.cells_from_blocked(self.centres, self.radius, (NEAR_CELLS, MID_CELLS))
            self.cost = np.where(self.room <= NEAR_CELLS, NEAR_COST, np.where(self.room <= MID_CELLS, MID_COST, 1.))
        self.graph = Graph(self.compiled, self.cost)
        self.graph.close_into(~self.usable)
        self.filter_s = time.monotonic() - started
        # 2. the first leg: from the command's start to a neighbouring usable cell, tested as the sweep tests a command
        self.first_leg = dict(start_in_graph=bool(self.start >= 0), neighbours=0, usable=0, passed=0)
        if self.start >= 0:
            around = self.graph.neighbours(self.start)
            self.first_leg.update(neighbours=int(len(around)), usable=int(self.usable[around].sum()))
            ends = around[self.usable[around]]
            legs = [densify(np.vstack((self.start_xyz, self.centres[node]))) for node in ends]
            if len(ends) and not bool(grid.hit_at(self.start_xyz[None], self.radius)[0]):
                # a start the sweep passes has no leaving phase: body_sweep_first passes a leg exactly when the
                # point test passes at each of its points (sweep and _floor_first_violation read the same two
                # functions), so the legs of all neighbours are tested in one pass
                fails = point_fails(grid, np.concatenate(legs), self.radius, self.floor_m, self.start_xyz)
                bounds = np.cumsum([0] + [len(leg) for leg in legs])
                passes = [not fails[a:b].any() for a, b in zip(bounds[:-1], bounds[1:])]
            else:                  # a start inside the swept radius: each leg by the sweep's test with its leave rule
                passes = [polyline_failures(grid, leg[[0, -1]], self.radius, escape, self.floor_m) is None for leg in legs]
            for node, leg, ok in zip(ends, legs, passes):
                if ok and leg_free(densify(leg[[0, -1]], .05)[1:]):
                    self.graph.set_edge(self.start, int(node), float(np.linalg.norm(self.centres[node] - self.start_xyz))
                                        * (1. if self.cost is None else float(self.cost[node])))
                    self.first_leg['passed'] += 1
                else:
                    self.graph.set_edge(self.start, int(node), np.inf)
        self.opened, self.fallback, self.closed_edges = set(), set(), 0
        self.first_s = time.monotonic() - started - self.filter_s

    def counts(self):
        return dict(graph_cells=int(len(self.usable)), usable_cells=int(self.usable.sum()))

    def clearance_receipt(self, path):
        """check_v2: the bands, how many usable cells lie in each, and how many cells of ``path`` after its start."""
        nodes = [self.compiled._node(cell) for cell in path[1:]]
        nodes = np.asarray([node for node in nodes if node >= 0], np.int64)
        near, mid = self.room <= NEAR_CELLS, (self.room > NEAR_CELLS) & (self.room <= MID_CELLS)
        return dict(near_cells=NEAR_CELLS, mid_cells=MID_CELLS, near_cost=NEAR_COST, mid_cost=MID_COST,
                    usable_near=int((near & self.usable).sum()), usable_mid=int((mid & self.usable).sum()),
                    path_cells=int(len(nodes)), path_near=int(near[nodes].sum()), path_mid=int(mid[nodes].sum()))

    def _open_goal(self, node):
        """A goal whose own cell fails the test stays reachable, as a route's last cell only (today's meaning: the
        sweep of the timed command cuts the route short of it)."""
        if node < 0 or node == self.start or self.usable[node] or node in self.opened:
            return
        self.opened.add(node)
        for other in self.graph.neighbours(node):
            if other != self.start and self.usable[other]:
                self.graph.set_edge(int(other), node, None)
        self.graph.close_out(node)

    def close_legs(self, path, legs):
        """Close the graph edges of the given legs of ``path`` (cells; leg j joins cell j and j + 1), both ways."""
        nodes = [self.compiled._node(cell) for cell in path]
        for j in sorted(set(int(v) for v in legs)):
            a, b = nodes[j], nodes[j + 1]
            self.graph.set_edge(a, b, np.inf)
            if a != self.start:
                self.graph.set_edge(b, a, np.inf)
            self.closed_edges += 1

    def goal_fails(self, cell):
        node = self.compiled._node(cell)
        return node >= 0 and node != self.start and not self.usable[node]

    def search(self, goal_cells):
        """search_goal's (paths, lengths) for the goal cells: under the rules from the command's start; for a goal
        the rules leave without a route, today's path on the unfiltered graph from the anchor (``fallback``)."""
        goal_cells = [tuple(int(v) for v in cell) for cell in goal_cells]
        nodes = [self.compiled._node(cell) for cell in goal_cells] if self.start >= 0 else [-1] * len(goal_cells)
        for node in nodes:
            self._open_goal(node)
        found = self.graph.paths(self.start, nodes) if self.start >= 0 else [(None, float('inf'))] * len(nodes)
        paths, lengths, missing = [], [], []
        for index, (cell, (chain, length)) in enumerate(zip(goal_cells, found)):
            if chain is None:
                missing.append(index)
                paths.append([])
                lengths.append(float('inf'))
                continue
            self.fallback.discard(cell)
            cells = np.stack(np.unravel_index(self.compiled.node_cell[chain], self.compiled.shape), axis=1)
            paths.append([tuple(int(v) for v in c) for c in cells])
            if self.cost is not None:      # the search's distance is a cost: report the path's length in metres
                length = float(np.linalg.norm(np.diff(np.vstack((self.start_xyz, self.centres[chain[1:]])), axis=0), axis=1).sum())
            lengths.append(length)
        if missing:
            plain, plain_lengths = self.unfiltered.search(self.anchor_cell, [goal_cells[i] for i in missing])
            for i, path, length in zip(missing, plain, plain_lengths):
                paths[i], lengths[i] = path, length
                self.fallback.add(goal_cells[i])
        return paths, lengths
