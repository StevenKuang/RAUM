"""Compiled shortest paths on R3CON's navigation graph (path_search compiled_dijkstra_v1).

R3CON's PathPlanner.search_goal runs a pure-Python A* over ``VoxelGrpah.dense_graph`` and first
builds a distance dict over every graph node, so each call grows with the map. That graph is the
26-connected graph of the traversable mask (``VoxelGrpah.previous_traversable_mask``) with
Euclidean edge lengths (``direction_distances``). Here the same graph is a sparse matrix and one
scipy Dijkstra from the start serves every goal. Path lengths equal R3CON's (both exact shortest
paths); between equally short paths the choice may differ. Output format is search_goal's: per
goal a list of index tuples from start to goal (empty if unreachable) and the length (inf).
"""
import numpy as np


class GridShortestPaths:
    def __init__(self, mask, directions, direction_distances):
        from scipy.sparse import csr_matrix
        mask = np.asarray(mask, bool)
        self.shape = mask.shape
        flat = mask.ravel()
        self.node_cell = np.flatnonzero(flat)
        self.node_of = np.full(flat.size, -1, np.int64)
        self.node_of[self.node_cell] = np.arange(len(self.node_cell))
        rows, cols, weights = [], [], []
        grid = self.node_of.reshape(self.shape)
        for direction, length in zip(np.asarray(directions, int), np.asarray(direction_distances, float)):
            # Source cells s and neighbours s + direction, both inside the grid, by slicing.
            src = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(direction, self.shape))
            dst = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(direction, self.shape))
            a, b = grid[src], grid[dst]
            keep = (a >= 0) & (b >= 0)
            rows.append(a[keep])
            cols.append(b[keep])
            weights.append(np.full(int(keep.sum()), length))
        n = len(self.node_cell)
        self.matrix = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        # coo -> csr sums duplicates and sorts each row's columns: the stored order is canonical.
        self._directions = np.asarray(directions, int)
        self._distances = np.asarray(direction_distances, float)
        self._coo_rows = None

    def with_cells(self, cells):
        """The graph of ``mask | cells`` (the same matrix ``GridShortestPaths(mask | cells)`` builds:
        node order, edge set, stored column order and weights), assembled from this graph by inserting
        the given cells' nodes and their edges. Cells already in the mask change nothing.

        Admission compiles the traversable mask once per map/ledger state (the margin) and adds the
        request's robot allowance cells here, instead of recompiling the whole mask whenever the
        vehicle's cells change (planning/goal_actions.py _compiled_paths)."""
        from scipy.sparse import csr_matrix
        extra = np.unique(np.asarray(cells, np.int64).ravel())
        extra = extra[self.node_of[extra] < 0]
        if not len(extra):
            return self
        base_cells, n0, k = self.node_cell, len(self.node_cell), len(extra)
        n = n0 + k
        # Node order is raveled-cell order: the new cells are inserted, later base nodes shift.
        base_new = np.arange(n0) + np.searchsorted(extra, base_cells)
        extra_new = np.searchsorted(base_cells, extra) + np.arange(k)
        node_cell = np.empty(n, np.int64)
        node_cell[base_new], node_cell[extra_new] = base_cells, extra
        node_of = np.full(self.node_of.size, -1, np.int64)
        node_of[node_cell] = np.arange(n)
        matrix = self.matrix
        if self._coo_rows is None:
            self._coo_rows = np.repeat(np.arange(n0), np.diff(matrix.indptr))
        rows, cols, weights = base_new[self._coo_rows], base_new[matrix.indices], matrix.data
        # Edges of the new cells: s -> s + d for every direction (targets base or new), and
        # t -> t + d = s from base cells t (new -> new edges come from the first rule).
        shape = np.asarray(self.shape)
        coords = np.stack(np.unravel_index(extra, self.shape), axis=1)  # (k, 3)
        delta_rows, delta_cols, delta_w = [], [], []
        for direction, length in zip(self._directions, self._distances):
            target = coords + direction
            inside = np.all((target >= 0) & (target < shape), axis=1)
            cell = np.ravel_multi_index(tuple(target[inside].T), self.shape)
            keep = node_of[cell] >= 0
            delta_rows.append(extra_new[inside][keep]); delta_cols.append(node_of[cell[keep]])
            delta_w.append(np.full(int(keep.sum()), length))
            source = coords - direction
            inside = np.all((source >= 0) & (source < shape), axis=1)
            cell = np.ravel_multi_index(tuple(source[inside].T), self.shape)
            keep = self.node_of[cell] >= 0  # base cells only
            delta_rows.append(node_of[cell[keep]]); delta_cols.append(extra_new[inside][keep])
            delta_w.append(np.full(int(keep.sum()), length))
        delta_rows, delta_cols, delta_w = (np.concatenate(v) for v in (delta_rows, delta_cols, delta_w))
        order = np.lexsort((delta_cols, delta_rows))
        delta_rows, delta_cols, delta_w = delta_rows[order], delta_cols[order], delta_w[order]
        # Merge into the (row, column)-sorted base entries: the renumbering is monotone, so the base
        # order is unchanged; no entry is duplicated (new sources vs base sources into new targets).
        position = np.searchsorted(rows * n + cols, delta_rows * n + delta_cols)
        rows = np.insert(rows, position, delta_rows)
        cols = np.insert(cols, position, delta_cols)
        weights = np.insert(weights, position, delta_w)
        indptr = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=n))))
        result = object.__new__(GridShortestPaths)
        result.shape, result.node_cell, result.node_of = self.shape, node_cell, node_of
        result.matrix = csr_matrix((weights, cols, indptr), shape=(n, n))
        result._directions, result._distances, result._coo_rows = self._directions, self._distances, None
        return result

    def without_cells(self, cells):
        """This graph with the given cells' nodes isolated (no edge enters or leaves them): the shortest paths of
        ``mask & ~cells``, node order unchanged. Cells outside the graph change nothing. ``excluded`` counts the
        isolated nodes (path_search compiled_local_v1: the local obstacle ledger's hit cells)."""
        from scipy.sparse import diags
        cut = np.unique(np.asarray(cells, np.int64).ravel())
        cut = cut[(cut >= 0) & (cut < self.node_of.size)]
        nodes = self.node_of[cut]
        nodes = nodes[nodes >= 0]
        result = object.__new__(GridShortestPaths)
        result.shape, result.node_cell, result.node_of = self.shape, self.node_cell, self.node_of
        result._directions, result._distances, result._coo_rows = self._directions, self._distances, None
        result.excluded = int(len(nodes))
        if not len(nodes):
            result.matrix = self.matrix
            return result
        keep = np.ones(len(self.node_cell))
        keep[nodes] = 0.
        gate = diags(keep)
        matrix = (gate @ self.matrix @ gate).tocsr()
        matrix.eliminate_zeros()
        result.matrix = matrix
        return result

    @classmethod
    def from_graph(cls, graph):
        """The graph R3CON's update_graph last installed (its previous_traversable_mask)."""
        if graph.previous_traversable_mask is None:
            raise ValueError('navigation graph has no traversable mask yet')
        return cls(np.asarray(graph.previous_traversable_mask).reshape(tuple(int(v) for v in graph.dim)),
                   graph.directions, graph.direction_distances)

    def _node(self, cell):
        cell = np.asarray(cell, int)
        if np.any(cell < 0) or np.any(cell >= self.shape):
            return -1
        return int(self.node_of[np.ravel_multi_index(cell, self.shape)])

    def search(self, start_cell, goal_cells):
        """search_goal's (path_list, travel_distance_list) for cell-index goals."""
        from scipy.sparse.csgraph import dijkstra
        start = self._node(start_cell)
        goals = [self._node(cell) for cell in goal_cells]
        paths, lengths = [], []
        if start < 0:  # R3CON: an untraversable start has no edges; only start == goal is reached
            for cell in goal_cells:
                same = tuple(np.asarray(cell, int)) == tuple(np.asarray(start_cell, int))
                paths.append([tuple(int(v) for v in start_cell)] if same else [])
                lengths.append(0. if same else float('inf'))
            return paths, lengths
        distance, predecessor = dijkstra(self.matrix, directed=True, indices=start, return_predecessors=True)
        for goal in goals:
            if goal < 0 or not np.isfinite(distance[goal]):
                paths.append([])
                lengths.append(float('inf'))
                continue
            chain = [goal]
            while chain[-1] != start:
                chain.append(int(predecessor[chain[-1]]))
            chain.reverse()
            cells = np.stack(np.unravel_index(self.node_cell[chain], self.shape), axis=1)
            paths.append([tuple(int(v) for v in cell) for cell in cells])
            lengths.append(float(distance[goal]))
        return paths, lengths
