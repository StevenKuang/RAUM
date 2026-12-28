"""path_search compiled_local_v1: routes are searched without the local obstacle ledger's current hit cells.

M10b-escape apartment_1 (2026-11-05): the native-map search proposed routes through real surfaces the latest depth saw;
check_route refused every one of them for 53 consecutive decisions."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from raum.planning import goal_actions as ga
from raum.planning.grid_paths import GridShortestPaths
from raum.planning.navigation import initial_native_edges

SIZE = np.array([.2, .2, .2])
DIRECTIONS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
LENGTHS = np.linalg.norm(DIRECTIONS * SIZE, axis=1)


def test_without_cells_is_the_search_of_the_mask_without_them():
    rng = np.random.default_rng(11)
    mask = rng.random((14, 12, 4)) < .75
    base = GridShortestPaths(mask, DIRECTIONS, LENGTHS)
    cut = rng.choice(np.flatnonzero(mask.ravel()), 40, replace=False)
    cut_mask = mask.copy().ravel()
    cut_mask[cut] = False
    reference = GridShortestPaths(cut_mask.reshape(mask.shape), DIRECTIONS, LENGTHS)
    graph = base.without_cells(np.concatenate([cut, np.flatnonzero(~mask.ravel())[:5], [-3, mask.size + 7]]))
    assert graph.excluded == 40 and base.matrix.nnz > graph.matrix.nnz
    free = np.argwhere(cut_mask.reshape(mask.shape))
    goals = [tuple(c) for c in free[::17]] + [tuple(np.unravel_index(cut[0], mask.shape))]
    for start in (tuple(free[0]), tuple(free[len(free) // 2])):
        paths, lengths = graph.search(start, goals)
        _, expected = reference.search(start, goals)
        assert np.allclose(lengths, expected)
        assert lengths[-1] == float('inf') and paths[-1] == []  # a goal inside a hit cell is unreachable
        for path in paths:
            assert not set(map(tuple, path)) & {tuple(np.unravel_index(c, mask.shape)) for c in cut}
    assert base.without_cells([]).excluded == 0


def planner(mask, path_search, ledger):
    graph = SimpleNamespace(directions=DIRECTIONS, direction_distances=LENGTHS, dim=np.array(mask.shape),
                            previous_traversable_mask=None, dense_graph=defaultdict(list))
    initial_native_edges(graph, np.argwhere(mask), mask)
    voxel = SimpleNamespace(graph=graph, dim=np.array(mask.shape), size=SIZE.astype(np.float32),
                            bbox=np.array([[0., 0., 0.], np.array(mask.shape) * SIZE], np.float32))
    p = object.__new__(ga.GoalActionPlanner)
    p.path_search, p._compiled_graph, p._path_batch = path_search, None, None
    p._admission_traversable = mask.ravel()
    p._evidence = SimpleNamespace(voxel_map=voxel)
    p._catalog_phases = SimpleNamespace(annotations={})
    p._native = SimpleNamespace(paths=lambda *_: (_ for _ in ()).throw(AssertionError('compiled search expected')))
    p._local_obstacle_ledger = ledger
    return p


def ledger_with(cells, shape, origin=(0., 0., 0.)):
    return SimpleNamespace(cell_ids=np.asarray(sorted(cells), np.int64),
                           grid=(np.asarray(origin, float), SIZE.copy(), np.asarray(shape, np.int64)))


def test_planner_routes_around_local_hits_and_keeps_the_vehicle_cell():
    # A 9 x 5 x 1 room: the straight route along row y = 2 is blocked by a recent depth surface at x = 4.
    shape = (9, 5, 1)
    mask = np.ones(shape, bool)
    wall = [np.ravel_multi_index((4, y, 0), shape) for y in (1, 2, 3)]
    start_cell = (1, 2, 0)
    current = np.eye(4)
    current[:3, 3] = (np.array(start_cell) + .5) * SIZE
    target = (np.array([7, 2, 0]) + .5) * SIZE
    vehicle = np.ravel_multi_index(start_cell, shape)

    plain = planner(mask, 'compiled_dijkstra_v1', ledger_with(wall + [vehicle], shape))
    (path,), _ = plain._compiled_paths(current, [target])
    assert (4, 2, 0) in path  # the default search ignores the hits: check_route would refuse this route

    local = planner(mask, 'compiled_local_v1', ledger_with(wall + [vehicle], shape))
    (path,), (length,) = local._compiled_paths(current, [target])
    assert path and path[0] == start_cell and np.isfinite(length)
    assert not {(4, 1, 0), (4, 2, 0), (4, 3, 0)} & set(path)  # around the surface, through y = 0 or 4
    note = local._catalog_phases.annotations['local_hit_search']
    assert note == dict(policy='compiled_local_v1', hit_cells=4, excluded=3, grid_match=True)

    # A wall across the whole room: no route, the goal is honestly unreachable.
    closed = planner(mask, 'compiled_local_v1', ledger_with([np.ravel_multi_index((4, y, 0), shape) for y in range(5)], shape))
    (path,), (length,) = closed._compiled_paths(current, [target])
    assert path == [] and length == float('inf')

    # A ledger on another grid changes nothing (annotated).
    shifted = planner(mask, 'compiled_local_v1', ledger_with(wall, shape, origin=(.2, 0., 0.)))
    (path,), _ = shifted._compiled_paths(current, [target])
    assert (4, 2, 0) in path and shifted._catalog_phases.annotations['local_hit_search']['grid_match'] is False

    # No hits yet: the plain compiled search.
    empty = planner(mask, 'compiled_local_v1', SimpleNamespace(cell_ids=np.empty(0, np.int64), grid=None))
    assert empty._compiled_paths(current, [target]) == plain._compiled_paths(current, [target])


def test_compiled_local_is_an_accepted_path_search():
    assert 'compiled_local_v1' in ga.PATH_SEARCHES
