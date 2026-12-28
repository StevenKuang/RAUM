"""compiled_dijkstra_v1: the same graph and path lengths as R3CON's search_goal, one search for all goals."""
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning import goal_actions as ga
from raum.planning.grid_paths import GridShortestPaths
from raum.planning.navigation import initial_native_edges

ROOT = Path(__file__).resolve().parents[2]
SIZE = np.array([.2, .2, .2])
# R3CON VoxelGrpah's 26 directions and their lengths (mapping/voxel_map.py), without importing R3CON here.
DIRECTIONS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
LENGTHS = np.linalg.norm(DIRECTIONS * SIZE, axis=1)

# R3CON's A* in a separate interpreter (its top-level packages stay out of this test process).
REFERENCE = r'''
import contextlib, importlib.util, io, json, sys
from collections import defaultdict
from types import SimpleNamespace
import numpy as np, torch
sys.path.insert(0, sys.argv[1] + '/third_party/r3con'); sys.path.insert(0, sys.argv[1] + '/src')
# R3CON's PathPlanner (planning/utils.py) by file: its package __init__ and mapping/ (LPIPS on CUDA) stay unloaded.
spec = importlib.util.spec_from_file_location('r3con_planning_utils', sys.argv[1] + '/third_party/r3con/planning/utils.py')
r3con = importlib.util.module_from_spec(spec); spec.loader.exec_module(r3con)
from raum.planning.navigation import initial_native_edges  # R3CON's initial graph math (AST-pinned)
case = json.loads(sys.stdin.read())
mask = np.array(case['mask'], bool); size = np.array([.2, .2, .2]); dim = np.array(mask.shape)
directions = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
graph = SimpleNamespace(directions=directions, direction_distances=np.linalg.norm(directions * size, axis=1), dim=dim,
                        previous_traversable_mask=None, dense_graph=defaultdict(list))
initial_native_edges(graph, np.argwhere(mask), mask)
centres = (np.stack(np.meshgrid(*[np.arange(n) for n in dim], indexing='ij'), -1) + .5) * size
voxel = SimpleNamespace(graph=graph, size=torch.tensor(size, dtype=torch.float32), dim=torch.tensor(dim),
    bbox=torch.tensor([[0., 0., 0.], (dim * size).tolist()], dtype=torch.float32),
    voxel_centers=torch.tensor(centres.reshape(-1, 3), dtype=torch.float32))
with contextlib.redirect_stdout(io.StringIO()):
    paths, lengths = r3con.PathPlanner().search_goal((np.array(case['start']) + .5) * size, (np.array(case['goals']) + .5) * size, voxel)
print(json.dumps(dict(edges=sum(len(r) for r in graph.dense_graph.values()), nodes=len(graph.dense_graph),
    lengths=[None if not np.isfinite(l) else float(l) for l in lengths], ends=[list(map(int, p[-1])) if p else None for p in paths])))
'''


def reference(mask, start, goals):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    case = json.dumps(dict(mask=mask.astype(int).tolist(), start=[int(v) for v in start], goals=[[int(v) for v in g] for g in goals]))
    out = subprocess.run([sys.executable, '-c', REFERENCE, str(ROOT)], input=case, capture_output=True, text=True,
                         env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize('seed', [0, 1])
def test_same_graph_and_lengths_as_r3con_a_star(seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((18, 16, 5)) < .6
    cells = np.argwhere(mask)
    start, *goals = cells[rng.choice(len(cells), 6, replace=False)]
    goals.append(np.array([0, 0, 0]) if not mask[0, 0, 0] else cells[0])  # possibly untraversable goal
    ref = reference(mask, start, goals)
    compiled = GridShortestPaths(mask, DIRECTIONS, LENGTHS)
    assert compiled.matrix.nnz == ref['edges']
    assert int((compiled.matrix.getnnz(axis=1) > 0).sum()) == ref['nodes']
    paths, lengths = compiled.search(tuple(start), [tuple(g) for g in goals])
    assert [None if not np.isfinite(l) else pytest.approx(l, abs=1e-5) for l in lengths] == ref['lengths']
    for path, end in zip(paths, ref['ends']):
        assert bool(path) == (end is not None)
        if path:
            assert path[0] == tuple(start) and list(path[-1]) == end
            steps = np.abs(np.diff(np.array(path), axis=0))
            assert steps.max() == 1 and np.all(steps.sum(1) >= 1) and all(mask[c] for c in path)


def test_untraversable_start_reaches_only_itself():
    mask = np.ones((5, 5, 3), bool)
    mask[2, 2, 1] = False
    paths, lengths = GridShortestPaths(mask, DIRECTIONS, LENGTHS).search((2, 2, 1), [(0, 0, 0), (2, 2, 1)])
    assert paths == [[], [(2, 2, 1)]] and lengths == [float('inf'), 0.]


def test_planner_uses_the_request_mask_and_falls_back_on_a_different_graph():
    rng = np.random.default_rng(3)
    mask = rng.random((16, 16, 5)) < .7
    graph = SimpleNamespace(directions=DIRECTIONS, direction_distances=LENGTHS, dim=np.array(mask.shape),
                            previous_traversable_mask=None, dense_graph=defaultdict(list))
    initial_native_edges(graph, np.argwhere(mask), mask)
    voxel = SimpleNamespace(graph=graph, dim=np.array(mask.shape), size=SIZE.astype(np.float32),
                            bbox=np.array([[0., 0., 0.], np.array(mask.shape) * SIZE], np.float32))
    p = object.__new__(ga.GoalActionPlanner)
    p.path_search, p._compiled_graph, p._path_batch = 'compiled_dijkstra_v1', None, None
    p._admission_traversable = mask.ravel()
    p._evidence = SimpleNamespace(voxel_map=voxel)
    p._catalog_phases = SimpleNamespace(annotations={})
    calls = []
    p._native = SimpleNamespace(paths=lambda owner, current, xyz: calls.append(1) or ([[]], [float('inf')]))
    cells = np.argwhere(mask)
    current = np.eye(4)
    current[:3, 3] = (cells[0] + .5) * SIZE
    paths, _ = p._compiled_paths(current, [(cells[-1] + .5) * SIZE])
    assert not calls and paths[0] and paths[0][0] == tuple(cells[0])
    # A request mask that is not the installed native graph: the native search answers.
    p._admission_traversable = (mask & (rng.random(mask.shape) < .5)).ravel()
    p._compiled_paths(current, [(cells[-1] + .5) * SIZE])
    assert calls and 'compiled_path_graph_mismatch' in p._catalog_phases.annotations
    with pytest.raises(ValueError, match='path_search must be one of'):
        ga.GoalActionPlanner(path_search='astar_gpu')
