"""Run the native Python edge loop on CPU to check mutable NMS suppression."""
import ast
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch


SOURCE = Path(__file__).resolve().parents[2]/'native/estimator/factor_graph.py'
tree = ast.parse(SOURCE.read_text())
owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'FactorGraph')
namespace = dict(torch=torch, np=np)
exec(compile(ast.Module(body=[node for node in owner.body if isinstance(node, ast.FunctionDef)
    and node.name in ('add_proximity_factors', 'nms_invalidate_')], type_ignores=[]), str(SOURCE), 'exec'), namespace)


def edges(distances, existing=()):
    def distance(ii, jj, **kwargs):
        values = torch.full(ii.shape, 99.)
        for target, value in distances.items():
            values[(ii == 7) & (jj == target)] = value
        return values
    graph = SimpleNamespace(video=SimpleNamespace(counter=SimpleNamespace(value=8), distance=distance),
        device='cpu', max_factors=100,
        ii=torch.tensor([i for i, _ in existing], dtype=torch.long),
        jj=torch.tensor([j for _, j in existing], dtype=torch.long),
        ii_inac=torch.empty(0, dtype=torch.long), jj_inac=torch.empty(0, dtype=torch.long))
    graph.nms_invalidate_ = MethodType(namespace['nms_invalidate_'], graph)
    captured = []
    graph.add_factors = lambda ii, jj, remove: captured.extend(zip(ii.tolist(), jj.tolist()))
    namespace['add_proximity_factors'](graph, t0=7, t1=0, rad=2, nms=2, thresh=16.)
    return set(captured)


LOCAL = {(7, j) for j in (4, 5, 6)} | {(j, 7) for j in (4, 5, 6)}


def test_new_edge_suppresses_later_prefiltered_neighbor():
    assert edges({0: 1., 1: 2.}) == LOCAL | {(7, 0), (0, 7)}


def test_suppressed_edge_does_not_stop_later_unsuppressed_candidate():
    assert edges({0: 1., 1: 2., 3: 3.}) == LOCAL | {(7, 0), (0, 7), (7, 3), (3, 7)}


def test_threshold_is_inclusive_and_forced_local_edges_are_preserved():
    assert edges({0: 16., 1: 17.}) == LOCAL | {(7, 0), (0, 7)}
    assert edges({}) == LOCAL


def test_existing_edge_suppression_is_preserved():
    assert edges({0: 1., 1: 2., 3: 3.}, existing=[(7, 0)]) == LOCAL | {(7, 3), (3, 7)}
