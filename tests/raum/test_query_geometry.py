"""CPU geometric-domain contracts; actual offender NPZ SHA d8ef9135dd3d55fe342648d0d0257f6716f169d2c4c299f971285ff67e0a13c6.

The captured point24589/history31 constants below require no external Data files.
Native Python formulas execute without importing CUDA modules or constructors.
"""
import ast
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from raum.planning.metrics import angular_fields, query_components

EPS = torch.finfo(torch.float32).eps
DELTA = 8 * EPS


@pytest.fixture(scope='module')
def native_query():
    path = Path(__file__).resolve().parents[2] / 'third_party/r3con/mapping/renderability.py'
    owner = next(n for n in ast.parse(path.read_text()).body
                 if isinstance(n, ast.ClassDef) and n.name == 'PointMetrics')
    methods = [n for n in owner.body if isinstance(n, ast.FunctionDef)
               and n.name in ('query', 'compute_final_score')]
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
    def query(metric, data):
        metric.compute_final_score = MethodType(namespace['compute_final_score'], metric)
        return namespace['query'](metric, data)
    return query


def operands(inside=False):
    points, u, v = [torch.zeros((64, 3)) for _ in range(3)]
    points[31] = torch.tensor([.5407730937004089, .8410234451293945, .01562500186264515])
    points[32] = -points[31]
    u[31] = torch.tensor([-.008450612425804138, -.013142597861588001, .9998779296875])
    v[31] = torch.tensor([.8411261439323425, -.5408390760421753, 0.])
    keys = torch.full((1, 32), -1, dtype=torch.long)
    keys[0, 0] = 31
    if inside:
        keys[0, 1] = 32
    metric = SimpleNamespace(counts=torch.ones(1), color_M2=torch.zeros((1, 3, 3)),
        min_dists=torch.tensor([2.]), physical_scale=.0012990381041569497,
        keys_exist=keys, fibonacci_sphere=SimpleNamespace(points=points, u=u, v=v))
    data = dict(hidden_points=torch.zeros(1, dtype=torch.long),
        normaliz_ray_points=torch.tensor([[0., 1., 0.]]), dist_points=torch.ones(1))
    return metric, data


def assert_rejected(result):
    assert result['geometry_known'].tolist() == [True]
    assert torch.isnan(result['geometric_deficit']).all()
    with pytest.raises(ValueError, match='known geometric deficits'):
        angular_fields(1, np.array([0]), np.array([0]), result['geometric_deficit'].numpy(),
            result['geometry_known'].numpy(), np.array([], dtype=int), np.ones(1), np.ones(1, bool))


def test_real_offender_changes_only_independent_geometric_value(native_query):
    metric, data = operands()
    metric.min_dists[:] = 1.703437089920044
    data['dist_points'][:] = .8529143929481506
    data['normaliz_ray_points'][:] = torch.tensor([.5405380725860596, .8411759734153748, .015546179376542568])
    result = query_components(metric, data)
    assert not result['inside_history'].item()
    assert result['angle_cosine_raw'].item() == 1 + EPS
    assert result['angle_support'].item() == 1 + 2 * EPS
    assert result['distance_score'].item() == .49929797649383545
    assert result['recomposed_query'].item() == 1 + 3 * EPS
    assert torch.equal(native_query(metric, data), result['recomposed_query'])
    assert result['geometry_known'].tolist() == [True]
    assert result['geometric_deficit'].item() == 0.


@pytest.mark.parametrize('inside', [False, True])
@pytest.mark.parametrize('distance,minimum', [(0., 0.), (0., .0005), (.0012990381041569497, .0012990381041569497), (1., 2.), (2., 2.), (4., 2.)])
def test_legal_domain_preserves_original_bytes(inside, distance, minimum, native_query):
    metric, data = operands(inside)
    metric.min_dists[:] = minimum
    data['dist_points'][:] = distance
    result = query_components(metric, data)
    assert result['inside_history'].item() == inside
    angle, score = result['angle_support'], result['distance_score']
    original = 1 - angle * (1 - score) ** (1 - angle)
    assert result['geometric_deficit'].numpy().tobytes() == original.numpy().tobytes()
    assert torch.equal(native_query(metric, data), result['recomposed_query'])


@pytest.mark.parametrize('overshoot,corrected', [(0., True), (EPS, True), (DELTA, True), (DELTA + EPS, False)])
def test_pre_square_roundoff_bound_is_inclusive(overshoot, corrected):
    metric, data = operands()
    metric.fibonacci_sphere.points[31] = torch.tensor([1., 0., 0.])
    data['normaliz_ray_points'][:] = torch.tensor([1 + overshoot, 0., 0.])
    result = query_components(metric, data)
    if corrected:
        assert result['geometric_deficit'].item() == 0.
    else:
        assert_rejected(result)


@pytest.mark.parametrize('bad_norm', ['query', 'best_history'])
def test_small_cosine_overshoot_does_not_admit_nonunit_vectors(bad_norm):
    metric, data = operands()
    query, history = ((2., (1 + EPS) / 2) if bad_norm == 'query' else ((1 + EPS) / 2, 2.))
    data['normaliz_ray_points'][:] = torch.tensor([query, 0., 0.])
    metric.fibonacci_sphere.points[31] = torch.tensor([history, 0., 0.])
    result = query_components(metric, data)
    assert result['angle_cosine_raw'].item() == 1 + EPS
    assert_rejected(result)


def test_cosine_bound_is_required_even_when_both_norms_qualify():
    metric, data = operands()
    metric.fibonacci_sphere.points[31] = torch.tensor([1 + DELTA, 0., 0.])
    data['normaliz_ray_points'][:] = torch.tensor([1 + DELTA, 0., 0.])
    result = query_components(metric, data)
    assert result['angle_cosine_raw'].item() > 1 + DELTA
    assert_rejected(result)


def test_only_best_history_norm_qualifies_the_roundoff_correction():
    metric, data = operands(inside=True)
    metric.fibonacci_sphere.points[31] = torch.tensor([1., 0., 0.])
    metric.fibonacci_sphere.points[32] = torch.tensor([0., 10., 0.])
    data['normaliz_ray_points'][:] = torch.tensor([1 + EPS, 0., 0.])
    result = query_components(metric, data)
    assert result['angle_cosine_raw'].item() == 1 + EPS
    assert result['geometric_deficit'].item() == 0.


def test_norm_qualification_does_not_redefine_cosine_below_one():
    metric, data = operands()
    metric.fibonacci_sphere.points[31] = torch.tensor([.25, 0., 0.])
    data['normaliz_ray_points'][:] = torch.tensor([2., 0., 0.])
    result = query_components(metric, data)
    angle, score = result['angle_support'], result['distance_score']
    original = 1 - angle * (1 - score) ** (1 - angle)
    assert torch.equal(result['geometric_deficit'], original)


@pytest.mark.parametrize('target', ['distance', 'minimum', 'query', 'history'])
@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_known_nonfinite_operands_remain_rejected(target, value):
    metric, data = operands()
    if target == 'distance': data['dist_points'][:] = value
    elif target == 'minimum': metric.min_dists[:] = value
    elif target == 'query': data['normaliz_ray_points'][0, 0] = value
    else: metric.fibonacci_sphere.points[31, 0] = value
    assert_rejected(query_components(metric, data))


@pytest.mark.parametrize('target', ['distance', 'minimum'])
def test_illegal_known_distance_is_not_hidden_by_small_minimum(target):
    metric, data = operands()
    metric.min_dists[:] = .0001
    if target == 'distance': data['dist_points'][:] = -1.
    else: metric.min_dists[:] = -1.
    result = query_components(metric, data)
    assert result['distance_score'].item() == 0.  # Original native branch is retained.
    assert_rejected(result)


def test_unknown_is_never_promoted_to_known_or_finite():
    metric, data = operands()
    metric.counts.zero_()
    metric.keys_exist.fill_(-1)
    metric.min_dists.fill_(float('inf'))
    result = query_components(metric, data)
    assert result['geometry_known'].tolist() == [False]
    assert torch.isnan(result['geometric_deficit']).all()
    assert result['recomposed_query'].item() == 0.
