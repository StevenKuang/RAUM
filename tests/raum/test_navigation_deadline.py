"""CPU equivalence against the maintained released class, without CUDA imports."""
import ast
from collections import defaultdict
import hashlib
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from raum.planning import graph_keys, navigation
from raum.planning.grid_setup import declared_grid_header
from raum.planning.metrics import PhaseRecorder


SOURCE = Path(__file__).resolve().parents[2] / 'third_party/r3con/mapping/voxel_map.py'


def native_class(path=SOURCE):
    """Execute only the real class AST; inspect still sees its actual source."""
    tree = ast.parse(path.read_text())
    node = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'VoxelGrpah')
    module = ModuleType('_cpu_graph_' + hashlib.sha256(str(path).encode()).hexdigest())
    module.__file__ = str(path)
    module.__dict__.update(np=np, defaultdict=defaultdict)
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module.VoxelGrpah


def grid(dim=(4, 4, 3), size=(.2, .3, .7)):
    data = declared_grid_header([[0, 0, 0], np.asarray(dim) * size], size)
    header, _, _ = navigation.GridCache().geometry(data)
    table = graph_keys.prepare_graph_key_table(header)
    assert table is not None
    cls = native_class()
    return cls, table


def voxel(graph):
    # VoxelMap.update_graph supplies a boolean planning mask; no CUDA or map
    # implementation is imported to qualify the native graph's exact behavior.
    return SimpleNamespace(graph=graph, update_graph=lambda mask: graph.update_graph(mask))


def same_graph(actual, expected):
    assert type(actual.dense_graph) is type(expected.dense_graph) is defaultdict
    assert actual.dense_graph.default_factory is expected.dense_graph.default_factory is list
    assert list(actual.dense_graph) == list(expected.dense_graph)
    assert list(actual.dense_graph.items()) == list(expected.dense_graph.items())
    for key, edges in actual.dense_graph.items():
        assert all(type(x) is np.int64 for x in key)
        assert all(all(type(x) is np.int64 for x in target) and type(weight) is np.float64
                   for target, weight in edges)
    assert np.array_equal(actual.previous_traversable_mask, expected.previous_traversable_mask)


def test_empty_type_params_only_are_canonicalized(tmp_path):
    cls = native_class()
    source = inspect.getsource(cls)
    assert navigation._published(cls(np.ones(3), (1, 1, 1), np.zeros((1, 3), np.int64)))
    assert navigation._graph_ast_sha256(source) == navigation.NATIVE_GRAPH_AST_SHA256
    generic = source.replace('class VoxelGrpah:', 'class VoxelGrpah[T]:')
    if sys.version_info >= (3, 12):
        assert navigation._graph_ast_sha256(generic) != navigation.NATIVE_GRAPH_AST_SHA256
    else:
        with pytest.raises(SyntaxError):
            navigation._graph_ast_sha256(generic)
    for old, new in [('offsets = [-1, 0, 1]', 'offsets = [-2, 0, 1]'),
                     ('current_traversable_mask.reshape(self.dim)', 'current_traversable_mask.copy().reshape(self.dim)'),
                     ('class VoxelGrpah:', 'class OtherGraph:')]:
        altered = source.replace(old, new)
        assert altered != source
        assert navigation._graph_ast_sha256(altered) != navigation.NATIVE_GRAPH_AST_SHA256
    path = tmp_path / 'mutant.py'
    path.write_text(source.replace('offsets = [-1, 0, 1]', 'offsets = [-2, 0, 1]'))
    changed = native_class(path)(np.ones(3), (2, 2, 2), np.indices((2, 2, 2)).reshape(3, -1).T)
    assert not navigation._published(changed)
    assert not navigation.update_native_graph(voxel(changed), np.ones((2, 2, 2), bool))


@pytest.mark.parametrize('prepared', [False, True])
@pytest.mark.parametrize('pattern', ['empty', 'full', 'isolated', 'disconnected', 'random'])
def test_initial_graph_exact_released_keys_edges_weights_and_order(prepared, pattern):
    cls, table = grid()
    mask = np.zeros(table.dimensions, bool)
    if pattern == 'full':
        mask[:] = True
    elif pattern == 'isolated':
        mask[0, 0, 0] = True
    elif pattern == 'disconnected':
        mask[0, 0, :2] = True
        mask[-1, -1, -1] = True
    elif pattern == 'random':
        mask = np.random.default_rng(71).random(table.dimensions) < .47
    expected = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    expected.update_graph(mask.copy())
    assert navigation.update_native_graph(voxel(actual), mask.copy(), key_table=table if prepared else None)
    same_graph(actual, expected)
    if pattern == 'isolated':
        assert (0, 0, 0) not in actual.dense_graph
    if pattern == 'disconnected':
        assert tuple(np.asarray(table.dimensions) - 1) not in actual.dense_graph


def test_incremental_falls_back_and_retains_released_state():
    cls, table = grid()
    expected = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    mask = np.ones(table.dimensions, bool)
    expected.update_graph(mask.copy())
    assert navigation.update_native_graph(voxel(actual), mask.copy(), key_table=table)
    mask[0, 0, 0] = False
    expected.update_graph(mask.copy())
    assert not navigation.update_native_graph(voxel(actual), mask.copy(), key_table=table)
    same_graph(actual, expected)
    mask[0, 0, 0] = True
    expected.update_graph(mask.copy())
    assert not navigation.update_native_graph(voxel(actual), mask.copy(), key_table=table)
    same_graph(actual, expected)


def test_all_two_cube_masks_match_released_graph():
    cls, table = grid(dim=(2, 2, 2), size=(1., 1., 1.))
    for bits in range(256):
        mask = np.asarray([(bits >> i) & 1 for i in range(8)], bool).reshape(table.dimensions)
        expected = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
        actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
        expected.update_graph(mask.copy())
        assert navigation.update_native_graph(voxel(actual), mask.copy(), key_table=table)
        same_graph(actual, expected)


def test_existing_instance_override_keeps_native_fallback():
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    calls = []
    original = graph._add_edges_bulk
    def custom(centers, mask):
        calls.append(len(centers))
        return original(centers, mask)
    graph._add_edges_bulk = custom
    assert not navigation.update_native_graph(voxel(graph), np.ones(table.dimensions, bool), key_table=table)
    assert calls == [len(table.keys)] and graph._add_edges_bulk is custom


def test_deadline_rejection_does_not_commit_partial_graph_or_leave_override():
    cls, table = grid()
    actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    original = actual.dense_graph
    def check(phase):
        if phase == 'room_native_initial_graph_commit':
            raise TimeoutError('controlled exact graph deadline')
    with pytest.raises(TimeoutError, match='controlled exact graph deadline'):
        navigation.update_native_graph(voxel(actual), np.ones(table.dimensions, bool), check, table)
    assert actual.dense_graph is original and not actual.dense_graph
    assert actual.previous_traversable_mask is None
    assert '_add_edges_bulk' not in actual.__dict__


def test_prepared_table_rejects_changed_current_directions_and_center_order():
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    mask = np.ones(table.dimensions, bool)
    centers = np.argwhere(mask)
    assert not graph_keys.initial_native_edges_prepared(graph, centers[::-1], mask, table)
    graph.directions = graph.directions.copy()
    graph.directions[0, 0] -= 1
    assert not graph_keys.initial_native_edges_prepared(graph, centers, mask, table)
    assert not graph.dense_graph and graph.previous_traversable_mask is None


def test_native_prepare_records_real_subphases_and_current_header():
    # CPU torch is enough for pose conversion. Native module is never imported.
    from raum.planning.room_planner import NativeBoundary
    cls, table = grid()
    header = table.header
    n = len(table.keys)
    native = voxel(cls(header['size'], table.dimensions, header['keys_numeric']))
    native.__dict__.update(voxel_indices=header['keys_numeric'], voxel_centers=header['centers'],
        bbox=np.stack([header['origin'], header['origin'] + np.asarray(table.dimensions) * header['size']]),
        size=header['size'], free_mask=np.ones(n, bool), free_mask_w_margin=np.ones(n, bool),
        occ_mask=np.zeros(n, bool), unexplored_mask=np.zeros(n, bool), frontier_mask=np.zeros(n, bool))
    native.update_graph = lambda robot: native.graph.update_graph(
        (native.free_mask_w_margin + robot).reshape(table.dimensions))
    planner = SimpleNamespace(get_robot_space=lambda _: np.zeros(n, bool),
        fibonaccisphere=SimpleNamespace(points=np.ones((1, 3)), fov_mask=np.ones((1, 1), bool)))
    owner = SimpleNamespace(_evidence=SimpleNamespace(voxel_map=native), _planner=planner,
        _grid_cache=navigation.GridCache(), _catalog_phases=PhaseRecorder(),
        neighbor_policy='canonical_keys_v1', room_runtime_policy='strict_v1')
    result = NativeBoundary().prepare(owner, np.eye(4))
    receipt = owner._catalog_phases.receipt()
    assert list(receipt['phases']) == ['native_prepare_robot_space', 'native_prepare_header_validation',
                                      'native_prepare_graph_update', 'native_prepare_mask_copy']
    assert all(row['completed'] and row['ended_monotonic_s'] >= row['began_monotonic_s']
               for row in receipt['intervals'])
    assert receipt['annotations']['exact_initial_native_graph_v1'] is True
    assert receipt['annotations']['native_prepare_header']['cell_count'] == n
    assert result['keys'] is header['keys_numeric'] and result['free'] is native.free_mask
    # A revised replay may retain immutable geometry but must use fresh masks
    # and a freshly built graph, rather than reuse last catalog's observations.
    native.graph = cls(header['size'], table.dimensions, header['keys_numeric'])
    native.free_mask_w_margin = np.zeros(n, bool)
    native.free_mask_w_margin[:2] = True
    owner._catalog_phases = PhaseRecorder()
    result = NativeBoundary().prepare(owner, np.eye(4))
    assert owner._catalog_phases.annotations['native_key_table_hit'] is True
    assert len(result['graph']) == 2
    assert result['margin'] is native.free_mask_w_margin
