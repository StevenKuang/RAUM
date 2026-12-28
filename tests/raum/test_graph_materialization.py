"""Exact graph object/order contracts and cancellation beyond one materialized row."""
from dataclasses import replace

import numpy as np
import pytest

from raum.planning import graph_keys, navigation
from test_navigation_deadline import grid, same_graph, voxel


def test_thin_boundary_graph_preserves_native_types_bytes_and_discovery_order():
    cls, table = grid(dim=(1, 7, 5), size=(.1, .2, .3))
    mask = np.zeros(table.dimensions, bool)
    mask[0, :3, :3] = True
    mask[0, 5:, 3:] = True
    mask[0, 0, 4] = True  # isolated occupied planning vertex must stay omitted
    expected = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    expected.update_graph(mask.copy())
    assert navigation.update_native_graph(voxel(actual), mask.copy(), key_table=table)
    same_graph(actual, expected)
    assert (0, 0, 4) not in actual.dense_graph
    # Tuple/np scalar types and IEEE bytes remain observable downstream contracts.
    for (key_a, edges_a), (key_b, edges_b) in zip(actual.dense_graph.items(), expected.dense_graph.items()):
        assert type(key_a) is type(key_b) is tuple
        assert [type(x) for x in key_a] == [np.int64]*3
        assert type(edges_a) is type(edges_b) is list
        for edge_a, edge_b in zip(edges_a, edges_b):
            assert type(edge_a) is type(edge_b) is tuple
            assert type(edge_a[1]) is type(edge_b[1]) is np.float64
            assert edge_a[1].tobytes() == edge_b[1].tobytes()


def test_cancellation_after_multiple_materialization_rows_is_atomic():
    cls, table = grid(dim=(12, 12, 5), size=(.1, .1, .1))
    actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    original_pointer = actual.dense_graph
    checks = []
    def check(phase):
        checks.append(phase)
        if phase == 'room_native_initial_graph_rows' and checks.count(phase) == 2:
            raise TimeoutError('cancel after first 256 source rows')
    with pytest.raises(TimeoutError, match='first 256'):
        navigation.update_native_graph(voxel(actual), np.ones(table.dimensions, bool), check, table)
    assert actual.dense_graph is original_pointer and not actual.dense_graph
    assert actual.previous_traversable_mask is None
    assert '_add_edges_bulk' not in actual.__dict__
    assert 'room_native_initial_graph_commit' not in checks


def test_forged_table_is_rejected_without_mutating_native_graph():
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    mask = np.ones(table.dimensions, bool)
    forged = replace(table, native_keys=tuple(reversed(table.native_keys)))
    before = graph.dense_graph
    assert not graph_keys.initial_native_edges_prepared(graph, np.argwhere(mask), mask, forged)
    assert graph.dense_graph is before and not before
    assert graph.previous_traversable_mask is None
    # The caller still executes its original guarded fallback, with exact math.
    expected = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    expected.update_graph(mask.copy())
    assert navigation.update_native_graph(voxel(graph), mask.copy(), key_table=forged)
    same_graph(graph, expected)


def test_bad_weight_representation_retains_original_graph_and_cancellation_interface():
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    graph.direction_distances = graph.direction_distances.astype(np.float32)
    mask = np.ones(table.dimensions, bool)
    original = graph.dense_graph
    checks = []
    assert not graph_keys.initial_native_edges_prepared(graph, np.argwhere(mask), mask, table, checks.append)
    assert graph.dense_graph is original and not original
    assert checks == ['room_native_initial_graph_entry']


def test_multi_batch_sparse_rows_preserve_order_and_subsequent_native_updates():
    cls, table = grid(dim=(18, 9, 4), size=(.1, .2, .3))
    mask = np.zeros(table.dimensions, bool)
    mask[:12] = np.random.default_rng(47).random((12, 9, 4)) < .83
    mask[16, 8, 3] = True  # degree-zero source after the first full batch
    assert np.count_nonzero(mask) > 256
    expected = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    expected.update_graph(mask.copy())
    assert navigation.update_native_graph(voxel(actual), mask.copy(), key_table=table)
    same_graph(actual, expected)
    assert (16, 8, 3) not in actual.dense_graph
    # A does not own incremental updates; native removal/addition still follows.
    changed = mask.copy()
    changed[0, 0, 0] = not changed[0, 0, 0]
    changed[10, 5, 2] = not changed[10, 5, 2]
    expected.update_graph(changed.copy())
    assert not navigation.update_native_graph(voxel(actual), changed.copy(), key_table=table)
    same_graph(actual, expected)


@pytest.mark.parametrize('phase', ['room_native_initial_graph_batch_prepare',
                                    'room_native_initial_graph_batch_ready'])
def test_cancel_around_vectorized_degree_preparation_retains_original_state(phase):
    cls, table = grid(dim=(12, 12, 5), size=(.1, .1, .1))
    actual = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    original = actual.dense_graph
    def check(current):
        if current == phase:
            raise TimeoutError('cancel bounded batch preparation')
    with pytest.raises(TimeoutError, match='batch preparation'):
        navigation.update_native_graph(voxel(actual), np.ones(table.dimensions, bool), check, table)
    assert actual.dense_graph is original and not original
    assert actual.previous_traversable_mask is None
    assert '_add_edges_bulk' not in actual.__dict__
