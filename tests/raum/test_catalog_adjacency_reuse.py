"""Same-call native adjacency proof: exact equivalence, mutation and cancellation."""
from collections import deque
from dataclasses import replace
import threading

import numpy as np
import pytest

from raum.planning import graph_keys, navigation, regions
from raum.planning.room_planner import _native_neighbors, NativeBoundary, observed_navigation
from raum.planning.metrics import PhaseRecorder
from test_navigation_deadline import grid, voxel
from test_margin_reuse import native, owner


def prepared(dim=(5, 5, 3), *, sealed=False):
    cls, table = grid(dim=dim, size=(.1, .2, .3))
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    mask = np.ones(table.dimensions, bool)
    captured = []
    options = {}
    if sealed:
        observed = np.ones(len(table.keys), bool)
        observed[0] = observed[-1] = False
        options['observed_margin_mask'] = observed
    assert navigation.update_native_graph(voxel(graph), mask, key_table=table,
        adjacency_capture=captured.append, **options)
    assert len(captured) == 1
    return graph, table, captured[0]


def nav_for(graph, table, proof=None):
    margin = np.ones(len(table.keys), bool)
    margin[0] = margin[-1] = False  # Native control adjacency is not observed evidence.
    return dict(keys=table.keys, lookup=table.lookup, grid_header=table.header,
                graph=graph.dense_graph, margin=margin, adjacency_proof=proof)


def test_reused_adjacency_exact_original_parser_and_current_margin():
    graph, table, proof = prepared()
    expected = navigation.catalog_adjacency(nav_for(graph, table), _native_neighbors)
    current = nav_for(graph, table, proof)
    calls = []
    def parser(*args):
        calls.append(True)
        return _native_neighbors(*args)
    actual = navigation.catalog_adjacency(current, parser)
    assert current['adjacency_proof_reused'] and not calls
    assert actual.nodes == expected.nodes and actual.symmetric == expected.symmetric
    assert list(actual.neighbors.items()) == list(expected.neighbors.items())
    assert table.keys[0] not in actual.nodes
    assert all(table.keys[0] not in targets for targets in actual.neighbors.values())
    # A consumed receipt cannot be reused in another catalog, even unchanged.
    another = nav_for(graph, table, proof)
    navigation.catalog_adjacency(another, parser)
    assert not another['adjacency_proof_reused'] and calls


@pytest.mark.parametrize('change', ['append', 'replace_row', 'reverse_edges', 'replace_equal_edge',
                                    'equal_but_types_changed', 'key_order', 'mapping', 'stale_header', 'forged'])
@pytest.mark.parametrize('sealed', [False, True])
def test_changed_graph_or_proof_uses_original_parser(change, sealed):
    graph, table, proof = prepared(sealed=sealed)
    current = nav_for(graph, table, proof)
    key = next(key for key, row in graph.dense_graph.items() if len(row) > 1)
    row = graph.dense_graph[key]
    if change == 'append': row.append(row[0])
    if change == 'replace_row': graph.dense_graph[key] = row.copy()
    if change == 'reverse_edges': row.reverse()
    if change == 'replace_equal_edge': row[0] = (row[0][0], row[0][1])
    if change == 'equal_but_types_changed': row[0] = (tuple(int(x) for x in row[0][0]), float(row[0][1]))
    if change == 'key_order': graph.dense_graph[key] = graph.dense_graph.pop(key)
    if change == 'mapping': current['graph'] = graph.dense_graph.copy()
    if change == 'stale_header':
        _, another = grid(dim=(5, 5, 3), size=(.1, .2, .3))
        current.update(keys=another.keys, lookup=another.lookup, grid_header=another.header)
    if change == 'forged': current['adjacency_proof'] = replace(proof)
    expected_nav = dict(current, adjacency_proof=None)
    expected = navigation.catalog_adjacency(expected_nav, _native_neighbors)
    calls = []
    def parser(*args):
        calls.append(True)
        return _native_neighbors(*args)
    actual = navigation.catalog_adjacency(current, parser)
    assert calls and not current['adjacency_proof_reused']
    assert actual.nodes == expected.nodes and actual.symmetric == expected.symmetric
    assert dict(actual.neighbors) == dict(expected.neighbors)


def test_owner_field_rewrite_does_not_forge_same_call_proof():
    result = []
    thread = threading.Thread(target=lambda: result.append(prepared()))
    thread.start()
    thread.join(timeout=2.)
    assert not thread.is_alive() and len(result) == 1
    graph, table, proof = result[0]
    # This bypasses frozen dataclass syntax, but cannot change its private seal.
    object.__setattr__(proof, 'owner_thread', threading.get_ident())
    current = nav_for(graph, table, proof)
    navigation.catalog_adjacency(current, _native_neighbors)
    assert not current['adjacency_proof_reused']


@pytest.mark.parametrize('cancel_phase', ['room_catalog_adjacency_proof_rows',
                                          'room_catalog_symmetry', 'room_catalog_adjacency_commit'])
def test_cancel_during_consume_symmetry_or_commit_publishes_no_adjacency(cancel_phase):
    graph, table, proof = prepared()
    before = graph.dense_graph
    current = nav_for(graph, table, proof)
    def check(phase):
        if phase == cancel_phase:
            raise TimeoutError('cancel catalog adjacency')
    with pytest.raises(TimeoutError, match='catalog adjacency'):
        navigation.catalog_adjacency(current, _native_neighbors, check)
    assert 'catalog_adjacency' not in current
    assert graph.dense_graph is before


def test_cancel_mint_does_not_commit_graph_or_publish_proof():
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    before, captured = graph.dense_graph, []
    def check(phase):
        if phase == 'room_native_adjacency_capture_rows':
            raise TimeoutError('cancel proof mint')
    with pytest.raises(TimeoutError, match='proof mint'):
        navigation.update_native_graph(voxel(graph), np.ones(table.dimensions, bool), check,
            key_table=table, adjacency_capture=captured.append)
    assert graph.dense_graph is before and not before and not captured
    assert graph.previous_traversable_mask is None
    assert '_add_edges_bulk' not in vars(graph)


def test_native_prepare_carries_proof_without_caching_it_on_graph(native):
    _, make = native
    actual = make()
    current = owner(actual)
    data = NativeBoundary().prepare(current, np.eye(4))
    assert data['adjacency_proof'] is not None
    assert data['adjacency_proof'].catalog is not None
    nav = observed_navigation(data, current._grid_cache)
    actual_adjacency = navigation.catalog_adjacency(nav, _native_neighbors)
    assert actual_adjacency is data['adjacency_proof'].catalog
    assert nav['adjacency_proof_reused']
    assert not any('proof' in key for key in vars(actual.graph))
    # A later incremental preparation cannot inherit the previous call's proof.
    current._catalog_phases = PhaseRecorder()
    later = NativeBoundary().prepare(current, np.eye(4))
    assert later['adjacency_proof'] is None


def test_sealed_observed_adjacency_is_exact_immutable_and_skips_duplicate_edge_loops():
    graph, table, proof = prepared(sealed=True)
    expected = navigation.catalog_adjacency(nav_for(graph, table), _native_neighbors)
    current = nav_for(graph, table, proof)
    phases = []
    def forbidden_parser(*args):
        pytest.fail('A fully authenticated observed adjacency needs no parser')
    actual = navigation.catalog_adjacency(current, forbidden_parser, phases.append)
    assert actual is proof.catalog
    assert actual.nodes == expected.nodes and actual.symmetric == expected.symmetric
    assert list(actual.neighbors.items()) == list(expected.neighbors.items())
    assert all(record[-1] is None for record in proof.rows), 'Do not also build legacy neighbor tuples'
    assert 'room_catalog_adjacency_proof_rows' in phases
    assert 'room_catalog_adjacency' not in phases and 'room_catalog_symmetry' not in phases
    with pytest.raises(TypeError): actual.neighbors[next(iter(actual.nodes))] = frozenset()
    with pytest.raises(AttributeError): actual.nodes = frozenset()
    # Single-use even when the old native graph remains identical.
    calls = []
    navigation.catalog_adjacency(nav_for(graph, table, proof), lambda *a: calls.append(1) or _native_neighbors(*a))
    assert calls


@pytest.mark.parametrize('change', ['margin', 'catalog', 'nodes', 'neighbors', 'symmetric'])
def test_changed_observed_nodes_or_sealed_catalog_uses_current_full_parser(change):
    graph, table, proof = prepared(sealed=True)
    current = nav_for(graph, table, proof)
    if change == 'margin': current['margin'][1] = False
    if change == 'catalog': object.__setattr__(proof, 'catalog', replace_catalog(proof.catalog))
    if change == 'nodes': object.__setattr__(proof.catalog, 'nodes', frozenset(set(proof.catalog.nodes)))
    if change == 'neighbors': object.__setattr__(proof.catalog, 'neighbors', replace_catalog(proof.catalog).neighbors)
    if change == 'symmetric': object.__setattr__(proof.catalog, 'symmetric', False)
    expected = navigation.catalog_adjacency(dict(current, adjacency_proof=None), _native_neighbors)
    calls = []
    actual = navigation.catalog_adjacency(current, lambda *a: calls.append(1) or _native_neighbors(*a))
    assert calls and not current['adjacency_proof_reused']
    assert actual.nodes == expected.nodes and dict(actual.neighbors) == dict(expected.neighbors)


def replace_catalog(value):
    return regions._CatalogAdjacency(value.nodes, value.neighbors, value.symmetric)


def test_sealed_catalog_from_another_owner_thread_cannot_be_consumed():
    result = []
    thread = threading.Thread(target=lambda: result.append(prepared(sealed=True)))
    thread.start(); thread.join(timeout=2.)
    assert not thread.is_alive()
    graph, table, proof = result[0]
    nav = nav_for(graph, table, proof)
    navigation.catalog_adjacency(nav, _native_neighbors)
    assert not nav['adjacency_proof_reused']


@pytest.mark.parametrize('phase', ['room_catalog_adjacency_proof_rows',
    'room_catalog_adjacency_proof_complete', 'room_catalog_adjacency_commit'])
def test_sealed_catalog_cancel_never_commits_or_reuses_consumed_proof(phase):
    graph, table, proof = prepared(sealed=True)
    nav = nav_for(graph, table, proof)
    def check(current):
        if current == phase: raise TimeoutError('cancel sealed consume')
    with pytest.raises(TimeoutError, match='sealed consume'):
        navigation.catalog_adjacency(nav, _native_neighbors, check)
    assert 'catalog_adjacency' not in nav
    calls = []
    retry = nav_for(graph, table, proof)
    navigation.catalog_adjacency(retry, lambda *a: calls.append(1) or _native_neighbors(*a))
    assert calls and not retry['adjacency_proof_reused']


@pytest.mark.parametrize('phase', ['room_native_initial_graph_rows',
    'room_native_adjacency_capture_rows', 'room_native_initial_graph_commit'])
def test_sealed_catalog_mint_cancel_keeps_graph_and_proof_unpublished(phase):
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    before, captured = graph.dense_graph, []
    def check(current):
        if current == phase: raise TimeoutError('cancel sealed mint')
    with pytest.raises(TimeoutError, match='sealed mint'):
        navigation.update_native_graph(voxel(graph), np.ones(table.dimensions, bool), check,
            key_table=table, adjacency_capture=captured.append,
            observed_margin_mask=np.ones(len(table.keys), bool))
    assert graph.dense_graph is before and not before and not captured
    assert graph.previous_traversable_mask is None and '_add_edges_bulk' not in vars(graph)


def test_observed_mask_is_owned_before_native_capture_callbacks():
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    observed = np.ones(len(table.keys), bool)
    original = observed.copy()
    captured = []
    def check(phase):
        if phase == 'room_native_initial_graph_batch_prepare': observed[:] = False
    navigation.update_native_graph(voxel(graph), np.ones(table.dimensions, bool), check,
        key_table=table, adjacency_capture=captured.append, observed_margin_mask=observed)
    nav = nav_for(graph, table, captured[0]); nav['margin'] = original
    assert navigation.catalog_adjacency(nav, _native_neighbors) is captured[0].catalog
    assert not observed.any() and len(captured[0].catalog.nodes) == len(table.keys)


@pytest.mark.parametrize('layout', ['empty_observed', 'isolated', 'interior_holes'])
def test_sealed_observed_subset_matches_original_with_empty_or_disconnected_graph(layout):
    cls, table = grid()
    graph = cls(table.header['size'], table.dimensions, table.header['keys_numeric'])
    planning = np.ones(table.dimensions, bool)
    observed = np.ones(len(table.keys), bool)
    if layout == 'empty_observed': observed[:] = False
    if layout == 'isolated':
        planning[:] = False; planning[0, 0, 0] = planning[-1, -1, -1] = True
        observed = planning.reshape(-1).copy()
    if layout == 'interior_holes': observed[::3] = False
    captured = []
    navigation.update_native_graph(voxel(graph), planning, key_table=table,
        adjacency_capture=captured.append, observed_margin_mask=observed)
    nav = nav_for(graph, table, captured[0])
    nav['margin'] = observed & np.array([key in graph.dense_graph for key in table.keys])
    expected = navigation.catalog_adjacency(dict(nav, adjacency_proof=None), _native_neighbors)
    actual = navigation.catalog_adjacency(nav, _native_neighbors)
    assert actual is captured[0].catalog and actual.nodes == expected.nodes
    assert dict(actual.neighbors) == dict(expected.neighbors) and actual.symmetric == expected.symmetric


def test_components_cancel_is_cooperative_and_retains_input():
    nodes = {(i, 0, 0) for i in range(700)}
    adjacency = {key: frozenset({(key[0]-1, 0, 0), (key[0]+1, 0, 0)}) & nodes for key in nodes}
    original = nodes.copy()
    seen = []
    def check(phase):
        seen.append(phase)
        if phase == 'room_components_rows' and seen.count(phase) == 2:
            raise TimeoutError('cancel component traversal')
    with pytest.raises(TimeoutError, match='component traversal'):
        regions._components(nodes, adjacency, check)
    assert nodes == original
    assert regions._components(nodes, adjacency) == [nodes]


def test_region_assignment_checks_dequeues_with_nonmultiple_initial_label_count(monkeypatch):
    # Two wide cores contain 432 already-labelled cells, followed by a long
    # assignment queue. A label-count modulo check can skip this entry entirely.
    free = {(x, y, z) for start in (0, 10) for x in range(start, start+8)
            for y in range(8) for z in range(8)}
    free.update({(8, 3, 3), (9, 3, 3)})
    pops = [0]
    class CountingDeque(deque):
        def popleft(self):
            pops[0] += 1
            return super().popleft()
    monkeypatch.setattr(regions, 'deque', CountingDeque)
    last_components_end = [None]
    def check(phase):
        if phase == 'room_components_complete':
            last_components_end[0] = pops[0]
        if phase == 'room_region_assignment_rows':
            assert pops[0] == last_components_end[0]
            raise TimeoutError('check before first assignment dequeue')
    with pytest.raises(TimeoutError, match='first assignment dequeue'):
        regions.partition_free_cells(free, check=check)
