"""Loop-speed pass (2026-11-03), section C: bit-identical planning outputs.

Every reference below is the code these items replaced, kept verbatim so the new
paths are compared against it on random inputs: C1 component reachability, C2
column support minimum, C5 region freshness hoist, C6 dedup prefilter / shared
region index / ledger flag, C3 adapter CPU centres and C4 cached padded stack.
"""
from collections import deque
import copy
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning import graph_keys, navigation, regions
from raum.planning import room_planner as rp
from raum.planning import evidence as ev
from raum.planning.grid_setup import canonical_native_neighbors
from raum.planning.gaussian_surface import (GaussianSurfaceAdapter, GaussianCamera,
    padded_render_inputs, padded_render_arrays, validate_surface_arrays)
from test_navigation_deadline import native_class
from test_margin_reuse import native  # noqa: F401  (fixture)

OFFSETS26 = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]


# --------------------------------------------------------------------------------------
# References: the previous implementations, verbatim.
# --------------------------------------------------------------------------------------

def _reachable_keys_reference(nav, current):
    lookup, graph = nav["lookup"], nav["graph"]
    neighbors = nav.get("neighbor_parser", rp._native_neighbors)
    camera = regions._key(np.floor((current[:3, 3] - nav["origin"]) / nav["size"]))
    robot = nav["robot_space"] if nav.get("robot_space") is not None else np.zeros(len(nav["margin"]), bool)
    passable = nav["margin"] | (robot & ~nav["occupied_all"])
    seen, queue = {camera}, deque([camera] if camera in graph else [])
    while queue:
        for neighbor in neighbors(graph, queue.popleft(), lookup):
            if neighbor not in seen and passable[lookup[neighbor]]:
                seen.add(neighbor)
                queue.append(neighbor)
    return seen


def _reachable_usable_reference(nav, topology, current):
    regions_ = {tuple(cell): region["region_id"] for region in topology["regions"] for cell in region["cells"]}
    current_id = topology["current_region_id"]
    lookup = nav["lookup"]
    seen = _reachable_keys_reference(nav, current)
    indices = np.asarray(sorted(lookup[key] for key in seen if key in lookup and nav["margin"][lookup[key]]), int)
    if not len(indices):
        return None
    room_of_cell, rooms = rp.segment_rooms(nav, current[2, 3])
    room = room_of_cell[indices]
    centers = nav["centers"][indices]
    labelled = np.flatnonzero(room)
    current_room = 0 if not len(labelled) else int(room[labelled[np.argmin(
        np.linalg.norm(centers[labelled] - current[:3, 3], axis=1))]])
    inside = room == current_room if current_room else np.zeros(len(room), bool)
    floor, ceiling = rp.room_floor_ceiling(nav, room_of_cell == current_room if current_room else room_of_cell > 0,
                                           current[2, 3])
    usable = (centers[:, 2] >= floor + rp.MIN_FLOOR_CLEARANCE_M) & (centers[:, 2] <= ceiling - rp.MIN_CEILING_CLEARANCE_M)
    keys = np.asarray(nav["keys_numeric"], int)
    occupied = nav["occupied_all"] & (nav["centers"][:, 2] >= floor - .5)
    lowest = {}
    for key, z in zip(map(tuple, keys[occupied, :2]), nav["centers"][occupied, 2]):
        lowest[key] = min(z, lowest.get(key, np.inf))
    usable &= np.array([lowest.get(tuple(key), np.inf) < z for key, z in zip(keys[indices, :2], centers[:, 2])], bool)
    return dict(regions=regions_, current_id=current_id, indices=indices, centers=centers, room=room,
                inside=inside, usable=usable, rooms=rooms, current_room=current_room, floor=floor, ceiling=ceiling)


def _supported_below_reference(keys, heights, occupied, indices, z):
    lowest = {}
    for key, value in zip(map(tuple, keys[occupied, :2]), heights[occupied]):
        lowest[key] = min(value, lowest.get(key, np.inf))
    return np.array([lowest.get(tuple(key), np.inf) < value for key, value in zip(keys[indices, :2], z)], bool)


def _dedup_views_reference(frames, max_translation_m, max_rotation_deg):
    kept = []
    for frame in reversed(frames):
        if not any(ev.views_close(frame.pose_c2w_cv, other.pose_c2w_cv, max_translation_m, max_rotation_deg)
                   for other in kept):
            kept.append(frame)
    return kept[::-1]


class _ReferenceTracker(regions.RegionTracker):
    """RegionTracker.update before the freshness hoist (partition before the duplicate test)."""
    def update(self, *, keys, known_free, source_ids, revision_id, source_time_s, validated_adjacency=None,
               current_pose, current_cell=None, voxel_origin=(0, 0, 0), voxel_size=(1, 1, 1),
               graph=None, known_boundary_keys=(), observed_free_keys=None, max_doorway_width_m=1.2,
               gauge_valid=True, geometry_valid=True, check=None):
        try:
            time_ = float(source_time_s)
            pose = np.asarray(current_pose, dtype=float)
            if not math.isfinite(time_) or time_ < 0 or (self._last_time is not None and time_ < self._last_time):
                raise ValueError("invalid_source_time")
            if not gauge_valid:
                raise ValueError("gauge_invalid")
            if not geometry_valid:
                raise ValueError("geometry_invalid")
            if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)):
                raise ValueError("invalid_full_pose")
            all_keys = regions.validated_keys(keys) if len(keys) else regions._ValidatedKeys()
            flags = np.asarray(known_free)
            if flags.shape != (len(all_keys),) or flags.dtype != np.dtype(bool):
                raise ValueError("known_free must be a bool flag per key")
            if not isinstance(keys, regions._UniqueValidatedKeys) and len(set(all_keys)) != len(all_keys):
                raise ValueError("duplicate_cell_key")
            sources = {str(s) for s in source_ids}
            if not sources or any(not s for s in sources) or revision_id is None:
                raise ValueError("missing_source_provenance")
            if current_cell is None:
                origin, size = np.asarray(voxel_origin, float), np.asarray(voxel_size, float)
                if origin.shape != (3,) or size.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(size).all() or np.any(size <= 0):
                    raise ValueError("invalid_grid_calibration")
                current_cell = regions._key(np.floor((pose[:3, 3] - origin) / size))
            else:
                current_cell = regions._key(current_cell)
            groups, portals, reason = regions.partition_free_cells(
                [all_keys[i] for i in np.flatnonzero(flags)], graph=graph, validated_adjacency=validated_adjacency,
                known_boundary_keys=known_boundary_keys, observed_free_keys=observed_free_keys,
                voxel_size=voxel_size, max_doorway_width_m=max_doorway_width_m, check=check)
        except (TypeError, ValueError, OverflowError) as exc:
            self._invalidated = True
            self._signature, self._confirmations = None, 0
            return self._result(None, False, str(exc), frozen=True)
        revision = str(revision_id)
        fresh = revision not in self._seen_revisions and bool(sources - self._seen_sources)
        if not fresh:
            return self._result(current_cell, bool(self._last and self._last["topology_stable"]),
                                "duplicate_revision_or_reused_sources")
        self._seen_revisions.add(revision)
        self._seen_sources.update(sources)
        self._last_time = time_
        signature = tuple(tuple(sorted(c)) for c in groups) if len(groups) > 1 else None
        if signature is not None:
            self._confirmations = self._confirmations + 1 if signature == self._signature else 1
        else:
            self._confirmations = 0
        self._signature = signature
        stable = signature is not None and self._confirmations >= 3
        if not stable:
            groups = [set().union(*groups)] if groups else []
            portals = []
            reason = "split_pending_new_sources" if signature is not None else reason
        self._regions = self._identity(groups, sources, reset=self._invalidated)
        self._invalidated = False
        self._portals = [dict(regions=[self._regions[i]["region_id"] for i in p["labels"]],
                              cells=[list(k) for k in p["cells"]],
                              boundary_keys=[list(k) for k in p["boundary_keys"]],
                              support_paths=[{key: ([[list(cell) for cell in path] for path in value]
                                                    if key == "observed_free_paths" else
                                                    [list(cell) for cell in value] if key == "boundary_keys" else
                                                    list(value) if key == "interface_cell" else value)
                                               for key, value in record.items()} for record in p["support_paths"]],
                              source_ids=sorted(sources)) for p in portals]
        return self._result(current_cell, stable, reason)


# --------------------------------------------------------------------------------------
# Native-graph fixtures through observed_navigation (as the catalog builds them).
# --------------------------------------------------------------------------------------

def exact26_adjacency(keys, planning, dim):
    """Reference 26-neighbourhood graph of a planning mask: node -> neighbour key set."""
    grid = planning.reshape(dim)
    adjacency = {}
    for key in map(tuple, keys[planning].tolist()):
        targets = set()
        for offset in OFFSETS26:
            target = (key[0] + offset[0], key[1] + offset[1], key[2] + offset[2])
            if all(0 <= t < d for t, d in zip(target, dim)) and grid[target]:
                targets.add(target)
        if targets:
            adjacency[key] = targets
    return adjacency


def random_masks(rng, count, free_density):
    free = rng.random(count) < free_density
    unexplored = rng.random(count) < .12
    occupied = ~free & (rng.random(count) < .7)
    margin = free & (rng.random(count) < .85)
    robot = rng.random(count) < .1
    frontier = margin & (rng.random(count) < .25)
    return dict(free=free, unexplored=unexplored, occupied=occupied, margin=margin, robot=robot, frontier=frontier)


def native_nav(rng, dim, free_density, incremental, flag=True):
    """Masks, the native VoxelGrpah graph (initial, optionally incremental) and the nav dict."""
    dim = tuple(int(d) for d in dim)
    keys = np.argwhere(np.ones(dim, bool)).astype(np.int64)
    size = np.array([.2, .25, .3])
    origin = np.array([-1., .5, -.3])
    cls = native_class()
    graph = cls(size, dim, keys)
    masks = random_masks(rng, len(keys), free_density)
    graph.update_graph((masks['margin'] | masks['robot']).copy())
    if incremental:
        masks = random_masks(rng, len(keys), free_density)
        graph.update_graph((masks['margin'] | masks['robot']).copy())
    data = dict(keys=keys, centers=origin + (keys + .5) * size, origin=origin, size=size,
                free=masks['free'], margin=masks['margin'], occupied=masks['occupied'],
                unexplored=masks['unexplored'], frontier=masks['frontier'], robot_space=masks['robot'],
                graph=graph.dense_graph, native_graph_exact26_v1=flag)
    nav = rp.observed_navigation(data, navigation.GridCache())
    return nav, graph, masks, dim


def parsers(nav):
    table = graph_keys.prepare_graph_key_table(nav['grid_header'])
    assert table is not None
    original = lambda graph, key, lookup: canonical_native_neighbors(graph, key, lookup, nav['keys'], rp._native_neighbors)
    return dict(original_v1=rp._native_neighbors, canonical_native_v1=original,
                canonical_keys_v1=lambda graph, key, lookup: graph_keys.prepared_key_neighbors(
                    graph, key, lookup, nav['keys'], table, original))


def pose_at(nav, cell, rng=None):
    current = np.eye(4)
    jitter = np.zeros(3) if rng is None else rng.uniform(.05, .95, 3)
    current[:3, 3] = nav['origin'] + (np.asarray(cell, float) + (.5 if rng is None else jitter)) * nav['size']
    return current


def camera_cells(nav, masks, rng):
    """Camera placements: passable margin, robot-only, robot and occupied (in graph, not
    passable), unexplored free, isolated, and two outside the grid."""
    keys = nav['keys_numeric']
    graph = nav['graph']
    picks = []
    def choose(mask):
        rows = np.flatnonzero(mask)
        if len(rows):
            picks.append(tuple(int(v) for v in keys[rng.choice(rows)]))
    choose(nav['margin'])
    choose(nav['robot_space'] & ~nav['occupied_all'] & ~nav['margin'])
    choose(nav['robot_space'] & nav['occupied_all'] & np.array([key in graph for key in nav['keys']]))
    choose(masks['free'] & masks['unexplored'])
    choose(~masks['free'] & ~nav['robot_space'])
    picks.append((-1, -1, -1))
    picks.append(tuple(int(v) + 3 for v in keys.max(axis=0)))
    return picks


def stub_rooms(monkeypatch):
    def segment(nav, z):
        keys = np.asarray(nav['keys_numeric'])
        room = np.where(keys[:, 0] < keys[:, 0].max() / 2, 1, 2)
        room[nav['occupied_all']] = 0
        return room, dict(room_count=2)
    def floor_ceiling(nav, mask, z):
        lo = float(nav['origin'][2])
        return lo + .35, lo + float(nav['size'][2]) * float(np.asarray(nav['keys_numeric'])[:, 2].max() + 1) - .35
    monkeypatch.setattr(rp, 'segment_rooms', segment)
    monkeypatch.setattr(rp, 'room_floor_ceiling', floor_ceiling)
    monkeypatch.setattr(rp, '_dump_navigation', lambda *args: None)


def topology_for(nav, rng):
    rows = np.flatnonzero(nav['margin'])
    split = rng.permutation(rows)
    half = len(split) // 2
    return dict(regions=[dict(region_id='region_A', cells=[nav['keys_numeric'][i].tolist() for i in sorted(split[:half])]),
                         dict(region_id='region_B', cells=[nav['keys_numeric'][i].tolist() for i in sorted(split[half:])])],
                current_region_id='region_A', topology_stable=True, frozen=False)


def same_base(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert set(actual) == set(expected)
    for name in ('indices', 'centers', 'room', 'inside', 'usable'):
        assert np.array_equal(actual[name], expected[name]) and actual[name].dtype == expected[name].dtype, name
    for name in ('regions', 'current_id', 'rooms', 'current_room', 'floor', 'ceiling'):
        assert actual[name] == expected[name], name


CASES = [(seed, dim, density, incremental) for seed in range(40)
         for dim, density in (((6, 6, 4), .8), ((8, 7, 5), .6), ((10, 9, 5), .45))
         for incremental in (False, True)]  # 240 graphs


@pytest.mark.parametrize('seed,dim,density,incremental', CASES)
def test_c1_native_graph_is_exact_26_neighbourhood_and_parsers_agree(seed, dim, density, incremental):
    rng = np.random.default_rng(seed)
    nav, graph, masks, dim = native_nav(rng, dim, density, incremental)
    planning = masks['margin'] | masks['robot']
    expected = exact26_adjacency(nav['keys_numeric'], planning, dim)
    # The native class (initial build, and the incremental add/remove update) yields the
    # 26-neighbourhood graph of margin | robot: node set and neighbour sets.
    assert set(graph.dense_graph) == set(expected)
    variants = parsers(nav)
    for key in graph.dense_graph:
        sets = {name: parser(nav['graph'], key, nav['lookup']) for name, parser in variants.items()}
        assert all(value == sets['original_v1'] for value in sets.values())
        assert set(sets['original_v1']) == expected[key]
        assert all(planning[nav['lookup'][target]] for target in sets['original_v1'])
    # Every passable cell is on the planning mask (robot allowance and observed margin).
    assert not np.any(rp._passable(nav) & ~planning)
    assert nav['native_graph_exact26_v1'] is True


@pytest.mark.parametrize('seed,dim,density,incremental', CASES)
def test_c1_c2_component_reachability_matches_the_graph_search(seed, dim, density, incremental, monkeypatch):
    stub_rooms(monkeypatch)
    rng = np.random.default_rng(seed)
    nav, graph, masks, dim = native_nav(rng, dim, density, incremental)
    topology = topology_for(nav, rng)
    variants = parsers(nav)
    for cell in camera_cells(nav, masks, rng):
        for jitter in (None, rng):
            current = pose_at(nav, cell, jitter)
            for name, parser in variants.items():
                reference = dict(nav)
                if name != 'original_v1':
                    reference['neighbor_parser'] = parser
                seen = _reachable_keys_reference(reference, current)
                mask = rp._reachable_cells(nav, current)
                assert {nav['keys'][i] for i in np.flatnonzero(mask)} == {key for key in seen if key in nav['lookup']}
                assert all(key not in nav['lookup'] for key in seen - set(nav['keys'][i] for i in np.flatnonzero(mask)))
                same_base(rp._reachable_usable(nav, topology, current), _reachable_usable_reference(reference, topology, current))
            # reserve_proposals: the search path (no provenance) and the component path agree.
            slow = dict(nav, native_graph_exact26_v1=False)
            assert (rp.reserve_proposals(nav, topology, current, frontier_spread=True)
                    == rp.reserve_proposals(slow, topology, current, frontier_spread=True))


def test_c1_native_prepare_marks_exact_graph_provenance(native):
    """Fresh build (exact builder) and the held native incremental update are flagged;
    an instance override of the native row update is not."""
    from test_margin_reuse import owner
    from raum.planning.room_planner import NativeBoundary
    from raum.planning.metrics import PhaseRecorder
    _, make = native
    voxel = make()
    current = owner(voxel)
    first = NativeBoundary().prepare(current, np.eye(4))
    assert first['native_graph_exact26_v1'] is True
    assert rp.observed_navigation(first, current._grid_cache)['native_graph_exact26_v1'] is True
    current._catalog_phases = PhaseRecorder()
    second = NativeBoundary().prepare(current, np.eye(4))   # incremental native update
    assert current._catalog_phases.annotations['exact_initial_native_graph_v1'] is False
    assert second['native_graph_exact26_v1'] is True
    voxel.graph._add_edges_bulk = lambda *args: None
    current._catalog_phases = PhaseRecorder()
    third = NativeBoundary().prepare(current, np.eye(4))
    assert third['native_graph_exact26_v1'] is False
    assert rp.observed_navigation(third, current._grid_cache)['native_graph_exact26_v1'] is False


def test_c1_without_provenance_hand_built_graphs_keep_the_graph_search():
    # A chain cut between x=10 and x=11 is not a 26-neighbourhood graph: without the
    # provenance flag the original search decides (the existing spread-proposal test).
    keys = [(x, 0, 5) for x in range(21)]
    graph = {k: [] for k in keys}
    for a, b in zip(keys, keys[1:]):
        if a[0] != 10:
            graph[a].append((b, .2)); graph[b].append((a, .2))
    nav = dict(keys=keys, keys_numeric=np.array(keys), lookup={k: i for i, k in enumerate(keys)}, graph=graph,
               centers=np.array([[.2 * x + .1, .1, 1.1] for x in range(21)]), margin=np.ones(21, bool),
               frontier=np.ones(21, bool), origin=np.zeros(3), size=np.full(3, .2), robot_space=None,
               occupied_all=np.zeros(21, bool))
    current = np.eye(4); current[:3, 3] = nav['centers'][0]
    mask = rp._reachable_cells(nav, current)
    assert mask.sum() == 11 and {keys[i] for i in np.flatnonzero(mask)} == _reachable_keys_reference(nav, current)


def test_c1_isolated_cells_and_camera_outside_graph(monkeypatch):
    """Camera on an isolated observed cell (no planning neighbour: not in the graph), on a
    margin cell whose only planning neighbours are occupied robot cells, and off the grid."""
    stub_rooms(monkeypatch)
    dim = (7, 7, 5)
    keys = np.argwhere(np.ones(dim, bool)).astype(np.int64)
    n = len(keys)
    cls = native_class()
    size, origin = np.array([.2, .2, .2]), np.zeros(3)
    graph = cls(size, dim, keys)
    linear = lambda cell: int(np.ravel_multi_index(cell, dim))
    free = np.zeros(n, bool); margin = np.zeros(n, bool); robot = np.zeros(n, bool); occupied = np.zeros(n, bool)
    # Blob of free margin cells.
    for cell in np.argwhere(np.ones((3, 3, 3), bool)):
        free[linear(tuple(cell))] = margin[linear(tuple(cell))] = True
    isolated = (6, 6, 4)
    free[linear(isolated)] = margin[linear(isolated)] = True
    walled = (6, 0, 0)   # margin cell whose planning neighbours are robot & occupied only
    free[linear(walled)] = margin[linear(walled)] = True
    for cell in ((5, 0, 0), (5, 1, 0), (6, 1, 0), (5, 0, 1), (5, 1, 1), (6, 1, 1), (6, 0, 1)):
        robot[linear(cell)] = occupied[linear(cell)] = True
    graph.update_graph((margin | robot).copy())
    data = dict(keys=keys, centers=origin + (keys + .5) * size, origin=origin, size=size, free=free, margin=margin,
                occupied=occupied, unexplored=np.zeros(n, bool), frontier=np.zeros(n, bool), robot_space=robot,
                graph=graph.dense_graph, native_graph_exact26_v1=True)
    nav = rp.observed_navigation(data, navigation.GridCache())
    assert isolated not in nav['graph'] and walled in nav['graph'] and not nav['margin'][linear(isolated)]
    topology = dict(regions=[dict(region_id='A', cells=keys[margin].tolist())], current_region_id='A',
                    topology_stable=True, frozen=False)
    for cell in (isolated, walled, (1, 1, 1), (5, 0, 0), (-2, 0, 0), (7, 7, 5), (6, 6, 3)):
        current = pose_at(nav, cell)
        seen = _reachable_keys_reference(nav, current)
        mask = rp._reachable_cells(nav, current)
        assert {nav['keys'][i] for i in np.flatnonzero(mask)} == {key for key in seen if key in nav['lookup']}
        same_base(rp._reachable_usable(nav, topology, current), _reachable_usable_reference(nav, topology, current))
    # The walled cell reaches itself only; a robot-occupied camera reaches the walled cell.
    assert rp._reachable_cells(nav, pose_at(nav, walled)).sum() == 1
    assert rp._reachable_cells(nav, pose_at(nav, (5, 0, 0))).sum() == 2


@pytest.mark.parametrize('seed', range(200))
def test_c2_column_support_minimum_matches_dict_loop(seed):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 400))
    keys = rng.integers(-3, 12, size=(count, 3)).astype(np.int64)
    heights = rng.normal(size=count) * 2
    heights[rng.random(count) < .05] = np.inf
    heights[rng.random(count) < .05] = 0.   # exact ties within a column
    occupied = rng.random(count) < rng.uniform(0., .8)
    indices = np.sort(rng.choice(count, size=int(rng.integers(0, count + 1)), replace=False))
    z = heights[indices] + rng.normal(size=len(indices)) * .5
    actual = rp._supported_below(keys, heights, occupied, indices, z)
    expected = _supported_below_reference(keys, heights, occupied, indices, z)
    assert actual.dtype == expected.dtype and np.array_equal(actual, expected)


def test_c6b_region_cell_index_is_the_inline_dictionary_and_is_shared():
    topology = dict(regions=[dict(region_id='r1', cells=[[0, 0, 0], [1, 0, 0]]), dict(region_id='r2', cells=[[2, 2, 2]])],
                    current_region_id='r1', frozen=False, topology_stable=True)
    index = rp.region_cell_index(topology)
    assert index == {(0, 0, 0): 'r1', (1, 0, 0): 'r1', (2, 2, 2): 'r2'}
    receipt = dict(admitted=True, entry_keys=[[0, 0, 0], [1, 0, 0]], region_ids=[], region_unique=False, reason=None)
    assert rp.bind_place_ownership(receipt, topology) == rp.bind_place_ownership(receipt, topology, index)
    assert rp.bind_place_ownership(receipt, topology, index)['region_ids'] == ['r1']


# --------------------------------------------------------------------------------------
# C5: RegionTracker freshness before the partition.
# --------------------------------------------------------------------------------------

def two_room_cells():
    """Two 4x4x4 free boxes joined by a one-cell corridor with occupied walls beside it."""
    free, boundary = set(), set()
    for x in range(4):
        for y in range(4):
            for z in range(4):
                free.add((x, y, z)); free.add((x + 7, y, z))
    for x in (4, 5, 6):
        free.add((x, 1, 1))
        for dy, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            boundary.add((x, 1 + dy, 1 + dz))
    return sorted(free), sorted(boundary)


def pose(x=.5, y=.5, z=.5):
    value = np.eye(4); value[:3, 3] = [x, y, z]
    return value


def tracker_sequence():
    free, boundary = two_room_cells()
    keys = free
    flags = np.ones(len(keys), bool)
    steps = []
    def step(revision, sources, **extra):
        value = dict(keys=keys, known_free=flags, source_ids=sources, revision_id=revision, source_time_s=float(len(steps)),
                     current_pose=pose(), known_boundary_keys=boundary)
        value.update(extra)
        steps.append(value)
    step('r1', ['a'])
    step('r1', ['a'])                 # duplicate revision
    step('r2', ['a'])                 # reused sources only
    step('r2', ['a', 'b'])            # seen revision with a new source
    step('r3', ['b'])                 # new revision, seen source
    step('r4', ['c'])                 # fresh: second confirmation
    step('r5', ['d'])                 # fresh: third confirmation -> stable split
    step('r5', ['d'])                 # duplicate after the split
    step('r6', ['d'], known_boundary_keys=boundary + [free[0]])   # partition operands invalid on a duplicate source
    step('r7', ['e'], current_pose=np.full((4, 4), np.nan))        # invalid pose on a fresh revision
    step('r8', ['f'])                 # recovers with a reset identity
    step('r8', ['f'])
    return steps


def test_c5_duplicate_revisions_return_identical_results_without_partitioning(monkeypatch):
    calls = []
    original = regions._partition_groups
    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(regions, '_partition_groups', counted)
    actual, reference = regions.RegionTracker(), _ReferenceTracker()
    reasons = []
    for step in tracker_sequence():
        expected = reference.update(**step)   # partitions through partition_free_cells (counted too)
        before = len(calls)
        result = actual.update(**step)
        assert result == expected
        reasons.append(result['reason'])
        if result['reason'] == 'duplicate_revision_or_reused_sources':
            assert len(calls) == before          # no components/cores/portals computed
        elif not result['frozen']:
            assert len(calls) == before + 1
    assert reasons.count('duplicate_revision_or_reused_sources') == 5 and 'supported_split' in reasons
    assert sum('overlap' in reason or 'invalid_full_pose' in reason for reason in reasons) == 2
    assert actual._regions == reference._regions and actual._portals == reference._portals
    assert actual._seen_revisions == reference._seen_revisions and actual._seen_sources == reference._seen_sources


def test_c5_partition_free_cells_unchanged_and_split_is_reached():
    free, boundary = two_room_cells()
    groups, portals, reason = regions.partition_free_cells(free, known_boundary_keys=boundary)
    assert reason == 'supported_split' and len(groups) == 2 and portals
    with pytest.raises(ValueError, match='overlap'):
        regions.partition_free_cells(free, known_boundary_keys=[free[0]])
    with pytest.raises(ValueError, match='eight core cells'):
        regions.partition_free_cells(free, min_core_cells=4)
    tracker = regions.RegionTracker()
    for index, source in enumerate('abc'):
        result = tracker.update(keys=free, known_free=np.ones(len(free), bool), source_ids=[source], revision_id=index,
                                source_time_s=float(index), current_pose=pose(), known_boundary_keys=boundary)
    assert result['topology_stable'] and len(result['regions']) == 2 and result['reason'] == 'supported_split'


# --------------------------------------------------------------------------------------
# C6a: dedup_views translation prefilter.
# --------------------------------------------------------------------------------------

def random_frames(rng, count, spread, dtype):
    centres = rng.normal(size=(int(rng.integers(1, 5)), 3)) * 2.
    frames = []
    for index in range(count):
        value = np.eye(4)
        value[:3, 3] = centres[rng.integers(len(centres))] + rng.normal(size=3) * spread
        angle = rng.normal() * np.radians(1.5)
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        value[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
        frames.append(SimpleNamespace(source_id=str(index), pose_c2w_cv=value.astype(dtype)))
    return frames


@pytest.mark.parametrize('seed', range(200))
def test_c6a_dedup_views_keeps_the_same_frames(seed):
    rng = np.random.default_rng(seed)
    dtype = np.float32 if seed % 3 == 0 else np.float64
    thresholds = ((.02, 1.), (.3, 10.), (.05, 2.))[seed % 3]
    frames = random_frames(rng, int(rng.integers(0, 40)), thresholds[0] * rng.uniform(.3, 3.), dtype)
    actual = ev.dedup_views(frames, *thresholds)
    expected = _dedup_views_reference(frames, *thresholds)
    assert len(actual) == len(expected) and all(a is b for a, b in zip(actual, expected))


def test_c6a_dedup_views_exact_threshold_boundaries():
    def at(x, dtype=np.float64):
        value = np.eye(4, dtype=dtype); value[0, 3] = x
        return SimpleNamespace(pose_c2w_cv=value)
    frames = [at(0.), at(.02), at(.02 + 1e-9), at(.04), at(.1)]
    for thresholds in ((.02, 1.), (.0200000001, 1.), (.019999, 1.)):
        actual = ev.dedup_views(frames, *thresholds)
        expected = _dedup_views_reference(frames, *thresholds)
        assert [f is g for f, g in zip(actual, expected)] and len(actual) == len(expected)
    assert ev.dedup_views([], .02, 1.) == []


# --------------------------------------------------------------------------------------
# C6c: ledger reconciliation flag.
# --------------------------------------------------------------------------------------

def test_c6c_return_ledger_flag_is_explicit():
    value = ev.R3ConEvidence('.', [[-1, -1, -1], [1, 1, 1]], variant='neutral', device='cpu')
    assert value.return_ledger is True
    assert ev.R3ConEvidence('.', [[-1, -1, -1], [1, 1, 1]], variant='neutral', device='cpu',
                            return_ledger=False).return_ledger is False
    with pytest.raises(ValueError, match='return_ledger'):
        ev.R3ConEvidence('.', [[-1, -1, -1], [1, 1, 1]], variant='neutral', device='cpu', return_ledger=1)


# --------------------------------------------------------------------------------------
# C3: adapter CPU centres in the contributor gate.
# --------------------------------------------------------------------------------------

def surface(count=5, seed=0):
    rng = np.random.default_rng(seed)
    rotations = rng.normal(size=(count, 4)); rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    return dict(centers=(rng.normal(size=(count, 3)) * .3 + [0., 0., 2.]).astype(np.float32),
        scales=rng.uniform(.01, .2, size=(count, 3)).astype(np.float32), rotations=rotations.astype(np.float32),
        opacities=rng.uniform(.3, 1., size=(count, 1)).astype(np.float32),
        colors=rng.uniform(0., 1., size=(count, 3)).astype(np.float32), birth_source_indices=np.arange(count, dtype=np.int64))


def rotated_transform():
    c, s = np.cos(.4), np.sin(.4)
    transform = np.eye(4)
    transform[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    transform[:3, 3] = [.1, -.2, .3]
    return transform


@pytest.mark.parametrize('transform', [np.eye(4), rotated_transform()])
def test_c3_adapter_points_cpu_is_the_device_tensor_source(transform):
    adapter = GaussianSurfaceAdapter(surface(7), transform, device='cpu')
    assert adapter.points_cpu.dtype == np.float32 and not adapter.points_cpu.flags.writeable
    assert np.array_equal(adapter.points_cpu, adapter.points.cpu().numpy())
    assert adapter.points_cpu.tobytes() == adapter.points.cpu().numpy().tobytes()
    assert len(adapter.points_cpu) == len(adapter)


def test_c3_contributor_gate_uses_adapter_cpu_centres_and_copies_contrib_once(monkeypatch):
    import torch
    value = ev.R3ConEvidence('.', [[-5, -5, -5], [5, 5, 5]], variant='neutral', device='cpu')
    value._gaussian_surface = surface(2)
    value._gaussian_surface['centers'][:] = [[0., 0., 2.], [1., 0., 2.]]
    value.hash_map = GaussianSurfaceAdapter(value._gaussian_surface, np.eye(4), 'cpu')
    seen, copies = [], []
    original = ev.contributor_mask
    def gate(points, *args):
        seen.append(points)
        return original(points, *args)
    monkeypatch.setattr(ev, 'contributor_mask', gate)
    value.metric_map = SimpleNamespace(update_all=lambda data: None)
    value.voxel_map = SimpleNamespace(update=lambda data: None)
    contrib = torch.tensor([0, 1])
    value.observer = SimpleNamespace(render_simple=lambda *a: dict(contrib=contrib, pixel_contrib=torch.tensor([[0, 0], [1, 0]])))
    value.dataframe = lambda frame, coded_depth: dict(extrinsic=torch.eye(4), rgb=torch.full((3, 1, 2), .5), depth=torch.tensor(coded_depth))
    monkeypatch.setitem(sys.modules, 'utils.operations', SimpleNamespace(
        compute_valid_point_cloud=lambda data: torch.tensor([[0., 0., 2.], [1., 0., 2.]]),
        get_visible_points=lambda out, *args: dict(hidden_points=out['contrib'])))
    frame = ev.EvidenceFrame('source', 3., np.eye(4), np.full((1, 2, 3), 128, np.uint8), np.array([[2., 2.]], np.float32),
                             np.ones((1, 2), np.float32), True, 7)
    result = value._update_frame(frame)
    assert result['metric_accepted'] == 2 and seen and seen[0] is value.hash_map.points_cpu
    seen.clear()
    result = value._update_frame(frame, metric=True, voxel=False, metric_floor=1)
    assert result == {'metric_accepted': 1, 'metric_rejected': 1, 'surface_points': 2} and seen[0] is value.hash_map.points_cpu
    # A native hash map without CPU centres keeps the device copy path.
    class NativeLike:
        def __init__(self, points):
            self.points, self.opacities, self.scales, self.rotations, self.colors = points, None, None, None, None
        def __len__(self):
            return len(self.points)
    value.hash_map = NativeLike(value.hash_map.points)
    seen.clear()
    value._update_frame(frame)
    assert isinstance(seen[0], np.ndarray) and np.array_equal(seen[0], value.hash_map.points.numpy())


@pytest.mark.skipif(not __import__('torch').cuda.is_available(), reason='CUDA adapter check')
def test_c3_cuda_adapter_points_cpu_bitwise():
    adapter = GaussianSurfaceAdapter(surface(64, seed=3), rotated_transform(), device='cuda')
    assert adapter.points_cpu.tobytes() == adapter.points.detach().cpu().numpy().tobytes()


# --------------------------------------------------------------------------------------
# C4: padded stack prepared once per surface stack.
# --------------------------------------------------------------------------------------

def adapter_arrays(adapter):
    return dict(centers=adapter.points.numpy(), scales=adapter.scales.numpy(), rotations=adapter.rotations.numpy(),
                opacities=adapter.opacities.numpy(), colors=adapter.colors.numpy(),
                birth_source_indices=adapter.birth_source_indices.numpy())


def test_c4_padded_inputs_match_cpu_reference_padding():
    import torch
    value = surface(6, seed=1)
    adapter = GaussianSurfaceAdapter(value, rotated_transform(), 'cpu')
    reference = padded_render_arrays(adapter_arrays(adapter))
    points, opacity, scale, rot, colors, screen = padded_render_inputs(adapter.points, adapter.opacities, adapter.scales,
                                                                        adapter.rotations, adapter.colors)
    for name, actual in (('centers', points), ('opacities', opacity), ('scales', scale), ('rotations', rot), ('colors', colors)):
        assert np.array_equal(actual.numpy(), reference[name]) and actual.dtype == torch.float32
    assert torch.equal(screen, torch.zeros_like(points)) and padded_render_inputs(adapter.points, adapter.opacities,
        adapter.scales, adapter.rotations)[4] is None


def fake_rasterizer(monkeypatch, calls):
    import torch
    class Settings:
        def __init__(self, **kwargs): self.kwargs = kwargs
    class Rasterizer:
        def __init__(self, raster_settings): pass
        def __call__(self, **kwargs):
            calls.append(kwargs)
            count = len(kwargs['means3D'])
            raw = torch.zeros(4, dtype=torch.int64); raw[1] = min(1, count - 1); raw[3] = min(2, count - 1)
            return (torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2)), torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2)),
                    torch.ones(count), None, raw, torch.full((4, 2), 9999))
    monkeypatch.setitem(sys.modules, 'diff_gauss', SimpleNamespace(GaussianRasterizationSettings=Settings, GaussianRasterizer=Rasterizer))
    return GaussianCamera(SimpleNamespace(width=2, height=2, tanfovx=1., tanfovy=1., bg=torch.zeros(3), spherical=False,
                                          full_proj_transform=lambda matrix: matrix))


def test_c4_padded_stack_is_reused_only_for_the_identical_surface_tensors(monkeypatch):
    import torch
    calls = []
    camera = fake_rasterizer(monkeypatch, calls)
    adapter = GaussianSurfaceAdapter(surface(4), np.eye(4), 'cpu')
    args = (adapter.points, adapter.opacities, adapter.scales, adapter.rotations)
    first = camera.render_simple(*args, torch.eye(4), adapter.colors)
    second = camera.render_simple(*args, torch.eye(4), adapter.colors)
    names = ('means3D', 'opacities', 'scales', 'rotations', 'colors_precomp', 'means2D')
    assert all(calls[1][name] is calls[0][name] for name in names)
    assert first['contrib'].tolist() == second['contrib'].tolist() == [0, 1]
    reference = padded_render_arrays(adapter_arrays(adapter))
    for name, key in (('means3D', 'centers'), ('opacities', 'opacities'), ('scales', 'scales'), ('rotations', 'rotations'),
                      ('colors_precomp', 'colors')):
        assert np.array_equal(calls[0][name].numpy(), reference[key]), name
    # Same values in new tensors: a new stack, padded again.
    other = GaussianSurfaceAdapter(surface(4), np.eye(4), 'cpu')
    camera.render_simple(other.points, other.opacities, other.scales, other.rotations, torch.eye(4), other.colors)
    assert calls[2]['means3D'] is not calls[0]['means3D'] and torch.equal(calls[2]['means3D'], calls[0]['means3D'])
    # Without an override colour the stack differs (colors None) and is cached separately.
    camera.render_simple(other.points, other.opacities, other.scales, other.rotations, torch.eye(4))
    assert calls[3]['colors_precomp'] is None and calls[3]['means3D'] is not calls[2]['means3D']
    # An in-place change of a held tensor (version counter) invalidates the cache.
    camera.render_simple(other.points, other.opacities, other.scales, other.rotations, torch.eye(4))
    assert calls[4]['means3D'] is calls[3]['means3D']
    other.points.mul_(1.)
    camera.render_simple(other.points, other.opacities, other.scales, other.rotations, torch.eye(4))
    assert calls[5]['means3D'] is not calls[4]['means3D'] and torch.equal(calls[5]['means3D'], calls[4]['means3D'])
    # A subset view (the KF display render) is a different stack.
    visible = torch.tensor([0, 2])
    out = camera.render_simple(other.points[visible], other.opacities[visible], other.scales[visible],
                               other.rotations[visible], torch.eye(4), other.colors[visible])
    assert len(calls[6]['means3D']) == 3 and out['radii'].shape == (2,)
    assert len(calls) == 7


def test_c4_range_check_still_raises_before_results(monkeypatch):
    import torch
    calls = []
    camera = fake_rasterizer(monkeypatch, calls)
    adapter = GaussianSurfaceAdapter(surface(1), np.eye(4), 'cpu')
    class Escaping:
        def __init__(self, raster_settings): pass
        def __call__(self, **kwargs):
            return (torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2)), torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2)),
                    torch.ones(2), None, torch.tensor([0, 5, 0, 0]), torch.full((4, 2), 9999))
    sys.modules['diff_gauss'].GaussianRasterizer = Escaping
    with pytest.raises(ValueError, match='escaped'):
        camera.render_simple(adapter.points, adapter.opacities, adapter.scales, adapter.rotations, torch.eye(4), adapter.colors)


@pytest.mark.skipif(not __import__('torch').cuda.is_available(), reason='CUDA render equivalence')
def test_c4_cuda_render_outputs_identical_with_and_without_the_cache():
    import torch
    from mapping.camera_new_utils import SimpleCamera
    value = surface(300, seed=5)
    value['centers'] = (np.random.default_rng(5).uniform(-1., 1., size=(300, 3)) * [1., 1., .3] + [0., 0., 2.5]).astype(np.float32)
    adapter = GaussianSurfaceAdapter(value, rotated_transform(), device='cuda')
    base = SimpleCamera(width=64, height=48, fx=50., fy=50., scale_val=.0433, tag='perspective', device='cuda')
    c2w = torch.eye(4, device='cuda')
    args = (adapter.points, adapter.opacities, adapter.scales, adapter.rotations, c2w, adapter.colors)
    cached = GaussianCamera(base)
    with torch.no_grad():
        first = cached.render_simple(*args)
        second = cached.render_simple(*args)       # cache hit
        fresh = GaussianCamera(base).render_simple(*args)   # padded again
        uncached = GaussianCamera(base)
        uncached.padded_inputs = lambda *a: padded_render_inputs(*a)
        third = uncached.render_simple(*args)
    assert cached._padded is not None and second['viewspace_points'].data_ptr() == first['viewspace_points'].data_ptr()
    assert int(first['contrib'].numel()) > 0
    for out in (second, fresh, third):
        for name in ('render', 'depth', 'alpha', 'radii', 'visibility_filter', 'contrib', 'pixel_contrib', 'raw_contrib'):
            assert torch.equal(first[name], out[name]), name
    assert torch.cuda.memory_allocated() < 2 ** 30


# --------------------------------------------------------------------------------------
# Timing (opt in): LOOP_SPEED_BENCH=1 pytest -s -k bench
# --------------------------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get('LOOP_SPEED_BENCH') != '1', reason='opt-in timing')
def test_bench_c1_c2_200x200x40(monkeypatch):
    stub_rooms(monkeypatch)
    dim = (200, 200, 40)
    rng = np.random.default_rng(0)
    keys = np.argwhere(np.ones(dim, bool)).astype(np.int64)
    size, origin = np.full(3, .2), np.zeros(3)
    n = len(keys)
    grid = np.zeros(dim, bool)
    grid[60:130, 60:130, 5:27] = rng.random((70, 70, 22)) < .72   # about 76k cells in one blob
    grid[140:180, 20:60, 8:24] = rng.random((40, 40, 16)) < .8     # a second, unreachable blob
    margin = grid.reshape(-1)
    free = margin | (rng.random(n) < .05)
    occupied = ~free & (rng.random(n) < .3)
    robot = rng.random(n) < .01
    cls = native_class()
    graph = cls(size, dim, keys)
    started = time.perf_counter()
    mask = (margin | robot).reshape(dim)
    navigation.initial_native_edges(graph, np.argwhere(mask), mask)
    graph.previous_traversable_mask = mask
    build_s = time.perf_counter() - started
    data = dict(keys=keys, centers=origin + (keys + .5) * size, origin=origin, size=size, free=free, margin=margin,
                occupied=occupied, unexplored=np.zeros(n, bool), frontier=np.zeros(n, bool), robot_space=robot,
                graph=graph.dense_graph, native_graph_exact26_v1=True)
    started = time.perf_counter()
    nav = rp.observed_navigation(data, navigation.GridCache())
    nav_s = time.perf_counter() - started
    topology = dict(regions=[dict(region_id='A', cells=keys[margin][::7].tolist())], current_region_id='A',
                    topology_stable=True, frozen=False)
    rows = np.flatnonzero(nav['margin'])
    camera = tuple(int(v) for v in keys[rows[np.argmin(np.abs(keys[rows] - [95, 95, 15]).sum(axis=1))]])
    current = pose_at(nav, camera)
    timings = {}
    for name, function in (('reference', lambda: _reachable_usable_reference(nav, topology, current)),
                           ('new', lambda: rp._reachable_usable(nav, topology, current))):
        started = time.perf_counter()
        result = function()
        timings[name] = time.perf_counter() - started
        timings[name + '_cells'] = len(result['indices'])
    same_base(rp._reachable_usable(nav, topology, current), _reachable_usable_reference(nav, topology, current))
    reachable = rp._reachable_cells(nav, current)
    indices = np.flatnonzero(reachable & nav['margin'])
    heights = nav['centers'][:, 2]
    floor = float(origin[2]) + .35
    occ = nav['occupied_all'] & (heights >= floor - .5)
    z = nav['centers'][indices, 2]
    started = time.perf_counter(); old = _supported_below_reference(keys, heights, occ, indices, z); timings['c2_reference'] = time.perf_counter() - started
    started = time.perf_counter(); new = rp._supported_below(keys, heights, occ, indices, z); timings['c2_new'] = time.perf_counter() - started
    assert np.array_equal(old, new)
    started = time.perf_counter(); rp._reachable_cells(nav, current); timings['c1_component_only'] = time.perf_counter() - started
    started = time.perf_counter(); _reachable_keys_reference(nav, current); timings['c1_bfs_only'] = time.perf_counter() - started
    print('\nLOOP_SPEED_BENCH dim=%s cells=%d graph_nodes=%d graph_build_s=%.2f observed_navigation_s=%.2f' % (
        dim, n, len(graph.dense_graph), build_s, nav_s))
    print('LOOP_SPEED_BENCH ' + ' '.join('%s=%.4g' % item for item in sorted(timings.items())))
