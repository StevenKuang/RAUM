"""CPU-only operational places from causal native free cells, never semantic rooms.

The caller supplies observed free cells *after* native collision margin, and
observed occupied boundary keys separately. Controller-prior free allowances
must not enter ``known_free``. No torch, simulator services, or GT are used.
"""
from collections import deque
import math
from types import MappingProxyType
import numpy as np

OFFSETS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _key(value):
    if type(value) is tuple and len(value)==3 and type(value[0]) is int and type(value[1]) is int and type(value[2]) is int:
        return value
    if isinstance(value, (tuple, list)) and len(value) == 3 and all(isinstance(x, (int, np.integer, bool, np.bool_)) for x in value):
        return tuple(int(x) for x in value)
    a = np.asarray(value)
    if a.shape != (3,) or not np.isfinite(a).all() or not np.equal(a, np.round(a)).all():
        raise ValueError("cell keys must be finite integer xyz")
    return tuple(int(x) for x in a)


class _ValidatedKeys(tuple):
    """Immutable keys produced only after complete Nx3 grid validation."""


class _UniqueValidatedKeys(_ValidatedKeys):
    """Complete grid whose uniqueness was also checked by its owning cache."""


class _CatalogAdjacency:
    """Owned current adjacency, scoped to one fully checked native catalog."""
    __slots__=('nodes','neighbors','symmetric')
    def __init__(self,nodes,neighbors,symmetric):
        object.__setattr__(self,'nodes',frozenset(nodes))
        object.__setattr__(self,'neighbors',MappingProxyType(dict(neighbors)))
        object.__setattr__(self,'symmetric',bool(symmetric))
    def __setattr__(self,name,value):
        raise AttributeError('catalog adjacency is immutable')


def validated_keys(values):
    if isinstance(values, _ValidatedKeys):
        return values
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all() or not np.equal(array, np.round(array)).all():
        raise ValueError("cell keys must be finite integer xyz")
    return _ValidatedKeys(tuple(int(x) for x in row) for row in array.tolist())


def _neighbor(key, offset):
    return tuple(x + y for x, y in zip(key, offset))


def _components(nodes, adjacency,check=None):
    if check is not None:check('room_components_entry')
    unseen = set(nodes)
    result = []
    visited=0
    while unseen:
        if check is not None:check('room_components_group')
        first = min(unseen)
        unseen.remove(first)
        group, queue = {first}, deque([first])
        while queue:
            if check is not None and visited%256==0:check('room_components_rows')
            visited+=1
            for other in sorted(adjacency[queue.popleft()] & unseen):
                unseen.remove(other)
                group.add(other)
                queue.append(other)
        result.append(group)
    if check is not None:check('room_components_complete')
    return result


def _axis_spans(free):
    """Contiguous full-3D native free span per cell/axis, in voxel units."""
    output = []
    for axis in range(3):
        lines = {}
        for key in free:
            line = tuple(value for j, value in enumerate(key) if j != axis)
            lines.setdefault(line, []).append(key)
        spans = {}
        for keys in lines.values():
            keys.sort(key=lambda key: key[axis])
            run = []
            for key in keys:
                if run and key[axis] != run[-1][axis] + 1:
                    for cell in run:
                        spans[cell] = len(run)
                    run = []
                run.append(key)
            for cell in run:
                spans[cell] = len(run)
        output.append(spans)
    return output


def _observed_portal_support(cell, raw_free, boundary, size, max_width):
    """Trace bounded occupied endpoints through only observed raw free cells."""
    if cell not in raw_free:
        return []
    result = []
    for axis in range(3):
        limit = int(math.floor(max_width / size[axis])) + 1
        endpoints, paths, distances = [], [], []
        for direction in (-1, 1):
            path, endpoint = [], None
            for step in range(1, limit + 1):
                target = list(cell)
                target[axis] += direction * step
                target = tuple(target)
                if target in boundary:
                    endpoint = target
                    distances.append(step)
                    break
                if target not in raw_free:
                    break  # Neither unknown nor controller-prior space bridges.
                path.append(target)
            endpoints.append(endpoint)
            paths.append(path)
        if any(endpoint is None for endpoint in endpoints):
            continue
        width = (sum(distances) - 1) * float(size[axis])
        if width > max_width + 1e-12:
            continue
        result.append(dict(axis=axis, boundary_keys=endpoints,
                           observed_free_paths=[[cell] + path for path in paths],
                           physical_free_width_m=width))
    return result


def partition_free_cells(keys, *, graph=None, known_boundary_keys=(), min_core_cells=8, validated_adjacency=None,
                         observed_free_keys=None, voxel_size=(1, 1, 1), max_doorway_width_m=1.2,check=None):
    """Erode one extra voxel in full xyz, then geodesically assign narrow cells.

    Without raw ``observed_free_keys``, legacy support requires immediately
    opposing observed occupied neighbors. With this separately declared causal
    pre-margin inventory, axis rays may bridge the native safety margin only
    through observed free cells to occupied endpoints. The gap between occupied
    voxel faces is <=1.2m, and its margin-safe graph span must be smaller than
    the span through each adjacent eroded wide core on the same axis. Full
    supporting raw-free paths are returned. Unknown gaps never supply support.
    All core interfaces must have supported portals; otherwise return one place.
    Native adjacency, when supplied, is retained rather than projecting into 2D.
    """
    return _partition_groups(*_partition_inputs(keys, graph=graph, known_boundary_keys=known_boundary_keys,
        min_core_cells=min_core_cells, validated_adjacency=validated_adjacency, observed_free_keys=observed_free_keys,
        voxel_size=voxel_size, max_doorway_width_m=max_doorway_width_m), check=check)


def _partition_inputs(keys, *, graph=None, known_boundary_keys=(), min_core_cells=8, validated_adjacency=None,
                      observed_free_keys=None, voxel_size=(1, 1, 1), max_doorway_width_m=1.2):
    """Validate every ``partition_free_cells`` operand and own its adjacency (no components yet).

    All exceptions of ``partition_free_cells`` are raised here, in the original order, so a
    caller may check freshness before paying for ``_partition_groups``.
    """
    if min_core_cells < 8:
        raise ValueError("development contract requires at least eight core cells")
    free = {_key(k) for k in keys}
    boundary = {_key(k) for k in known_boundary_keys}
    if free & boundary:
        raise ValueError("observed free and occupied boundary cannot overlap")
    raw_free = size = max_width = None
    if observed_free_keys is not None:
        raw_free = {_key(k) for k in observed_free_keys}
        size = np.asarray(voxel_size, dtype=float)
        max_width = float(max_doorway_width_m)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("invalid_native_voxel_size")
        if not math.isfinite(max_width) or max_width <= 0 or max_width > 1.2:
            raise ValueError("doorway width must be positive and <=1.2m development cap")
        if raw_free & boundary:
            raise ValueError("raw observed free and occupied boundary cannot overlap")
    if validated_adjacency is not None:
        if not isinstance(validated_adjacency,_CatalogAdjacency) or validated_adjacency.nodes!=free:
            raise ValueError('validated catalog adjacency population changed')
        if not validated_adjacency.symmetric:
            raise ValueError('native graph must be undirected')
        adjacency=validated_adjacency.neighbors
    elif graph is None:
        adjacency = {k: {_neighbor(k, o) for o in OFFSETS} & free for k in free}
    else:
        adjacency = {}
        for k in free:
            if k not in graph:
                raise ValueError("known-free cell missing from native graph")
            neighbors = set()
            for raw in graph[k]:
                # Native dense_graph stores (neighbor_xyz, edge_weight).
                if len(raw) == 2 and np.asarray(raw[0]).shape == (3,):
                    other, weight = _key(raw[0]), float(raw[1])
                    if not math.isfinite(weight) or weight <= 0:
                        raise ValueError("invalid native graph edge weight")
                else:
                    other = _key(raw)
                if other not in free:
                    continue
                if other == k:
                    raise ValueError("native graph contains self edge")
                neighbors.add(other)
            adjacency[k] = neighbors
        if any(k not in adjacency[n] for k, ns in adjacency.items() for n in ns):
            raise ValueError("native graph must be undirected")
    return free, boundary, raw_free, size, max_width, adjacency, min_core_cells


def _partition_groups(free, boundary, raw_free, size, max_width, adjacency, min_core_cells, check=None):
    """Components, cores, geodesic labels and portals of validated ``_partition_inputs``."""
    if len(_components(free, adjacency,check)) > 1:
        return [free], [], "disconnected_unknown_topology"
    core = {k for k in free if all(_neighbor(k, o) in free for o in OFFSETS)}
    cores = [c for c in _components(core, adjacency,check) if len(c) >= min_core_cells]
    if len(cores) < 2:
        return [free] if free else [], [], "no_supported_split"
    labels = {}
    queue = deque()
    for label, cells in enumerate(cores):
        for k in sorted(cells):
            labels[k] = label
            queue.append(k)
    assigned=0
    while queue:
        if check is not None and assigned%256==0:check('room_region_assignment_rows')
        assigned+=1
        k = queue.popleft()
        for n in sorted(adjacency[k]):
            if n not in labels:
                labels[n] = labels[k]
                queue.append(n)
    # Unreachable fragments cannot become a newly invented room.
    if len(labels) != len(free):
        return [free], [], "disconnected_unknown_topology"
    narrow = free - set().union(*cores)
    support, spans, core_spans = {}, None, None
    if raw_free is not None:
        spans = _axis_spans(free)
        core_spans = [[max(spans[axis][cell] for cell in group) for axis in range(3)] for group in cores]
    for k in narrow:
        if raw_free is not None:
            support[k] = _observed_portal_support(k, raw_free, boundary, size, max_width)
        else:
            legacy = []
            for axis in range(3):
                plus, minus = list(k), list(k)
                plus[axis] += 1
                minus[axis] -= 1
                if tuple(plus) in boundary and tuple(minus) in boundary:
                    legacy.append(dict(axis=axis, boundary_keys=[tuple(plus), tuple(minus)],
                                       observed_free_paths=[[k], [k]], support_mode="legacy_immediate_boundary"))
            support[k] = legacy
    portal_cells = {}
    for k in sorted(free):
        for n in sorted(adjacency[k]):
            if labels[k] == labels[n]:
                continue
            pair = tuple(sorted((labels[k], labels[n])))
            evidence = []
            for endpoint in (k, n):
                for record in support.get(endpoint, []):
                    accepted = dict(record, interface_cell=endpoint)
                    if raw_free is not None:
                        axis = record["axis"]
                        portal_span = spans[axis][endpoint]
                        wide_spans = [core_spans[label][axis] for label in pair]
                        if any(portal_span >= wide_span for wide_span in wide_spans):
                            continue
                        accepted.update(support_mode="observed_margin_bridge",
                                        graph_free_width_m=portal_span * float(size[axis]),
                                        core_graph_free_widths_m=[span * float(size[axis]) for span in wide_spans])
                    evidence.append(accepted)
            if not evidence:
                return [free], [], "unsupported_bottleneck"
            item = portal_cells.setdefault(pair, {"cells": set(), "boundary_keys": set(), "support_paths": []})
            item["cells"].update((k, n))
            for record in evidence:
                item["boundary_keys"].update(record["boundary_keys"])
                if record not in item["support_paths"]:
                    item["support_paths"].append(record)
    groups = [{k for k, label in labels.items() if label == i} for i in range(len(cores))]
    portals = [dict(labels=list(pair), cells=sorted(item["cells"]),
                    boundary_keys=sorted(item["boundary_keys"]), support_paths=item["support_paths"])
               for pair, item in sorted(portal_cells.items())]
    return groups, portals, "supported_split"


class RegionTracker:
    """Persistent identities with three distinct new-source split confirmations.

    ``update`` is keyword-only. ``current_pose`` is full finite SE(3). An explicit
    ``current_cell`` avoids assuming the native grid origin; otherwise native
    origin and per-axis voxel size must be supplied by the caller. On invalid
    geometry/gauge/time, the prior ledger freezes and completion is invalidated.
    Every return value is JSON safe; immutable integer keys are rendered as lists.
    """
    def __init__(self):
        self._regions = []
        self._next_id = 0
        self._signature = None
        self._confirmations = 0
        self._seen_sources = set()
        self._seen_revisions = set()
        self._last_time = None
        self._portals = []
        self._last = None
        self._invalidated = False

    def _identity(self, groups, sources, reset=False):
        overlaps = [[len(cells & old["_cells"]) for old in self._regions] for cells in groups]
        descendants = [sum(row[j] > 0 for row in overlaps) for j in range(len(self._regions))]
        output = []
        for cells, row in zip(groups, overlaps):
            parents = [old["region_id"] for old, n in zip(self._regions, row) if n]
            matches = [j for j, n in enumerate(row) if n and
                       n / max(len(cells), 1) >= .5 and
                       n / max(len(self._regions[j]["_cells"]), 1) >= .5]
            inherit = (not reset and len(parents) == 1 and len(matches) == 1
                       and descendants[matches[0]] == 1)
            if inherit:
                rid = self._regions[matches[0]]["region_id"]
                identity_reset = False
            else:
                rid = f"region_{self._next_id:04d}"
                self._next_id += 1
                identity_reset = True
            output.append(dict(region_id=rid, _cells=cells, cells=[list(k) for k in sorted(cells)],
                               parent_ids=parents, identity_reset=identity_reset,
                               source_ids=sorted(sources)))
        return output

    def _result(self, current_cell, stable, reason, frozen=False):
        current = next((r["region_id"] for r in self._regions if current_cell in r["_cells"]), None)
        result = dict(regions=[{k: v for k, v in r.items() if k != "_cells"} for r in self._regions],
                      portals=self._portals, current_region_id=current,
                      topology_stable=bool(stable), topology_unknown=not bool(stable),
                      frozen=frozen, reason=reason, split_confirmations=self._confirmations)
        self._last = result
        return result

    def update(self, *, keys, known_free, source_ids, revision_id, source_time_s, validated_adjacency=None,
               current_pose, current_cell=None, voxel_origin=(0, 0, 0), voxel_size=(1, 1, 1),
               graph=None, known_boundary_keys=(), observed_free_keys=None, max_doorway_width_m=1.2,
               gauge_valid=True, geometry_valid=True,check=None):
        try:
            time = float(source_time_s)
            pose = np.asarray(current_pose, dtype=float)
            if not math.isfinite(time) or time < 0 or (self._last_time is not None and time < self._last_time):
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
            all_keys = validated_keys(keys) if len(keys) else _ValidatedKeys()
            flags = np.asarray(known_free)
            if flags.shape != (len(all_keys),) or flags.dtype != np.dtype(bool):
                raise ValueError("known_free must be a bool flag per key")
            if not isinstance(keys,_UniqueValidatedKeys) and len(set(all_keys)) != len(all_keys):
                raise ValueError("duplicate_cell_key")
            sources = {str(s) for s in source_ids}
            if not sources or any(not s for s in sources) or revision_id is None:
                raise ValueError("missing_source_provenance")
            if current_cell is None:
                origin, size = np.asarray(voxel_origin, float), np.asarray(voxel_size, float)
                if origin.shape != (3,) or size.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(size).all() or np.any(size <= 0):
                    raise ValueError("invalid_grid_calibration")
                current_cell = _key(np.floor((pose[:3, 3] - origin) / size))
            else:
                current_cell = _key(current_cell)
            prepared = _partition_inputs(
                [all_keys[i] for i in np.flatnonzero(flags)], graph=graph, validated_adjacency=validated_adjacency,
                known_boundary_keys=known_boundary_keys, observed_free_keys=observed_free_keys,
                voxel_size=voxel_size, max_doorway_width_m=max_doorway_width_m)
        except (TypeError, ValueError, OverflowError) as exc:
            self._invalidated = True
            self._signature, self._confirmations = None, 0
            return self._result(None, False, str(exc), frozen=True)
        revision = str(revision_id)
        fresh = revision not in self._seen_revisions and bool(sources - self._seen_sources)
        if not fresh:
            # Rebuilds of reused sources are not independent topology observations: the
            # validated operands are not partitioned again (loop-speed C5).
            return self._result(current_cell, bool(self._last and self._last["topology_stable"]),
                                "duplicate_revision_or_reused_sources")
        try:
            groups, portals, reason = _partition_groups(*prepared, check=check)
        except (TypeError, ValueError, OverflowError) as exc:
            self._invalidated = True
            self._signature, self._confirmations = None, 0
            return self._result(None, False, str(exc), frozen=True)
        self._seen_revisions.add(revision)
        self._seen_sources.update(sources)
        self._last_time = time
        # Cell signatures intentionally conservative: a changing split is not stable.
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
