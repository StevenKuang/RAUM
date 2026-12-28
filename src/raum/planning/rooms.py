"""Causal room segmentation of the observed free space (planner frame, z up).

Rooms are wide free areas separated by narrow passages (doors): free cells at
flight height are projected to the floor plane, cells farther than
``core_clearance_m`` from any occupied or unknown cell form room cores, the
remaining free cells join the geodesically nearest core, and rooms touching
along more than ``merge_border_m`` (wider than a door) are merged.
"""
from collections import deque

import numpy as np
from scipy import ndimage


def segment_rooms(nav, camera_z, band_m=.5, core_clearance_m=.5, min_core_cells=6, merge_border_m=1.2, z_range=None,
                  column_rule='any_v1'):
    """Return ``(room_of_cell, info)``: a room label per free nav cell at any height (0 = none).
    ``z_range`` (column_stack_v1/v2): project the cells with ``z_range[0] <= z <= z_range[1]`` instead of the
    ``band_m`` band around the camera height. ``column_rule``: any_v1 = a column is free when any band cell is margin
    free and no band cell is occupied (a sofa blocks its columns like a wall); majority_v1 (column_stack_v2) = a column
    is free when its margin-free band cells outnumber its occupied band cells (a sofa, counter or table leaves more
    free height above it than it occupies; a wall or wardrobe does not)."""
    if column_rule not in COLUMN_RULES:
        raise ValueError('column_rule must be one of ' + ', '.join(COLUMN_RULES))
    keys = np.asarray(nav["keys_numeric"], int)
    size = float(np.asarray(nav["size"]).reshape(-1)[0])
    z = nav["centers"][:, 2]
    band = np.abs(z - camera_z) <= band_m if z_range is None else (z >= z_range[0]) & (z <= z_range[1])
    lo = keys[:, :2].min(axis=0) - 1
    shape = tuple(keys[:, :2].max(axis=0) - lo + 2)
    ij = keys[:, :2] - lo
    if column_rule == 'majority_v1':
        n_free = np.zeros(shape, int)
        n_occupied = np.zeros(shape, int)
        np.add.at(n_free, tuple(ij[band & nav["margin"]].T), 1)
        np.add.at(n_occupied, tuple(ij[band & nav["occupied_all"]].T), 1)
        free = (n_free > 0) & (n_free > n_occupied)
    else:
        free = np.zeros(shape, bool)
        blocked = np.zeros(shape, bool)
        free[tuple(ij[band & nav["margin"]].T)] = True
        blocked[tuple(ij[band & nav["occupied_all"]].T)] = True
        free &= ~blocked
    clearance = ndimage.distance_transform_edt(free) * size
    cores, count = ndimage.label(clearance >= core_clearance_m, structure=np.ones((3, 3)))
    sizes = np.bincount(cores.ravel(), minlength=count + 1)
    cores[sizes[cores] < min_core_cells] = 0
    labels = cores.copy()
    queue = deque(zip(*np.nonzero(labels)))
    while queue:  # geodesic growth: every free cell joins its nearest core
        i, j = queue.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < shape[0] and 0 <= b < shape[1] and free[a, b] and not labels[a, b]:
                labels[a, b] = labels[i, j]
                queue.append((a, b))
    # Merge rooms whose shared border is wider than a door.
    border = {}
    for axis in (0, 1):
        a = labels[:-1, :] if axis == 0 else labels[:, :-1]
        b = labels[1:, :] if axis == 0 else labels[:, 1:]
        touch = (a > 0) & (b > 0) & (a != b)
        for x, y in zip(a[touch], b[touch]):
            pair = (min(x, y), max(x, y))
            border[pair] = border.get(pair, 0) + 1
    parent = {label: label for label in np.unique(labels[labels > 0])}
    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for (x, y), cells in border.items():
        if cells * size > merge_border_m:
            parent[find(y)] = find(x)
    roots = sorted({find(x) for x in parent})
    renumber = np.zeros(labels.max() + 1, int)
    for x in parent:
        renumber[x] = roots.index(find(x)) + 1
    labels = renumber[labels]
    # A room owns its whole floor-plan column, so goals can be low (under tables) or high.
    room_of_cell = labels[tuple(ij.T)] * nav["margin"]
    info = dict(room_count=len(roots), room_cells=np.bincount(labels.ravel(), minlength=len(roots) + 1)[1:].tolist(),
                core_clearance_m=core_clearance_m, merge_border_m=merge_border_m)
    return room_of_cell, info


CEILING_POLICIES = ('median_v1', 'p90_v1')
# p90_v1: the median of the occupied cells above the camera is the tops of
# furniture and door frames while the ceiling is unobserved or sparse (mp3d D0: ceiling_z 0.4-1.4 m above the
# camera against a 2.5 m room), which confined goal heights to <= camera + 1 m; the 90th percentile follows the
# ceiling once any of it is observed.
CEILING_POLICY = {'policy': 'median_v1'}


def room_floor_ceiling(nav, room_cells, camera_z):
    """Floor/ceiling heights from occupied cells in the room's floor-plan columns:
    10th height percentile below the camera (furniture sits above the floor) and
    the median (median_v1) or 90th percentile (p90_v1) above it; camera ∓ 1 m when nothing is observed."""
    keys = np.asarray(nav["keys_numeric"], int)
    # Floor-plan columns of the room as a 2D mask (grid keys are non-negative indices).
    columns = np.zeros(tuple(keys[:, :2].max(axis=0) + 1), bool)
    room_keys = keys[np.asarray(room_cells, bool)]
    columns[room_keys[:, 0], room_keys[:, 1]] = True
    in_room = columns[keys[:, 0], keys[:, 1]]
    z = nav["centers"][in_room & nav["occupied_all"], 2]
    below, above = z[z < camera_z], z[z > camera_z]
    high = 90 if CEILING_POLICY['policy'] == 'p90_v1' else 50
    return (float(np.percentile(below, 10)) if len(below) else camera_z - 1.,
            float(np.percentile(above, high)) if len(above) else camera_z + 1.)


# room_segmentation (2026-11-07, apartment_1 d0 coverage analysis): camera_band_v1 segments the margin cells within
# 0.5 m of the current camera height, so the room count flipped 0-5 with the flight height (goal_heights two_v1
# alternates flight height and floor + 0.65 m); column_stack_v1 projects the cells between the estimated floor
# + STACK_MARGIN_M and ceiling - STACK_MARGIN_M (the camera band when no floor or ceiling is observed yet).
# column_stack_v2 (a flight on apartment_1: the living room persisted as three ledger ids split at the sofa / U
# furniture, each with a need of 50-105 and declared done early): the stack's columns are free by majority of their
# band cells, so furniture with free space above it no longer cuts a room while walls (occupied through the band)
# and doors (merge_border_m) still separate rooms.
ROOM_SEGMENTATIONS = ('camera_band_v1', 'column_stack_v1', 'column_stack_v2')
COLUMN_RULES = ('any_v1', 'majority_v1')
STACK_MARGIN_M = .3
LEDGER_OVERLAP = .5  # a new label keeps a persistent id when the 2-D column overlap reaches this fraction


def scene_floor_ceiling(nav, camera_z):
    """Floor/ceiling heights from the occupied cells in the floor-plan columns of all margin cells (the rules of
    ``room_floor_ceiling``); None when nothing occupied is observed below or above the camera."""
    keys = np.asarray(nav["keys_numeric"], int)
    margin = np.asarray(nav["margin"], bool)
    if not margin.any():
        return None
    columns = np.zeros(tuple(keys[:, :2].max(axis=0) + 1), bool)
    columns[keys[margin, 0], keys[margin, 1]] = True
    in_columns = columns[keys[:, 0], keys[:, 1]]
    z = nav["centers"][in_columns & np.asarray(nav["occupied_all"], bool), 2]
    below, above = z[z < camera_z], z[z > camera_z]
    if not len(below) or not len(above):
        return None
    high = 90 if CEILING_POLICY['policy'] == 'p90_v1' else 50
    return float(np.percentile(below, 10)), float(np.percentile(above, high))


def segment_rooms_policy(nav, camera_z, policy='camera_band_v1', ledger=None, **kwargs):
    """``segment_rooms`` under the named room_segmentation; with a ``RoomLedger`` the labels are persistent ids.
    camera_band_v1 without a ledger is exactly ``segment_rooms(nav, camera_z)``."""
    if policy not in ROOM_SEGMENTATIONS:
        raise ValueError('room_segmentation must be one of ' + ', '.join(ROOM_SEGMENTATIONS))
    z_range = None
    if policy in ('column_stack_v1', 'column_stack_v2'):
        estimate = scene_floor_ceiling(nav, camera_z)
        if estimate is not None and estimate[0] + STACK_MARGIN_M < estimate[1] - STACK_MARGIN_M:
            z_range = (estimate[0] + STACK_MARGIN_M, estimate[1] - STACK_MARGIN_M)
    if policy == 'column_stack_v2' and z_range is not None:
        kwargs = dict(kwargs, column_rule='majority_v1')
    room_of_cell, info = segment_rooms(nav, camera_z, z_range=z_range, **kwargs)
    if policy != 'camera_band_v1':
        info['segmentation'] = policy
        info['segmentation_band'] = ('camera_band_fallback' if z_range is None else
                                     dict(z_low=round(z_range[0], 4), z_high=round(z_range[1], 4)))
        info['column_rule'] = kwargs.get('column_rule', 'any_v1')
    if ledger is not None:
        persistent, receipt = ledger.update(room_of_cell, np.asarray(nav["keys_numeric"], int)[:, :2],
                                            size=float(np.asarray(nav["size"]).reshape(-1)[0]),
                                            merge_border_m=kwargs.get('merge_border_m', 1.2))
        room_of_cell = persistent[room_of_cell]
        info['room_ids'] = receipt['ids']
        info['ledger'] = receipt
    return room_of_cell, info


class RoomLedger:
    """Persistent room identities across catalogs. Each new label is matched to at most one stored room and each
    stored room to at most one label (greedy by shared column count, descending): a label claims a stored id only
    when the two are each other's largest overlap and the shared columns cover at least LEDGER_OVERLAP of the smaller
    of the two column sets (a room being entered grows and keeps its id; no two labels can swap ids). Unmatched labels get
    fresh ids, never renumbered; a stored room not matched this update keeps its columns until re-seen (stale); its
    columns inside a matched label resolve to that label's room. Deep-copied and restored with the planner's other
    policy fields."""
    def __init__(self):
        self.columns, self.next_id, self.updates = {}, 1, 0
        self.current, self._lookup = set(), {}

    def update(self, room_of_cell, keys2d, size=None, merge_border_m=1.2):
        """``size``: the grid cell size (m) for the fragment border rule; without it no label joins a room as a
        fragment."""
        labels = np.asarray(room_of_cell, int)
        keys2d = np.asarray(keys2d, int)
        present = [int(label) for label in np.unique(labels) if label > 0]
        new_columns = {label: set(map(tuple, keys2d[labels == label].tolist())) for label in present}
        shared = {(label, old): len(cols & old_cols) for label, cols in new_columns.items()
                  for old, old_cols in self.columns.items()}
        shared = {pair: n for pair, n in shared.items() if n}
        best_of_label, best_of_old = {}, {}  # largest overlaps; ties (a stale room's columns inside a current one) allowed
        for (label, old), n in shared.items():
            best_of_label[label] = max(best_of_label.get(label, 0), n)
            best_of_old[old] = max(best_of_old.get(old, 0), n)
        assigned, used = {}, set()
        for (label, old), n in sorted(shared.items(), key=lambda item: (-item[1], item[0])):
            if label in assigned or old in used:
                continue
            # mutual best match, and the shared columns cover at least LEDGER_OVERLAP of the SMALLER column set: a room
            # being entered grows by many never-seen columns per catalog and keeps its id (a flight on apartment_1:
            # measuring against the label's own columns spawned ids 1, 2, 3, 4, 6, 7, 8 for three rooms and the focus
            # chased them); a label that is some other room's best match cannot steal this id (no swaps)
            if n < best_of_label[label] or n < best_of_old[old]:
                continue
            if n < LEDGER_OVERLAP * min(len(new_columns[label]), len(self.columns[old])):
                continue
            assigned[label], used = old, used | {old}
        # Fragments (a flight on apartment_1: column_stack_v1 split the living room around U-shaped furniture into
        # 2-3 labels; the leftover labels became ids 2, 3, 5, 6, 7, 9 and id 7 even held the focus for 30 s): a label
        # left unmatched whose shared columns with exactly one stored room (current or stale) are >= LEDGER_OVERLAP of
        # its own columns joins that room's id when it is small against the host (<= 0.5 x the host's stored columns)
        # and touches the host's other columns along more than a door (merge_border_m, the segmentation's own
        # door-closing rule; in one flight the NW room shared half its columns with room 1 through a 0.8 m door and was
        # swallowed for the rest of the flight). Otherwise, as with two comparable hosts or no overlap, a new id.
        fragments = {}
        for label in present:
            if label in assigned or size is None:
                continue
            cols = new_columns[label]
            hosts = [old for old in self.columns if shared.get((label, old), 0) >= LEDGER_OVERLAP * len(cols)]
            if len(hosts) != 1 or len(cols) > LEDGER_OVERLAP * len(self.columns[hosts[0]]):
                continue
            outside = self.columns[hosts[0]] - cols   # the host's columns the label does not cover
            border = sum(1 for (i, j) in cols for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if n in outside)
            if border * float(size) > merge_border_m:
                fragments[label] = hosts[0]
        persistent = np.zeros(int(labels.max(initial=0)) + 1, int)
        receipt = dict(matched={}, new=[], stale=[], fragments={})
        for label in present:
            if label in assigned:
                room = assigned[label]
                receipt['matched'][str(label)] = room
            elif label in fragments:
                room = fragments[label]
                receipt['fragments'][str(label)] = room
            else:
                room, self.next_id = self.next_id, self.next_id + 1
                receipt['new'].append(room)
            persistent[label] = room
        self.current = {int(persistent[label]) for label in present}
        receipt['stale'] = sorted(old for old in self.columns if old not in self.current)
        for label in present:
            if label not in fragments:
                self.columns[int(persistent[label])] = new_columns[label]
        for label, room in fragments.items():  # a room's area is all the labels that carry its id
            self.columns[room] = (self.columns[room] if room in assigned.values() else set()) | new_columns[label]
        self.updates += 1
        # Stale rooms first, current rooms last: a column inside a current room resolves to it.
        self._lookup = {}
        for room in sorted(self.columns, key=lambda room: room in self.current):
            for column in self.columns[room]:
                self._lookup[column] = room
        receipt.update(ids=sorted(self.current), stored=sorted(self.columns), update=self.updates)
        return persistent, receipt

    def room_of_columns(self, ij):
        """Persistent room id per 2-D column key (0 when the column belongs to no stored room)."""
        ij = np.asarray(ij, int).reshape(-1, 2)
        return np.fromiter((self._lookup.get((int(i), int(j)), 0) for i, j in ij), int, len(ij))

    def column_centers(self, room):
        """The stored 2-D column keys of a room as an (n, 2) integer array (empty when unknown)."""
        return np.asarray(sorted(self.columns.get(room, ())), int).reshape(-1, 2)


NEAREST_ROOM_M = .5


def assign_nearest_rooms(room, keys2d, size, max_m=NEAREST_ROOM_M):
    """Cells without a room label take the room of the nearest labelled floor-plan column within ``max_m`` (2-D,
    column centres). Returns ``(room, assigned)``: the updated labels and the mask of cells assigned this way."""
    from scipy.spatial import cKDTree
    room = np.asarray(room, int).copy()
    keys2d = np.asarray(keys2d, int).reshape(-1, 2)
    assigned = np.zeros(len(room), bool)
    unlabelled = np.flatnonzero(room == 0)
    labelled = np.flatnonzero(room > 0)
    if not len(unlabelled) or not len(labelled):
        return room, assigned
    columns, first = np.unique(keys2d[labelled], axis=0, return_index=True)
    column_room = room[labelled][first]
    distance, index = cKDTree(columns * float(size)).query(keys2d[unlabelled] * float(size),
                                                           distance_upper_bound=max_m + 1e-9)
    hit = np.isfinite(distance)
    room[unlabelled[hit]] = column_room[index[hit]]
    assigned[unlabelled[hit]] = True
    return room, assigned
