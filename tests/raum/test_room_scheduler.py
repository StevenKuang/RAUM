"""room_segmentation column_stack_v1 + RoomLedger, room_scheduler need_v1 and commitment_switch arrival_v1 (CPU).

Synthetic grids and planner doubles establish the option contracts; defaults must leave today's behaviour.
"""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning import goal_actions as goal
from raum.planning import room_planner as room
from raum.planning.rooms import RoomLedger, assign_nearest_rooms, segment_rooms, segment_rooms_policy
from test_goal_actions import admission_fixture, batch, proposal, target
from recipes import WORKING_RECIPE

SIZE = .2


def _scene():
    """Two rooms (wall at i=15, 0.8 m door at j 5..8, full height) under a 2.4 m ceiling; a 1.0 m high partition at
    i=7 splits the left room only below 1 m (a counter), so the camera band segments 3 rooms low and 2 rooms high."""
    keys = np.array([(i, j, k) for i in range(31) for j in range(15) for k in range(12)])
    i, j, k = keys.T
    floor_ceiling = (k == 0) | (k == 11)
    wall = (i == 15) & ~((j >= 5) & (j < 9))
    partition = (i == 7) & (k >= 1) & (k <= 4)
    occupied = floor_ceiling | wall | partition
    return dict(keys_numeric=keys, centers=(keys + .5) * SIZE, size=SIZE, margin=~occupied, occupied_all=occupied,
                origin=np.zeros(3))


def test_column_stack_segmentation_does_not_move_with_the_flight_height():
    nav = _scene()
    low, high = .9, 1.7   # camera bands 0.4..1.4 m (partition inside) and 1.2..2.2 m (above it)
    band_low, band_high = segment_rooms(nav, low)[1], segment_rooms(nav, high)[1]
    assert (band_low['room_count'], band_high['room_count']) == (3, 2)   # the measured flip
    stack_low, info_low = segment_rooms_policy(nav, low, 'column_stack_v1')
    stack_high, info_high = segment_rooms_policy(nav, high, 'column_stack_v1')
    assert np.array_equal(stack_low, stack_high) and info_low['room_count'] == info_high['room_count']
    assert info_low['segmentation'] == 'column_stack_v1'
    assert .4 <= info_low['segmentation_band']['z_low'] < info_low['segmentation_band']['z_high'] <= 2.1
    # camera_band_v1 through the policy entry is exactly segment_rooms.
    default, default_info = segment_rooms_policy(nav, low, 'camera_band_v1')
    assert np.array_equal(default, segment_rooms(nav, low)[0]) and default_info == band_low
    with pytest.raises(ValueError, match='room_segmentation'):
        segment_rooms_policy(nav, low, 'stack')


def _furnished_scene(furniture_top_k, gap_cells=1):
    """Two rooms (wall at i=15 with a 0.8 m door, floor k=0, ceiling k=11) and a piece of furniture across the left
    room at i=7 (occupied k=1..furniture_top_k) leaving ``gap_cells`` free columns at j=0."""
    keys = np.array([(i, j, k) for i in range(31) for j in range(15) for k in range(12)])
    i, j, k = keys.T
    wall = (i == 15) & ~((j >= 5) & (j < 9))
    furniture = (i == 7) & (j >= gap_cells) & (k >= 1) & (k <= furniture_top_k)
    occupied = (k == 0) | (k == 11) | wall | furniture
    return dict(keys_numeric=keys, centers=(keys + .5) * SIZE, size=SIZE, margin=~occupied, occupied_all=occupied,
                origin=np.zeros(3))


def test_column_stack_v2_keeps_a_room_whole_across_furniture_but_splits_at_doors_and_wardrobes():
    # A sofa (0.2..1.0 m, free above): column_stack_v1 blocks its columns (any occupied cell in the band) and the
    # 0.2 m gap is no door, so the left room splits in two; v2 (free cells outnumber occupied: 6 vs 4 of the band's
    # 10 levels) keeps it whole, and the wall with its 0.8 m door still separates the two rooms.
    nav = _furnished_scene(furniture_top_k=4)
    labels_v1, info_v1 = segment_rooms_policy(nav, .9, 'column_stack_v1')
    labels_v2, info_v2 = segment_rooms_policy(nav, .9, 'column_stack_v2')
    assert info_v1['room_count'] == 3 and info_v2['room_count'] == 2 and info_v2['column_rule'] == 'majority_v1'
    left = labels_v2[(nav['keys_numeric'][:, 0] < 15) & (labels_v2 > 0)]
    right = labels_v2[(nav['keys_numeric'][:, 0] > 15) & (labels_v2 > 0)]
    assert len(set(left)) == 1 and len(set(right)) == 1 and set(left) != set(right)
    # A wardrobe (0.2..2.0 m: 9 of 10 band levels occupied) blocks its columns under both rules: the room splits.
    nav = _furnished_scene(furniture_top_k=9)
    assert segment_rooms_policy(nav, .9, 'column_stack_v2')[1]['room_count'] == 3
    # Without a floor/ceiling estimate v2 falls back to the camera band exactly like v1.
    nav = _furnished_scene(furniture_top_k=4)
    nav = dict(nav, occupied_all=nav['occupied_all'] & (nav['keys_numeric'][:, 2] != 11))
    labels, info = segment_rooms_policy(nav, .9, 'column_stack_v2')
    assert info['segmentation_band'] == 'camera_band_fallback' and info['column_rule'] == 'any_v1'
    assert np.array_equal(labels, segment_rooms(nav, .9)[0])
    with pytest.raises(ValueError, match='column_rule'):
        segment_rooms(nav, .9, column_rule='most')


def test_column_stack_falls_back_to_the_camera_band_without_floor_or_ceiling():
    nav = _scene()
    nav = dict(nav, occupied_all=nav['occupied_all'] & (nav['keys_numeric'][:, 2] != 11))  # ceiling unobserved
    labels, info = segment_rooms_policy(nav, .9, 'column_stack_v1')
    assert info['segmentation_band'] == 'camera_band_fallback'
    assert np.array_equal(labels, segment_rooms(nav, .9)[0])


def _ledger_update(ledger, columns_by_label, size=SIZE):
    """Feed a label field over the given 2-D columns (one cell per column) to the ledger."""
    keys, labels = [], []
    for label, columns in columns_by_label.items():
        for column in columns:
            keys.append(column); labels.append(label)
    return ledger.update(np.asarray(labels, int), np.asarray(keys, int), size=size)


def test_ledger_keeps_identities_across_renumbered_labels_and_merges_one_to_one():
    a = [(i, j) for i in range(0, 6) for j in range(0, 6)]
    b = [(i, j) for i in range(10, 16) for j in range(0, 6)]
    ledger = RoomLedger()
    persistent, receipt = _ledger_update(ledger, {1: a, 2: b})
    assert persistent.tolist() == [0, 1, 2] and receipt['new'] == [1, 2]
    # Renumbered labels (sorted roots change): identities follow the columns, not the label numbers.
    persistent, receipt = _ledger_update(ledger, {1: b, 2: a})
    assert persistent.tolist() == [0, 2, 1] and receipt['new'] == [] and receipt['matched'] == {'1': 2, '2': 1}
    # A room that grew by a third keeps its id (the old columns are >= 0.5 of the label).
    grown = a + [(i, j) for i in range(6, 8) for j in range(0, 6)]
    persistent, _ = _ledger_update(ledger, {1: grown, 2: b})
    assert persistent.tolist() == [0, 1, 2]
    # A door opened: one label covers both rooms -> it keeps the id it overlaps most (1); 2 is stale, never renumbered,
    # and its columns inside the current room resolve to 1.
    bridge = [(i, j) for i in range(8, 10) for j in range(0, 6)]
    persistent, receipt = _ledger_update(ledger, {1: grown + bridge + b})
    assert persistent.tolist() == [0, 1] and receipt['stale'] == [2] and 2 in ledger.columns
    assert ledger.room_of_columns([(12, 2)]).tolist() == [1]
    # A new disjoint room gets a fresh id (3), the merged room keeps 1.
    c = [(i, j) for i in range(20, 24) for j in range(0, 6)]
    persistent, receipt = _ledger_update(ledger, {1: c, 2: grown + bridge + b})
    assert persistent.tolist() == [0, 3, 1] and receipt['new'] == [3] and receipt['stale'] == [2]
    assert ledger.room_of_columns([(0, 0), (12, 2), (21, 1), (29, 9)]).tolist() == [1, 1, 3, 0]
    # The door closed again: the stale room is re-seen and gets its old id back.
    persistent, receipt = _ledger_update(ledger, {1: grown, 2: b, 3: c})
    assert persistent.tolist() == [0, 1, 2, 3] and receipt['stale'] == []
    # The planner's rollback copy is independent.
    twin = copy.deepcopy(ledger)
    _ledger_update(twin, {1: [(40, 40)]})
    assert twin.next_id == 5 and ledger.next_id == 4


def test_ledger_ids_follow_the_area_when_a_room_grows_and_never_swap_between_labels():
    """Ids follow areas, not label numbers (the segmentation renumbers labels every catalog). A room being entered
    grows by many never-seen columns and keeps its id (a flight on apartment_1 spawned ids 1, 2, 3, 4, 6, 7, 8 for
    three rooms when the shared columns were measured against the label's own size); a label with no overlap is a
    new room; two labels splitting one old id: the larger overlap keeps it, the other is new (one-to-one)."""
    s_room = [(i, j) for i in range(0, 10) for j in range(0, 6)]      # id 1
    s_part = [(i, j) for i in range(10, 14) for j in range(0, 5)]     # id 2: a 20-column room seen through a door
    ledger = RoomLedger()
    assert _ledger_update(ledger, {1: s_room, 2: s_part})[0].tolist() == [0, 1, 2]
    nw_room = [(i, j) for i in range(20, 36) for j in range(0, 5)]    # 80 new columns of the room being entered
    persistent, receipt = _ledger_update(ledger, {1: nw_room + s_part, 2: s_room})
    assert persistent.tolist() == [0, 2, 1] and receipt['new'] == [] and receipt['stale'] == []   # ids follow areas
    far_room = [(i, j) for i in range(50, 60) for j in range(0, 5)]
    persistent, receipt = _ledger_update(ledger, {1: s_room, 2: nw_room + s_part, 3: far_room})
    assert persistent.tolist() == [0, 1, 2, 3] and receipt['new'] == [3]                           # no overlap: new
    # Fragments (the living room split around U-shaped furniture): the larger label keeps the id by mutual
    # best match; the small leftover (<= half the host) lying inside that room and touching its other columns along
    # more than a door (9 cells = 1.8 m > 1.2 m) carries the same id (no new id); the room's area is both.
    living = [(i, j) for i in range(0, 10) for j in range(0, 9)]        # 90 columns
    ledger = RoomLedger()
    _ledger_update(ledger, {1: living})
    left, rest = [c for c in living if c[0] < 2], [c for c in living if c[0] >= 2]
    persistent, receipt = _ledger_update(ledger, {1: left, 2: rest})
    assert persistent.tolist() == [0, 1, 1] and receipt['matched'] == {'2': 1} and receipt['new'] == []
    assert receipt['fragments'] == {'1': 1} and ledger.columns[1] == set(living) and ledger.next_id == 2
    # Two labels of comparable size covering one stored room (the leftover, grown by new columns, exceeds half the
    # host's 90 stored columns): the larger overlap keeps the id, the other is new.
    ledger = RoomLedger()
    _ledger_update(ledger, {1: living})
    grown_left = [c for c in living if c[0] < 4] + [(i, j) for i in range(10, 13) for j in range(0, 9)]   # 63 columns
    persistent, receipt = _ledger_update(ledger, {1: grown_left, 2: [c for c in living if c[0] >= 4]})
    assert persistent.tolist() == [0, 2, 1] and receipt['new'] == [2] and receipt['fragments'] == {}
    # A label overlapping two stored rooms comparably (half each) is neither's fragment: a new id.
    ledger = RoomLedger()
    _ledger_update(ledger, {1: s_room, 2: s_part})
    persistent, receipt = _ledger_update(ledger, {1: s_room[10:], 2: s_part[10:], 3: s_room[:10] + s_part[:10]})
    assert persistent.tolist() == [0, 1, 2, 3] and receipt['new'] == [3] and receipt['fragments'] == {}
    # Without a cell size (no border rule) nothing joins as a fragment.
    ledger = RoomLedger()
    _ledger_update(ledger, {1: living}, size=None)
    assert _ledger_update(ledger, {1: left, 2: rest}, size=None)[1]['new'] == [2]


def test_door_connected_rooms_stay_separate_while_an_enclosed_leftover_joins():
    """In one flight, after the 0.8 m west door was crossed, the NW label shared half its columns with room 1 (the door and
    part of NW had carried label 1 in earlier catalogs) and joined id 1 for the rest of the flight (55 fragment
    events). A label that touches the host's other columns only through a door is a room of its own."""
    s_room = [(i, j) for i in range(0, 10) for j in range(0, 9)]                       # 90 columns
    door = [(10, 4), (11, 4)]                                                           # 0.2 m wide passage
    nw_near = [(i, j) for i in range(12, 18) for j in range(0, 5)]                      # NW part seen from the door
    nw_room = [(i, j) for i in range(12, 18) for j in range(0, 9)]                      # the whole NW room (54)
    ledger = RoomLedger()
    assert _ledger_update(ledger, {1: s_room + door + nw_near})[0].tolist() == [0, 1]  # one label so far (id 1: 122)
    persistent, receipt = _ledger_update(ledger, {1: s_room, 2: nw_room + door})
    assert persistent.tolist() == [0, 1, 2] and receipt['new'] == [2] and receipt['fragments'] == {}
    assert receipt['matched'] == {'1': 1}
    # The same leftover enclosed by the host along a wide border (a bay of the living room) does join.
    ledger = RoomLedger()
    bay = [(i, j) for i in range(10, 13) for j in range(0, 9)]                          # 27 columns, 9-cell border
    _ledger_update(ledger, {1: s_room + bay})
    persistent, receipt = _ledger_update(ledger, {1: s_room, 2: bay})
    assert persistent.tolist() == [0, 1, 1] and receipt['fragments'] == {'2': 1}


def test_unlabelled_cells_take_the_nearest_labelled_column_within_half_a_metre():
    keys = np.array([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (6, 0), (7, 0), (11, 0), (10, 4), (3, 9)])
    room = np.array([1, 1, 0, 0, 0, 2, 2, 0, 0, 0])
    assigned_room, assigned = assign_nearest_rooms(room, keys, .2)
    # i=2 -> room 1 (0.2 m), i=3 -> room 1 (0.4 m vs 0.6 m), i=4 -> room 2 (0.4 m vs 0.6 m), i=11 -> none (0.8 m),
    # (10, 4) and (3, 9) too far.
    assert assigned_room.tolist() == [1, 1, 1, 1, 2, 2, 2, 0, 0, 0]
    assert assigned.tolist() == [False, False, True, True, True, False, False, False, False, False]
    same, none = assign_nearest_rooms(np.zeros(3, int), keys[:3], .2)
    assert same.tolist() == [0, 0, 0] and not none.any()


def test_ledger_ids_persist_through_the_planner_segmentation():
    nav = _scene()
    ledger = RoomLedger()
    first, info = segment_rooms_policy(nav, 1.7, 'column_stack_v1', ledger)
    assert info['room_ids'] == sorted(set(first[first > 0]))
    # The same scene from another height: identities follow the columns.
    again, info2 = segment_rooms_policy(nav, .9, 'column_stack_v1', ledger)
    assert np.array_equal(first, again) and info2['ledger']['new'] == []


def _scheduler_planner(**options):
    planner = object.__new__(room.RoomOnlinePolicy)
    ledger = RoomLedger()
    columns = {1: [(i, j) for i in range(0, 5) for j in range(0, 5)],
               2: [(i, j) for i in range(10, 15) for j in range(0, 5)],
               3: [(i, j) for i in range(15, 20) for j in range(0, 5)]}
    _ledger_update(ledger, columns)
    planner._room_ledger, planner._room_focus = ledger, None
    planner._context = dict(now=1.)
    planner.room_scheduler, planner.room_segmentation = 'need_v1', 'column_stack_v1'
    planner.room_leave_need, planner.room_focus_gain, planner.room_done_multiplier = 50., 5., .5
    for name, value in options.items():
        setattr(planner, name, value)
    planner._last_explore_view = None
    # Reachable cells: one per room at k = 2, the room's first column; two more at a frontier (columns 30 and 31,
    # 8-connected: one cluster, no room) that the frontier tests switch on.
    indices = np.arange(5)
    keys = np.array([(0, 0, 2), (10, 0, 2), (15, 0, 2), (30, 0, 2), (31, 1, 2)])
    nav = dict(origin=np.zeros(3), size=SIZE, centers=(keys + .5) * SIZE, keys_numeric=keys, frontier=np.zeros(5, bool))
    room_cells = dict(indices=indices, room=np.array([1, 2, 3, 0, 0]))
    return planner, nav, room_cells, columns


def _need(planner, columns, counts, extra=()):
    """Unexplored voxel centres: ``counts[room]`` voxels in the room's columns (plus 7 in no room, far away) and
    ``extra`` (x, y) points."""
    points = []
    for room_id, count in counts.items():
        column = columns[room_id]
        for n in range(count):
            i, j = column[n % len(column)]
            points.append(((i + .5) * SIZE, (j + .5) * SIZE, .3 + .2 * (n // len(column))))
    points += [((60 + n) * SIZE, SIZE, .5) for n in range(7)]
    points += [(x, y, .5) for x, y in extra]
    points = np.asarray(points, float)
    planner._evidence = SimpleNamespace(voxel_map=SimpleNamespace(
        unexplored_mask=np.ones(len(points), bool), voxel_centers=points))


def test_need_v1_focus_follows_need_with_hysteresis_and_sets_the_multipliers():
    planner, nav, cells, columns = _scheduler_planner()
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]   # in room 1; room 2 at 1.65 m (3.3 s), room 3 at 2.63 m (5.3 s)
    rooms = dict(current_room=1)
    _need(planner, columns, {1: 200, 2: 100, 3: 120})
    result = planner._room_schedule(nav, rooms, cells, current)
    receipt = result['receipt']
    assert receipt['need'] == {'1': 200, '2': 100, '3': 120} and receipt['unassigned_need_voxels'] == 7
    assert result['focus'] == 1 and planner._room_focus['focus'] == 1   # current room still needs work
    assert result['multiplier'](dict(room=1)) == 5. and result['multiplier'](dict(room=2)) == 1.
    assert result['multiplier'](dict(room=1, map_driven=True)) == 1. and result['multiplier'](dict(room=0)) == 1.
    assert receipt['travel_source'] == 'straight_line' and receipt['travel_s']['2'] == pytest.approx(3.3, abs=.05)
    # The current room is finished: the focus moves to the best need / (1 + travel): room 2 (100 / 4.3) over room 3 (120 / 6.3).
    _need(planner, columns, {1: 10, 2: 100, 3: 120})
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['focus'] == 2 and result['receipt']['done_rooms'] == [1]
    assert result['multiplier'](dict(room=1)) == .5 and result['multiplier'](dict(room=2)) == 5. and result['multiplier'](dict(room=3)) == 1.
    assert len(planner._room_focus['events']) == 2 and planner._room_focus['events'][-1]['focus'] == 2
    # Hysteresis: room 3 wins the score at 148 (23.6 vs 23.3) but must exceed 1.5 x the focus room's need to take over.
    _need(planner, columns, {1: 10, 2: 100, 3: 148})
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['focus'] == 2 and result['receipt']['score']['3'] > result['receipt']['score']['2']
    _need(planner, columns, {1: 10, 2: 100, 3: 160})
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['focus'] == 3 and result['receipt']['switch_events'][-1]['previous'] == 2
    # Arriving in the focus room keeps it; a finished focus room releases immediately.
    assert planner._room_schedule(nav, dict(current_room=3), cells, current)['focus'] == 3
    _need(planner, columns, {1: 10, 2: 100, 3: 20})
    assert planner._room_schedule(nav, dict(current_room=3), cells, current)['focus'] == 2
    # The focus state is a policy field: rolled back with the catalog.
    assert '_room_focus' in goal.POLICY_FIELDS and '_room_ledger' in goal.POLICY_FIELDS


def test_need_v1_releases_a_focus_room_whose_need_stops_falling():
    planner, nav, cells, columns = _scheduler_planner(room_stall_s=30., _room_refused_rows={1: 4})
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]
    rooms = dict(current_room=1)
    def decide(now, counts):
        planner._context = dict(now=now)
        _need(planner, columns, counts)
        return planner._room_schedule(nav, rooms, cells, current)
    result = decide(0., {1: 200, 2: 100, 3: 120})
    assert result['focus'] == 1 and result['receipt']['progress']['drop'] == 20. and result['receipt']['refused_rows'] == {'1': 4}
    # Falling by more than the drop (10 % of 200 = 20 voxels) restarts the clock.
    assert decide(20., {1: 170, 2: 100, 3: 120})['receipt']['progress']['anchor_now'] == 20.
    # 73 -> 58 (as in a flight): under the drop; after room_stall_s without progress the room is released.
    assert decide(45., {1: 160, 2: 100, 3: 120})['focus'] == 1
    result = decide(51., {1: 155, 2: 100, 3: 120})
    assert result['focus'] == 2 and result['receipt']['stall_release']['room'] == 1 and 1 in result['done']
    assert result['receipt']['stalled_rooms']['1']['need'] == 155 and result['multiplier'](dict(room=1)) == .5
    assert planner._room_focus['events'][-2]['event'] == 'stall_release' and planner._room_focus['events'][-1]['focus'] == 2
    # Still stalled while nothing new appears; re-opened when the need grows by the drop (new area seen).
    assert decide(55., {1: 160, 2: 100, 3: 120})['focus'] == 2
    result = decide(60., {1: 400, 2: 100, 3: 120})
    assert result['receipt']['stalled_rooms'] == {} and result['focus'] == 1
    # An explicit drop parameter replaces the 10 % / 20 voxel rule.
    planner.room_stall_drop, planner._room_focus = 5., None
    assert decide(70., {1: 200, 2: 100, 3: 120})['receipt']['progress']['drop'] == 5.


DIM = (40, 6, 4)


def _dense_nav(frontier_columns=(), walls=(), unknown_from=None):
    """A dense 8 x 1.2 x 0.8 m grid (floor k=0, ceiling k=3, optional full-height walls at the given i); frontier
    cells at the given (i, j) columns at k=2; the reachable cells are the three room cells and the frontier cells.
    ``unknown_from``: cells with i >= this are unexplored (never observed) instead of observed free."""
    keys = np.stack(np.unravel_index(np.arange(np.prod(DIM)), DIM), axis=1)
    occupied = (keys[:, 2] == 0) | (keys[:, 2] == 3) | np.isin(keys[:, 0], list(walls))
    unexplored = np.zeros(len(keys), bool) if unknown_from is None else (keys[:, 0] >= unknown_from) & ~occupied
    frontier = np.zeros(len(keys), bool)
    cells = [np.ravel_multi_index(c, DIM) for c in ((0, 0, 2), (10, 0, 2), (15, 0, 2))]
    for i, j in frontier_columns:
        index = np.ravel_multi_index((i, j, 2), DIM)
        frontier[index] = True
        cells.append(index)
    raw = ~occupied & ~unexplored
    nav = dict(origin=np.zeros(3), size=SIZE, centers=(keys + .5) * SIZE, keys_numeric=keys, keys=[tuple(k) for k in keys],
               frontier=frontier, occupied_all=occupied, margin=raw, raw=raw, unexplored=unexplored)
    return nav, dict(indices=np.asarray(cells), room=np.array([1, 2, 3] + [0] * len(frontier_columns)))


def test_need_v1_focuses_a_frontier_cluster_when_no_room_is_a_candidate():
    planner, _, _, columns = _scheduler_planner()
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]
    rooms = dict(current_room=1)
    behind = [(33.5 * SIZE, .5 * SIZE), (34.5 * SIZE, .5 * SIZE), (35.5 * SIZE, 1.5 * SIZE)]   # within 2 m of the cluster
    # All rooms done and no frontier: focus none, multipliers as today.
    nav, cells = _dense_nav()
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=behind)
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['focus'] is None and result['receipt']['focus_kind'] == 'none' and result['receipt']['frontier'] is None
    assert result['multiplier'](dict(room=1)) == .5 and result['multiplier'](dict(room=0, xyz=[6.3, .1, .5])) == 1.
    assert result['frontier_proposal'] is None
    # A frontier cluster (two 8-connected columns) whose flood reaches the unexplored voxels behind it: the focus.
    nav, cells = _dense_nav([(30, 0), (31, 1)])
    result = planner._room_schedule(nav, rooms, cells, current)
    receipt = result['receipt']
    assert result['focus'] is None and receipt['focus_kind'] == 'frontier' and receipt['frontier_clusters'] == 1
    assert receipt['frontier']['cluster_cells'] == 2 and receipt['frontier']['frontier_cells'] == 2
    assert receipt['frontier']['unexplored_voxels'] == 3
    assert receipt['frontier']['travel_s'] == pytest.approx(np.linalg.norm([6.1 - .5, .1 - .5]) / .5, abs=.02)
    assert result['multiplier'](dict(room=0, xyz=[6.3, .1, .5])) == 5.      # near the cluster's cells
    assert result['multiplier'](dict(room=1, xyz=[6.3, .1, .5])) == 5.      # even when labelled with a done room
    assert result['multiplier'](dict(room=1, xyz=[.5, .5, .5])) == .5       # done room, away from the cluster
    assert result['multiplier'](dict(room=0, xyz=[9., .1, .5])) == 1.       # 2.8 m away
    assert planner._room_focus['events'][-1]['event'] == 'frontier_focus'
    # No slate row within frontier_focus_m of the cells: the cluster's own nearest reachable cell is proposed.
    proposal = result['frontier_proposal']
    assert (proposal['index'], proposal['room']) == (int(np.ravel_multi_index((30, 0, 2), DIM)), 0)
    assert proposal['xyz'] == pytest.approx([6.1, .1, .5])
    assert planner._room_schedule(nav, rooms, cells, current, proposals=[dict(xyz=[6.3, .1, .5])])['frontier_proposal'] is None
    # The same unexplored voxels behind a sealed wall at i=32 are not reachable: the cluster scores 0 (a 2 m radius
    # would still count 3) and the focus stays none; another cluster with reachable space scores its count.
    nav, cells = _dense_nav([(30, 0), (31, 1)], walls=(32,))
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['receipt']['focus_kind'] == 'none' and result['receipt']['frontier_clusters'] == 1
    nav, cells = _dense_nav([(30, 0), (31, 1), (20, 3)], walls=(32,))
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=behind + [(21.5 * SIZE, 3.5 * SIZE), (22.5 * SIZE, 3.5 * SIZE)])
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['receipt']['frontier']['unexplored_voxels'] == 2 and result['receipt']['frontier']['centre'] == pytest.approx([4.1, .7], abs=1e-6)
    # Hysteresis: the kept cluster (3 voxels at (20, 3)) holds against 4 voxels behind the other; 5 (> 1.5 x 3) take over.
    nav, cells = _dense_nav([(30, 0), (31, 1), (20, 3)])
    near3 = [(21.5 * SIZE, 3.5 * SIZE), (22.5 * SIZE, 3.5 * SIZE), (21.5 * SIZE, 4.5 * SIZE)]
    behind5 = [((i + .5) * SIZE, (j + .5) * SIZE) for i in (33, 34, 35) for j in (0, 1)][:5]
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=behind5[:4] + near3)
    assert planner._room_schedule(nav, rooms, cells, current)['receipt']['frontier']['centre'] == pytest.approx([4.1, .7], abs=1e-6)
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=behind5 + near3)
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['receipt']['frontier']['centre'] == pytest.approx([6.2, .2], abs=1e-6) and result['receipt']['frontier']['unexplored_voxels'] == 5
    # The gain lands on the cluster's frontier CELLS: a long cluster's far cell qualifies although it is 1.4 m from
    # the centre (in one flight the centre lay in unobserved space and no proposal qualified for 45 s).
    nav, cells = _dense_nav([(i, 0) for i in range(25, 40)])
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=[(27.5 * SIZE, 2.5 * SIZE)] * 3)
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['receipt']['frontier']['centre'] == pytest.approx([6.5, .1], abs=1e-6)
    assert result['multiplier'](dict(room=0, xyz=[7.9, .1, .5])) == 5. and result['multiplier'](dict(room=0, xyz=[6.5, 1.3, .5])) == 1.
    # Unexplored voxels inside a done room's columns do not count for a cluster.
    nav, cells = _dense_nav([(0, 0)])
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=[(1.5 * SIZE, 1.5 * SIZE)] * 9)
    assert planner._room_schedule(nav, rooms, cells, current)['receipt']['focus_kind'] == 'none'
    # A room known at that place takes over: the normal room focus.
    nav, cells = _dense_nav([(30, 0), (31, 1)])
    _need(planner, columns, {1: 10, 2: 120, 3: 10}, extra=behind)
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['focus'] == 2 and result['receipt']['focus_kind'] == 'room' and result['receipt']['frontier'] is None


def test_frontier_flood_does_not_cross_a_sealed_wall_into_deep_unknown():
    """In one flight the flood crossed a sealed wall into the unknown beyond it (non-occupied) and counted 112 phantom
    voxels. Unknown voxels pass only when they touch observed free space; deep unknown never does."""
    planner, _, _, columns = _scheduler_planner()
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]
    rooms = dict(current_room=1, floor_z=.1, ceiling_z=.7)
    behind = [((i + .5) * SIZE, (j + .5) * SIZE) for i in range(33, 36) for j in range(0, 6)]
    # Sealed wall at i=32 with unknown space beyond it (and the need voxels inside that unknown): nothing is reachable.
    nav, cells = _dense_nav([(30, 0), (31, 1)], walls=(32,), unknown_from=33)
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=behind)
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['receipt']['focus_kind'] == 'none' and result['receipt']['frontier_clusters'] == 1
    # The same unknown region without the wall: its first shell (adjacent to free) is observable and counted; voxels
    # deeper than one cell behind the shell are not reached (not observable from any free voxel).
    nav, cells = _dense_nav([(30, 0), (31, 1)], unknown_from=33)
    result = planner._room_schedule(nav, rooms, cells, current)
    assert result['receipt']['focus_kind'] == 'frontier' and result['receipt']['frontier']['unexplored_voxels'] == 6   # i = 33, j 0..5
    # Voxels above the estimated ceiling are outside the band and never counted.
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=[])
    planner._evidence.voxel_map.voxel_centers = np.array([[33.5 * SIZE, .5 * SIZE, 2.5]])
    planner._evidence.voxel_map.unexplored_mask = np.ones(1, bool)
    assert planner._room_schedule(nav, rooms, cells, current)['receipt']['focus_kind'] == 'none'


def test_frontier_focus_is_released_when_its_count_stops_falling():
    planner, _, _, columns = _scheduler_planner(room_stall_s=30.)
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]
    rooms = dict(current_room=1)
    nav, cells = _dense_nav([(30, 0), (31, 1)])
    behind = [((i + .5) * SIZE, (j + .5) * SIZE) for i in range(33, 36) for j in range(0, 6)]   # 18 distinct voxels
    def decide(now, voxels):
        planner._context = dict(now=now)
        _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=voxels)
        return planner._room_schedule(nav, rooms, cells, current)['receipt']
    receipt = decide(0., behind)
    assert receipt['focus_kind'] == 'frontier' and receipt['frontier_progress'] == dict(anchor_count=18, anchor_now=0.)
    assert decide(20., behind[:16])['frontier_progress']['anchor_now'] == 20.   # fell by >= 10 %: the clock restarts
    assert decide(45., behind[:16])['focus_kind'] == 'frontier'                   # 25 s without progress: still held
    receipt = decide(51., behind[:16])
    assert receipt['focus_kind'] == 'none' and receipt['frontier_stall_release']['unexplored_voxels'] == 16
    assert len(receipt['stalled_frontiers']) == 1 and receipt['stalled_frontiers'][0]['count'] == 16
    assert decide(55., behind[:16])['focus_kind'] == 'none'                       # stalled while nothing new appears
    receipt = decide(60., behind)                                                 # the count grew: released again
    assert receipt['focus_kind'] == 'frontier' and receipt['stalled_frontiers'] == []


def test_option_validation_defaults_and_name_suffixes():
    assert goal.room_option_kwargs(SimpleNamespace()) == {}
    assert goal.room_option_kwargs(SimpleNamespace(room_leave_need=50., room_focus_gain=5., commitment_switch='ratio_v1')) == {}
    assert goal.room_option_kwargs(SimpleNamespace(room_segmentation='column_stack_v1', room_scheduler='need_v1',
                                                   room_leave_need=80.)) == dict(
        room_segmentation='column_stack_v1', room_scheduler='need_v1', room_leave_need=80.)
    planner = goal.GoalActionPlanner()
    assert (planner.room_segmentation, planner.room_scheduler, planner.commitment_switch) == ('camera_band_v1', 'none', 'ratio_v1')
    assert planner._room_ledger is None and planner._room_focus is None
    for bad, match in [(dict(room_segmentation='stack_v1'), 'room_segmentation'),
                       (dict(room_scheduler='greedy'), 'room_scheduler'),
                       (dict(commitment_switch='hold'), 'commitment_switch'),
                       (dict(room_segmentation='column_stack_v1', room_scheduler='need_v1'), 'global'),
                       (dict(room_scheduler='need_v1', goal_candidates='global'), 'column_stack_v1'),
                       (dict(commitment_switch='arrival_v1'), 'column_stack_v1'),
                       (dict(room_segmentation='column_stack_v1', room_scheduler='need_v1', goal_candidates='global',
                             room_focus_gain=0.), 'room_focus_gain'),
                       (dict(room_segmentation='column_stack_v1', room_leave_need=-1), 'room_leave_need'),
                       (dict(room_stall_s=0), 'room_stall_s'), (dict(room_stall_drop=-1), 'room_stall_drop'),
                       (dict(commitment_grace_s='long'), 'commitment_grace_s'),
                       (dict(frontier_reach_m=0), 'frontier_reach_m'), (dict(frontier_focus_m=-.5), 'frontier_focus_m')]:
        with pytest.raises(ValueError, match=match):
            goal.GoalActionPlanner(**bad)
    full = goal.GoalActionPlanner(goal_candidates='global', room_segmentation='column_stack_v1', room_scheduler='need_v1',
                                  room_leave_need=80, room_done_multiplier=.5, commitment_switch='arrival_v1')
    assert isinstance(full._room_ledger, RoomLedger) and full.room_leave_need == 80.
    assert (full.room_stall_s, full.room_stall_drop, full.commitment_grace_s) == (30., None, 10.)


def _agent_options(tmp_path, **updates):
    from pathlib import Path
    import yaml
    from test_goal_score_lifetime_options import GOAL_PROCESS_DEFAULTS
    path = Path(__file__).resolve().parents[2] / WORKING_RECIPE
    value = yaml.safe_load(path.read_text())['method_options']
    for key in GOAL_PROCESS_DEFAULTS:  # the host-only process options the lifetime test also strips
        value.pop(key, None)
    value.update(output_dir=str(tmp_path / 'agent'), episode_id='test-episode', goal_candidates='global',
                 global_room_focus='legacy5_v1', **updates)
    return value


@pytest.mark.parametrize('switch,current_room,expected', [('ratio_v1', 1, 0), ('arrival_v1', 1, 2), ('arrival_v1', 2, 0)])
def test_arrival_v1_holds_a_cross_room_commitment_where_ratio_v1_switches(monkeypatch, switch, current_room, expected):
    value, _, request = admission_fixture(monkeypatch)
    value.goal_admission_policy = 'first_feasible_v1'; value.goal_candidates = 'global'
    value.commitment_switch = switch
    rows = [dict(proposal(gain=2., index=0), room=1), dict(proposal(gain=.9, index=1), room=1),
            dict(proposal(gain=.8, index=2), room=2)]
    original = batch(rows)
    original['proposal_slate'] = dict(rooms=dict(current_room=current_room, room_count=2))
    committed = goal.ranked_goals([dict(proposal(gain=.8, index=2), room=2)])[0]
    value._committed_goal = copy.deepcopy(committed)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    selected = receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['position_id'] == expected and selected['final_jit_revalidation'] and selected['room'] == (1 if expected == 0 else 2)
    if switch == 'ratio_v1':
        assert 'commitment_switch' not in receipt
    else:
        assert receipt['commitment_switch'] == dict(policy='arrival_v1', kept_room=2, current_room=current_room,
                                                    held=current_room != 2)


def test_arrival_v1_follows_the_commitment_to_the_re_proposed_goal_at_the_same_place(monkeypatch):
    value, _, request = admission_fixture(monkeypatch)
    value.goal_admission_policy = 'first_feasible_v1'; value.goal_candidates = 'global'
    value.commitment_switch = 'arrival_v1'
    # The next catalog re-proposes the committed goal (room 2) at the same place with a fresh gain (a new goal_id).
    rows = [dict(proposal(gain=2., index=0), room=1), dict(proposal(gain=.85, index=2), room=2)]
    original = batch(rows)
    original['proposal_slate'] = dict(rooms=dict(current_room=1))
    original['room_scheduler'] = dict(need={'1': 300, '2': 120})
    stale = goal.ranked_goals([dict(proposal(gain=.7, index=2), room=2)])[0]
    value._committed_goal = copy.deepcopy(stale)
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    fresh = next(g for g in original['goals'] if g['position_id'] == 2)
    assert receipt['commitment_identity']['previous_goal_id'] == stale['goal_id']
    assert receipt['commitment_identity']['goal_id'] == fresh['goal_id'] and value._committed_goal['gain'] == .85
    selected = receipt['rows'][receipt['room_choice']['selected_row']]
    assert selected['position_id'] == 2 and receipt['commitment_switch']['held'] is True
    assert all(row['goal_id'] != stale['goal_id'] for row in receipt['rows'])  # no stale copy competed
    # A same-place goal in another room is not the same commitment.
    value._committed_goal = copy.deepcopy(dict(stale, room=3))
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    assert 'commitment_identity' not in receipt


def test_arrival_v1_grace_keeps_a_refused_cross_room_commitment_then_releases(monkeypatch):
    value, _, request = admission_fixture(monkeypatch)
    value.goal_admission_policy = 'first_feasible_v1'; value.goal_candidates = 'global'
    value.commitment_switch = 'arrival_v1'
    rows = [dict(proposal(gain=2., index=0), room=1), dict(proposal(gain=.8, index=2), room=2)]
    original = batch(rows)
    original['proposal_slate'] = dict(rooms=dict(current_room=1))
    original['room_scheduler'] = dict(need={'1': 300, '2': 120})
    value._committed_goal = copy.deepcopy(next(g for g in original['goals'] if g['position_id'] == 2))
    route = value._admission_route
    def refusing(candidate, *args, **kwargs):
        row = route(candidate, *args, **kwargs)
        if candidate['position_id'] == 2:
            row.update(feasible=False, rejection='body_sweep_floor')
        return row
    value._admission_route = refusing
    # First refusal: the commitment is kept and nothing is admitted (the vehicle stops); refused rows are counted.
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    assert receipt['room_choice']['selected_row'] is None and value._committed_goal is not None
    assert receipt['commitment_grace'] == dict(policy='arrival_v1', held=True, reason='route_refused', elapsed_s=0.,
                                               grace_s=10., kept_room=2, current_room=1)
    assert receipt['room_refusals'] == {'2': 1}
    # The room's need fell since the last batch: its counter restarts; still within the grace.
    original['room_scheduler'] = dict(need={'1': 300, '2': 90})
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    assert receipt['room_refusals'] == {'2': 1} and receipt['commitment_grace']['held'] is True
    # Past commitment_grace_s since the first refusal: released, the best feasible goal is admitted.
    value._commit_grace_started = 101.1 - 10.5
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    assert receipt['commitment_grace']['held'] is False and receipt['commitment_grace']['elapsed_s'] == 10.5
    assert receipt['rows'][receipt['room_choice']['selected_row']]['position_id'] == 0
    assert value._committed_goal['position_id'] == 0
    # In the same room the refused commitment is released at once (as under ratio_v1).
    value._committed_goal = copy.deepcopy(next(g for g in original['goals'] if g['position_id'] == 2))
    original['proposal_slate'] = dict(rooms=dict(current_room=2))
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    assert receipt['commitment_grace']['held'] is False and receipt['commitment_grace']['reason'] == 'same_or_unknown_room'
    assert receipt['rows'][receipt['room_choice']['selected_row']]['position_id'] == 0


def test_rows_without_room_fields_keep_the_default_admission_receipt(monkeypatch):
    value, _, request = admission_fixture(monkeypatch)
    value.goal_admission_policy = 'first_feasible_v1'; value.goal_candidates = 'global'
    original = batch([proposal(gain=2., index=0), proposal(gain=.8, index=2)])
    value._committed_goal = copy.deepcopy(goal.ranked_goals([proposal(gain=.8, index=2)])[0])
    receipt, _, _ = value.admit_goals(None, value._evidence, {}, None, 1.1, request, original)
    assert 'commitment_switch' not in receipt and all('room' not in row for row in receipt['rows'])
    assert receipt['rows'][receipt['room_choice']['selected_row']]['position_id'] == 0


def test_schedule_survives_a_state_with_a_none_tracker():
    """A flight on apartment_1 died at goal job 12 with AttributeError 'NoneType'.get: the persisted
    scheduler state carried tracker None (a focus released to None) and the next decision read .get on it."""
    planner, nav, cells, columns = _scheduler_planner()
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]
    _need(planner, columns, {1: 200, 2: 100, 3: 120})
    planner._room_focus = dict(focus=None, events=[], tracker=None, stalled={})
    result = planner._room_schedule(nav, dict(current_room=1), cells, current)
    assert result['focus'] == 1
    planner._room_focus = dict(focus=2, events=[], tracker=None)
    assert planner._room_schedule(nav, dict(current_room=1), cells, current)['receipt']['need']['1'] == 200


def test_reached_v1_holds_the_committed_goal_without_any_room_model():
    from raum.planning.goal_actions import GoalActionPlanner, validate_room_options
    planner = object.__new__(GoalActionPlanner)
    planner.commitment_switch = 'reached_v1'
    held = planner._commitment_held(dict(goal_id='g', score=1.), dict())
    assert held == dict(policy='reached_v1', held=True)
    planner.commitment_switch = 'ratio_v1'
    assert planner._commitment_held(dict(goal_id='g'), dict()) is None
    # reached_v1 needs no persistent rooms (camera_band_v1 is fine); arrival_v1 still does
    assert validate_room_options('camera_band_v1', 'none', 50, 5., 1., 'reached_v1')['commitment_switch'] == 'reached_v1'
    with pytest.raises(ValueError):
        validate_room_options('camera_band_v1', 'none', 50, 5., 1., 'arrival_v1')


def test_frontier_reachable_cell_is_goal_usable_and_its_row_carries_the_gain():
    """A flight on apartment_1: the reachable cell nearest the cluster centre was a floor cell (refused by
    body_sweep_floor in every catalog) 4 m from the frontier cells, and the frontier_focus row got no gain."""
    planner, _, _, columns = _scheduler_planner()
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]
    rooms = dict(current_room=1)
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=[(33.5 * SIZE, .5 * SIZE), (34.5 * SIZE, .5 * SIZE)])
    nav, cells = _dense_nav([(30, 0), (31, 1)])
    # The cluster's columns are not reachable cells; the reachable set near it holds a floor-level cell (k=1, the
    # lowest free cell) at i=28 and a usable cell at i=22 (1.6 m from the cells, beyond frontier_focus_m): the usable
    # one is picked although it is farther.
    low, high = np.ravel_multi_index((28, 0, 1), DIM), np.ravel_multi_index((22, 0, 2), DIM)
    cells = dict(indices=np.asarray([0, np.ravel_multi_index((10, 0, 2), DIM), np.ravel_multi_index((15, 0, 2), DIM), low, high]),
                 room=np.array([1, 2, 3, 0, 0]), usable=np.array([True, True, True, False, True]))
    cells['indices'][0] = np.ravel_multi_index((0, 0, 2), DIM)
    result = planner._room_schedule(nav, rooms, cells, current)
    proposal = result['frontier_proposal']
    assert proposal['index'] == high and proposal['usable'] is True
    assert proposal['gap_m'] == pytest.approx(8 * SIZE, abs=1e-6)
    assert result['receipt']['frontier']['reach_gap_m'] == pytest.approx(8 * SIZE, abs=1e-6)
    assert result['receipt']['frontier']['reach_usable'] is True
    # The cluster's own slate row carries the focus gain although it stands outside frontier_focus_m of the cells.
    assert result['multiplier'](dict(room=0, xyz=proposal['xyz'], proposal_provenance='frontier_focus')) == 5.
    assert result['multiplier'](dict(room=0, xyz=proposal['xyz'])) == 1.
    # Without any usable cell the lowest cell stands in and is reported as such.
    cells['usable'][:] = False
    proposal = planner._room_schedule(nav, rooms, cells, current)['frontier_proposal']
    assert proposal['index'] == low and proposal['usable'] is False


def test_need_v2_stall_clock_starts_on_arrival_or_after_twice_the_travel_time():
    """A flight on apartment_1: the living room was focused at 255 s, never reached, and stall-released at 291 s for
    not progressing. need_v2 starts the clock when the vehicle is in the focus room, or after ROOM_ARRIVAL_ALLOWANCE x
    the travel time; need_v1 keeps its clock from focus start."""
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]   # in room 1; room 2 is 3.3 s away (allowance 6.6 s)
    counts = {1: 10, 2: 100, 3: 20}

    def run(scheduler, room_at):
        planner, nav, cells, columns = _scheduler_planner(room_stall_s=30., room_scheduler=scheduler)
        out = {}
        for now in (0., 5., 10., 31., 35., 38., 41.):
            planner._context = dict(now=now)
            _need(planner, columns, counts)
            out[now] = planner._room_schedule(nav, dict(current_room=room_at(now)), cells, current)
        return out
    v1 = run('need_v1', lambda now: 1)
    assert v1[0.]['focus'] == 2 and v1[31.]['receipt']['stall_release']['room'] == 2
    v2 = run('need_v2', lambda now: 1)                   # never arrives: the clock starts at 10 s (> 6.6 s)
    assert v2[0.]['focus'] == 2 and v2[0.]['receipt']['progress']['arrived'] is False
    assert v2[0.]['receipt']['progress']['arrival_allowance_s'] == pytest.approx(6.6, abs=.1)
    assert v2[5.]['receipt']['progress']['arrived'] is False
    assert v2[10.]['receipt']['progress']['arrived'] is True and v2[10.]['receipt']['progress']['anchor_now'] == 10.
    assert v2[31.]['receipt']['stall_release'] is None and v2[38.]['receipt']['stall_release'] is None and v2[38.]['focus'] == 2
    assert v2[41.]['receipt']['stall_release']['room'] == 2 and v2[41.]['receipt']['stall_release']['stalled_s'] == 31.
    arrived = run('need_v2', lambda now: 1 if now < 5. else 2)   # in room 2 from 5 s: the clock starts there
    assert arrived[5.]['receipt']['progress']['anchor_now'] == 5. and arrived[31.]['receipt']['stall_release'] is None
    assert arrived[35.]['receipt']['stall_release'] is None and arrived[38.]['receipt']['stall_release']['room'] == 2
    assert v2[0.]['receipt']['policy'] == 'need_v2' and v1[0.]['receipt']['policy'] == 'need_v1'


def test_need_v2_marks_the_focus_rows_and_the_catalog_puts_them_first():
    planner, nav, cells, columns = _scheduler_planner(room_scheduler='need_v2')
    current = np.eye(4); current[:3, 3] = [.5, .5, .5]
    _need(planner, columns, {1: 10, 2: 100, 3: 20})
    result = planner._room_schedule(nav, dict(current_room=1), cells, current)
    assert result['focus'] == 2
    assert result['in_focus'](dict(room=2)) and not result['in_focus'](dict(room=1)) and not result['in_focus'](dict(room=0))
    assert not result['in_focus'](dict(room=2, map_driven=True))
    # Frontier focus: the cluster's own row and rows near its cells belong to it, room rows do not.
    nav, cells = _dense_nav([(30, 0), (31, 1)])
    _need(planner, columns, {1: 10, 2: 10, 3: 10}, extra=[(33.5 * SIZE, .5 * SIZE), (34.5 * SIZE, .5 * SIZE)])
    planner._room_focus = None
    result = planner._room_schedule(nav, dict(current_room=1), cells, current)
    assert result['receipt']['focus_kind'] == 'frontier'
    assert result['in_focus'](dict(room=0, xyz=[6.3, .1, .5])) and result['in_focus'](dict(proposal_provenance='frontier_focus', xyz=[0, 0, 0]))
    assert not result['in_focus'](dict(room=1, xyz=[.5, .5, .5]))
    # The catalog order: a stable partition, focus rows first, each part in its own order.
    goals = [dict(goal_id='a'), dict(goal_id='b', room_focus=True), dict(goal_id='c'), dict(goal_id='d', room_focus=True)]
    assert [g['goal_id'] for g in goal.focus_rows_first(goals)] == ['b', 'd', 'a', 'c']
    assert goal.focus_rows_first([dict(goal_id='x')]) == [dict(goal_id='x')]
    assert 'need_v2' in room.ROOM_SCHEDULERS


@pytest.mark.parametrize('labels', ['one_room', 'no_room'])
def test_proposal_fill_any_v1_tops_up_a_slate_whose_room_absorbs_every_cell(monkeypatch, labels):
    """On the GS interiors (stability benchmark) column_stack_v2 put every reachable column into the current room,
    the out-of-room 3-D fill had no cell and slates fell to 0-4 rows. any_v1 tops the slate up from all usable cells;
    with an out-of-room pool (no_room labels) both fills give the same slate."""
    from test_map_proposals import nav_grid
    value = 1 if labels == 'one_room' else 0
    monkeypatch.setattr(room, 'segment_rooms', lambda nav, z: (np.full(len(nav['centers']), value, int), dict(room_count=value)))
    monkeypatch.setattr(room, 'room_floor_ceiling', lambda *args: (0., 2.5))
    monkeypatch.setattr(room, '_dump_navigation', lambda *args: None)
    current = np.eye(4); current[:3, 3] = [.25, .25, .75]
    topology = dict(regions=[], current_region_id='r')
    default = room.global_proposals(nav_grid(), topology, current)['rows']
    outside = room.global_proposals(nav_grid(), topology, current, fill='outside_v1')['rows']
    topped = room.global_proposals(nav_grid(), topology, current, fill='any_v1')['rows']
    assert [r['row_id'] for r in default] == [r['row_id'] for r in outside]
    if labels == 'one_room':
        assert len(outside) < 12 and len(topped) == 12
        assert [r['row_id'] for r in topped[:len(outside)]] == [r['row_id'] for r in outside]   # an extension, same order
        extra = topped[len(outside):]
        assert all(r['proposal_provenance'] == 'global_farthest_point_fill' for r in extra)
        assert len({r['row_id'] for r in topped}) == 12
        xyz = np.asarray([r['xyz'] for r in topped])
        gaps = np.linalg.norm(xyz[:, None] - xyz[None], axis=2) + np.eye(len(xyz)) * 9
        assert gaps.min() > .3
    else:
        assert [r['row_id'] for r in topped] == [r['row_id'] for r in outside] and len(outside) == 12
    with pytest.raises(ValueError, match='proposal_fill'):
        room.global_proposals(nav_grid(), topology, current, fill='bogus')


def test_proposal_fill_option_defaults_and_validation():
    assert goal.GoalActionPlanner(goal_candidates='global').proposal_fill == 'outside_v1'
    assert goal.GoalActionPlanner(goal_candidates='global', proposal_fill='any_v1').proposal_fill == 'any_v1'
    with pytest.raises(ValueError, match='proposal_fill'):
        goal.GoalActionPlanner(goal_candidates='global', proposal_fill='all')
    assert room.PROPOSAL_FILLS == ('outside_v1', 'any_v1')


def test_columns_in_equals_the_row_broadcast_it_replaces():
    """room_planner._columns_in (2026-11-10): the membership of the reachable cells' columns in a frontier cluster."""
    import numpy as np
    from raum.planning.room_planner import _columns_in
    rng = np.random.default_rng(5)
    for n, m, low, high in ((0, 5, 0, 9), (7, 0, 0, 9), (400, 60, 0, 40), (300, 300, -20, 20), (50, 1, 100, 400), (1, 1, 3, 4)):
        columns = rng.integers(low, high, (n, 2))
        members = rng.integers(low, high, (m, 2))
        want = (columns[:, None, :] == members[None, :, :]).all(axis=2).any(axis=1)
        got = _columns_in(columns, members)
        assert got.dtype == bool and got.shape == (n,) and np.array_equal(got, want)
    same = np.array([[3, 7], [3, 8], [4, 7]])
    assert _columns_in(same, same[::-1]).all() and not _columns_in(same + 100, same).any()
