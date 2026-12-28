import numpy as np

from raum.planning.rooms import segment_rooms


def _two_rooms(door_cells, size=.2):
    """Two 3 m rooms split by a wall at i=15 with a door of ``door_cells``."""
    keys = np.array([(i, j, k) for i in range(31) for j in range(15) for k in range(5)])
    wall = (keys[:, 0] == 15) & ~((keys[:, 1] >= 5) & (keys[:, 1] < 5 + door_cells))
    return dict(keys_numeric=keys, centers=(keys + .5) * size, size=size, margin=~wall, occupied_all=wall)


def test_door_separates_rooms_and_open_wall_merges_them():
    nav = _two_rooms(4)
    room, info = segment_rooms(nav, .5)
    left, right = room[nav["keys_numeric"][:, 0] < 14], room[nav["keys_numeric"][:, 0] > 16]
    assert info["room_count"] == 2 and set(left) == {1} and set(right) == {2}
    room, info = segment_rooms(_two_rooms(15), .5)
    assert info["room_count"] == 1
