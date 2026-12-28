"""room_floor_ceiling: the vectorised floor-plan column mask equals the original set lookup."""
import numpy as np

from raum.planning.rooms import room_floor_ceiling


def reference(nav, room_cells, camera_z):
    keys = np.asarray(nav["keys_numeric"], int)
    columns = {tuple(key) for key in keys[np.asarray(room_cells, bool), :2]}
    in_room = np.fromiter((tuple(key) in columns for key in keys[:, :2]), bool, len(keys))
    z = nav["centers"][in_room & nav["occupied_all"], 2]
    below, above = z[z < camera_z], z[z > camera_z]
    return (float(np.percentile(below, 10)) if len(below) else camera_z - 1.,
            float(np.median(above)) if len(above) else camera_z + 1.)


def test_column_mask_matches_the_original_lookup():
    rng = np.random.default_rng(1)
    dim = (12, 9, 7)
    keys = np.stack(np.unravel_index(np.arange(np.prod(dim)), dim), axis=1)
    nav = dict(keys_numeric=keys, centers=(keys + .5) * .2, occupied_all=rng.random(len(keys)) < .2)
    for trial in range(20):
        room = rng.random(len(keys)) < rng.uniform(0, .3)
        for camera_z in (0.1, 0.7, 1.3):
            assert room_floor_ceiling(nav, room, camera_z) == reference(nav, room, camera_z)
    assert room_floor_ceiling(nav, np.zeros(len(keys), bool), .7) == (.7 - 1., .7 + 1.)
