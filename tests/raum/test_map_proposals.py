"""map_driven_v1: goal positions come from the map's frontiers and far-seen surface, at any height."""
import numpy as np

from raum.planning import room_planner as rp


def nav_grid():
    """A 4 x 3 x 2 m free box (0.5 m cells) with a floor below; frontier on a high corner."""
    keys = np.array([(i, j, k) for i in range(8) for j in range(6) for k in range(-1, 4)])
    centers = (keys + .5) * .5
    floor = keys[:, 2] == -1
    lookup = {tuple(k): n for n, k in enumerate(keys.tolist())}
    graph = {tuple(k): None for k in keys.tolist()}
    frontier = (keys[:, 0] == 7) & (keys[:, 2] == 3)
    return dict(keys=[tuple(k) for k in keys.tolist()], keys_numeric=keys, lookup=lookup, graph=graph,
                centers=centers, margin=~floor, occupied_all=floor, frontier=frontier & ~floor,
                origin=np.zeros(3), size=np.full(3, .5), robot_space=None,
                neighbor_parser=lambda graph, key, lookup: [tuple(np.add(key, d)) for d in
                    [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] if tuple(np.add(key, d)) in lookup])


def test_frontier_and_near_view_positions_follow_the_map(monkeypatch):
    monkeypatch.setattr(rp, 'segment_rooms', lambda nav, z: (np.ones(len(nav['centers']), int), dict(room_count=1)))
    monkeypatch.setattr(rp, 'room_floor_ceiling', lambda nav, mask, z: (0., 2.5))
    monkeypatch.setattr(rp, '_dump_navigation', lambda *args: None)
    current = np.eye(4); current[:3, 3] = [.25, .25, .25]  # low camera
    debt = np.array([[1.0, 2.9, .75], [1.1, 2.95, .8]])  # far-seen surface near one wall
    slate = rp.map_proposals(nav_grid(), dict(regions=[], current_region_id='r'), current, debt)
    rows = slate['rows']
    kinds = [r['proposal_provenance'] for r in rows]
    assert kinds[0] == 'map_frontier' and 'map_near_view' in kinds and len(rows) <= 12
    frontier = rows[0]['xyz']
    assert frontier[2] > 1.  # follows the high frontier, not the low camera height
    near = rows[kinds.index('map_near_view')]['xyz']
    assert .6 <= np.linalg.norm(np.subtract(near, debt.mean(axis=0))) <= 1.4
    assert all(r['map_driven'] for r in rows)
