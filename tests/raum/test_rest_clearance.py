"""rest_clearance open_v1 (planning strategy, 2026-11-07): rest positions (goal cells, certified-cut ends) need
REST_CLEARANCE_M of native clearance."""
import numpy as np
import torch

from raum.planning import room_planner as RP
from raum.planning.base_planner import REST_CLEARANCE_M
from test_route_free_check import _fake


def test_point_clearance_reads_the_native_grid():
    agent = _fake(dim=(6, 1, 6))                       # wall at x = 5 (cells of 0.2 m)
    assert agent._point_clearance([.3, .1, .3]) > agent._point_clearance([.9, .1, .3])
    assert agent._point_clearance([.9, .1, .3]) == pytest_approx(.1)       # x = 4: 0.2 m centre-to-centre - half cell
    assert agent._point_clearance([1.1, .1, .3]) is None                     # occupied
    assert agent._point_clearance([-.1, .1, .3]) is None                     # outside


def pytest_approx(value):
    import pytest
    return pytest.approx(value, abs=1e-6)


def test_cell_clearance_matches_the_wall_distance():
    keys = np.array([[x, 0, z] for x in range(6) for z in range(6)], int)
    occupied = keys[:, 0] == 5
    nav = dict(keys_numeric=keys, size=np.array([.2, .2, .2]), occupied_all=occupied)
    idx = np.array([0, 6, 24])                         # x = 0, 1, 4
    c = RP._cell_clearance(nav, idx)
    assert c[0] > c[1] > c[2] and c[2] == pytest_approx(.1)
    assert c[2] < REST_CLEARANCE_M < c[0]
    assert np.isinf(RP._cell_clearance(dict(nav, occupied_all=np.zeros(len(keys), bool)), idx)).all()
