"""Route smoothing stays in free cells; one Bezier through all A* cells does not."""
import numpy as np

from raum.planning.base_planner import RaumAgent, _resample


class Planner:
    _free_smoothed = RaumAgent._free_smoothed

    def __init__(self, free):
        self.free = free

    def _positions_free(self, points):
        return all(tuple(np.floor(p[:2] / .1).astype(int)) in self.free for p in points)


def test_corner_cuts_stay_inside_free_cells():
    # L-shaped corridor one cell wide: along x at y=0, then up along y at x=0.9.
    cells = [(i, 0) for i in range(10)] + [(9, j) for j in range(1, 10)]
    waypoints = np.array([[(i + .5) * .1, (j + .5) * .1, 0.] for i, j in cells])
    planner = Planner(set(cells))
    smoothed = planner._free_smoothed(waypoints, 80)
    assert np.allclose(smoothed[0], waypoints[0]) and np.allclose(smoothed[-1], waypoints[-1])
    assert planner._positions_free(smoothed)
    from scipy.special import comb
    t = np.linspace(0, 1, 80)
    n = len(waypoints) - 1
    bezier = sum(np.outer(comb(n, i) * t**i * (1 - t)**(n - i), waypoints[i]) for i in range(n + 1))
    assert not planner._positions_free(bezier)


def test_resample_is_even_by_arc_length():
    points = _resample(np.array([[0., 0., 0.], [1., 0., 0.], [1., 3., 0.]]), 5)
    assert np.allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), 1.)
