"""Accepted-source reliability preserves unknown rows and last-three semantics."""
import numpy as np
import pytest

from raum.planning.metrics import reliability


def test_sparse_high_indices_preserve_unobserved_tail_and_unknown_denominator():
    count = 100_003
    indices = np.array([100000, 2, 0, 100000, 2, 100000, 2, 100000])
    sources = np.array(['a', 'a', 'a', 'b', 'a', 'c', 'b', 'd'])
    times = np.array([1., 1., 1., 2., 1., 3., 2., 4.])
    observed = np.array([True, True, True, False, True, True, True, True])
    weights = np.array([.2, .2, .9, np.nan, .2, .8, .4, .5])
    q, known, selected, observed_count = reliability(count, indices, sources, times, observed, weights)
    assert q.shape == known.shape == selected.shape == observed_count.shape == (count,)
    assert q[100000] == pytest.approx((.8+.5)/3)  # Missing b still occupies one of the last three.
    assert selected[100000] == 3 and observed_count[100000] == 2 and known[100000]
    assert q[2] == pytest.approx(.3) and selected[2] == observed_count[2] == 2
    assert np.isnan(q[0]) and not known[0] and selected[0] == observed_count[0] == 1
    untouched = np.ones(count, bool)
    untouched[[0, 2, 100000]] = False
    assert np.isnan(q[untouched]).all() and not known[untouched].any()
    assert not selected[untouched].any() and not observed_count[untouched].any()
    assert q.dtype == np.float64 and known.dtype == np.bool_ and selected.dtype == np.int64


def test_same_time_source_ties_use_source_identity_independent_of_input_order():
    source = np.array(['z', 'a', 'd', 'b'])
    weights = np.array([.9, .2, .8, .5])
    observed = np.array([True, True, True, False])
    expected = (.9+.8)/3
    for order in (np.arange(4), np.array([3, 2, 0, 1])):
        q, known, selected, count = reliability(1, np.zeros(4, int), source[order],
            np.ones(4), observed[order], weights[order])
        assert q[0] == pytest.approx(expected) and known[0] and selected[0] == 3 and count[0] == 2


@pytest.mark.parametrize('damage', ['time', 'observed', 'weight'])
def test_conflicting_duplicate_sources_still_fail(damage):
    times, observed, weights = np.ones(2), np.ones(2, bool), np.full(2, .5)
    if damage == 'time': times[1] = 2.
    elif damage == 'observed': observed[1] = False
    else: weights[1] = .6
    with pytest.raises(ValueError, match='conflicting duplicate'):
        reliability(1, np.zeros(2, int), np.array(['same', 'same']), times, observed, weights)
