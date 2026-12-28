import pytest

from raum.planning.command_horizon import COMMAND_HORIZONS, RefusalHorizon, combined_cap


def test_refusals_halve_the_horizon_down_to_the_floor_and_admitted_starts_add_it_back():
    h = RefusalHorizon()
    assert h.value is None and h.started('r0', 1.) is None            # no limit: a start changes nothing
    assert h.refused('r1', 2.)['new_s'] == 3. and h.value == 3.       # from 6 s: 3 s
    assert h.refused('r2', 3.)['new_s'] == 1.5
    assert h.refused('r3', 4.)['new_s'] == 1. and h.refused('r4', 5.)['new_s'] == 1.   # floor
    event = h.started('r5', 6.)
    assert (event['old_s'], event['new_s'], event['cause']) == (1., 3., 'admitted_start')
    assert h.started('r6', 7.)['new_s'] == 5.
    assert h.started('r7', 8.)['new_s'] is None and h.value is None   # reaches 6 s: lifted
    assert (h.refusals, h.starts) == (4, 3)


def test_horizon_parameters_and_the_combined_cap():
    h = RefusalHorizon(h_start=4., h_min=.5, h_add=1.)
    assert h.refused('a', 0.)['new_s'] == 2. and h.refused('b', 0.)['new_s'] == 1.
    assert h.refused('c', 0.)['new_s'] == .5 and h.refused('d', 0.)['new_s'] == .5
    with pytest.raises(ValueError):
        RefusalHorizon(h_min=0.)
    with pytest.raises(ValueError):
        RefusalHorizon(h_start=1., h_min=2.)
    with pytest.raises(ValueError):
        RefusalHorizon(h_add=0.)
    assert combined_cap(None, None) is None and combined_cap(2.5, None) == 2.5
    assert combined_cap(None, 1.5) == 1.5 and combined_cap(2.5, 1.5) == 1.5 and combined_cap(1., 3.) == 1.
    assert COMMAND_HORIZONS == ('none', 'refusal_aimd_v1', 'refusal_aimd_v2')


def test_v2_has_a_two_second_floor_and_recovers_with_time_without_any_admitted_start():
    """A flight on apartment_1 at D3 (v1): the horizon fell to 1 s and stayed there for 234 s because no motion command
    could be admitted under it. v2 recovers at RECOVER_RATE s per s since the last refusal."""
    h = RefusalHorizon.for_policy('refusal_aimd_v2')
    assert RefusalHorizon.for_policy('none') is None and RefusalHorizon.for_policy('refusal_aimd_v1').recover_rate == 0.
    assert h.refused('a', 10.)['new_s'] == 3. and h.refused('b', 10.)['new_s'] == 2. and h.refused('c', 10.)['new_s'] == 2.
    assert h.value_at(10.) == 2. and h.value_at(14.) == pytest.approx(3.)       # +0.25 s per s
    assert h.refused('d', 14.)['new_s'] == 2.                                   # halved from 3 s, floor 2 s
    assert h.value_at(26.) == pytest.approx(5.)
    assert h.value_at(30.) is None and h.value is None                          # back to no limit at 6 s
    assert h.started('e', 31.) is None
    h.refused('f', 40.)
    assert h.started('g', 42.)['new_s'] == pytest.approx(3. + .5 + 2.)          # time recovery, then +2 s
    v1 = RefusalHorizon.for_policy('refusal_aimd_v1')
    v1.refused('x', 0.); v1.refused('y', 0.); v1.refused('z', 0.)
    assert v1.value_at(1000.) == 1. and v1.value == 1.                          # v1: no time recovery
