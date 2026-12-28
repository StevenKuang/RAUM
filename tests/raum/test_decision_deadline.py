"""Actual deadline context must not inherit an unrelated recovery budget label."""
from types import SimpleNamespace

import pytest

from raum.planning import base_planner
from raum.planning.base_planner import RaumAgent
from raum.policy.room import RaumRoomAgent


def checker(deadline=11.9, context=None):
    return SimpleNamespace(_act_deadline_monotonic_s=deadline,
        _act_deadline_context=context, _deadline_last_check_s=None, _diagnostics={})


def test_planning_expiry_names_real_scope_and_preserves_deadline(monkeypatch):
    owner = checker(context=dict(scope='planning_decision', source_age_limit_s=2.,
        action_ttl_s=2., transport_reserve_s=.1))
    monkeypatch.setattr(base_planner.time, 'monotonic', lambda: 11.95)
    with pytest.raises(RuntimeError, match='planning decision deadline exhausted') as error:
        RaumAgent._check_recovery_deadline(owner, 'room_native_prepare_completed')
    assert '30s' not in str(error.value)
    receipt = owner._diagnostics['decision_deadline_exhaustion']
    assert receipt['deadline_monotonic_s'] == owner._act_deadline_monotonic_s == 11.9
    assert receipt['remaining_s'] == pytest.approx(-.05)
    assert receipt['phase'] == 'room_native_prepare_completed'
    assert not any(key.startswith('support_') for key in owner._diagnostics)


def test_genuine_recovery_retains_its_existing_contract(monkeypatch):
    owner = checker(deadline=40.)
    monkeypatch.setattr(base_planner.time, 'monotonic', lambda: 39.)
    RaumAgent._check_recovery_deadline(owner, 'recovery_yaw_return')
    assert owner._diagnostics['support_deadline_remaining_s'] == 1.
    monkeypatch.setattr(base_planner.time, 'monotonic', lambda: 40.01)
    with pytest.raises(RuntimeError, match='support recovery exhausted 30s'):
        RaumAgent._check_recovery_deadline(owner, 'recovery_yaw_return')


def test_room_deadline_keeps_original_reference_submit_and_episode_limits():
    owner = SimpleNamespace(room_runtime_policy='causal_room_runtime_v1',
        context=dict(epoch_monotonic_s=100., deadline_monotonic_s=220.))
    request = dict(reference_time_s=10., submitted_monotonic_s=110.5)
    assert RaumRoomAgent._planning_deadline(owner, request) == pytest.approx(111.9)
    request['submitted_monotonic_s'] = 109.5
    assert RaumRoomAgent._planning_deadline(owner, request) == pytest.approx(111.4)
    owner.context['deadline_monotonic_s'] = 111.
    assert RaumRoomAgent._planning_deadline(owner, request) == 111.
