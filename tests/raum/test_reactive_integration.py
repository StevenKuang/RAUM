"""Reactive-layer S3 integration contracts (policy/goal_actions.py host hooks, planning/room_planner.py frame-bank
admission) with stand-ins for the reactive host and the bridge: the verdict monitor's brake / shorten / no-permission
rules, the plan reference lifecycle, and the row admission (translate, cut to d_cert, turn first, refuse, shadow)."""
import sys
import types

import numpy as np
import pytest

from raum.planning import room_planner as RP
from raum.planning.base_planner import CandidateNoMotion
from raum.policy import goal_actions as GA


# ------------------------------------------------------------------------------------------------- host monitor

class FakeReactive:
    def __init__(self, status='current', verdict='ok', reason=None):
        self.status, self.value, self.reason = status, verdict, reason
        self.events = []
        self.acting = True

    def verdict(self, plan_id, *, now_monotonic_s=None):
        self.events.append(('verdict', plan_id))
        return self.status, (None if self.value is None else dict(verdict=self.value, reason=self.reason))

    def plan_started(self, request_id, plan, started_s):
        self.events.append(('started', request_id, started_s))
        return True

    def plan_ended(self, request_id, *, end_s, cause):
        self.events.append(('ended', request_id, round(end_s, 3), cause))
        return True


def straight_world(length=1., n=11, duration=2.):
    out = []
    for k in range(n):
        T = np.eye(4)
        T[2, 3] = length * k / (n - 1)
        out.append(dict(t=duration * k / (n - 1), c2w=T.tolist()))
    return out


def host(reactive, *, plan=None, running=True, epoch=100.):
    records = []
    self = types.SimpleNamespace(_motion_current=plan, _reactive=reactive, context=dict(epoch_monotonic_s=epoch),
                                 _record=records.append, _motion_running=lambda: running)
    return self, records


@pytest.mark.parametrize('status, value, translating_world, brake, shorten', [
    ('current', 'ok', True, False, False),
    ('current', 'brake', True, True, False),
    ('current', 'shorten', True, False, True),
    ('stale', 'ok', True, True, False),          # no current verdict while translating: no permission
    ('missing', None, True, True, False),
    ('stale', 'ok', False, False, False),        # an in-place remainder needs no verdict to continue
])
def test_frame_bank_monitor_rules(monkeypatch, status, value, translating_world, brake, shorten):
    world = straight_world() if translating_world else straight_world(length=0.)
    plan = dict(request_id='decision-7', started_s=0., world=world)
    self, records = host(FakeReactive(status, value), plan=plan)
    monkeypatch.setattr(GA.time, 'monotonic', lambda: 100.5)          # tau 0.5 s into a 2 s plan
    out = GA.RaumGoalActionAgent._frame_bank_monitor(self, dict(request_id='decision-9'))
    assert out == (brake, shorten)
    assert records[-1]['event'] == 'execution_monitor' and records[-1]['policy'] == 'frame_bank_v1'
    assert records[-1]['plan_id'] == 'decision-7' and records[-1]['translating'] is translating_world


def test_frame_bank_monitor_without_an_executing_plan_never_brakes():
    self, records = host(FakeReactive('missing', None), plan=None)
    assert GA.RaumGoalActionAgent._frame_bank_monitor(self, dict(request_id='decision-1')) == (False, False)
    assert not records


# --------------------------------------------------------------------------------------- room planner admission

class FakePlanner:
    """The RoomOnlinePolicy attributes _frame_bank_route reads, with a deterministic timed route builder."""
    local_safety_source = 'frame_bank_v1'

    def __init__(self):
        self._reactive_view = object()
        self._reactive_anchor_id = 'anchor-3'
        self._reactive_executing = None
        self._reactive_pin_receipt = None
        from raum.ports.motion import AgentMotionModel
        self.motion = AgentMotionModel()
        self.timed_calls = []

    def _timed_route(self, current, route, timed):
        self.timed_calls.append(len(route))
        end = np.asarray(route[-1])[:3, 3]
        n = 11
        world = [dict(t=.2 * k, c2w=np.block([[np.eye(3), (end * k / (n - 1))[:, None]], [0, 0, 0, 1]]).tolist())
                 for k in range(n)]
        return np.stack(route), dict(kind='trajectory', poses=len(route)), dict(timed_world=world), 2.

    def _exact_route(self, current, route):
        return self._timed_route(current, route, None)

    def _route_is_free(self, matrices):
        return True

    _frame_bank_cut = RP.RoomOnlinePolicy._frame_bank_cut
    _frame_bank_turn_only = RP.RoomOnlinePolicy._frame_bank_turn_only
    _frame_bank_route = RP.RoomOnlinePolicy._frame_bank_route


def route_poses(length=2., n=11):
    out = []
    for k in range(1, n):
        T = np.eye(4)
        T[2, 3] = length * k / (n - 1)
        out.append(T)
    return out


@pytest.fixture
def bridge(monkeypatch):
    """Stand-in for reactive.planner_bridge.certify_row: certifies up to `limit` metres of the executed prefix."""
    state = dict(limit=10., kind=None, calls=[])

    def certify_row(view, *, anchor_id, current_c2w_cv, projection, executing=None, **kw):
        pts = np.asarray([np.asarray(s['c2w'])[:3, 3] for s in projection['timed_world']])
        prefix = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        state['calls'].append(prefix)
        if state['kind'] is not None:
            return dict(kind=state['kind'], admitted=state['kind'] != 'refuse', d_cert_m=0., prefix_m=prefix,
                        max_progress_m=None, turn_end_s=.4, reason=None if state['kind'] != 'refuse' else 'no_turn_uncertified',
                        admitted_samples_odo=pts[:1].tolist(), certified_m=0.)
        d = min(prefix, state['limit'])
        if d < .2:
            return dict(kind='refuse', admitted=False, d_cert_m=d, prefix_m=prefix, max_progress_m=None,
                        reason='no_turn_uncertified')
        return dict(kind='translate', admitted=True, d_cert_m=d, prefix_m=prefix,
                    max_progress_m=None if d >= prefix - 1e-9 else d, reason=None,
                    admitted_samples_odo=pts.tolist(), certified_m=d)

    module = types.ModuleType('raum.reactive.planner_bridge')
    module.certify_row = certify_row
    monkeypatch.setitem(sys.modules, 'raum.reactive.planner_bridge', module)
    return state


def admit(planner, *, act=True, projection_extra=None):
    current = np.eye(4)
    route = route_poses()
    m, a, p, d = planner._timed_route(current, route, {})
    p = dict(p, **(projection_extra or {}))
    return planner._frame_bank_route(current, route, {}, m, a, p, d, act=act)


def test_whole_prefix_certified_stands(bridge):
    out = admit(FakePlanner())
    assert out['local']['admitted'] and out['local']['frame_bank']['kind'] == 'translate'
    assert out['local']['reactive_admission']['certified_m'] == pytest.approx(2.)


def test_partial_certification_cuts_the_route_and_recertifies(bridge):
    bridge['limit'] = .9
    planner = FakePlanner()
    out = admit(planner)
    assert out['local']['admitted']
    cut = out['local']['frame_bank']['cut']
    assert cut['admitted'] and cut['length_m'] <= .9 + 1e-9
    assert len(bridge['calls']) == 2 and bridge['calls'][1] <= .9 + 1e-9      # re-certified once, inside d_cert
    assert planner.timed_calls[-1] < len(route_poses())


def test_cut_below_the_floor_is_refused(bridge):
    bridge['limit'] = .1
    out = admit(FakePlanner())
    assert not out['local']['admitted'] and out['local']['reason'] == 'no_turn_uncertified'


def test_turn_first_from_rest_issues_the_turn_alone(bridge):
    bridge['kind'] = 'turn_first'
    planner = FakePlanner()
    current = np.eye(4)
    route = route_poses()
    world = []
    for k in range(11):
        yaw = min(1., k / 4.) * .8
        T = np.eye(4)
        T[:3, :3] = [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]]
        T[2, 3] = max(0., (k - 4) * .1)
        world.append(dict(t=.1 * k, c2w=T.tolist()))
    out = planner._frame_bank_route(current, route, {}, np.stack(route), {}, dict(timed_world=world, turn_end_s=.4), 2.)
    assert out['local']['admitted'] and out['local']['frame_bank']['kind'] == 'turn_first'
    tw = out['projection']['timed_world']
    pos = np.asarray([np.asarray(s['c2w'])[:3, 3] for s in tw])
    assert np.allclose(pos, 0., atol=1e-6)                                   # the command is the turn alone


def test_turn_first_while_moving_is_refused(bridge):
    bridge['kind'] = 'turn_first'
    out = admit(FakePlanner(), projection_extra=dict(predicted_start=True, turn_end_s=.4))
    assert not out['local']['admitted'] and out['local']['reason'] == 'turn_first_while_moving'


def test_no_bank_no_permission(bridge):
    planner = FakePlanner()
    planner._reactive_view = None
    out = admit(planner)
    assert not out['local']['admitted'] and out['local']['reason'] == 'layer_unavailable'


def test_shadow_records_only_the_first_certification(bridge):
    bridge['limit'] = .9
    planner = FakePlanner()
    out = admit(planner, act=False)
    assert len(bridge['calls']) == 1 and 'cut' not in out['local']['frame_bank']


# ------------------------------------------------------------------------------------------------- ReactiveHost

class FakeClient:
    instances = []

    def __init__(self, **kw):
        self.kw, self.calls = kw, []
        FakeClient.instances.append(self)

    def offer(self, packet):
        self.calls.append(('offer', packet['sequence']))
        return True

    def stats_due(self, now_monotonic_s=None):
        return dict(event='reactive_offer_stats', monotonic_s=1.5, offered=len(self.calls))

    def commit(self, reference, record):
        self.calls.append(('commit', reference['commit_revision']))
        return True

    def plan_started(self, **kw):
        self.calls.append(('plan_started', kw['plan_id'], kw['anchor_id']))
        return True

    def plan_ended(self, **kw):
        self.calls.append(('plan_ended', kw['plan_id'], kw['cause']))
        return True

    def verdict_status(self, *, plan_id, max_age_s, now_monotonic_s=None):
        return 'current', dict(verdict='ok', plan_id=plan_id)

    def decision_pin(self):
        return dict(instance='i', head_revision=3, published_monotonic_s=1., table_revision=2, forwarded_commits=[])


def make_host(monkeypatch, sink):
    from raum.policy import reactive_host as RH
    from raum.reactive import client as RC
    monkeypatch.setattr(RC, 'ReactiveClient', FakeClient)
    return RH.ReactiveHost(mode='frame_bank_v1', options=dict(num_tokens=1200), episode_id='ep', output_dir='/tmp/x',
                           record=sink)


def test_reactive_host_records_never_collide_or_raise(monkeypatch):
    rows = []

    def sink(row):                       # joint._record: dict(monotonic_s=now, **row)
        rows.append(dict(monotonic_s=0., **row))
    host = make_host(monkeypatch, sink)
    assert host.offer(dict(sequence=0)) is True
    assert rows[-1]['event'] == 'reactive_offer_stats' and rows[-1]['source_monotonic_s'] == 1.5

    def sealed(row):
        raise RuntimeError('diagnostic journal is sealed after owner shutdown')
    host._sink = sealed
    assert host.offer(dict(sequence=1)) is True and host.counts['record_errors'] == 1


def test_reactive_host_plan_lifecycle_and_payload(monkeypatch):
    host = make_host(monkeypatch, lambda row: None)
    client = FakeClient.instances[-1]
    assert client.kw['episode_id'] == 'ep' and host.settings['num_tokens'] == 1200
    assert host.settings['verdict_provider'] == 'frame_bank_monitor_v1' and host.settings['anchor_state_table']
    plan = dict(world=straight_world(), turn_end_s=None,
                reactive_ref=dict(anchor_id='a-1', reference_time_s=1., motion_generation=0, current_c2w_cv=np.eye(4).tolist()))
    assert host.plan_started('decision-3', plan, 2.)
    assert host.plan_ended('decision-3', end_s=.5, cause='hover_hold')
    assert not host.plan_ended('decision-3', end_s=.6, cause='superseded')        # ended once
    assert client.calls[-2:] == [('plan_started', 'decision-3', 'a-1'), ('plan_ended', 'decision-3', 'hover_hold')]
    assert host.verdict('decision-3') == ('current', dict(verdict='ok', plan_id='decision-3'))
    assert host.decision_payload() is None                                         # before the episode
    host.ring_path, host._expectation, host._embodiment = '/dev/shm/x/ring.bin', dict(episode_id='ep'), dict(body_radius_m=.15)
    payload = host.decision_payload(executing=dict(certified_m=.4))
    assert payload['pin']['head_revision'] == 3 and payload['executing'] == dict(certified_m=.4)
    assert payload['embodiment'] == dict(body_radius_m=.15)


def test_reactive_host_refuses_unknown_options(monkeypatch):
    from raum.policy import reactive_host as RH
    with pytest.raises(ValueError):
        RH.ReactiveHost(mode='frame_bank_v1', options=dict(bogus=1), episode_id='ep', output_dir='/tmp/x',
                        record=lambda row: None)
    with pytest.raises(ValueError):
        RH.ReactiveHost(mode='other', options={}, episode_id='ep', output_dir='/tmp/x', record=lambda row: None)


def test_takeover_turn_at_rest_admits_the_turn_at_the_take_over_point(bridge):
    """takeover_turn rest_v1 (2026-11-07): a take-over row at rest (v0 0, start given) is admitted as the in-place
    turn at the take-over point; moving (v0 > 0) stays refused as turn_first_while_moving."""
    bridge['kind'] = 'turn_first'
    planner = FakePlanner()
    planner.takeover_turn = 'rest_v1'
    current = np.eye(4)
    route = route_poses()
    m, a, p, d = planner._timed_route(current, route, {})
    start = np.eye(4); start[2, 3] = .3
    c, s = np.cos(np.radians(60.)), np.sin(np.radians(60.))
    turned = np.array([[c, 0., s, 0.], [0., 1., 0., 0.], [-s, 0., c, 0.], [0., 0., 0., 1.]])
    for sample in p['timed_world']:   # the fake world has no rotation: the turn-end view is 60 deg off
        if sample['t'] >= .4 - 1e-9:
            sample['c2w'] = (turned @ np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])).tolist()
    timed = dict(start=start, v0=0., horizon_s=1.8, accel=.5, forward_facing='view_v1', whole_turn=True)
    out = planner._frame_bank_route(current, route, timed, m, a, dict(p, predicted_start=True, turn_end_s=.4, v0=0.), d)
    assert out['local']['admitted'] and out['local']['frame_bank']['kind'] == 'turn_first'
    moving = planner._frame_bank_route(current, route, dict(timed, v0=.2), m, a,
                                       dict(p, predicted_start=True, turn_end_s=.4, v0=.2), d)
    assert not moving['local']['admitted'] and moving['local']['reason'] == 'turn_first_while_moving'


def test_reactive_host_layer_overrides_reach_the_monitor_and_the_decision_payload(monkeypatch):
    """layer_overrides (2026-11-07): explicit LayerParams fields go to the verdict provider's options and to the
    planner's decision payload (the admission banks); an unknown field is refused."""
    from raum.policy import reactive_host as RH
    monkeypatch.setattr(RH, 'ReactiveClient', FakeClient, raising=False)
    host = RH.ReactiveHost(mode='frame_bank_v1', options=dict(layer_overrides=dict(continuity_angle_deg=60.)),
                           episode_id='ep', output_dir='/tmp/x', record=lambda row: None)
    assert host.settings['verdict_options']['continuity_angle_deg'] == 60.
    host.ring_path = '/tmp/ring'
    host.client.decision_pin = lambda: dict(pin=1)
    assert host.decision_payload()['layer_overrides'] == dict(continuity_angle_deg=60.)
    with pytest.raises(ValueError):
        RH.ReactiveHost(mode='frame_bank_v1', options=dict(layer_overrides=dict(bogus=1)), episode_id='ep',
                        output_dir='/tmp/x', record=lambda row: None)
