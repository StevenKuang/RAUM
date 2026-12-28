"""plan_terminal_policy own_progress_v1 (platform verdicts, refusal
and stop reasons are never method inputs; an own-observation non-progress check is allowed).

The executing plan ends on its command's completion event (the reason is never read) or when the method's own pose
estimates have not advanced along a translating plan by more than a declared fraction over a declared window; in-place
turns are never judged; the reactive child is told of an own end through the real contract. The takeoff ladder
(completion_imu_v1) steps only on the stroke's own IMU against its profile: non-progress during the stroke, or, at its
completion event, the vehicle braking or at rest while the profile still moved, from rows stamped before the
completion only. Built on the goal-action host stand-ins of test_init_watchdog.py; the hooks are also driven through
their real entry points (plan, _published, enqueue_sensor)."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

import test_init_watchdog
from test_continuous_handover import CONT, running_plan, timed_world
from test_init_watchdog import control_request, make_host

from raum.policy import goal_actions as ga
from raum.policy import own_progress as op
from raum.ports.realtime_takeoff import get_profile

OWN = dict(CONT, plan_terminal_policy='own_progress_v1', goal_refusal_memory='none')
GAUGE = ('episode', 'episode:native', 1)


@pytest.fixture(autouse=True)
def plain_feedback(monkeypatch):
    # As test_takeover_motion.py: the parent's feedback validation is the platform contract, tested elsewhere.
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'on_action_feedback', lambda self, feedback: None, raising=False)


def estimates(times, positions, gauge=GAUGE):
    track = []
    for t, p in zip(times, positions):
        pose = np.eye(4)
        pose[:3, 3] = p
        track.append((float(t), pose, gauge))
    return track


def host(tmp_path, monkeypatch, **updates):
    agent = make_host(tmp_path, monkeypatch, **dict(OWN, **updates))
    agent.ever_ready = True
    return agent


def executing(agent, started_s=25., world=None, request_id='route-1'):
    plan = running_plan(agent, started_s=started_s)
    if world is not None:
        plan['world'] = world
    agent._motion_plans[request_id] = plan
    agent._motion_current = plan
    agent._motion_current_request_id = request_id
    return plan


# ---- the pure check ----

W = op.WINDOW_S
SPEED = .5                                                     # timed_world: 0.5 m/s along +x


def at(position, yaw=0.):
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]]
    pose[:3, 3] = position
    return pose


def track(times, where, yaw=lambda t: 0.):
    return [(float(t), at(where(t), yaw(t))) for t in times]


def test_a_translating_plan_with_the_vehicle_at_rest_is_not_progressing():
    plan = dict(started_s=10., world=timed_world(6.))
    times = np.arange(10., 12.51, .1)
    verdict = op.plan_check(plan, track(times, lambda t: np.zeros(3)))
    assert verdict['judged'] and verdict['non_progress']
    assert verdict['window_s'] == pytest.approx(W) and verdict['expected_m'] == pytest.approx(SPEED * W)
    assert verdict['observed_m'] == pytest.approx(0.) and verdict['observed_rad'] == pytest.approx(0.)
    verdict = op.plan_check(plan, track(times, lambda t: np.array([SPEED * (t - 10.), 0., 0.])))
    assert not verdict['non_progress'] and verdict['observed_m'] == pytest.approx(SPEED * W)


def test_progress_at_a_fraction_of_the_plan_counts_and_below_it_does_not():
    plan = dict(started_s=0., world=timed_world(6.))
    for speed, stalls in ((.2, False), (.1, True)):           # 0.3 / 0.15 m where 0.75 m are expected (fraction 0.25)
        verdict = op.plan_check(plan, track(np.arange(0., 2.51, .1), lambda t: np.array([speed * t, 0., 0.])))
        assert verdict['non_progress'] is stalls


def test_a_vehicle_that_moves_or_turns_otherwise_than_planned_is_progressing():
    """Only a vehicle at rest is not progressing: a take-over predicted past the actual pose leaves the vehicle behind
    the plan's start, approaching it; a leg the platform stretches for its turn rotates the vehicle in place (seen in
    a replay of recorded flights)."""
    plan = dict(started_s=0., world=timed_world(6.))
    times = np.arange(0., 2.51, .1)
    sideways = op.plan_check(plan, track(times, lambda t: np.array([0., .4 * t, 0.])))
    assert not sideways['non_progress'] and sideways['along_m'] == pytest.approx(0.)
    approach = op.plan_check(plan, track(times, lambda t: np.array([-1. + .3 * t, 0., 0.])))
    assert not approach['non_progress']                        # behind the plan's start, moving toward it
    turning = op.plan_check(plan, track(times, lambda t: np.zeros(3), yaw=lambda t: np.radians(20.) * t))
    assert not turning['non_progress'] and turning['observed_rad'] == pytest.approx(np.radians(20.) * W)
    slow = op.plan_check(plan, track(times, lambda t: np.zeros(3), yaw=lambda t: np.radians(2.) * t))
    assert slow['non_progress']                                # 3 deg in the window: below the declared turn


def test_nothing_is_judged_before_a_window_of_own_estimates():
    plan = dict(started_s=10., world=timed_world(6.))
    assert op.plan_check(plan, track((10., 10.5, 10. + W - .1), lambda t: np.zeros(3))) is None
    assert op.plan_check(plan, track((8., 9., 10.5), lambda t: np.zeros(3))) is None   # estimates before the start
    assert op.plan_check(dict(plan, started_s=None), track((12.,), lambda t: np.zeros(3))) is None


def turn_world(duration_s=6., dt=.5):
    """An in-place turn: the timed samples rotate about z without translation."""
    samples = []
    for k in range(int(duration_s / dt) + 1):
        c2w = np.eye(4)
        angle = .3 * k * dt
        c2w[:3, :3] = [[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]]
        samples.append(dict(t=k * dt, c2w=c2w.tolist(), speed=0.))
    return samples


def test_in_place_turns_and_a_held_plan_are_never_judged():
    still = track(np.arange(10., 13.01, .1), lambda t: np.zeros(3))
    verdict = op.plan_check(dict(started_s=10., world=turn_world()), still)
    assert not verdict['judged'] and not verdict['non_progress'] and verdict['expected_m'] == pytest.approx(0.)
    # a hover held the plan at 0.5 s: it expects no further translation
    verdict = op.plan_check(dict(started_s=10., world=timed_world(6.), end_s=.5), still)
    assert not verdict['judged'] and not verdict['non_progress']


def test_the_gyro_check_against_the_takeoff_profile():
    profile = get_profile('vertical_cycle_100_040_4s_cw_v1')
    t = np.arange(0., 12.001, .01)
    rate = np.array([profile.state(x)['yaw_rate_rad_s'] for x in t])       # about world +Y: camera -y when level
    turning = np.stack([t, np.zeros_like(t), -rate, np.zeros_like(t)], 1)
    still = np.stack([t, np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)], 1)
    verdict = op.stroke_check(profile, 0., turning, 8.)
    assert verdict['judged'] and not verdict['non_progress']
    assert verdict['observed_rad'] == pytest.approx(verdict['expected_rad'], rel=.02)
    assert op.stroke_check(profile, 0., still, 8.)['non_progress']
    assert not op.stroke_check(profile, 0., still, 1.5)['judged']        # the profile's initial rest: no rotation expected
    assert op.stroke_check(profile, 0., still[:300], 8.) is None          # no gyro rows for the window yet
    assert op.stroke_check(profile, 5., still, 5.5) is None               # the window starts before the stroke


# ---- the host ----


def test_a_plan_without_own_progress_ends_with_its_receipt(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = executing(agent, started_s=25.)
    agent._own_pose_track.extend(estimates(np.arange(25., 27.01, .1), [np.zeros(3)] * 21))
    receipt = agent._own_progress_check(dict(request_id='decision-9'))
    assert agent._motion_current is None and agent._motion_state_payload()['current'] is None
    (row,) = agent.events('own_progress_end')
    assert row == receipt and row['request_id'] == 'route-1' and row['decision_request_id'] == 'decision-9'
    assert row['expected_m'] == pytest.approx(SPEED * W) and row['observed_m'] == pytest.approx(0.)
    assert row['observed_rad'] == pytest.approx(0.) and row['window_s'] == pytest.approx(W)
    assert row['time'] == pytest.approx(30.) and row['plan_started_s'] == 25.
    assert 'reason' not in row and plan['started_s'] == 25.


def test_a_progressing_plan_or_an_estimate_of_another_gauge_keeps_the_plan(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = executing(agent, started_s=25.)
    times = np.arange(25., 27.01, .1)
    agent._own_pose_track.extend(estimates(times, [np.array([.5 * (t - 25.), 0., 0.]) for t in times]))
    assert agent._own_progress_check(dict(request_id='d1')) is None and agent._motion_current is plan
    agent._own_pose_track.clear()
    agent._own_pose_track.extend(estimates(times, [np.zeros(3)] * len(times), gauge=('episode', 'episode:native', 2)))
    assert agent._own_progress_check(dict(request_id='d2')) is None and agent._motion_current is plan


def test_turns_are_exempt(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = executing(agent, started_s=25., world=turn_world())
    agent._own_pose_track.extend(estimates(np.arange(25., 28.01, .1), [np.zeros(3)] * 31))
    assert agent._own_progress_check(dict(request_id='d1')) is None and agent._motion_current is plan
    assert not agent.events('own_progress_end')


def test_the_plan_frame_is_the_plans_gravity_transform(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = executing(agent, started_s=25.)
    gravity = np.eye(4)
    gravity[:3, 3] = [3., 0., 0.]                 # planner frame = gravity @ estimator world
    plan['gravity'] = gravity
    times = np.arange(25., 27.01, .1)
    # estimator-world positions that advance 0.5 m/s along the plan once mapped into its planner frame
    agent._own_pose_track.extend(estimates(times, [np.array([.5 * (t - 25.) - 3., 0., 0.]) for t in times]))
    assert agent._own_progress_check(dict(request_id='d1')) is None and agent._motion_current is plan


def terminal(request_id, event, reason, t):
    return dict(request_id=request_id, event=event, reason=reason, episode_time_s=t)


@pytest.mark.parametrize('reason', [None, 'lookahead_stop', 'partial_collision', 'goal_completed'])
def test_a_completion_ends_the_plan_whatever_its_reason(tmp_path, monkeypatch, reason):
    agent = host(tmp_path, monkeypatch)
    executing(agent, started_s=25.)
    agent.on_action_feedback(dict(request_id='route-1', event='command_started', episode_time_s=25.))
    agent.on_action_feedback(terminal('route-1', 'command_completed', reason, 26.))
    assert agent._motion_current is None
    (row,) = agent.events('motion_plan_ended')
    assert row['policy'] == 'own_progress_v1' and row['feedback_event'] == 'command_completed' and 'reason' not in row


@pytest.mark.parametrize('event,reason', [('command_expired', 'action_ttl'), ('command_expired', 'superseded'),
                                          ('command_expired', None),
                                          ('command_rejected', 'collision_proposal_refused')])
def test_no_reason_ends_the_plan_only_its_own_observation_does(tmp_path, monkeypatch, event, reason):
    agent = host(tmp_path, monkeypatch)
    plan = executing(agent, started_s=25.)
    agent.on_action_feedback(terminal('route-1', event, reason, 26.))
    assert agent._motion_current is plan and not agent.events('motion_plan_ended')
    agent._own_pose_track.extend(estimates(np.arange(25., 27.01, .1), [np.zeros(3)] * 21))
    agent._own_progress_check(dict(request_id='d1'))
    assert agent._motion_current is None and agent.events('own_progress_end')


def test_a_completion_of_another_command_leaves_the_current_plan(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    old, new = running_plan(agent, started_s=20.), running_plan(agent, started_s=25.)
    agent._motion_plans.update({'route-1': old, 'route-2': new})
    agent.on_action_feedback(dict(request_id='route-2', event='command_started', episode_time_s=25.))
    agent.on_action_feedback(terminal('route-1', 'command_completed', 'lookahead_stop', 26.))
    assert agent._motion_current is new


def test_the_receding_intent_ends_on_own_non_progress_not_on_a_reason(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    plan = executing(agent, started_s=25.)
    plan['intent_id'] = 'intent-1'
    agent._intent = dict(request_id='intent-1', started_s=25.)
    agent._motion_plans['prefix-2'] = dict(running_plan(agent, started_s=None), intent_id='intent-1')
    agent.on_action_feedback(terminal('prefix-2', 'command_rejected', 'collision_proposal_refused', 26.))
    assert agent._intent is not None and not agent.events('executor_intent_ended')
    agent._own_pose_track.extend(estimates(np.arange(25., 27.01, .1), [np.zeros(3)] * 21))
    agent._own_progress_check(dict(request_id='d1'))
    assert agent._intent is None


def test_the_pose_track_takes_ready_registered_pins(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    monkeypatch.setattr(ga, 'is_validated_composite', lambda pin: True)
    for revision, t, ready in ((1, 3., True), (2, 3.5, False), (3, 4., True), (4, 3.9, True)):
        pose = np.eye(4)
        pose[0, 3] = t
        pub = dict(state_ref=dict(revision=revision), ready_for_planning=ready)
        agent.publications[revision] = pub
        agent.snapshot_handoff.bind(pub, SimpleNamespace(pose_context=dict(time_s=t, T_world_camera=pose.tolist()),
            geometry_snapshot=SimpleNamespace(episode_id='episode', metadata=dict(
                estimator_instance_id='episode:native', estimator_gauge_generation=1))))
        agent._own_track_pose(pub)
    assert [entry[0] for entry in agent._own_pose_track] == [3., 4.]       # ready only, time-ordered
    assert agent._own_pose_track[-1][2] == GAUGE


# ---- the hooks through their real entry points ----

def stalled(agent, started_s=25.):
    executing(agent, started_s=started_s)
    agent._own_pose_track.extend(estimates(np.arange(started_s, started_s + 2.01, .1), [np.zeros(3)] * 21))


def test_a_decision_runs_the_own_check_before_it_plans(tmp_path, monkeypatch):
    """plan() -> _plan_decision: a live continuous-motion decision ends a stalled plan before anything reads it."""
    agent = host(tmp_path, monkeypatch)
    stalled(agent)
    sentinel = ga.AgentAction.hover(.2)
    seen = []

    def parent_plan(self, observation, *, state_ref, request):
        seen.append(self._motion_current)
        return sentinel
    monkeypatch.setattr(type(agent).__mro__[1], 'plan', parent_plan)
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    request = dict(control_request(agent, 'decision-7'), state_ref=dict(revision=7))
    assert agent.plan(None, state_ref=request['state_ref'], request=request) is sentinel
    (row,) = agent.events('own_progress_end')
    assert row['decision_request_id'] == 'decision-7' and row['request_id'] == 'route-1'
    assert seen == [None] and agent._motion_current is None      # the planner saw no executing plan


@pytest.mark.parametrize('attribute,value', [('continuous_motion', False), ('ever_ready', False), ('error', 'x')])
def test_no_own_check_unless_the_decision_is_live_and_continuous(tmp_path, monkeypatch, attribute, value):
    agent = host(tmp_path, monkeypatch)
    stalled(agent)
    plan, checked = agent._motion_current, []
    monkeypatch.setattr(agent, '_own_progress_check', checked.append)
    sentinel = ga.AgentAction.hover(.2)
    monkeypatch.setattr(type(agent).__mro__[1], 'plan', lambda self, observation, *, state_ref, request: sentinel)
    monkeypatch.setattr(agent, '_safety_stop', lambda: False)
    request = dict(control_request(agent, 'decision-8'), state_ref=dict(revision=7))
    agent.plan(None, state_ref=request['state_ref'], request=request)
    assert len(checked) == 1                                    # the live, continuous decision checks
    setattr(agent, attribute, value)
    agent.plan(None, state_ref=request['state_ref'], request=dict(request, request_id='decision-9'))
    assert len(checked) == 1 and agent._motion_current is plan


def test_a_ready_publication_grows_the_pose_track(tmp_path, monkeypatch):
    """_published (the native publication callback) feeds the own pose track with ready, registered pins only."""
    agent = host(tmp_path, monkeypatch)
    monkeypatch.setattr(ga, 'is_validated_composite', lambda pin: True)
    produced = []
    monkeypatch.setattr(agent, '_produce_ready_goal', produced.append)
    for revision, (t, ready) in enumerate(((28.5, True), (28.8, False), (29.1, True)), start=1):
        pub, pin = test_init_watchdog.publication(revision, [t, 0., 0.], anchor_time=t, ready=ready)
        pin.geometry_snapshot.episode_id = 'episode'
        agent.pending_snapshot_handoff.bind(pub, pin)
        agent._published(pub)
    assert [entry[0] for entry in agent._own_pose_track] == [28.5, 29.1]
    assert [entry[1][0, 3] for entry in agent._own_pose_track] == [28.5, 29.1]
    assert agent._own_pose_track[-1][2] == GAUGE and produced


def packet(rows, sequence=5):
    return dict(observation=dict(imu_samples=rows), controller_anchor_id='a%d' % sequence, measurement_time_s=1.,
                motion_generation=0, sequence=sequence)


def test_sensor_packets_feed_the_imu_rows_before_readiness_only(tmp_path, monkeypatch):
    """enqueue_sensor (the platform's sensor intake) taps the IMU rows during the takeoff, never after readiness."""
    agent = host(tmp_path, monkeypatch)
    agent.ever_ready = False
    forwarded = []
    monkeypatch.setattr(ga.RaumUnifiedAgent, 'enqueue_sensor', lambda self, p: forwarded.append(p['sequence']))
    rows = [[1., 0., .1, 0., 0., -9.81, 0.], [1.01, 0., .1, 0., 0., -9.81, 0.]]
    agent.enqueue_sensor(packet(rows, 5))
    assert [row[0] for row in agent._own_imu] == [1., 1.01] and agent._own_imu[0][5] == -9.81
    agent.ever_ready = True
    agent.enqueue_sensor(packet([[1.02, 0., .1, 0., 0., -9.81, 0.]], 6))
    assert [row[0] for row in agent._own_imu] == [1., 1.01] and forwarded == [5, 6]


# ---- the reactive child is told of an own end (the real contract) ----

def reactive_host(tmp_path, records):
    from raum.policy.reactive_host import ReactiveHost
    reactive = ReactiveHost(mode='body_sweep_v1', options={}, episode_id='episode', output_dir=str(tmp_path / 'reactive'),
                            record=records.append)
    reactive.client._state = 'ready'      # before begin_episode: messages are buffered in order (client S4)
    return reactive


def test_an_own_end_reaches_the_reactive_child_through_the_contract(tmp_path, monkeypatch):
    from raum.reactive import contract as C
    assert 'own_non_progress' in C.PLAN_END_CAUSES
    agent = host(tmp_path, monkeypatch)
    records = []
    agent._reactive = reactive = reactive_host(tmp_path, records)
    stalled(agent)
    plan = agent._motion_current
    plan['reactive_ref'] = dict(anchor_id='a1', reference_time_s=24.5, motion_generation=0,
                                current_c2w_cv=np.eye(4).tolist())
    assert reactive.plan_started('route-1', plan, 25.) and reactive.plan_open('route-1')
    row = agent._own_progress_check(dict(request_id='d1'))
    assert row['reactive_plan_end'] == dict(cause='own_non_progress', forwarded=True, open_before=True)
    assert not reactive.plan_open('route-1') and reactive.client.counts['plan_errors'] == 0
    (kind, ended) = reactive.client._pre_episode[-1]
    assert kind == 'message' and C.validate_plan_ended(ended, episode_id='episode') == ended
    assert ended['plan_id'] == 'route-1' and ended['cause'] == 'own_non_progress'
    assert ended['end_s'] == pytest.approx(5.)
    assert not agent.events('own_progress_reactive_end_failed')
    assert not [r for r in records if r.get('event') == 'reactive_plan_end_not_forwarded']
    # the platform's later completion of the same command ends nothing twice
    assert not reactive.plan_ended('route-1', end_s=5.5, cause='command_completed')


def test_an_own_end_the_reactive_child_could_not_take_is_recorded(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch)
    calls = []

    class Refusing:
        def plan_open(self, request_id):
            return True

        def plan_ended(self, request_id, *, end_s, cause):
            calls.append(cause)
            return False
    agent._reactive = Refusing()
    stalled(agent)
    row = agent._own_progress_check(dict(request_id='d1'))
    assert calls == ['own_non_progress'] and row['reactive_plan_end']['forwarded'] is False
    (failure,) = agent.events('own_progress_reactive_end_failed')
    assert failure['request_id'] == 'route-1' and failure['open_before'] is True
    # a plan the child never had (or already ended, e.g. by a hover hold) is not a failure
    Refusing.plan_open = lambda self, request_id: False
    stalled(agent)
    agent._own_progress_check(dict(request_id='d2'))
    assert len(agent.events('own_progress_reactive_end_failed')) == 1


# ---- the takeoff ladder: completion_imu_v1 ----

PROFILE = test_init_watchdog.RECIPE['bootstrap_policy']
G = 9.81
STOP, BRAKE = 24.2, .18          # the 1.0 m stroke stopped 4.2 s in at ~0.45 m/s, braked at 2.5 m/s^2 to rest
COMPLETION = STOP + BRAKE + .01  # command_completed at the control tick after the rest


def stroke_host(tmp_path, monkeypatch, starts=0):
    agent = host(tmp_path, monkeypatch)
    agent.ever_ready = False
    monkeypatch.setattr(agent, '_init_guard', lambda: dict(retry_strokes=2))
    source = dict(anchor_id='a0', reference_time_s=1., state_ref=None)
    agent.takeoff_goal = dict(trajectory_id='lift', request_id='t1', source_ref=source, command_id='takeoff-command-lift',
                              accepted=True, started=False, terminal=None, renewal_sequence=0, last_sensor_sequence=3)
    agent._takeoff_starts = starts
    agent._takeoff_feedback(stroke_feedback(agent, 'command_started', 20.))
    assert agent._own_takeoff['started_s'] == 20. and agent._own_takeoff['profile'] == PROFILE
    assert agent._own_gravity_m_s2() == pytest.approx(G)
    return agent


def stroke_feedback(agent, event, t, reason=None, feedback_id=1):
    return dict(feedback_id=feedback_id, event=event, request_id='t1', command_id='takeoff-command-lift',
                source_ref=copy.deepcopy(agent.takeoff_goal['source_ref']), episode_time_s=t, reason=reason)


def executed_elapsed(t, stop_s=None, brake_s=0.):
    """The profile time the stroke started at 20 s has executed at episode time t: its own clock until ``stop_s``, then
    the look-ahead brake (the committed clock slowed at a constant rate to rest over ``brake_s``, as the platform's
    BrakePath), then held; brake_s 0: frozen at once."""
    if stop_s is None or t <= stop_s:
        return t - 20.
    u = min(t - stop_s, brake_s)
    return stop_s - 20. + (u - u * u / (2. * brake_s) if brake_s > 0. else 0.)


def imu_rows(start, end, **clock):
    """100 Hz calibrated rows like the platform's centred synthesis (h = 0.01 s) of the executed stroke: the gyro from
    the profile's yaw (camera -y while level), the accelerometer from its height (|f| = g + vertical acceleration)."""
    profile, h = get_profile(PROFILE), .01

    def at(x, key):
        return profile.state(max(executed_elapsed(x, **clock), 0.))[key]
    t = np.round(np.arange(start, end + 1e-9, h), 2)
    rows = np.zeros((len(t), 7))
    rows[:, 0] = t
    rows[:, 2] = [-(at(x + h, 'yaw_rad') - at(x - h, 'yaw_rad')) / (2. * h) for x in t]
    rows[:, 5] = [-(G + (at(x + h, 'height_m') - 2. * at(x, 'height_m') + at(x - h, 'height_m')) / h ** 2) for x in t]
    return rows


def imu(agent, start, end, **clock):
    agent._own_offer_imu(dict(observation=dict(imu_samples=imu_rows(start, end, **clock).tolist())))


def reply(agent, request_id):
    return agent._takeoff_reply(None, control_request(agent, request_id))


def test_the_completion_check_reads_no_row_at_or_after_the_completion():
    profile = get_profile(PROFILE)
    follows, rests_after = imu_rows(20., COMPLETION + 1.), imu_rows(20., COMPLETION + 1., stop_s=COMPLETION)
    a = op.completion_check(profile, 20., follows, COMPLETION, gravity_m_s2=G)
    b = op.completion_check(profile, 20., rests_after, COMPLETION, gravity_m_s2=G)
    assert a == b and a['judged'] and not a['non_progress'] and a['t1_s'] == COMPLETION
    assert a['rotation']['observed_rad_s'] == pytest.approx(a['rotation']['expected_rad_s'], rel=.02)
    assert a['vertical']['observed_m_s'] == pytest.approx(a['vertical']['expected_m_s'], rel=.05)
    early = imu_rows(20., COMPLETION - .05)                            # the rows up to the completion not all in yet
    assert op.completion_check(profile, 20., early, COMPLETION, gravity_m_s2=G) is None
    braked = imu_rows(20., COMPLETION + 1., stop_s=STOP, brake_s=BRAKE)
    verdict = op.completion_check(profile, 20., braked, COMPLETION, gravity_m_s2=G)
    assert verdict['non_progress'] and verdict['rotation']['at_rest'] and verdict['vertical']['at_rest']
    no_gravity = op.completion_check(profile, 20., braked, COMPLETION)
    assert no_gravity['vertical'] is None and no_gravity['non_progress']        # the rotation channel alone
    # the profile's end or initial rest: nothing to judge, no rows needed
    assert not op.completion_check(profile, 20., (), 20. + profile.duration_s, gravity_m_s2=G)['judged']
    assert not op.completion_check(profile, 20., (), 21.5, gravity_m_s2=G)['judged']


def test_every_judged_channel_must_show_the_stop():
    """The rotation at rest while the accelerometer shows the profile's climb (or the reverse) is no stop."""
    profile = get_profile(PROFILE)
    braked = imu_rows(20., COMPLETION + 1., stop_s=STOP, brake_s=BRAKE)
    follows = imu_rows(20., COMPLETION + 1.)
    gyro_only = np.concatenate([braked[:, :4], follows[:, 4:]], axis=1)
    accel_only = np.concatenate([follows[:, :4], braked[:, 4:]], axis=1)
    for rows in (gyro_only, accel_only):
        verdict = op.completion_check(profile, 20., rows, COMPLETION, gravity_m_s2=G)
        assert verdict['judged'] and not verdict['non_progress']
        assert verdict['rotation']['at_rest'] != verdict['vertical']['at_rest']


@pytest.mark.parametrize('reason', ['lookahead_stop', None])
@pytest.mark.parametrize('brake_s', [BRAKE, .09])
def test_a_completion_after_braking_in_the_imu_steps_the_ladder(tmp_path, monkeypatch, reason, brake_s):
    agent = stroke_host(tmp_path, monkeypatch)
    clock = dict(stop_s=STOP, brake_s=brake_s)
    completion = round(STOP + brake_s + .01, 2)
    imu(agent, 20., completion - .1, **clock)              # the rows up to the completion are not all delivered yet
    agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', completion, reason=reason, feedback_id=2))
    assert agent.takeoff_goal['terminal'] is None and not agent.events('takeoff_fallback')
    (pending,) = agent.events('own_progress_takeoff_pending')
    assert pending['takeoff_ladder'] == 'completion_imu_v1' and pending['completion_time_s'] == completion
    assert reply(agent, 'q1').kind == 'no_command'
    imu(agent, completion - .09, completion + 1., **clock)
    assert reply(agent, 'q2').kind == 'takeoff_return'      # stepped: back to the origin height, then the fallback
    (step,) = agent.events('takeoff_fallback')
    assert step['cause'] == 'own_non_progress' and step['fallback_profile'] == agent.takeoff_fallback[0]
    verdict = step['own_progress']
    assert verdict['rule'] == 'completion' and verdict['takeoff_ladder'] == 'completion_imu_v1'
    assert verdict['t1_s'] == completion and verdict['t0_s'] == pytest.approx(completion - op.COMPLETION_WINDOW_S)
    rotation, vertical = verdict['rotation'], verdict['vertical']
    assert rotation['judged'] and rotation['observed_rad_s'] < op.FRACTION * rotation['expected_rad_s']
    assert vertical['judged'] and abs(vertical['observed_m_s']) < .05 and vertical['expected_m_s'] > .4
    (end,) = agent.events('own_progress_end')
    assert end['kind'] == 'takeoff_stroke' and end['rule'] == 'completion' and end['vertical']['at_rest']


def test_a_completion_judged_at_once_when_its_rows_are_in(tmp_path, monkeypatch):
    agent = stroke_host(tmp_path, monkeypatch)
    imu(agent, 20., COMPLETION + .5, stop_s=STOP, brake_s=BRAKE)
    agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', COMPLETION, feedback_id=2))
    assert not agent.events('own_progress_takeoff_pending') and agent.takeoff_goal is None
    assert agent.events('takeoff_fallback')[0]['cause'] == 'own_non_progress'


def test_a_completion_with_the_imu_following_the_profile_settles_the_takeoff(tmp_path, monkeypatch):
    agent = stroke_host(tmp_path, monkeypatch)
    imu(agent, 20., COMPLETION + 1.)                       # the vehicle followed the profile through the completion
    agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', COMPLETION, reason='lookahead_stop', feedback_id=2))
    assert not agent.events('own_progress_takeoff_pending') and not agent.events('takeoff_fallback')
    (done,) = agent.events('own_progress_takeoff_completed')
    verdict = done['verdict']
    assert done['takeoff_ladder'] == 'completion_imu_v1' and verdict['judged'] and not verdict['non_progress']
    assert not verdict['rotation']['at_rest'] and not verdict['vertical']['at_rest']
    assert agent.takeoff_goal['terminal'] == 'command_completed' and agent.events('bootstrap_takeoff_completed')


@pytest.mark.parametrize('order', ['rows_first', 'completion_first'])
def test_rest_after_the_completion_alone_never_steps_the_ladder(tmp_path, monkeypatch, order):
    """The vehicle followed the profile up to the completion and rests after it. The rule this replaces judged the
    second after the completion, at rest by construction once the command ended, and stepped on every early
    completion. Rows stamped at or after the completion are never evidence: neither the completion check nor an
    in-stroke window that reaches the completion (the rows arrived before the completion event) steps the ladder."""
    agent = stroke_host(tmp_path, monkeypatch)
    clock = dict(stop_s=COMPLETION)
    if order == 'rows_first':
        imu(agent, 20., COMPLETION + 1.5, **clock)
        reply(agent, 'q0')                                     # the in-stroke check sees the rest after the completion
        assert agent._own_takeoff['observed']['non_progress']
        agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', COMPLETION, feedback_id=2))
        (dropped,) = agent.events('own_progress_takeoff_verdict_dropped')
        assert dropped['reason'] == 'window_after_terminal' and dropped['verdict']['t1_s'] > COMPLETION
    else:
        imu(agent, 20., COMPLETION - .1, **clock)
        agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', COMPLETION, feedback_id=2))
        assert reply(agent, 'q1').kind == 'no_command'
        imu(agent, COMPLETION - .09, COMPLETION + 1.5, **clock)
        reply(agent, 'q2')
    assert not agent.events('takeoff_fallback')
    (done,) = agent.events('own_progress_takeoff_completed')
    assert done['verdict']['judged'] and not done['verdict']['non_progress']
    assert agent.takeoff_goal['terminal'] == 'command_completed' and agent.events('bootstrap_takeoff_completed')


def test_rows_that_never_arrive_settle_the_completion(tmp_path, monkeypatch):
    agent = stroke_host(tmp_path, monkeypatch)
    imu(agent, 20., COMPLETION - .1, stop_s=STOP, brake_s=BRAKE)
    agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', COMPLETION, feedback_id=2))
    assert reply(agent, 'q1').kind == 'no_command'
    agent.clock['now'] += op.TAKEOFF_VERDICT_MAX_WAIT_S
    reply(agent, 'q2')
    (done,) = agent.events('own_progress_takeoff_completed')
    assert done['verdict'] is None and done['reason'] == 'imu_rows_unavailable' and not agent.events('takeoff_fallback')
    assert agent.takeoff_goal['terminal'] == 'command_completed'


def test_a_completion_at_the_profile_end_completes_at_once(tmp_path, monkeypatch):
    agent = stroke_host(tmp_path, monkeypatch)
    end = 20. + get_profile(PROFILE).duration_s
    agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', end, feedback_id=2))
    assert agent.takeoff_goal['terminal'] == 'command_completed' and not agent.events('own_progress_takeoff_pending')
    assert not agent.events('own_progress_takeoff_completed')[0]['verdict']['judged']


def test_non_progress_seen_during_the_stroke_steps_at_its_terminal(tmp_path, monkeypatch):
    agent = stroke_host(tmp_path, monkeypatch)
    imu(agent, 20., 26., stop_s=24., brake_s=BRAKE)
    reply(agent, 'q1')                                      # the control request judges the running stroke
    (end,) = agent.events('own_progress_end')
    assert end['rule'] == 'in_stroke' and agent.takeoff_goal['terminal'] is None
    agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', 26.1, reason=None, feedback_id=2))
    assert agent.takeoff_goal is None and agent.events('takeoff_fallback')[0]['cause'] == 'own_non_progress'


def test_no_step_without_a_start_left_in_the_allowance(tmp_path, monkeypatch):
    agent = stroke_host(tmp_path, monkeypatch, starts=2)    # this stroke is the third start
    imu(agent, 20., COMPLETION + .5, stop_s=STOP, brake_s=BRAKE)
    agent._takeoff_feedback(stroke_feedback(agent, 'command_completed', COMPLETION, reason='lookahead_stop', feedback_id=2))
    assert not agent.events('takeoff_fallback') and agent.events('bootstrap_takeoff_completed')


def test_a_refusal_never_steps_the_ladder_under_terminal_v0(tmp_path, monkeypatch):
    # takeoff_start_rejection terminal_v0: a rejection, also of a stroke that never started, ends the run
    agent = host(tmp_path, monkeypatch, takeoff_start_rejection='terminal_v0')
    agent.ever_ready = False
    source = dict(anchor_id='a0', reference_time_s=1., state_ref=None)
    agent.takeoff_goal = dict(trajectory_id='lift', request_id='t1', source_ref=source, command_id=None,
                              accepted=False, started=False, terminal=None, renewal_sequence=0, last_sensor_sequence=3)
    with pytest.raises(RuntimeError, match='takeoff startup command_rejected'):
        agent._takeoff_feedback(dict(feedback_id=1, event='command_rejected', request_id='t1', command_id=None,
                                     source_ref=source, episode_time_s=2., reason='collision_proposal_refused'))
    assert not agent.events('takeoff_fallback')


def unstarted_stroke(agent, request_id='t1', trajectory_id='lift'):
    source = dict(anchor_id='a0', reference_time_s=1., state_ref=None)
    agent.takeoff_goal = dict(trajectory_id=trajectory_id, request_id=request_id, source_ref=source, command_id=None,
                              accepted=False, started=False, terminal=None, renewal_sequence=0, last_sensor_sequence=3)
    return source


@pytest.mark.parametrize('reason', ['collision_proposal_refused', 'another_reason', None])
def test_ladder_v1_steps_on_a_rejection_before_the_start_whatever_the_reason(tmp_path, monkeypatch, reason):
    # Seen on mp3d: a takeoff stroke rejected whole before it started was not executed;
    # takeoff_start_rejection ladder_v1 tries the next named profile, without reading the reason.
    agent = host(tmp_path, monkeypatch)
    agent.ever_ready = False
    assert agent.takeoff_start_rejection == 'ladder_v1' and '-takeoff_start_rejection_ladder_v1' in agent.info().name
    ladder = agent.takeoff_fallback
    source = unstarted_stroke(agent)
    agent._takeoff_feedback(dict(feedback_id=1, event='command_rejected', request_id='t1', command_id=None,
                                 source_ref=source, episode_time_s=.55, reason=reason))
    (step,) = agent.events('takeoff_fallback')
    assert step['fallback_profile'] == ladder[0] and step['ladder_step'] == 1 and step['cause'] == 'refused'
    assert agent.takeoff_goal is None and agent._takeoff_profile == ladder[0]
    assert getattr(agent, '_ladder_stopped', None) is None and getattr(agent, '_takeoff_return', None) is None
    # every named profile rejected before its start: the ladder ends with terminal_v0's terminal failure
    for k in range(1, len(ladder) + 1):
        source = unstarted_stroke(agent, request_id='t%d' % (k + 1), trajectory_id='lift-%d' % k)
        feedback = dict(feedback_id=k + 1, event='command_rejected', request_id='t%d' % (k + 1), command_id=None,
                        source_ref=source, episode_time_s=.55 + k, reason=reason)
        if k < len(ladder):
            agent._takeoff_feedback(feedback)
            assert agent._takeoff_profile == ladder[k] and len(agent.events('takeoff_fallback')) == k + 1
        else:
            with pytest.raises(RuntimeError, match='takeoff startup command_rejected'):
                agent._takeoff_feedback(feedback)


def test_ladder_v1_keeps_every_other_takeoff_terminal(tmp_path, monkeypatch):
    agent = host(tmp_path, monkeypatch, takeoff_start_rejection='ladder_v1')
    agent.ever_ready = False
    source = unstarted_stroke(agent)
    # a rejection of another request than the pending stroke is not that stroke's rejection
    agent._takeoff_feedback(dict(feedback_id=1, event='command_rejected', request_id='other', command_id=None,
                                 source_ref=source, episode_time_s=.5, reason=None))
    assert not agent.events('takeoff_fallback')
    # a stroke that started is judged by its own IMU only (completion_imu_v1), never by a rejection
    agent.takeoff_goal['started'] = True
    with pytest.raises(RuntimeError, match='takeoff startup command_rejected'):
        agent._takeoff_feedback(dict(feedback_id=2, event='command_rejected', request_id='t1', command_id=None,
                                     source_ref=source, episode_time_s=.6, reason=None))
    assert not agent.events('takeoff_fallback')


def test_takeoff_start_rejection_option(tmp_path, monkeypatch):
    # on by default, named where it changes behaviour; terminal_v0 adds nothing to the name
    assert host(tmp_path, monkeypatch).takeoff_start_rejection == 'ladder_v1'
    assert '-takeoff_start_rejection_ladder_v1' in host(tmp_path, monkeypatch).info().name
    assert '-takeoff_start_rejection' not in host(tmp_path, monkeypatch, takeoff_start_rejection='terminal_v0').info().name
    with pytest.raises(ValueError, match='takeoff start rejection'):
        host(tmp_path, monkeypatch, takeoff_start_rejection='bogus')


def test_the_imu_rows_are_kept_once_and_finite(tmp_path, monkeypatch):
    agent = stroke_host(tmp_path, monkeypatch)
    rows = [[1., 0., .1, 0., 0., 9.81, 0.], [1.01, 0., .1, 0., 0., 9.81, 0.]]
    agent._own_offer_imu(dict(observation=dict(imu_samples=rows)))
    agent._own_offer_imu(dict(observation=dict(imu_samples=rows)))                 # repeated rows are kept once
    assert [row[0] for row in agent._own_imu] == [1., 1.01] and agent._own_imu[0][4:] == (0., 9.81, 0.)
    agent._own_offer_imu(dict(observation=dict(imu_samples=[[float('nan')] * 7])))
    agent._own_offer_imu(dict(observation=None))
    agent._own_offer_imu(dict(observation=dict(imu_samples=[[1.02, 0., .1, 0.]])))  # gyro only: no accelerometer
    assert len(agent._own_imu) == 3 and np.isnan(agent._own_imu[-1][4:]).all()
