"""CPU contracts of the initialization-robustness host half:
the plausibility watchdog on published states, the planner prior refusal feed,
retry strokes through the takeoff machinery, absent native field = previous behaviour, receipts.

The real goal-action host is built from the live recipe; publications, pins, takeoff feedback and
the native `initialization` field are synthetic stand-ins driven through the host's own methods.
"""
import copy
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.agent import build
from raum.policy import joint
from raum.policy import unified
from raum.policy.goal_actions import INIT_WATCHDOG_DEFAULTS, RaumGoalActionAgent
from raum.policy.joint import INIT_RETRY_STROKE_PROFILE_ID, validate_initialization
from raum.ports.api import AgentAction
from raum.ports.realtime_takeoff import get_profile
from recipes import WORKING_RECIPE

ROOT = Path(__file__).resolve().parents[2]
RECIPE = yaml.safe_load((ROOT / WORKING_RECIPE).read_text())['method_options']
GOAL_ONLY = ('native_pose_publication_policy', 'action_execution_prefix_s', 'goal_action_policy', 'goal_production_policy',
             'goal_map_policy', 'pose_source_age_policy', 'admission_candidates', 'goal_job_deadline_s',
             'local_observation_max_age_s', 'idle_policy', 'takeoff_fallback', 'occupancy_source', 'goal_process',
             'goal_map_sync', 'host_planning_cache', 'goal_candidates', 'global_room_focus', 'goal_admission_policy',
             'goal_refusal_memory', 'goal_score_lifetime_s', 'goal_min_interval_s', 'start_allowance_policy',
             'attitude_guard', 'planning_volume_m', 'admission_owner', 'route_heading', 'path_search', 'catalog_ranking',
             'state_max_excursion_m', 'state_max_speed_m_s', 'state_implausible_streak', 'init_retry_strokes', 'displacement_check', 'explore_voxels', 'ceiling_estimate', 'sweep_at_stop', 'bootstrap_release', 'perception_pacing_s', 'surface_gap')
# The live recipe's continuous-motion options (absent = stationary runtime) and its other
# goal-action-only options; older variants do not take them.
CONTINUOUS_ONLY = ('continuous_motion', 'motion_horizon_s', 'handover_horizon_s', 'forward_heading', 'turn_policy',
                   'motion_accel')
GOAL_ONLY_OPTIONS = CONTINUOUS_ONLY + ('commitment_policy', 'local_safety_scope', 'takeover_motion_policy',
                                  'rotation_rate_cap_deg_s')
GOAL_ONLY += GOAL_ONLY_OPTIONS
# displacement_check as an earlier recipe set it; the live recipe runs it disabled.
EARLIER_DISPLACEMENT_CHECK = dict(enabled=True, threshold_m=.25, threshold_frac=.15, adaptive_k=6., history=20, hold_s=2.,
                                 unusable_streak=0)
PRIMARY = 'episode:takeoff'
REFUSED = dict(qualification=dict(admitted=False, reason='estimated_pose_outside_declared_operational_prior'))
ADMITTED = dict(qualification=dict(admitted=True, semantic_room_qualification=False))


class Pins:
    def __init__(self):
        self.values = {}
    def bind(self, publication, pin):
        self.values[publication['state_ref']['revision']] = pin
    def lookup(self, publication):
        return self.values.get(publication['state_ref']['revision'])
    def discard(self, publication):
        self.values.pop(publication['state_ref']['revision'], None)


def init_field(status, attempts, after=None):
    return validate_initialization(dict(status=status, attempts=attempts, last_attempt=None, next_attempt_after_s=after))


def stationary(options):
    """Recipe options without the continuous-motion options: the code defaults, the stationary runtime."""
    for key in CONTINUOUS_ONLY:
        options.pop(key, None)
    return options


def stationary_recipe(monkeypatch):
    """make_host() hosts without the continuous-motion options for the rest of the test."""
    for key in CONTINUOUS_ONLY:
        monkeypatch.delitem(RECIPE, key, raising=False)


def make_host(tmp_path, monkeypatch, **updates):
    """The real goal-action host from the live recipe, with a controllable clock, captured
    journal/callbacks and stand-in pin registries; nothing is started."""
    options = dict(RECIPE, output_dir=str(tmp_path / ('method-%d' % len(list(tmp_path.iterdir())))), episode_id='episode')
    options.update(updates)
    agent = build(options)
    assert type(agent) is RaumGoalActionAgent
    clock = dict(now=1000.)
    monkeypatch.setattr(joint.time, 'monotonic', lambda: clock['now'])
    agent.clock = clock
    agent.context = dict(epoch_monotonic_s=clock['now'] - 30., deadline_monotonic_s=clock['now'] + 300.)
    agent.records, agent.states, agent.errors = [], [], []
    agent._record = agent.records.append
    agent.callbacks = dict(state=agent.states.append, error=agent.errors.append, control=lambda _: None)
    agent.pending_snapshot_handoff, agent.snapshot_handoff = Pins(), Pins()
    agent.latest_motion_generation = 0
    agent.full_scan_terminal_time_s, agent.full_scan_publication_floor = 21., 0
    agent.takeoff_goal = completed_takeoff()
    agent.events = lambda name: [row for row in agent.records if row.get('event') == name]
    return agent


def completed_takeoff():
    return dict(trajectory_id=PRIMARY, request_id='r0', source_ref=dict(anchor_id='a0', reference_time_s=1., state_ref=None),
                command_id='takeoff-command-' + PRIMARY, accepted=True, started=True, terminal='command_completed',
                renewal_sequence=0, last_sensor_sequence=3)


def publication(revision, position, velocity=None, *, gauge=1, ready=True, anchor_time=5., velocity_in_context=False):
    pose = np.eye(4)
    pose[:3, 3] = position
    metadata = dict(estimator_instance_id='episode:native', estimator_gauge_generation=gauge,
                    inertial_base=None if velocity is None or velocity_in_context else dict(velocity_world_body_m_s=list(velocity)))
    context = dict(kind='frontend_native', T_world_camera=pose.tolist(), time_s=anchor_time)
    if velocity_in_context:
        context.update(kind='imu_prediction', velocity_world_body_m_s=list(velocity))
    pin = SimpleNamespace(pose_context=context, host_revision=revision,
                          geometry_snapshot=SimpleNamespace(revision=revision, metadata=metadata))
    pub = dict(state_ref=dict(revision=revision), consumed_sensor_sequence=revision, payload_format='x',
               planning_anchor=dict(controller_anchor_id='anchor-%d' % revision, measurement_time_s=anchor_time, motion_generation=0),
               payload_sha256='%064x' % revision, ready_for_planning=ready)
    return pub, pin


def publish(agent, revision, position, velocity=None, *, pin=True, **kwargs):
    pub, candidate = publication(revision, position, velocity, **kwargs)
    if pin:
        agent.pending_snapshot_handoff.bind(pub, candidate)
    joint.RaumJointAgent._published(agent, pub)  # the inherited gate; the goal producer is out of scope here
    return agent.publications[revision]


def control_request(agent, request_id, anchor_id='a1', sequence=4):
    now, epoch = agent.clock['now'], agent.context['epoch_monotonic_s']
    agent.delivered_anchors[anchor_id] = dict(measurement_time_s=now - epoch - 1., motion_generation=0, sequence=sequence)
    return dict(request_id=request_id, anchor_id=anchor_id, reference_time_s=now - epoch - 1., motion_generation=0,
                state_ref=None, deadline_monotonic_s=agent.context['deadline_monotonic_s'], submitted_monotonic_s=now - .1)


def takeoff_reply(agent, request):
    return joint.RaumJointAgent._takeoff_reply(agent, None, request)


def feedback(agent, event, *, reason=None, command_id='auto', time_s=30.):
    goal = agent.takeoff_goal
    if command_id == 'auto':
        command_id = 'takeoff-command-' + goal['trajectory_id']
    return dict(feedback_id=0, event=event, request_id=goal['request_id'], command_id=command_id,
                source_ref=copy.deepcopy(goal['source_ref']), episode_time_s=time_s, reason=reason)


def complete_stroke(agent, time_s):
    for event in ('command_accepted', 'command_started', 'command_completed'):
        agent._takeoff_feedback(feedback(agent, event, time_s=time_s))


def test_validate_initialization_contract():
    assert validate_initialization(None) is None
    plain = validate_initialization(MappingProxyType(dict(status='rejected', attempts=1, next_attempt_after_s=22.5,
        last_attempt=MappingProxyType(dict(decision='rejected', reasons=('stage_ratio',))))))
    assert plain == dict(status='rejected', attempts=1, next_attempt_after_s=22.5,
                         last_attempt=dict(decision='rejected', reasons=['stage_ratio']))
    assert type(plain) is dict and type(plain['last_attempt']) is dict
    for bad in (dict(status='pending', attempts=0, last_attempt=None), dict(status='done', attempts=1, last_attempt=None, next_attempt_after_s=None),
                dict(status='pending', attempts=True, last_attempt=None, next_attempt_after_s=None),
                dict(status='accepted', attempts=0, last_attempt=None, next_attempt_after_s=None),
                dict(status='rejected', attempts=1, last_attempt=None, next_attempt_after_s=float('nan')), 'pending'):
        with pytest.raises(ValueError):
            validate_initialization(bad)


def test_pin_kinematics_reads_only_the_published_estimate():
    _, pin = publication(1, [1., 2., 3.], [0., .5, 0.])
    position, velocity, gauge = joint._pin_kinematics(pin)
    assert position.tolist() == [1., 2., 3.] and velocity.tolist() == [0., .5, 0.] and gauge == ('episode:native', 1)
    _, pin = publication(2, [0., 0., 0.], [3., 0., 0.], velocity_in_context=True)
    assert joint._pin_kinematics(pin)[1].tolist() == [3., 0., 0.]
    _, pin = publication(3, [0., 0., 0.])
    assert joint._pin_kinematics(pin)[1] is None
    assert joint._pin_kinematics(None) is None and joint._pin_kinematics(SimpleNamespace(pose_context=dict())) is None


def test_capability_declares_the_counted_retry_allowance(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch)
    capabilities = agent.realtime_capabilities()
    assert capabilities['continuous_takeoff_control_v1'] is True and capabilities['takeoff_retry_v1'] == 2
    assert make_host(tmp_path, monkeypatch, init_retry_strokes=1).realtime_capabilities()['takeoff_retry_v1'] == 1
    assert 'takeoff_retry_v1' not in make_host(tmp_path, monkeypatch, init_retry_strokes=0).realtime_capabilities()


def test_violation_streak_marks_states_not_ready_then_unusable_and_suppresses_idle_turns(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch)
    agent.ever_ready = True
    assert publish(agent, 1, [0., 0., 0.], [0., .2, 0.])['ready_for_planning'] is True
    reference = agent.events('plausibility_reference_recorded')
    assert len(reference) == 1 and reference[0]['revision'] == 1 and reference[0]['gauge'] == ('episode:native', 1)
    for revision in (2, 3, 4, 5):
        registered = publish(agent, revision, [61., 0., 0.], [0., .2, 0.])
        assert registered['ready_for_planning'] is False and agent.states[-1]['ready_for_planning'] is False
        assert agent.error is None and agent._estimate_unusable is None
    rows = agent.events('state_plausibility_violation')
    assert [(r['source'], r['streak'], round(r['excursion_m'], 6), r['speed']) for r in rows] == [
        ('publication', k, 61., .2) for k in (1, 2, 3, 4)]
    assert all(r['max_excursion_m'] == 60. and r['max_speed_m_s'] == 3. and r['ready_for_planning'] is False for r in rows)
    # Fifth consecutive violation (speed this time, position fine) -> unusable, terminal failure.
    assert publish(agent, 6, [0., 0., 0.], [3.5, 0., 0.])['ready_for_planning'] is False
    unusable = agent.events('estimate_unusable')
    assert len(unusable) == 1 and unusable[0]['disposition'] == 'terminal_failure' and unusable[0]['streak'] == 5
    assert unusable[0]['trigger'] == 'state_plausibility_streak' and unusable[0]['limits'] == agent._init_watchdog
    assert agent.error.startswith('estimate_unusable: 5 consecutive implausible published states')
    assert agent.errors == []  # declared under the host condition: the owner loop emits once it unwinds
    agent._emit_failure()
    assert agent.errors == [agent.error]
    assert agent.events('terminal_failure')[0]['error'] == agent.error
    assert agent._idle_action(None, None, dict(request_id='r')).kind == 'hover'  # idle_policy level_turn_v2 is suppressed
    # Later states are diagnostic only once the run failed; the registry keeps the last decision.
    joint.RaumJointAgent._published(agent, publication(7, [0., 0., 0.], [0., 0., 0.])[0])
    assert 7 not in agent.publications and agent.events('postdeadline_state_diagnostic_only')
    # The plan path hovers on an unusable estimate before any map or planner work.
    live = make_host(tmp_path, monkeypatch)
    live.ever_ready = True
    live._estimate_unusable = dict(trigger='state_plausibility_streak')
    request = control_request(live, 'r9')
    action = joint.RaumJointAgent.plan(live, None, state_ref=None, request=request)
    assert action.kind == 'hover' and live.events('hover_issued')[-1]['reason'] == 'estimate unusable: state_plausibility_streak'


def test_plausible_state_resets_the_publication_streak_and_missing_pin_is_unchecked(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch)
    agent.ever_ready = True
    publish(agent, 1, [0., 0., 0.])
    for revision in (2, 3, 4):
        publish(agent, revision, [0., 65., 0.])
    assert publish(agent, 5, [1., 1., 1.])['ready_for_planning'] is True and agent._implausible['publication'] == 0
    publish(agent, 6, [0., 65., 0.])
    assert agent.events('state_plausibility_violation')[-1]['streak'] == 1 and agent._estimate_unusable is None
    # No pin: nothing to judge, said so, state untouched (velocity-less pins judge excursion only).
    assert publish(agent, 7, [0., 65., 0.], pin=False)['ready_for_planning'] is True
    assert agent.events('state_plausibility_unchecked')[-1] == dict(event='state_plausibility_unchecked', revision=7, reason='no_pose_pin')
    # A new estimator gauge re-takes the reference instead of comparing across gauges.
    assert publish(agent, 8, [80., 0., 0.], gauge=2)['ready_for_planning'] is True
    assert agent.events('plausibility_reference_recorded')[-1]['revision'] == 8


def test_retry_strokes_only_while_native_rejected_after_completed_takeoff_at_most_n(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch)
    # Absent field: today's behaviour, no stroke, no journal.
    assert takeoff_reply(agent, control_request(agent, 'r1')).kind == 'no_command'
    assert not agent.events('takeoff_retry_issued') and not agent.events('takeoff_retry_skipped')
    # pending before any attempt: wait, silently.
    agent._observe_initialization(init_field('pending', 0), 5, False)
    assert takeoff_reply(agent, control_request(agent, 'r2')).kind == 'no_command'
    assert not agent.events('takeoff_retry_skipped')
    observed = agent.events('initialization_status_observed')
    assert len(observed) == 1 and observed[0]['initialization'] == dict(status='pending', attempts=0, next_attempt_after_s=None)
    # rejected after one attempt: the first stroke.
    agent._observe_initialization(init_field('rejected', 1, 26.), 7, False)
    request = control_request(agent, 'r3')
    reply = takeoff_reply(agent, request)
    assert reply.kind == 'takeoff_start' and reply.profile == INIT_RETRY_STROKE_PROFILE_ID == 'vertical_cycle_040_020_000_4s_cw_v1'
    assert reply.trajectory_id == 'episode:takeoff:init_retry1:' + INIT_RETRY_STROKE_PROFILE_ID
    issued = agent.events('takeoff_retry_issued')
    assert len(issued) == 1 and issued[0]['attempt'] == 1 and issued[0]['max_strokes'] == 2
    assert issued[0]['native_status'] == 'rejected' and issued[0]['native_attempts'] == 1 and issued[0]['next_attempt_after_s'] == 26.
    assert issued[0]['episode_time_s'] == pytest.approx(30.) and issued[0]['completed_trajectory_id'] == PRIMARY
    assert issued[0]['stroke_duration_s'] == get_profile(INIT_RETRY_STROKE_PROFILE_ID).duration_s == 21.
    assert agent.takeoff_goal['init_retry'] == 1 and agent.takeoff_goal['request_id'] == 'r3'
    # While the stroke runs: no second start, and metric states stay gated (not ready).
    assert takeoff_reply(agent, control_request(agent, 'r4')).kind == 'no_command'
    assert publish(agent, 1, [0., 0., 0.], [0., .2, 0.])['ready_for_planning'] is False
    assert agent.events('bootstrap_state_gated')[-1]['reason'] == 'scan_incomplete' and not agent.ever_ready
    complete_stroke(agent, time_s=52.)
    assert agent.takeoff_goal['terminal'] == 'command_completed' and agent.full_scan_terminal_time_s == 52.
    assert agent.events('bootstrap_takeoff_completed')[-1]['init_retry'] == 1
    assert agent.events('takeoff_retry_terminal')[-1]['outcome'] == 'command_completed'
    # Still attempt 1: the native has not re-attempted since the stroke -> wait (journaled once).
    agent.clock['now'] += 22.
    assert takeoff_reply(agent, control_request(agent, 'r5')).kind == 'no_command'
    assert takeoff_reply(agent, control_request(agent, 'r6')).kind == 'no_command'
    skipped = agent.events('takeoff_retry_skipped')
    assert [r['reason'] for r in skipped] == ['awaiting_native_attempt'] and skipped[0]['strokes_issued'] == 1
    # Second rejection -> second stroke; a third rejection finds the strokes exhausted.
    agent._observe_initialization(init_field('rejected', 2, 50.), 20, False)
    reply = takeoff_reply(agent, control_request(agent, 'r7'))
    assert reply.kind == 'takeoff_start' and reply.trajectory_id.startswith('episode:takeoff:init_retry2:')
    complete_stroke(agent, time_s=75.)
    agent.clock['now'] += 22.
    agent._observe_initialization(init_field('rejected', 3, 74.), 30, False)
    assert takeoff_reply(agent, control_request(agent, 'r8')).kind == 'no_command'
    assert [r['reason'] for r in agent.events('takeoff_retry_skipped')] == ['awaiting_native_attempt', 'exhausted']
    assert len(agent.events('takeoff_retry_issued')) == 2 and agent.error is None
    # Accepted: no stroke, and readiness proceeds as before once a fresh post-stroke state arrives.
    agent._observe_initialization(init_field('accepted', 3), 31, True)
    assert takeoff_reply(agent, control_request(agent, 'r9')).kind == 'no_command'


def test_retry_stroke_needs_the_readiness_budget_and_a_completed_takeoff(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch)
    agent._observe_initialization(init_field('rejected', 1), 7, False)
    agent.clock['now'] = agent.context['epoch_monotonic_s'] + 70.  # 20 s left: a 21 s stroke cannot complete
    assert takeoff_reply(agent, control_request(agent, 'r1')).kind == 'no_command'
    assert [r['reason'] for r in agent.events('takeoff_retry_skipped')] == ['budget']
    agent.clock['now'] = agent.context['epoch_monotonic_s'] + 60.
    assert takeoff_reply(agent, control_request(agent, 'r2')).kind == 'takeoff_start'
    # Strokes are never issued before the first takeoff completed (that path is unchanged).
    fresh = make_host(tmp_path, monkeypatch)
    fresh._observe_initialization(init_field('rejected', 1), 7, False)
    fresh.takeoff_goal = dict(completed_takeoff(), terminal=None, accepted=True, started=True)
    reply = takeoff_reply(fresh, control_request(fresh, 'r3'))
    assert reply.kind == 'takeoff_renew' and not fresh.events('takeoff_retry_issued')
    # Disabled by option: nothing issued, nothing journaled.
    off = make_host(tmp_path, monkeypatch, init_retry_strokes=0)
    off._observe_initialization(init_field('rejected', 1), 7, False)
    assert takeoff_reply(off, control_request(off, 'r4')).kind == 'no_command'
    assert [r['reason'] for r in off.events('takeoff_retry_skipped')] == ['disabled']


@pytest.mark.parametrize('platform_reason', ['takeoff_retry_allowance_exhausted', 'takeoff_start_already_attempted'])
def test_platform_refusal_of_the_stroke_restores_the_takeoff_and_never_steps_the_ladder(tmp_path, monkeypatch, platform_reason):
    agent = make_host(tmp_path, monkeypatch)
    agent._observe_initialization(init_field('rejected', 1), 7, False)
    assert takeoff_reply(agent, control_request(agent, 'r1')).kind == 'takeoff_start'
    # The platform admits further starts only within the declared takeoff_retry_v1 allowance and after
    # the previous takeoff is terminal: command_rejected without a command id ends the retries, not the run.
    agent._takeoff_feedback(feedback(agent, 'command_rejected', reason=platform_reason, command_id=None, time_s=31.))
    assert agent.takeoff_goal['trajectory_id'] == PRIMARY and agent.takeoff_goal['terminal'] == 'command_completed'
    assert agent.error is None and agent._init_retry['platform_refused'] == platform_reason
    terminal = agent.events('takeoff_retry_terminal')[-1]
    assert terminal['outcome'] == 'command_rejected' and terminal['restored_trajectory_id'] == PRIMARY and terminal['further_strokes'] is False
    assert terminal['retries_terminal_reason'] == platform_reason and terminal['run_failed'] is False
    agent._observe_initialization(init_field('rejected', 2), 9, False)
    assert takeoff_reply(agent, control_request(agent, 'r2')).kind == 'no_command'
    assert [r['reason'] for r in agent.events('takeoff_retry_skipped')] == ['platform_refused']
    # A collision preflight refusal of a stroke goes the same way; the fallback ladder is untouched.
    other = make_host(tmp_path, monkeypatch)
    other._observe_initialization(init_field('rejected', 1), 7, False)
    assert takeoff_reply(other, control_request(other, 'r1')).kind == 'takeoff_start'
    other._takeoff_feedback(feedback(other, 'command_rejected', reason='collision_proposal_refused', time_s=31.))
    assert getattr(other, '_takeoff_profile', None) is None and other.takeoff_goal['trajectory_id'] == PRIMARY
    assert not other.events('takeoff_fallback') and other.error is None
    # The ladder itself keeps its semantics for the primary takeoff.
    ladder = make_host(tmp_path, monkeypatch)
    ladder.takeoff_goal = dict(completed_takeoff(), terminal=None, accepted=False, started=False)
    ladder._takeoff_feedback(dict(request_id='r0', event='command_rejected', reason='collision_proposal_refused'))
    assert ladder._takeoff_profile == 'vertical_cycle_070_030_000_4s_cw_v1' and ladder.takeoff_goal is None


def test_native_failed_and_budget_exhaustion_end_the_run_with_estimate_unusable(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch)
    agent._observe_initialization(init_field('failed', 3), 40, False)
    unusable = agent.events('estimate_unusable')
    assert len(unusable) == 1 and unusable[0]['trigger'] == 'native_initialization_failed'
    assert unusable[0]['disposition'] == 'terminal_failure' and unusable[0]['native_initialization']['status'] == 'failed'
    assert agent.error == 'estimate_unusable: native initialization failed; native initialization failed after 3 attempts; 0 retry strokes issued'
    assert agent.errors == [agent.error] and agent.events('terminal_failure')[0]['error'] == agent.error
    # Budget exhaustion with a known rejection carries the reason; the absent field keeps today's message.
    budget = make_host(tmp_path, monkeypatch)
    budget._observe_initialization(init_field('rejected', 2), 40, False)
    budget._wall_watchdog_failure(budget.context['epoch_monotonic_s'] + 90.)
    assert budget.error == ('estimate_unusable: 90s bootstrap wall budget exhausted without an accepted initialization; '
                            'native initialization rejected after 2 attempts; 0 retry strokes issued')
    assert budget.events('estimate_unusable')[0]['trigger'] == 'bootstrap_budget_exhausted'
    legacy = make_host(tmp_path, monkeypatch)
    legacy._wall_watchdog_failure(legacy.context['epoch_monotonic_s'] + 90.)
    assert legacy.error == '90s bootstrap wall budget exhausted without metric initialization and actual inertial BA'
    assert not legacy.events('estimate_unusable')
    never = make_host(tmp_path, monkeypatch)
    never._observe_initialization(init_field('pending', 0), 3, False)
    never._wall_watchdog_failure(never.context['epoch_monotonic_s'] + 90.)
    assert never.error == '90s bootstrap wall budget exhausted without metric initialization and actual inertial BA'
    ready = make_host(tmp_path, monkeypatch)
    ready.ever_ready = True
    ready._wall_watchdog_failure(ready.context['epoch_monotonic_s'] + 90.)
    assert ready.error == '30s without a usable fresh estimated state'


def test_unusable_before_readiness_requests_reinitialization_when_the_native_can_retry(tmp_path, monkeypatch):
    agent = make_host(tmp_path, monkeypatch)
    agent._observe_initialization(init_field('rejected', 1), 7, False)
    # Five implausible metric states before readiness (ever_ready False; the bootstrap gate also holds).
    for revision in range(1, 7):
        publish(agent, revision, [0., 0., 0.] if revision == 1 else [0., 0., 70.])
    unusable = agent.events('estimate_unusable')[0]
    assert unusable['disposition'] == 'reinitialization_requested' and agent.error is None
    reply = takeoff_reply(agent, control_request(agent, 'r1'))
    assert reply.kind == 'takeoff_start' and agent.events('takeoff_retry_issued')[0]['after_estimate_unusable'] is True
    assert agent._estimate_unusable is None and agent._implausible == dict(publication=0, planner_prior_refusal=0)
    # With the native already accepted there is nothing to retry: terminal.
    accepted = make_host(tmp_path, monkeypatch)
    accepted._observe_initialization(init_field('accepted', 1), 7, True)
    for revision in range(1, 7):
        publish(accepted, revision, [0., 0., 0.] if revision == 1 else [0., 0., 70.])
    assert accepted.events('estimate_unusable')[0]['disposition'] == 'terminal_failure'
    assert accepted.error.startswith('estimate_unusable: ') and accepted.events('estimate_unusable')[0]['retry_refusal'] == 'native_accepted'


# ---- displacement_check_v1: commanded vs estimated displacement per executed route command -----------------

def route_action(dx, dy, dz):
    from raum.ports.api import AgentAction
    from raum.ports.camera import CameraPose
    return AgentAction.trajectory([CameraPose.from_xyz_yaw_pitch([0., 0., 0.]), CameraPose.from_xyz_yaw_pitch([dx / 2, dy / 2, dz / 2]),
                                   CameraPose.from_xyz_yaw_pitch([dx, dy, dz])], frame='camera')


def issue_route(agent, request_id, anchor_position, dx, dy, dz, reference_time_s):
    pub, pin = publication(10, anchor_position, anchor_time=reference_time_s)
    request = dict(request_id=request_id, reference_time_s=reference_time_s, anchor_id='a', state_ref=pub['state_ref'],
                   motion_generation=0, submitted_monotonic_s=agent.clock['now'], deadline_monotonic_s=agent.clock['now'] + 300.)
    agent._displacement_issued(request, route_action(dx, dy, dz), pin)
    return request


def complete(agent, request_id, done_time_s):
    agent._displacement_feedback(dict(event='command_completed', request_id=request_id, episode_time_s=done_time_s,
                                      feedback_id=1, command_id='c', reason=None, source_ref=None))


def checked_host(tmp_path, monkeypatch, **updates):
    """A host with displacement_check on with an earlier recipe's parameters (the live recipe disables it), in the
    stationary configuration it was qualified in."""
    stationary_recipe(monkeypatch)
    return make_host(tmp_path, monkeypatch, displacement_check=dict(EARLIER_DISPLACEMENT_CHECK), **updates)


def test_displacement_check_recipe_defaults_and_validation(tmp_path, monkeypatch):
    from raum.policy.goal_actions import DISPLACEMENT_CHECK_DEFAULTS
    assert RECIPE['displacement_check'] == dict(enabled=False) and make_host(tmp_path, monkeypatch)._displacement_check is None
    agent = checked_host(tmp_path, monkeypatch)
    assert agent._displacement_check == dict(DISPLACEMENT_CHECK_DEFAULTS, **EARLIER_DISPLACEMENT_CHECK)
    assert make_host(tmp_path, monkeypatch, displacement_check=dict(enabled=False))._displacement_check is None
    for bad in (dict(threshold_m=-1.), dict(unusable_streak=1.5), dict(unknown=1), 'on'):
        with pytest.raises(ValueError, match='displacement_check'):
            make_host(tmp_path, monkeypatch, displacement_check=bad)


def test_consistent_command_passes_and_inconsistent_command_holds_routes(tmp_path, monkeypatch):
    agent = checked_host(tmp_path, monkeypatch)
    agent.ever_ready = True
    # command 1: 1 m forward (camera z, identity anchor rotation); the estimate moves 1.02 m: consistent
    issue_route(agent, 'd1', [0., 0., 0.], 0., 0., 1., 30.)
    complete(agent, 'd1', 36.)
    publish(agent, 11, [0., 0., .5], anchor_time=35.)          # before completion: not evaluated
    assert agent._displacement['pending']['d1']['done_time_s'] == 36. and not agent.events('displacement_consistency')
    publish(agent, 12, [0., .01, 1.02], anchor_time=36.2)
    rows = agent.events('displacement_consistency')
    assert len(rows) == 1 and rows[0]['flagged'] is False and rows[0]['mismatch_m'] == pytest.approx(.0224, abs=1e-3)
    assert rows[0]['limit_m'] == pytest.approx(.25 + .15, abs=1e-6) and agent._displacement['hold_until_monotonic_s'] is None
    # command 2: 2 m forward from the new anchor; the estimate moves 2 m but sideways: flagged, routes held 2 s
    issue_route(agent, 'd2', [0., .01, 1.02], 0., 0., 2., 40.)
    complete(agent, 'd2', 47.)
    agent.clock['now'] = 1050.
    publish(agent, 13, [2., .01, 1.02], anchor_time=47.3)
    rows = agent.events('displacement_consistency')
    assert len(rows) == 2 and rows[1]['flagged'] is True and rows[1]['mismatch_m'] == pytest.approx(2. * np.sqrt(2.), abs=1e-3)
    assert rows[1]['streak'] == 1 and agent._displacement['hold_until_monotonic_s'] == pytest.approx(1052.)
    assert agent._estimate_unusable is None   # unusable_streak 0: never terminal
    request = dict(request_id='p1', reference_time_s=47.5, anchor_id='a', state_ref=agent.publications[13]['state_ref'],
                   motion_generation=0, submitted_monotonic_s=1050.5, deadline_monotonic_s=agent.context['deadline_monotonic_s'])
    assert joint.RaumJointAgent.plan(agent, None, state_ref=request['state_ref'], request=request).kind == 'hover'
    assert agent.events('displacement_hold')[0]['request_id'] == 'p1'
    agent.clock['now'] = 1053.
    assert agent._displacement['hold_until_monotonic_s'] < agent.clock['now']   # the hold has lapsed; plan proceeds past it


def test_rotation_only_commands_and_stale_completions_are_not_checked(tmp_path, monkeypatch):
    agent = checked_host(tmp_path, monkeypatch)
    issue_route(agent, 'turn', [0., 0., 0.], 0., 0., 0., 30.)
    assert not agent._displacement['pending']
    issue_route(agent, 'd1', [0., 0., 0.], 0., 0., 1., 30.)
    complete(agent, 'd1', 36.)
    publish(agent, 12, [0., 0., 1.], anchor_time=39.)          # first state 3 s after completion: skipped, not judged
    skipped = agent.events('displacement_consistency_skipped')
    assert skipped and skipped[-1]['reason'] == 'no_state_within_2s' and not agent.events('displacement_consistency')
    assert not agent._displacement['pending']
