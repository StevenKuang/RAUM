"""CPU checks of opt-in dispatch and the actual parent/owner boundary."""
import copy
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.agent import build
from raum.policy.goal_actions import RaumGoalActionAgent
from raum.policy.unified import RaumUnifiedAgent
from raum.planning.gaussian_map import cpu_admission_evidence

from test_init_watchdog import GOAL_ONLY_OPTIONS
from recipes import WORKING_RECIPE


ROOT = Path(__file__).resolve().parents[2]


GOAL_DEFAULTS = dict(native_pose_publication_policy='frontend_pose_commit_v1', action_execution_prefix_s=6.,
    goal_action_policy='goal_action_split_v1', goal_production_policy='ready_state_v1',
    goal_map_policy='historical_score_v1', pose_source_age_policy='no_upper_bound_v1',
    admission_candidates=12, goal_job_deadline_s=5., local_observation_max_age_s=8., idle_policy='level_turn_v2',
    takeoff_fallback=['vertical_cycle_070_030_000_4s_cw_v1', 'vertical_cycle_040_020_000_4s_cw_v1'],
    occupancy_source='gaussian_v1', goal_process=True, goal_map_sync='goal_first_v1',
    host_planning_cache='admission_only_v1', goal_candidates='global', global_room_focus='legacy5_v1',
    goal_admission_policy='first_feasible_v1', goal_refusal_memory='recent_refusal_v1', goal_score_lifetime_s=8.,
    goal_min_interval_s=3., start_allowance_policy='current_cell_v1', attitude_guard='pitch_range_v2',
    planning_volume_m=[[-20.1, -20.1, -4.1], [19.9, 19.9, 3.9]], admission_owner='planner_process_v1')


def options(tmp_path, name):
    """Recipe options without the goal-split defaults; tests opt in explicitly."""
    value = yaml.safe_load((ROOT/WORKING_RECIPE).read_text())['method_options']
    for key in GOAL_DEFAULTS:
        value.pop(key, None)
    for key in ('route_heading', 'path_search', 'catalog_ranking',  # current defaults: older agent variants do not take them
                'state_max_excursion_m', 'state_max_speed_m_s', 'state_implausible_streak', 'init_retry_strokes', 'displacement_check', 'explore_voxels', 'ceiling_estimate', 'sweep_at_stop', 'bootstrap_release', 'perception_pacing_s', 'surface_gap') + GOAL_ONLY_OPTIONS:  # init watchdog; direction A; the live recipe's options
        value.pop(key, None)
    value.update(output_dir=str(tmp_path/name), episode_id='episode')
    return value


def test_goal_feedback_is_transferred_without_cross_owner_history_write():
    planner = SimpleNamespace(_choice_history={})
    agent = SimpleNamespace(planner=planner, _room_completed_commands=[])
    completed = dict(source_start_s=2., action_id='command-7')
    row = dict(proposal_id='goal-4', goal_id='candidate-2', region_id='A')
    RaumGoalActionAgent._room_command_completed(agent, completed, row)
    assert planner._choice_history == {}
    assert completed['_goal_choice'] == row
    row['region_id'] = 'changed'
    assert completed['_goal_choice']['region_id'] == 'A'
    agent._room_completed_commands = [None]*1024
    with pytest.raises(RuntimeError, match='feedback history exhausted'):
        RaumGoalActionAgent._room_command_completed(agent, {}, row)


def test_worker_gets_private_wrappers_and_original_immutable_local_measurement():
    captured = []
    metric = SimpleNamespace(query='original', counts=np.array([3.]))
    evidence = SimpleNamespace(metric_map=metric, voxel_map=SimpleNamespace(graph=SimpleNamespace()),
        diagnostics={'source': 4})
    raw = dict(time_s=7., source_id='stream:000070', depth=np.ones((2, 2)))
    raw['coded_depth'] = raw['depth']
    started = time.monotonic()
    agent = SimpleNamespace(context=dict(epoch_monotonic_s=started-8., deadline_monotonic_s=started+20.),
        config={'episode_id': 'episode'}, condition=threading.Condition(), stop=False,
        _goal_sequence=0, _fresh_local_observation=lambda _: raw,
        _goal_worker=SimpleNamespace(submit=lambda job: captured.append(job)),
        _check_goal_context=lambda identity: None)
    pin = SimpleNamespace(host_revision=7)
    RaumGoalActionAgent._submit_goal_job(agent, object(), evidence, {}, pin, [], ('map', 4))
    job = captured[0]
    private = job.payload['evidence']
    assert private is not evidence and private.metric_map is not metric
    assert private.voxel_map is not evidence.voxel_map
    assert private.voxel_map.graph is not evidence.voxel_map.graph
    private.metric_map.query = 'scoped instrumentation'
    assert metric.query == 'original'
    local = job.payload['local_observation']
    assert local['time_s'] == 7.  # Capture/job time never substitutes measurement time.
    assert not local['depth'].flags.writeable
    assert local['depth'] is local['coded_depth']
    raw['depth'][0, 0] = 9.
    assert local['depth'][0, 0] == 1.
    assert job.payload['context']['context_kind'] == 'goal_proposal'
    assert 'request_id' not in job.payload['context']


def test_cpu_admission_has_no_device_copy_and_preserves_completed_state(monkeypatch):
    import torch
    def forbidden(*args, **kwargs):
        raise AssertionError('fast path attempted a device-wide wait')
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
    voxel = SimpleNamespace(voxel_centers=torch.tensor(matrix), device='cuda',
        graph=SimpleNamespace(indices=torch.tensor([[0, 0, 0]])))
    operands = dict(source_identity=('native', 1), voxel={'voxel_centers': matrix},
        graph={'indices': np.array([[0, 0, 0]])}, points=matrix)
    evidence = SimpleNamespace(voxel_map=voxel, hash_map=SimpleNamespace(points='original GPU points'),
        navigation_cache=SimpleNamespace(source_identity=('native', 1)),
        _cpu_admission_operands=operands, diagnostics={})
    view = cpu_admission_evidence(evidence)
    assert view.voxel_map.voxel_centers.device.type == 'cpu'
    assert np.array_equal(view.voxel_map.voxel_centers.numpy(), matrix)
    assert view.voxel_map.device.type == 'cpu'
    view.voxel_map.voxel_centers[0, 0] = 99.
    assert voxel.voxel_centers[0, 0] == 0.
    assert evidence.hash_map.points == 'original GPU points'
    # The genuine inherited barrier is a CPU no-op, not a deleted GPU barrier.
    from raum.policy.goal_actions import GoalAdmissionPlanner
    planner = object.__new__(GoalAdmissionPlanner)
    planner.device = 'cpu'
    planner._sync()


def test_historical_completion_retains_lineage_without_policy_authority():
    agent = SimpleNamespace(_room_completed_commands=[])
    row = dict(proposal_id='goal-old', policy_credit_eligible=False,
               goal_dependency_identity=['old', 1], admission_dependency_identity=['current', 2])
    completed = dict(action_id='command-1', completed=True)
    RaumGoalActionAgent._room_command_completed(agent, completed, row)
    assert completed['policy_credit_eligible'] is False
    assert completed['_goal_choice'] == row
    row['goal_dependency_identity'][1] = 99
    assert completed['goal_dependency_identity'] == ['old', 1]
    assert completed['_goal_choice']['goal_dependency_identity'] == ['old', 1]


@pytest.mark.parametrize('kind', ['static', 'debt'])
def test_suppressed_credit_cannot_reuse_old_choice_or_take_another_commands_rgb(kind):
    from raum.planning.room_planner import RoomOnlinePolicy
    planner = object.__new__(RoomOnlinePolicy)
    planner._source_history = {}
    planner._consumed_commands = set()
    planner._choice_history = {
        1.: dict(priority_class=kind, region_id='old', anchor_id='old-anchor'),
        2.: dict(priority_class='frontier', region_id='current'),
    }
    planner._context = dict(commands=[
        dict(action_id='old', completed=True, source_start_s=1., terminal_boundary_s=3.,
             region_id='old', policy_credit_eligible=False),
        dict(action_id='current', completed=True, source_start_s=2., terminal_boundary_s=3.5,
             region_id='current'),
    ])
    actions, debts = planner._completed({'only-new-rgb': 4.}, now=5.)
    assert actions == [dict(action_id='current', region_id='current', completed=True,
                            new_source_ids=['only-new-rgb'])]
    assert debts == []
    assert planner._consumed_commands == {'old', 'current'}
    assert planner._completed({'only-new-rgb': 4.}, now=5.) == ([], [])


def test_goal_expiring_during_outer_work_is_discarded_before_rpc(monkeypatch):
    from activebench.api import AgentAction
    from activebench.common.camera import CameraPose
    import raum.policy.goal_actions as policy
    action = AgentAction.trajectory([CameraPose.from_xyz_yaw_pitch([.1, 0, 0])], frame='camera')
    monkeypatch.setattr(RaumUnifiedAgent, 'plan', lambda *args, **kwargs: action)
    monkeypatch.setattr(policy.time, 'monotonic', lambda: 12.)
    agent = object.__new__(RaumGoalActionAgent)
    agent.planner = SimpleNamespace(last_catalog=dict(
        room_choice=dict(selected_row=0), proposal_id='goal-old', goal_expires_monotonic_s=11.9,
        rows=[dict(policy_credit_eligible=False, action=action.to_dict())]))
    agent._room_issued = {'decision-1': {'pending': True}}
    receipts = []
    agent._record = receipts.append
    agent._hover = lambda *args: AgentAction.hover(.2)
    result = agent.plan(None, state_ref={}, request={'request_id': 'decision-1'})
    assert result.to_dict()['kind'] == 'hover'
    assert agent._room_issued == {}
    assert receipts[0]['event'] == 'goal_action_discarded'


def test_takeoff_fallback_ladder_steps_down_once_per_preflight_refusal():
    from types import SimpleNamespace
    from raum.policy.goal_actions import RaumGoalActionAgent
    ladder = ('vertical_cycle_070_030_000_4s_cw_v1', 'vertical_cycle_040_020_000_4s_cw_v1')
    records = []
    agent = SimpleNamespace(takeoff_fallback=ladder, _takeoff_profile=None, _record=records.append,
                            config=dict(bootstrap_policy='vertical_cycle_100_040_000_4s_cw_v1'))
    for request, expected in (('decision-0', ladder[0]), ('decision-1', ladder[1])):
        agent.takeoff_goal = dict(request_id=request, started=False)
        RaumGoalActionAgent._takeoff_feedback(agent, dict(request_id=request, event='command_rejected',
                                                               reason='collision_proposal_refused'))
        assert agent._takeoff_profile == expected and agent.takeoff_goal is None
    assert [(r['rejected_profile'], r['fallback_profile'], r['ladder_step']) for r in records] == [
        ('vertical_cycle_100_040_000_4s_cw_v1', ladder[0], 1), (ladder[0], ladder[1], 2)]


def test_takeoff_fallback_ladder_steps_down_when_the_platform_stops_a_started_takeoff():
    """lookahead_stop_v1: no preflight refusal; a stroke stopped short of the ceiling steps the ladder instead."""
    from types import SimpleNamespace
    from raum.policy.goal_actions import RaumGoalActionAgent
    ladder = ('vertical_cycle_070_030_000_4s_cw_v1', 'vertical_cycle_040_020_000_4s_cw_v1')
    records = []
    agent = SimpleNamespace(takeoff_fallback=ladder, _takeoff_profile=None, _record=records.append,
                            config=dict(bootstrap_policy='vertical_cycle_100_040_000_4s_cw_v1'),
                            _init_guard=lambda: dict(retry_strokes=2), _takeoff_starts=1)   # a start left in the allowance
    agent.takeoff_goal = dict(trajectory_id='lift', request_id='decision-0', started=True)
    RaumGoalActionAgent._takeoff_feedback(agent, dict(request_id='decision-0', event='command_completed',
                                                           reason='lookahead_stop'))
    assert agent._takeoff_profile == ladder[0] and agent.takeoff_goal is None
    assert records[-1]['cause'] == 'stopped' and records[-1]['ladder_step'] == 1
    assert agent._takeoff_return == dict(trajectory_id='lift')   # back to the origin height first


def _ladder_host(tmp_path, monkeypatch, starts):
    from test_init_watchdog import make_host
    agent = make_host(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, '_init_guard', lambda: dict(retry_strokes=2))
    source = dict(anchor_id='a0', reference_time_s=1., state_ref=None)
    agent.takeoff_goal = dict(trajectory_id='lift', request_id='t1', source_ref=source, command_id='takeoff-command-lift',
                              accepted=True, started=True, terminal=None, renewal_sequence=0, last_sensor_sequence=3)
    agent._takeoff_starts = starts
    return agent, source


def test_a_stop_after_the_release_at_acceptance_settles_the_takeoff_without_a_return(tmp_path, monkeypatch):
    agent, source = _ladder_host(tmp_path, monkeypatch, 1)
    agent._bootstrap_release = dict(policy='metric_accepted_v1')
    agent._takeoff_feedback(dict(feedback_id=1, event='command_completed', request_id='t1',
                                 command_id='takeoff-command-lift', source_ref=source, episode_time_s=4.,
                                 reason='lookahead_stop'))
    assert not agent.events('takeoff_fallback') and getattr(agent, '_takeoff_return', None) is None
    assert agent._takeoff_settled()
    agent.takeoff_goal = dict(kind='return', terminal=None)
    assert not agent._takeoff_settled()
