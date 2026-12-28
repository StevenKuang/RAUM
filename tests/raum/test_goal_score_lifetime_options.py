"""Historical score lifetime is separate from action authority and defaults."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from raum.agent import build
from raum.policy import goal_actions as policy
from recipes import WORKING_RECIPE


# The recipe's goal-process planning defaults; option tests opt in to them explicitly.
GOAL_PROCESS_DEFAULTS = ('goal_process', 'goal_map_sync', 'host_planning_cache', 'goal_candidates', 'global_room_focus',
                         'goal_admission_policy', 'goal_refusal_memory', 'goal_score_lifetime_s', 'goal_min_interval_s',
                         'start_allowance_policy', 'planning_volume_m', 'admission_owner',
                         'catalog_ranking',  # joint_path_v1 catalogs are computed in the goal process
                         'state_max_excursion_m', 'state_max_speed_m_s', 'state_implausible_streak',
                         'init_retry_strokes', 'displacement_check', 'explore_voxels', 'ceiling_estimate', 'sweep_at_stop', 'bootstrap_release', 'perception_pacing_s', 'surface_gap')  # initialization watchdog/retry (goal-action agent only)


def options(tmp_path, **updates):
    path = Path(__file__).resolve().parents[2] / WORKING_RECIPE
    value = yaml.safe_load(path.read_text())['method_options']
    for key in GOAL_PROCESS_DEFAULTS:
        value.pop(key, None)
    value.update(output_dir=str(tmp_path / 'agent'), episode_id='test-episode', **updates)
    return value


@pytest.mark.parametrize('lifetime', [2., 8.])
def test_bound_reaches_actual_worker_and_fast_consumer_without_changing_actions(tmp_path, monkeypatch, lifetime):
    configured = options(tmp_path, goal_map_policy='historical_score_v1', goal_score_lifetime_s=lifetime)
    agent = build(configured)
    try:
        assert agent.goal_score_lifetime_s == agent._goal_worker.goal_score_lifetime_s == lifetime
        seen = {}
        def fast(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace()
        monkeypatch.setattr(policy.RaumUnifiedAgent, 'planner_class', fast)
        agent.planner_class()
        assert seen.get('goal_score_lifetime_s', 2.) == lifetime
        assert ('goal_score_lifetime_s' in seen) == (lifetime != 2.)
        assert seen['goal_map_policy'] == 'historical_score_v1'
        assert agent.goal_job_deadline_s == configured.get('goal_job_deadline_s', 2.)
        assert agent.local_observation_max_age_s == configured.get('local_observation_max_age_s', 2.)
        assert ('goal_score_lifetime_8s' in agent.info().name) == (lifetime == 8.)
    finally:
        agent.close_streaming()
        agent.close_planning()


def test_default_and_explicit_default_have_same_method_name(tmp_path):
    first = build(options(tmp_path))
    second = build(options(tmp_path / 'second', goal_score_lifetime_s=2.))
    try:
        assert first.info().name == second.info().name
        assert first._goal_worker.goal_score_lifetime_s == 2.
    finally:
        for agent in (first, second):
            agent.close_streaming()
            agent.close_planning()


@pytest.mark.parametrize('bad', [True, None, '8', 1.9, 8.01, float('nan'), float('inf')])
def test_invalid_bound_is_rejected_before_resources(tmp_path, bad):
    with pytest.raises(ValueError, match='goal_score_lifetime_s'):
        build(options(tmp_path, goal_map_policy='historical_score_v1', goal_score_lifetime_s=bad))


def test_unsupported_consumption_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='goal_score_lifetime_s'):
        build(options(tmp_path, goal_score_lifetime_s=8., goal_map_policy='exact_map_v1'))


def test_goal_process_receives_lifetime_and_start_allowance(tmp_path):
    # The child stamps the host's lifetime and plans from the host's start allowance.
    agent = build(options(tmp_path, goal_score_lifetime_s=8., goal_map_policy='historical_score_v1',
                          goal_process=True, goal_production_policy='ready_state_v1',
                          goal_candidates='global', start_allowance_policy='current_cell_v1'))
    captured = {}
    agent._goal_worker = SimpleNamespace(start=lambda init, stderr_path: captured.update(init) or 1)
    agent._record = lambda row: None
    agent.config['output_dir'] = str(tmp_path / 'agent')
    agent._start_goal_process()
    assert captured['goal_options']['goal_score_lifetime_s'] == 8.
    assert captured['goal_options']['start_allowance_policy'] == 'current_cell_v1'
