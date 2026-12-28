"""Explicit admission policy ownership; defaults preserve existing payloads."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from raum.agent import build
from raum.policy import goal_actions as module
from raum.policy.goal_process import ChildGoalOwner
from recipes import WORKING_RECIPE


@pytest.fixture
def agent(tmp_path):
    from test_goal_score_lifetime_options import GOAL_PROCESS_DEFAULTS
    options = yaml.safe_load((Path(__file__).resolve().parents[2] / WORKING_RECIPE).read_text())['method_options']
    for key in GOAL_PROCESS_DEFAULTS:  # the recipe's goal-process defaults; tests opt in explicitly
        options.pop(key, None)
    options.update(output_dir=str(tmp_path / 'agent'), episode_id='episode', goal_action_policy='goal_action_split_v1')
    value = build(options)
    yield value
    value.close_streaming()
    value.close_planning()


@pytest.mark.parametrize('policy', ['compare3_v1', 'first_feasible_v1'])
def test_fast_slow_and_child_payload_propagation(agent, monkeypatch, policy):
    agent.goal_admission_policy = policy
    expected = {} if policy == 'compare3_v1' else {'goal_admission_policy': policy}
    captured = {}
    def fast(self, **options):
        captured['fast'] = options
        return SimpleNamespace()
    monkeypatch.setattr(module.RaumUnifiedAgent, 'planner_class', fast)
    agent.planner_class()
    assert {k: v for k, v in captured['fast'].items() if k == 'goal_admission_policy'} == expected

    original_worker = agent._goal_worker
    def start(init, **kwargs):
        captured['child'] = init['goal_options']
        return 123
    agent._goal_worker = SimpleNamespace(start=start)
    agent._record = lambda row: None
    agent.config.update(variant='neutral', repo_root='/unused', device='cpu', seed=0)
    agent._start_goal_process()
    agent._goal_worker = original_worker
    assert {k: v for k, v in captured['child'].items() if k == 'goal_admission_policy'} == expected

    def slow(**options):
        captured['slow'] = options
        return SimpleNamespace(goal_catalog=lambda *args: ({'qualification': {'admitted': True}}, {}, {}))
    monkeypatch.setattr(module, 'GoalActionPlanner', slow)
    agent.planner = SimpleNamespace(speed=1., yaw_rate=1., pitch_rate=1., close=lambda: None)
    agent.context = {'epoch_monotonic_s': 0.}
    agent.prepared_graph_key_table = None
    agent._goal_slow_planner = None
    job = SimpleNamespace(payload=dict(snapshot=object(), evidence=object(), accepted={},
        local_observation=None, context={}, pin=object()), job_id='job', dependency_identity=('identity',))
    agent._compute_goal_job(job)
    assert {k: v for k, v in captured['slow'].items() if k == 'goal_admission_policy'} == expected


def test_default_and_explicit_default_keep_name_and_validate_before_start(agent, tmp_path):
    from test_goal_score_lifetime_options import GOAL_PROCESS_DEFAULTS
    assert agent.goal_admission_policy == 'compare3_v1'
    name = agent.info().name
    options = yaml.safe_load((Path(__file__).resolve().parents[2] / WORKING_RECIPE).read_text())['method_options']
    for key in GOAL_PROCESS_DEFAULTS:
        options.pop(key, None)
    options.update(output_dir=str(tmp_path / 'other'), episode_id='episode', goal_admission_policy='compare3_v1')
    other = build(options)
    try:
        assert other.info().name == name
        assert not other.started
    finally:
        other.close_streaming()
        other.close_planning()
    for invalid in ('unknown', None, 1):
        with pytest.raises(ValueError, match='goal_admission_policy'):
            build(dict(options, goal_admission_policy=invalid))


def test_child_rejects_invalid_option_before_resources():
    owner = object.__new__(ChildGoalOwner)
    with pytest.raises(ValueError, match='child goal_admission_policy'):
        owner.setup(dict(config={}, goal_options={'goal_admission_policy': 'unknown'}))


@pytest.mark.parametrize('options, expected', [({}, 'compare3_v1'), ({'goal_admission_policy': 'first_feasible_v1'}, 'first_feasible_v1')])
def test_child_sets_policy_before_native_resources(monkeypatch, options, expected):
    import raum.policy.goal_process as child_module
    class SetupBoundary(Exception):
        pass
    def stop(*args, **kwargs):
        raise SetupBoundary
    monkeypatch.setattr(child_module.os, 'makedirs', stop)
    owner = object.__new__(ChildGoalOwner)
    with pytest.raises(SetupBoundary):
        owner.setup(dict(config={}, goal_options=options, planner_timing_policy='existing', output_dir='/unused'))
    assert owner.goal_admission_policy == expected
