"""The current recipe enables safety without changing historical worker inputs."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from raum.policy import unified
from recipes import WORKING_RECIPE


@pytest.mark.parametrize('value', [None, 0, 1, 'true', np.bool_(True)])
def test_invalid_option_fails_before_native_constructor(value):
    with pytest.raises(ValueError, match='local_obstacle_safety'):
        unified.RaumUnifiedAgent(local_obstacle_safety=value)


@pytest.mark.parametrize('enabled', [False, True])
def test_option_is_consumed_once_and_binds_map_and_existing_planner(monkeypatch, enabled):
    worker_options, planner_options = [], []
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, '__init__',
        lambda self, **options: worker_options.append(options))
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, 'planner_class',
        lambda self, **options: planner_options.append(options) or object())
    agent = unified.RaumUnifiedAgent(local_obstacle_safety=enabled)
    agent.planner_class()
    assert 'local_obstacle_safety' not in worker_options[0]
    expected = {'local_obstacle_safety': True} if enabled else {}
    assert agent._planning_map_options() == expected
    assert planner_options == [expected]


def test_main_recipe_explicitly_enables_constraint():
    root = Path(__file__).resolve().parents[2]
    options = yaml.safe_load((root/WORKING_RECIPE).read_text())['method_options']
    assert options['local_obstacle_safety'] is True
    assert options['occupancy_resolution_m'] == .2
