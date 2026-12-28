"""Protect the published settings independently of installation-specific paths."""
import hashlib
import json
from pathlib import Path

import yaml

from test_admission_escape import build_agent, flight_planners

ROOT = Path(__file__).resolve().parents[2]
# Derived from the published recipe, excluding the two installation fields
# in each section. The entry points and cache paths are checked separately.
RECIPE_METHOD_OPTIONS = 'fa4e001b64a822655020d48dd5bff8ad46dc1da0c25758965aa0d0ee60f3d623'
RECIPE_ENVIRONMENT = '4fa375c3e4ea816b7ad7680a1bf0a20cd2331b86b7442eb58d1cce5588548f2a'
NATIVE_CONFIG = 'b9784e2b03d266030ba48a3a5a83021d4d7b63e85c7aee066ba67ae0edf3d03a'


def recipe():
    return yaml.safe_load((ROOT / 'configs/raum.yaml').read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_published_settings_and_native_configuration():
    raum = recipe()
    options = dict(raum['method_options'])
    env = dict(raum['environment'])
    assert options.pop('native_python_exe') == raum['runtime']['method_python']
    assert options.pop('native_worker_path') == 'src/raum/native/abi312_multiarch_v1/native_terminal_worker.py'
    assert env.pop('RAUM_NATIVE_CACHE_MODULE').startswith('/opt/raum-native/cache/build/')
    assert env.pop('RAUM_NATIVE_EXPOSURE_IMU_MODULE').startswith('/opt/raum-native/imu/build/')
    assert digest(options) == RECIPE_METHOD_OPTIONS
    assert digest(env) == RECIPE_ENVIRONMENT
    assert digest(yaml.safe_load((ROOT / options['config_path']).read_text())) == NATIVE_CONFIG


def test_the_recipe_is_complete_in_itself():
    """Nothing is inherited from another recipe: every option of a flight is a value of this file, and the files
    it names inside the checkout are in the checkout."""
    raum = recipe()
    assert set(raum) == {'schema', 'episode', 'runtime', 'method_options', 'environment', 'viewer'}
    assert raum['schema'] == 'raum_launch_v1'
    options = raum['method_options']
    assert not [key for key in options if 'inherit' in key or key in ('base', 'extends', 'include')]
    assert options['config_path'] == 'configs/raum_native.yaml'
    for key in ('config_path', 'repo_root'):
        assert not Path(options[key]).is_absolute() and (ROOT / options[key]).exists(), key
    assert options['route_rules'] == 'check_v2' and options['admission_escape'] == 'leave_v1'
    assert raum['environment']['ACTIVEBENCH_OWNER_GC_POLICY'] == 'freeze_no_full_v1'


def test_every_planner_of_a_flight_builds_with_the_route_rule_and_the_name_shows_it(tmp_path, monkeypatch):
    agent = build_agent(tmp_path / 'raum', 'configs/raum.yaml')
    assert '-escape_leave_v1-rules_check_v2' in agent.info().name
    host, admission, catalog, init = flight_planners(agent, monkeypatch)
    assert init['admission']['planner_options']['route_rules'] == init['goal_options']['route_rules'] == 'check_v2'
    assert [planner.route_rules for planner in (host, admission, catalog)] == ['check_v2'] * 3
    assert host.local_safety_source == admission.local_safety_source == 'body_sweep_v1'
    assert host.admission_escape == admission.admission_escape == 'leave_v1'
    assert admission.path_search == 'compiled_dijkstra_v1'
    assert agent.execution_monitor == 'evidence_grid_v1'
