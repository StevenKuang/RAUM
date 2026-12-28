"""CPU launcher contracts: historical 2s and explicit final-campaign age budgets."""
import copy
import json

import pytest
import yaml

from raum import launch


def episode(age=300, ttl=300, duration=300):
    return dict(episode=dict(clock_mode='realtime_wall_v1',max_sim_time=duration,realtime=dict(
        max_source_age_s=age,action_ttl_s=ttl,pose_source_age_policy='no_upper_bound_v1',
        planning_state_policy='freshest_valid_anchor_v1',scheduling='overlap')))


def options():
    return dict(pose_source_age_policy='no_upper_bound_v1',goal_action_policy='goal_action_split_v1',
                goal_production_policy='ready_state_v1',gaussian_surface=True,local_obstacle_safety=True,
                native_pose_publication_policy='frontend_pose_commit_v1')


@pytest.mark.parametrize('ttl',[2,8,300])
def test_original_two_seconds_preserved(ttl):
    e=episode(2,ttl);e['episode']['realtime'].pop('pose_source_age_policy')
    before=copy.deepcopy(e)
    assert launch.validate_source_age_contract(e,{})=='old_two_seconds_v1'
    assert e==before


def test_exact_campaign_budget_contract_is_nonmutating():
    e=episode();o=options();before=copy.deepcopy((e,o))
    assert launch.validate_source_age_contract(e,o)=='campaign_budget_source_age_v1'
    assert (e,o)==before


@pytest.mark.parametrize('failure',['runtime_bounded','method_bounded','runtime_missing','method_missing',
    'duration','ttl','age','nan','infinity','boolean'])
def test_campaign_incomplete_or_nonfinite_declarations_refused(failure):
    e=episode();o=options();timing=e['episode']['realtime']
    if failure=='runtime_bounded':timing['pose_source_age_policy']='bounded_v1'
    elif failure=='method_bounded':o['pose_source_age_policy']='bounded_v1'
    elif failure=='runtime_missing':del timing['pose_source_age_policy']
    elif failure=='method_missing':del o['pose_source_age_policy']
    elif failure=='duration':e['episode']['max_sim_time']=299
    elif failure=='ttl':timing['action_ttl_s']=299
    elif failure=='age':timing['max_source_age_s']=299
    elif failure=='nan':timing['max_source_age_s']=float('nan')
    elif failure=='infinity':timing['action_ttl_s']=float('inf')
    elif failure=='boolean':timing['max_source_age_s']=True
    with pytest.raises(ValueError):launch.validate_source_age_contract(e,o)


def recipe_fixture(tmp_path):
    artifact=tmp_path/'placeholder';artifact.write_text('CPU fixture')
    ep=tmp_path/'episode-source.yaml';ep.write_text(yaml.safe_dump(episode()))
    opt=options();opt.update(native_worker_path=str(artifact),config_path=str(artifact),repo_root=str(tmp_path))
    recipe=dict(schema='raum_launch_v1',episode=str(ep),method_options=opt,
        runtime=dict(transport='ros2_v1',method_python=str(artifact),habitat_python=str(artifact)),
        environment=dict(RAUM_NATIVE_CACHE_MODULE=str(artifact),RAUM_NATIVE_EXPOSURE_IMU_MODULE=str(artifact)))
    path=tmp_path/'recipe.yaml';path.write_text(yaml.safe_dump(recipe));return path,recipe


def test_transport_choice_changes_only_delivery_and_preserves_the_episode(tmp_path):
    path, recipe = recipe_fixture(tmp_path)
    bridge = tmp_path / "bridge"
    bridge.touch()
    recipe["runtime"]["ros_python"] = str(bridge)
    path.write_text(yaml.safe_dump(recipe))
    _, paper, references, _ = launch.prepare(path, tmp_path / "paper")
    _, standard, messages, _ = launch.prepare(path, tmp_path / "standard", ros_sensor_payloads=True)
    assert "--ros-sensor-payloads" not in references
    assert messages[-3:] == ["--ros-python", str(bridge), "--ros-sensor-payloads"]
    for name in ("episode.yaml", "agent-options.json"):
        assert (standard / name).read_bytes() == (paper / name).read_bytes()
    for directory, expected in ((paper, False), (standard, True)):
        assert json.loads((directory / "submitted.json").read_text())["ros_sensor_payloads"] is expected
    with pytest.raises(ValueError, match="ros2_v1"):
        launch.prepare(path, tmp_path / "bad", transport="pipe", ros_sensor_payloads=True)

def test_prepare_records_contract_and_keeps_episode_bytes_semantics(tmp_path,monkeypatch):
    path,recipe=recipe_fixture(tmp_path)
    monkeypatch.setattr(launch.subprocess,'check_output',lambda *a,**kw:'cpu-fixture-commit\n')
    out=tmp_path/'prepared'
    launch.prepare(path,out,lightweight_recording=True)
    receipt=json.loads((out/'submitted.json').read_text())
    assert receipt['source_age_contract']=='campaign_budget_source_age_v1'
    assert yaml.safe_load((out/'episode.yaml').read_text())==episode()


@pytest.mark.parametrize('change',['anchor','scheduling','goal_action'])
def test_prepare_still_enforces_current_pose_safety_contracts(tmp_path,change):
    path,recipe=recipe_fixture(tmp_path)
    ep=episode()
    if change=='anchor':ep['episode']['realtime']['planning_state_policy']='unsafe'
    elif change=='scheduling':ep['episode']['realtime']['scheduling']='serial'
    else:recipe['method_options']['goal_action_policy']='other'
    (tmp_path/'episode-source.yaml').write_text(yaml.safe_dump(ep));path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError,match='qualified goal/action'):
        launch.prepare(path,tmp_path/'refused',lightweight_recording=True)
    assert not (tmp_path/'refused').exists()
