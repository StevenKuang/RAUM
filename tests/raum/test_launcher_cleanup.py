"""Actual orphan ownership cleanup and interrupted-launch status, without GPU."""
import json
import os
import signal
import subprocess
import sys
import uuid

import pytest

from raum import launch


def test_dead_host_does_not_hide_owned_descendant(tmp_path):
    owner = 'raum-test-' + uuid.uuid4().hex
    (tmp_path / 'submitted.json').write_text(json.dumps(
        {'environment': {'ACTIVEBENCH_EXPERIMENT_OWNER': owner}}))
    code = ('import subprocess,sys; '
            'child=subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); '
            'print(child.pid,flush=True)')
    host = subprocess.Popen([sys.executable, '-c', code],
        env={**os.environ, 'ACTIVEBENCH_EXPERIMENT_OWNER': owner},
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    child = int(host.stdout.readline())
    host.wait(timeout=3.)
    try:
        assert child in launch.owned_snapshot(tmp_path)
        launch.stop(host, tmp_path)
        assert not launch.owned_snapshot(tmp_path)
        receipt = json.loads((tmp_path / 'launcher-cleanup.json').read_text())
        assert receipt['emergency'] and not receipt['normal_qualification']
    finally:
        launch.signal_owned(launch.owned_snapshot(tmp_path), signal.SIGKILL)
        host.stdout.close()


def test_keyboard_interrupt_has_nonzero_status_and_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, 'prepare', lambda *args, **kwargs: (
        {'runtime': {'transport': 'pipe'}}, tmp_path, ['unused'], {}))
    monkeypatch.setattr(launch.subprocess, 'check_output', lambda *args, **kwargs: '')
    class InterruptedHost:
        def wait(self):
            raise KeyboardInterrupt
    monkeypatch.setattr(launch.subprocess, 'Popen', lambda *args, **kwargs: InterruptedHost())
    cleaned = []
    monkeypatch.setattr(launch, 'stop', lambda process, output=None: cleaned.append(process))
    with pytest.raises(SystemExit) as error:
        launch.main([])
    assert error.value.code == 130
    assert json.loads((tmp_path/'launcher-interrupted.json').read_text())['exit_code'] == 130
    assert len(cleaned) == 2


def test_map_export_is_explicit_and_saved_in_effective_recipe(tmp_path, monkeypatch):
    import yaml
    backend = tmp_path/'backend'
    backend.mkdir()
    worker = backend/'worker.py'; worker.touch()
    native_config = backend/'native.yaml'; native_config.touch()
    extension = backend/'existing.so'; extension.touch()
    episode = tmp_path/'episode-source.yaml'
    episode.write_text(yaml.safe_dump({'episode': {'clock_mode': 'realtime_wall_v1',
        'realtime': {'max_source_age_s': 2., 'action_ttl_s': 2.}}}))
    recipe = {'schema': 'raum_launch_v1', 'episode': str(episode),
        'runtime': {'transport': 'ros2_v1', 'method_python': sys.executable,
            'habitat_python': sys.executable, 'output_root': str(tmp_path/'runs')},
        'method_options': {'native_worker_path': str(worker), 'config_path': str(native_config),
            'repo_root': str(backend), 'observer_map_export': False},
        'environment': {'RAUM_NATIVE_CACHE_MODULE': str(extension), 'RAUM_NATIVE_EXPOSURE_IMU_MODULE': str(extension)},
        'viewer': {'estimated_map': True}}
    config = tmp_path/'recipe.yaml'; config.write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(launch, 'ROOT', tmp_path)
    monkeypatch.setattr(launch.subprocess, 'check_output', lambda *args, **kwargs: 'fixture-head\n')
    for visible in (False, True):
        _, output, _, _ = launch.prepare(config, tmp_path/('visible' if visible else 'headless'),
                                         map_view=visible)
        effective = yaml.safe_load((output/'recipe.yaml').read_text())
        options = json.loads((output/'agent-options.json').read_text())
        assert effective['method_options']['observer_map_export'] is visible
        assert options['observer_map_export'] is visible
        limits = yaml.safe_load((output/'episode.yaml').read_text())['episode']['realtime']
        assert limits == {'max_source_age_s': 2., 'action_ttl_s': 2.}


@pytest.mark.parametrize('policy,prepare_only,exit_code,checkpoint_ok', [
    ('per_publication',False,0,True), ('end_of_run',True,0,True),
    ('end_of_run',False,0,True), ('end_of_run',False,7,False),
    ('end_of_run',False,0,False)])
def test_checkpoint_after_reap_only_opt_in_and_original_failure_preserved(
        tmp_path, monkeypatch, policy, prepare_only, exit_code, checkpoint_ok):
    from raum.perception import checkpoint
    recipe = {'runtime':{'transport':'pipe'}, 'method_options':{'persistence_policy':policy}}
    monkeypatch.setattr(launch,'prepare',lambda *a,**k:(recipe,tmp_path,['unused'],{}))
    monkeypatch.setattr(launch,'gpu_snapshot',lambda:dict(query_errors=[],processes=[]))
    events=[]
    class Host:
        def wait(self):return exit_code
    host=Host()
    monkeypatch.setattr(launch.subprocess,'Popen',lambda *a,**k:host)
    monkeypatch.setattr(launch,'stop',lambda process,output=None:events.append(('stop',process)))
    monkeypatch.setattr(launch,'owned_snapshot',lambda output:{})
    def run(output,*,remaining_owners):
        assert events==[('stop',host),('stop',None)]
        assert remaining_owners=={}
        events.append(('checkpoint',output))
        return {'complete':checkpoint_ok,'error':'injected checkpoint failure'}
    monkeypatch.setattr(checkpoint,'checkpoint',run)
    if not prepare_only and exit_code:
        with pytest.raises(SystemExit) as error:launch.main([])
        assert error.value.code==exit_code
    elif not prepare_only and not checkpoint_ok:
        with pytest.raises(RuntimeError,match='checkpoint incomplete'):launch.main([])
    else:launch.main(['--prepare-only'] if prepare_only else [])
    assert any(e[0]=='checkpoint' for e in events)==(policy=='end_of_run' and not prepare_only)


def test_real_prepare_requires_matching_pose_age_policy_and_qualified_scope(tmp_path, monkeypatch):
    import yaml
    backend=tmp_path/'backend';backend.mkdir()
    for name in ('worker.py','native.yaml','existing.so'):(backend/name).touch()
    episode=tmp_path/'episode.yaml';recipe_path=tmp_path/'recipe.yaml'
    timing=dict(max_source_age_s=2.,action_ttl_s=2.,pose_source_age_policy='no_upper_bound_v1',
        scheduling='overlap',planning_state_policy='freshest_valid_anchor_v1')
    method=dict(native_worker_path=str(backend/'worker.py'),config_path=str(backend/'native.yaml'),
        repo_root=str(backend),goal_action_policy='goal_action_split_v1',goal_production_policy='rpc_v1',
        gaussian_surface=True,local_obstacle_safety=True,native_pose_publication_policy='frontend_pose_commit_v1',
        pose_source_age_policy='no_upper_bound_v1')
    def save(options):
        episode.write_text(yaml.safe_dump({'episode':{'clock_mode':'realtime_wall_v1','realtime':timing}}))
        recipe_path.write_text(yaml.safe_dump(dict(schema='raum_launch_v1',episode=str(episode),
            runtime=dict(transport='ros2_v1',method_python=sys.executable,habitat_python=sys.executable,
                output_root=str(tmp_path/'runs')),method_options=options,
            environment=dict(RAUM_NATIVE_CACHE_MODULE=str(backend/'existing.so'),RAUM_NATIVE_EXPOSURE_IMU_MODULE=str(backend/'existing.so')))))
    monkeypatch.setattr(launch,'ROOT',tmp_path)
    monkeypatch.setattr(launch.subprocess,'check_output',lambda *args,**kwargs:'fixture-head\n')
    save(dict(method,pose_source_age_policy='bounded_v1'))
    with pytest.raises(ValueError,match='must agree'):
        launch.prepare(recipe_path,tmp_path/'mismatch')
    assert not (tmp_path/'mismatch').exists()
    for field,bad in [('goal_action_policy','none'),('goal_production_policy','timer'),
                      ('native_pose_publication_policy','none')]:
        save(dict(method,**{field:bad}))
        with pytest.raises(ValueError,match='qualified goal/action'):
            launch.prepare(recipe_path,tmp_path/field)
        assert not (tmp_path/field).exists()
    save(method)
    _,out,_,_=launch.prepare(recipe_path,tmp_path/'matched')
    assert json.loads((out/'agent-options.json').read_text())['pose_source_age_policy']=='no_upper_bound_v1'
    assert yaml.safe_load((out/'episode.yaml').read_text())['episode']['realtime']==timing
