"""Optional diagnostic recording must not change estimator/planner inputs."""
import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from raum import launch
from raum.policy import unified


def recipe_fixture(tmp_path, monkeypatch):
    backend = tmp_path / 'backend'
    backend.mkdir()
    worker = backend / 'worker.py'
    config = backend / 'native.yaml'
    extension = backend / 'existing.so'
    for path in (worker, config, extension):
        path.touch()
    episode = tmp_path / 'episode-source.yaml'
    episode.write_text(yaml.safe_dump(dict(episode=dict(clock_mode='realtime_wall_v1',
        realtime=dict(max_source_age_s=2., action_ttl_s=2.)))))
    recipe = dict(schema='raum_launch_v1', episode=str(episode),
        runtime=dict(transport='ros2_v1', method_python=sys.executable,
                     habitat_python=sys.executable, output_root=str(tmp_path / 'runs')),
        method_options=dict(native_worker_path=str(worker), config_path=str(config),
                            repo_root=str(backend), observer_map_export=False),
        environment=dict(RAUM_NATIVE_CACHE_MODULE=str(extension), RAUM_NATIVE_EXPOSURE_IMU_MODULE=str(extension)),
        viewer=dict(estimated_map=True))
    path = tmp_path / 'recipe.yaml'
    path.write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(launch, 'ROOT', tmp_path)
    monkeypatch.setattr(launch.subprocess, 'check_output', lambda *a, **k: 'fixture-head\n')
    return path


@pytest.mark.parametrize('debug,map_view', [(False, False), (False, True), (True, False), (True, True)])
def test_prepare_persists_selected_mode_and_headless_debug(tmp_path, monkeypatch, debug, map_view):
    source = recipe_fixture(tmp_path, monkeypatch)
    _, output, command, env = launch.prepare(source, tmp_path / 'run', map_view=map_view,
                                             debug_recording=debug)
    recipe = yaml.safe_load((output / 'recipe.yaml').read_text())
    options = json.loads((output / 'agent-options.json').read_text())
    receipt = json.loads((output / 'submitted.json').read_text())
    embedded = json.loads(command[command.index('--agent-options') + 1])
    assert options['observer_debug_recording'] is debug
    assert recipe['method_options']['observer_debug_recording'] is debug
    assert receipt['debug_recording'] is debug
    assert embedded == options
    assert options['observer_map_export'] is (map_view or debug)
    assert (env.get('ACTIVEBENCH_OBSERVER_ACTORS') == '1') is (map_view or debug)
    assert yaml.safe_load((output / 'episode.yaml').read_text())['episode']['realtime'] == {
        'max_source_age_s': 2., 'action_ttl_s': 2.}


@pytest.mark.parametrize('invalid', [1, 'true', None])
def test_prepare_rejects_non_boolean_debug_before_writing(tmp_path, invalid):
    with pytest.raises(ValueError, match='debug_recording'):
        launch.prepare(tmp_path / 'absent.yaml', debug_recording=invalid)
    assert list(tmp_path.iterdir()) == []


def make_agent(monkeypatch, tmp_path, *, debug=False, observer=True, gaussian=False):
    def init(self, **options):
        self.received_options = options
        self.config = dict(output_dir=str(tmp_path / 'method'), episode_id='episode',
                           gaussian_surface=gaussian)
        self.context = dict(epoch_monotonic_s=100., deadline_monotonic_s=400.)
        self.stop = False
        self._record = lambda row: None
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, '__init__', init)
    return unified.RaumUnifiedAgent(observer_map_export=observer, observer_debug_recording=debug)


@pytest.mark.parametrize('debug,observer,gaussian', [
    (False, True, True), (True, True, True), (True, False, True), (True, True, False)])
def test_only_debug_gaussian_observer_enables_extra_kf_work(tmp_path, monkeypatch, debug, observer, gaussian):
    agent = make_agent(monkeypatch, tmp_path, debug=debug, observer=observer, gaussian=gaussian)
    assert 'observer_debug_recording' not in agent.received_options
    assert 'observer_map_export' not in agent.received_options
    options = agent._planning_map_options()
    assert ('kf_view_sink' in options) is (debug and observer and gaussian)
    if gaussian:
        assert options['episode_deadline_monotonic_s'] == 400.
    if not debug:
        assert agent._capture_kf_view(None, None, None, None, None, 120.) is None
        assert agent._kf_view_writer is None
        # No KF target is selected, so the Gaussian cache creates no optional
        # RGB/alpha render. This early return precedes all snapshot access.
        from raum.planning.gaussian_map import GaussianRoomMap
        maps = object.__new__(GaussianRoomMap)
        maps._kf_view_sink = options.get('kf_view_sink')
        assert maps._kf_view_target(object()) is None


def test_debug_option_default_false_and_does_not_reach_native_kwargs(tmp_path, monkeypatch):
    normal = make_agent(monkeypatch, tmp_path, debug=False)
    debug = make_agent(monkeypatch, tmp_path, debug=True)
    assert normal.received_options == debug.received_options
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, '__init__', lambda self, **kwargs: None)
    default = unified.RaumUnifiedAgent()
    assert default._observer_debug_recording is False
    for invalid in (1, 'true', None):
        with pytest.raises(ValueError, match='observer_debug_recording'):
            unified.RaumUnifiedAgent(observer_debug_recording=invalid)


@pytest.mark.parametrize('debug', [False, True])
def test_writers_receive_mode_without_native_changes(tmp_path, monkeypatch, debug):
    import raum.query_display as query
    import raum.kf_renderability as kf
    calls = []
    class Writer:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)
        def capture(self, *args):
            return 'recorded'
    monkeypatch.setattr(query, 'QueryDisplayWriter', Writer)
    monkeypatch.setattr(kf, 'KfViewWriter', Writer)
    agent = make_agent(monkeypatch, tmp_path, debug=debug)
    assert agent._query_display_exporter() is not None
    assert calls[-1]['retain_all'] is debug
    before = len(calls)
    result = agent._capture_kf_view(None, None, None, None, None, 120.)
    if debug:
        assert result == 'recorded' and len(calls) == before + 1
        assert calls[-1]['retain_all'] is True
    else:
        assert result is None and len(calls) == before


@pytest.mark.parametrize('debug,rviz', [(False, True), (True, True), (True, False)])
def test_cli_debug_recording_and_optional_diagnostic_panels(tmp_path, monkeypatch, debug, rviz):
    selected = []
    def prepare(*args, **kwargs):
        selected.append(kwargs)
        recipe = dict(runtime=dict(transport='pipe'), method_options={},
                      viewer=dict(mesh='scene.glb', intrinsics=[1, 2, 3, 4], estimated_map=True))
        return recipe, tmp_path, ['host'], dict(DISPLAY='fixture', ACTIVEBENCH_EXPERIMENT_OWNER='test')
    monkeypatch.setattr(launch, 'prepare', prepare)
    monkeypatch.setattr(launch, 'gpu_snapshot', lambda: dict(query_errors=[], processes=[]))
    processes = []
    def start(command, **kwargs):
        processes.append(command)
        return SimpleNamespace(wait=lambda: 0, poll=lambda: 0, returncode=0)
    monkeypatch.setattr(launch.subprocess, 'Popen', start)
    monkeypatch.setattr(launch, 'stop', lambda *a, **k: None)
    args = (['--debug-recording'] if debug else []) + (['--rviz'] if rviz else [])
    launch.main(args)
    assert selected[0]['debug_recording'] is debug
    assert selected[0]['map_view'] is rviz
    assert len(processes) == (2 if rviz else 1)
    if rviz:
        assert ('--diagnostic-images' in processes[1]) is debug
