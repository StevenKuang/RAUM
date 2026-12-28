"""Playback entry and normal/debug UI boundaries; no simulator or GPU."""
import json
from pathlib import Path

import pytest
import yaml

from raum.replay import resolve_episode, replay_layout, PlaybackControls
from activebench.visualization.playback import ReplayClock
from activebench.visualization.__main__ import viewer_layout


def completed(root, name, *, mode='realtime_wall_v1'):
    episode = root / name / 'episode'
    episode.mkdir(parents=True)
    (episode / 'manifest.json').write_text(json.dumps(dict(clock=dict(mode=mode,
        epoch_monotonic_s=100., deadline_monotonic_s=220., acquisition_stop_monotonic_s=180.))))
    return episode


def test_latest_requires_completed_manifest_and_uses_recorded_stop(tmp_path):
    completed(tmp_path, '001')
    newest = completed(tmp_path, '002')
    (tmp_path / '003' / 'episode').mkdir(parents=True)
    assert resolve_episode('latest', tmp_path) == (newest, 100., 80.)
    assert resolve_episode(newest.parent) == (newest, 100., 80.)
    with pytest.raises(ValueError, match='completed'):
        resolve_episode(tmp_path / '003')
    historical = completed(tmp_path, 'old', mode='sync_wall')
    with pytest.raises(ValueError, match='realtime_wall'):
        resolve_episode(historical)


def test_layout_normal_hides_diagnostics_replay_keeps_images_and_deletable_camera(tmp_path):
    source = viewer_layout('estimated_map.rviz', diagnostic_images=True, output_dir=tmp_path)
    before = source.read_bytes()
    normal = viewer_layout('estimated_map.rviz', diagnostic_images=False, output_dir=tmp_path)
    displays = yaml.safe_load(normal.read_text())['Visualization Manager']['Displays']
    for display in displays:
        topic = display.get('Topic', {}).get('Value', '')
        if '/keyframe/' in topic or topic.endswith('/renderability_image'):
            assert display['Enabled'] is False
        if topic.endswith('/hud'):
            assert display['Enabled'] is True
    replay = replay_layout('activebench.rviz', tmp_path)
    for display in yaml.safe_load(replay.read_text())['Visualization Manager']['Displays']:
        if display['Class'] == 'rviz_default_plugins/Pose':
            assert display['Enabled'] is False
    assert source.read_bytes() == before


def test_frame_steps_pause_and_clamp_to_actual_rgb_availability():
    controls = object.__new__(PlaybackControls)
    controls.clock = ReplayClock(100., 4., now=lambda: 0.)
    controls.frame_times = (0.05, 1.03, 2.07)
    controls.clock.play()
    controls.step(1)
    assert controls.clock.cursor_s == .05 and not controls.clock.playing
    controls.step(1)
    assert controls.clock.cursor_s == 1.03
    controls.step(-1)
    assert controls.clock.cursor_s == .05
    controls.step(-1)
    assert controls.clock.cursor_s == .05
    controls.seek(4.)
    controls.step(1)
    assert controls.clock.cursor_s == 2.07


def test_normal_observer_does_not_publish_extra_kf_images(tmp_path):
    pytest.importorskip('rclpy')
    from builtin_interfaces.msg import Time
    from test_rviz_diagnostics import node
    from test_map_diagnostics import emit
    reader, *_ = emit(tmp_path)
    observer = node()
    observer.args.diagnostic_images = False
    snapshot = reader.poll()
    observer._publish_diagnostics(snapshot, Time())
    observer._publish_renderability(snapshot, Time())
    assert observer.gaussian_pub.messages[-1].width == 2
    assert len(observer.keyframes_pub.messages[-1].markers) > 1
    for name in ('kf_rgb_pub', 'kf_uncertainty_pub', 'renderability_panel_pub'):
        assert getattr(observer, name).messages == []


@pytest.mark.parametrize('kind', ['kf', 'query'])
@pytest.mark.parametrize('debug', [False, True])
def test_debug_incomplete_archive_is_reported_even_after_clean_writer_exit(kind, debug, monkeypatch):
    import threading
    from types import SimpleNamespace
    from raum.policy.unified import RaumUnifiedAgent, RaumCurrentPoseAgent
    agent = object.__new__(RaumUnifiedAgent)
    agent.planner_owner = None
    agent.config = dict(gaussian_surface=False)
    agent._display_lock = threading.Lock()
    agent._display_cancelled = False
    agent._observer_debug_recording = debug
    agent._display_writer = agent._kf_view_writer = agent._query_display_writer = None
    agent._record = lambda value: None
    writer = SimpleNamespace(stop_admission=lambda: None,
        close=lambda **options: dict(clean_exit=True, retention_complete=False))
    setattr(agent, '_kf_view_writer' if kind == 'kf' else '_query_display_writer', writer)
    cleaned = []
    monkeypatch.setattr(RaumCurrentPoseAgent, 'close_planning', lambda self: cleaned.append(True))
    if debug:
        with pytest.raises(RuntimeError, match='debug recording incomplete'):
            agent.close_planning()
    else:
        agent.close_planning()
    assert cleaned == [True]
