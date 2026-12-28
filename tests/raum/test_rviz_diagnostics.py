"""ROS message construction from authenticated CPU snapshots; no DDS/GPU needed."""
from types import SimpleNamespace
import json
import numpy as np
import pytest

pytest.importorskip('rclpy')
from builtin_interfaces.msg import Time
from activebench.visualization.node import ObserverNode, colored_cloud
from activebench.visualization.diagnostics import frustum_lines, scalar_colors
from test_map_diagnostics import emit


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def node():
    observer = object.__new__(ObserverNode)
    observer.args = SimpleNamespace(diagnostic_images=True, world_labels=False)
    observer.stamp = lambda *args: Time(sec=123)
    for name in ('gaussian_pub', 'ellipsoids_pub', 'keyframes_pub', 'kf_rgb_pub',
                 'kf_uncertainty_pub', 'reliability_pub', 'renderability_pub', 'renderability_panel_pub',
                 'query_markers_pub', 'actors_pub', 'candidates_pub'):
        setattr(observer, name, Publisher())
    observer.last_candidates_key = None
    return observer


def test_native_colors_and_raw_scalar_channels():
    cloud = colored_cloud(np.array([[1., 2., 3.]]), np.array([[1., 0., .5]]), Time(sec=4), reliability=[.8])
    raw = np.frombuffer(bytes(cloud.data), dtype=[('xyz', '<f4', 3), ('rgb', '<u4'), ('q', '<f4')])
    assert cloud.header.frame_id == 'map_est_gravity' and cloud.header.stamp.sec == 4
    assert raw['rgb'][0] == 0xff0080 and raw['q'][0] == pytest.approx(.8)
    assert np.allclose(scalar_colors([np.nan, .1], [False, False]), .45)


def test_non_square_frustum_preserves_native_dimensions_and_roll():
    pose = np.eye(4); pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [3, 4, 5]
    lines = frustum_lines(pose, [100, 100, 0, 0], [201, 101], distance=1.)
    assert np.allclose(lines[1], [3, 4, 6])
    assert np.allclose(lines[3], [3, 6, 6])
    assert np.allclose(lines[5], [2, 6, 6])


def test_native_kf_images_unknown_weights_and_query_clear(tmp_path):
    reader, *_ = emit(tmp_path, observed=False)
    snapshot = reader.poll()
    observer = node()
    observer.map_snapshot, observer.map_error = snapshot, None
    observer.args = SimpleNamespace(mode='recorded-inspection', diagnostic_images=True)
    assert json.loads(json.dumps(observer._map_status(200.), allow_nan=False))['gaussian_count'] == 2
    observer._publish_diagnostics(snapshot, Time(sec=10))
    observer._publish_query(snapshot, Time(sec=10))
    assert observer.gaussian_pub.messages[-1].width == 2
    assert len(observer.ellipsoids_pub.messages[-1].markers) == 3  # delete + two actual Gaussians
    image = observer.kf_uncertainty_pub.messages[-1]
    assert image.header.stamp.sec == 123 and set(bytes(image.data)) == {115}
    assert observer.renderability_pub.messages[-1].width == 0
    assert len(observer.query_markers_pub.messages[-1].markers) == 1
    snapshot['diagnostics'] = dict(snapshot['diagnostics'], selected_keyframe=None)
    observer._publish_diagnostics(snapshot, Time())
    assert observer.kf_rgb_pub.messages[-1].width == 1  # old retained image removed


def test_actor_reference_transform_and_removal():
    observer = node()
    pose = np.eye(4); pose[:3, 3] = [1, 2, 3]
    observer._publish_actors(dict(scene_time_s=2., actors=[dict(id='rigid:cup', kind='rigid',
        T_world_actor=pose, size_xyz=[.1, .2, .3], representation='rigid_bounds')]))
    markers = observer.actors_pub.messages[-1].markers
    assert markers[1].header.frame_id == 'scene_gt_zup'
    assert np.allclose([markers[1].pose.position.x, markers[1].pose.position.y, markers[1].pose.position.z], [1, -3, 2])
    observer._publish_actors(dict(scene_time_s=3., actors=[]))
    assert len(observer.actors_pub.messages[-1].markers) == 1


def test_query_writer_failure_still_closes_other_owned_writers(monkeypatch):
    import threading
    from raum.policy.unified import RaumUnifiedAgent, RaumCurrentPoseAgent
    calls = []
    agent = object.__new__(RaumUnifiedAgent)
    agent.planner_owner = None
    agent._display_lock = threading.Lock()
    agent._display_cancelled = False
    agent._kf_view_writer = None
    agent.config = dict(gaussian_surface=False)
    agent._record = lambda row: None
    agent._query_display_writer = SimpleNamespace(close=lambda **kw: (calls.append('query') or dict(clean_exit=False)))
    agent._display_writer = SimpleNamespace(close=lambda **kw: (calls.append('map') or dict(clean_exit=True)))
    monkeypatch.setattr(RaumCurrentPoseAgent, 'close_planning', lambda self: calls.append('base'))
    with pytest.raises(RuntimeError, match='query display writer'):
        agent.close_planning()
    assert calls == ['query', 'map', 'base']


def test_candidates_replace_clear_and_do_not_republish_unchanged():
    observer = node()
    pose = np.eye(4); pose[:3, 3] = [1, 2, 3]
    rows = [dict(row_id=i, position_id=0, target_pose_c2w_cv=pose, feasible=i==1,
        rejection=None if i==1 else 'path blocked', priority_class='static', gain=.1*i) for i in (0,1)]
    data = dict(state='evaluated_preview', request_id='r1', source_time_s=2., candidate_rows=rows,
        selected_row=1, reason='last evaluated preview', executing=False)
    observer._publish_candidates(data)
    first = observer.candidates_pub.messages[-1].markers
    assert len(first) == 3 and first[0].action == first[0].DELETEALL
    assert all(marker.type != marker.TEXT_VIEW_FACING for marker in first)
    assert first[2].points[1].z == 3.5  # OpenCV forward Z, not local X
    observer._publish_candidates(data)
    assert len(observer.candidates_pub.messages) == 1
    observer._publish_candidates(dict(data, state='cleared', candidate_rows=[], selected_row=None))
    assert len(observer.candidates_pub.messages[-1].markers) == 1


def test_renderability_panel_uses_same_kf_camera_grid_and_caches_source():
    observer = node()
    bundle = dict(native_manifest_sha256='a'*64, native_revision=7, completed_monotonic_s=111.,
        epoch_monotonic_s=100., selected_keyframe=dict(source_id='a',time_s=2.),
        metric_rgb=np.full((2,3,3),70,np.uint8),valid_mask=np.array([[True,False,True],[True,True,True]]))
    snapshot = dict(kf_renderability=bundle, kf_view_status=dict(available=True, reason='same KF'),
        diagnostics=dict(gravity_transform=np.eye(4)))
    observer._publish_renderability(snapshot, Time())
    image = observer.renderability_panel_pub.messages[-1]
    assert (image.width, image.height) == (3,2)
    assert np.frombuffer(bytes(image.data),np.uint8).reshape(2,3,3)[0,1,0] == 115
    assert observer.renderability_pub.messages[-1].width == 0
    assert len(observer.query_markers_pub.messages[-1].markers) == 1
    observer._publish_renderability(snapshot, Time())
    assert len(observer.renderability_panel_pub.messages) == 1
    observer._publish_renderability(None, Time(), 'no matching query')
    assert observer.renderability_pub.messages[-1].width == 0
