"""Learned-row contracts and CPU routing; these do not qualify CUDA rendering."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from raum.planning.gaussian_surface import (validate_surface_arrays, aligned_surface,
    padded_render_arrays, screen_contributors, GaussianSurfaceAdapter, GaussianCamera)
from raum.planning.evidence import (EvidenceFrame, latest_local_observation,
    snapshot_local_observation, R3ConEvidence)
from raum.perception.joint_state import JointSnapshot


def surface(count=2):
    return dict(centers=np.tile([0., 0., 2.], (count, 1)).astype(np.float32),
        scales=np.tile([.01, .1, .2], (count, 1)).astype(np.float32),
        rotations=np.tile([1., 0., 0., 0.], (count, 1)).astype(np.float32),
        opacities=np.full((count, 1), .8, np.float32), colors=np.full((count, 3), .5, np.float32),
        birth_source_indices=np.arange(count, dtype=np.int64))


def test_surface_arrays_owned_readonly_and_extra_metadata_is_not_geometry():
    original = surface()
    original['source_poses_w2c'] = np.zeros((2, 4, 4))
    result = validate_surface_arrays(original)
    original['centers'][0, 0] = 99
    assert result['centers'][0, 0] == 0 and 'source_poses_w2c' not in result
    assert len(result['centers']) == 2
    for value in result.values():
        assert not value.flags.writeable
        with pytest.raises(ValueError):
            value.setflags(write=True)


@pytest.mark.parametrize('damage', ['missing', 'shape', 'nonfinite', 'scales', 'opacity',
    'rotation', 'birth_float', 'birth_negative', 'underflow'])
def test_reject_invalid_activated_parameters(damage):
    value = surface()
    if damage == 'missing': del value['colors']
    if damage == 'shape': value['opacities'] = np.ones((2,), np.float32)
    if damage == 'nonfinite': value['centers'][0, 0] = np.nan
    if damage == 'scales': value['scales'][0, 0] = 0
    if damage == 'opacity': value['opacities'][0, 0] = 1.01
    if damage == 'rotation': value['rotations'][0] *= 2
    if damage == 'birth_float': value['birth_source_indices'] = np.zeros(2)
    if damage == 'birth_negative': value['birth_source_indices'][0] = -1
    if damage == 'underflow': value['scales'] = np.full((2, 3), 1e-100)
    with pytest.raises(ValueError):
        validate_surface_arrays(value)


def quaternion_matrix(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@pytest.mark.parametrize('angle', [0., np.pi/2, np.pi])
def test_gravity_rotation_preserves_anisotropic_covariance_and_rows(angle):
    value = surface()
    value['rotations'][0] = [np.cos(.3), np.sin(.3), 0, 0]
    c, s = np.cos(angle), np.sin(angle)
    transform = np.eye(4)
    transform[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    transform[:3, 3] = [1, 2, 3]
    result = aligned_surface(value, transform)
    assert np.allclose(result['centers'], [[1, 2, 5], [1, 2, 5]])
    for index in range(2):
        actual = quaternion_matrix(result['rotations'][index])
        expected = transform[:3, :3] @ quaternion_matrix(value['rotations'][index])
        assert np.allclose(actual, expected, atol=2e-7)
    assert np.array_equal(result['scales'], value['scales'])
    assert np.array_equal(result['birth_source_indices'], value['birth_source_indices'])


def test_render_only_padding_does_not_pollute_real_rows_or_birth_identity():
    value = surface()
    result = padded_render_arrays(value)
    assert len(value['centers']) == 2 and len(result['centers']) == 3
    assert result['opacities'][0, 0] == 0 and np.isfinite(result['scales']).all()
    assert np.array_equal(result['rotations'][0], [1, 0, 0, 0])
    for key in result:
        assert np.array_equal(result[key][1:], value[key])
    assert 'birth_source_indices' not in result


def test_row_zero_and_true_screen_pixels_survive_representative_selection():
    ids, pixels = screen_contributors(np.array([0, 2, 1, 1, 2, 0]), 3, 2, 2)
    assert ids.tolist() == [0, 1]
    assert pixels.tolist() == [[2, 0], [1, 0]]
    with pytest.raises(ValueError):
        screen_contributors(np.array([3, 0]), 2, 1, 2)


def test_empty_surface_has_no_real_or_padding_contributors():
    value = validate_surface_arrays(surface(0))
    assert value['centers'].shape == (0, 3)
    ids, pixels = screen_contributors(np.zeros(4, dtype=np.int64), 2, 2, 0)
    assert ids.shape == (0,) and pixels.shape == (0, 2)
    assert padded_render_arrays(value)['opacities'].shape == (1, 1)


def test_cpu_adapter_keeps_learned_parameters_without_voxel_update():
    adapter = GaussianSurfaceAdapter(surface(), np.eye(4), device='cpu')
    assert len(adapter) == 2 and not hasattr(adapter, 'update')
    assert adapter.points.device.type == 'cpu'
    assert np.array_equal(adapter.scales.numpy(), surface()['scales'])
    assert np.array_equal(adapter.opacities.numpy(), surface()['opacities'])


@pytest.mark.parametrize('empty', [False, True])
def test_camera_routes_native_raw_pixels_not_offscreen_center_aux(monkeypatch, empty):
    import torch
    calls = []
    class Settings:
        def __init__(self, **kwargs): self.kwargs = kwargs
    class Rasterizer:
        def __init__(self, raster_settings):
            assert raster_settings.kwargs['visible_thresh'] == float('inf')
        def __call__(self, **kwargs):
            calls.append(kwargs)
            assert kwargs['opacities'][0].item() == 0
            assert torch.isfinite(kwargs['means3D']).all()
            raw = torch.zeros(4, dtype=torch.int64) if empty else torch.tensor([1, 0, 1, 2])
            return (torch.zeros((3, 2, 2)), torch.zeros((1, 2, 2)), torch.zeros((3, 2, 2)),
                torch.zeros((1, 2, 2)), torch.ones(len(kwargs['means3D'])), None,
                raw, torch.full((4, 2), 9999))
    monkeypatch.setitem(sys.modules, 'diff_gauss', SimpleNamespace(
        GaussianRasterizationSettings=Settings, GaussianRasterizer=Rasterizer))
    camera = GaussianCamera(SimpleNamespace(width=2, height=2, tanfovx=1., tanfovy=1.,
        bg=torch.zeros(3), spherical=False, full_proj_transform=lambda matrix: matrix))
    adapter = GaussianSurfaceAdapter(surface(0 if empty else 2), np.eye(4), 'cpu')
    out = camera.render_simple(adapter.points, adapter.opacities, adapter.scales,
        adapter.rotations, torch.eye(4), adapter.colors)
    assert len(calls) == 1 and out['radii'].shape == (len(adapter),)
    assert out['viewspace_points'].shape == (len(adapter), 3)
    assert out['contrib'].tolist() == ([] if empty else [0, 1])
    assert out['pixel_contrib'].tolist() == ([] if empty else [[0, 0], [1, 1]])


def frame(depth):
    return EvidenceFrame('source', 3., np.eye(4), np.full((*depth.shape, 3), 128, np.uint8),
        depth.astype(np.float32), np.ones_like(depth, dtype=np.float32), True, 7)


def test_local_backprojection_preserves_roll_and_original_measurement():
    source = frame(np.array([[2.]]))
    source.pose_c2w_cv[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    source.pose_c2w_cv[:3, 3] = [1, 2, 3]
    result = latest_local_observation(source, [1, 1, 0, 0], [0, 0, 0], [1, 1, 1], [5, 5, 5])
    assert result['hit_cell_ids'].tolist() == [28]  # camera z=2 -> world (1,0,3)
    assert result['time_s'] == 3. and result['payload_revision'] == 7
    assert np.array_equal(result['pose_c2w_cv'], source.pose_c2w_cv)
    assert not result['coded_depth'].flags.writeable


def test_local_unknown_and_out_of_range_never_create_hit_cells():
    source = frame(np.array([[0., np.nan, -1., 6.]]))
    result = latest_local_observation(source, [1, 1, 0, 0], [0, 0, 0], [1, 1, 1], [5, 5, 5])
    assert result['hit_cell_ids'].size == 0
    assert result['coded_depth'].tolist() == [[-2., -2., -2., -1.]]


def test_snapshot_local_uses_only_latest_components_and_explicit_map_gravity(monkeypatch):
    calls = []
    records = [dict(source_id='old', time_s=1., components={}),
        dict(source_id='new', time_s=3., uncertainty_observed=True,
            components={k:dict(revision=7) for k in ('depth', 'depth_valid', 'pose_c2w_cv', 'prepared_rgb', 'static_weight', 'intrinsics_px')})]
    payload = dict(depth=np.array([[2.]], np.float32), depth_valid=np.ones((1, 1), bool),
        pose_c2w_cv=np.eye(4), prepared_rgb=np.full((1, 1, 3), 128, np.uint8),
        static_weight=np.ones((1, 1), np.float32), intrinsics_px=np.array([1, 1, 0, 0]))
    snapshot = JointSnapshot(metadata=dict(episode_id='episode', revision=9, keyframes=records,
        metric_initialized=True, inertial_ba_steps=3, finite_state_status=True,
        input_watermark_s=3., estimated_gravity_direction=[0, 1, 0]),
        arrays={('str', 'new'):payload}, geometry_signature='g', manifest_sha256='m',
        manifest_path='path', diagnostics={}, _path_arrays={})
    original = JointSnapshot.component
    def load(self, sid, name):
        calls.append((sid, name)); assert sid == 'new'
        return original(self, sid, name)
    monkeypatch.setattr(JointSnapshot, 'component', load)
    explicit = np.eye(4); explicit[0, 3] = 1.
    result = snapshot_local_observation(snapshot, explicit, [0, 0, 0], [1, 1, 1], [5, 5, 5])
    assert calls and result['hit_cell_ids'].tolist() == [27]  # world (1,0,2)
    assert result['pose_c2w_cv'][0, 3] == 1. and result['time_s'] == 3.
    assert np.array_equal(result['gravity_transform'], explicit)


def test_visible_capture_hook_imports_at_call_time_for_existing_capture(monkeypatch):
    value = R3ConEvidence('.', [[-1, -1, -1], [1, 1, 1]])
    monkeypatch.setitem(sys.modules, 'utils.operations', SimpleNamespace(get_visible_points=lambda *a, **k: 'first'))
    assert value._get_visible_points() == 'first'
    monkeypatch.setitem(sys.modules, 'utils.operations', SimpleNamespace(get_visible_points=lambda *a, **k: 'wrapped'))
    assert value._get_visible_points() == 'wrapped'


def test_gaussian_frame_updates_history_and_occupancy_without_surface_insertion(monkeypatch):
    import torch
    value = R3ConEvidence('.', [[-5, -5, -5], [5, 5, 5]], variant='neutral', device='cpu')
    value._gaussian_surface = surface()
    value.hash_map = GaussianSurfaceAdapter(value._gaussian_surface, np.eye(4), 'cpu')
    updated, occupied = [], []
    value.metric_map = SimpleNamespace(update_all=lambda data: updated.append(data))
    value.voxel_map = SimpleNamespace(update=lambda data: occupied.append(data))
    value.observer = SimpleNamespace(render_simple=lambda *a: dict(
        contrib=torch.tensor([0, 1]), pixel_contrib=torch.tensor([[0, 0], [1, 0]])))
    value.dataframe = lambda frame, coded_depth: dict(extrinsic=torch.eye(4),
        rgb=torch.full((3, 1, 2), .5), depth=torch.tensor(coded_depth))
    monkeypatch.setitem(sys.modules, 'utils.operations', SimpleNamespace(
        compute_valid_point_cloud=lambda data: torch.tensor([[0., 0., 2.], [1., 0., 2.]]),
        get_visible_points=lambda out, *args: dict(hidden_points=out['contrib'])))
    before = value.hash_map.points.clone()
    result = value._update_frame(frame(np.array([[2., 2.]])))
    assert result['metric_accepted'] == 2 and result['metric_rejected'] == 0
    assert len(updated) == len(occupied) == 1
    assert updated[0]['hidden_points'].tolist() == [0, 1]
    assert torch.equal(before, value.hash_map.points) and len(value.hash_map) == 2
