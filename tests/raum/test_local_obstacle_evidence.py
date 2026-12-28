"""CPU native endpoint equivalence, immutable provenance and old opt-out contracts."""
import ast
import __future__
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from einops import einsum, rearrange

from raum.planning.evidence import (EvidenceFrame, R3ConEvidence,
    gravity_alignment, local_obstacle_observation, native_intrinsic, surface_hit_cell_ids)
from raum.planning.revisioned_map import RevisionedR3ConEvidenceMap
from test_map_timing import snapshot
from test_margin_reuse import native

NATIVE = Path(__file__).resolve().parents[2]/'third_party/r3con'
BOUNDS = np.array([[-3., -3., -3.], [3., 3., 3.]], np.float32)


@pytest.fixture
def endpoint_native(native, monkeypatch):
    """Unchanged native CPU class/rays only; no native estimator/render integration."""
    module, _ = native
    names = {'compute_valid_point_cloud', 'sample_image_grid', 'homogenize_points',
        'homogenize_vectors', 'transform_rigid', 'transform_cam2world', 'unproject', 'get_world_rays'}
    namespace = dict(torch=torch, np=np, einsum=einsum, rearrange=rearrange)
    for path, selected in [(NATIVE/'utils/operations.py', names),
                           (NATIVE/'mapping/utils.py', {'cal_distance'})]:
        nodes = [n for n in ast.parse(path.read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name in selected]
        assert {n.name for n in nodes} == selected
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec',
            flags=__future__.annotations.compiler_flag), namespace)
    module.__dict__.update(namespace, TextColors=SimpleNamespace(CYAN='', RESET=''))
    operations = SimpleNamespace(**namespace, get_visible_points=lambda *a: None)
    monkeypatch.setitem(sys.modules, 'utils.operations', operations)
    cfg = SimpleNamespace(min_gaussian_per_voxel=5, safety_margin=.3, map_resolution=[.5]*3)
    calls = []
    def reset(model):
        model.voxel_map = module.VoxelMap(cfg, model.volume, torch.device('cpu'), None)
        class Hash:
            offset, R, new_num_voxels = 128, 256, 0
            def __len__(self): return 0
            def voxelize_points(self, points): return torch.floor(points)
            def update(self, points): calls.append(points.clone())
        model.hash_map = Hash()
        model.metric_map = SimpleNamespace(add_new_points=lambda n: None)
        model.intrinsic = torch.tensor(native_intrinsic(model.intrinsics_px, model.resolution), dtype=torch.float32)
        xy, _ = namespace['sample_image_grid'](tuple(model.resolution))
        model._xy_ray = xy.reshape(-1, 1, 2)
    monkeypatch.setattr(R3ConEvidence, '_new_native_stack', reset)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    return namespace, calls


@pytest.mark.parametrize('bad', [None, 0, 1, 'true', np.bool_(True)])
def test_option_is_strict_bool_before_native_loading(bad):
    for cls in (R3ConEvidence, RevisionedR3ConEvidenceMap):
        with pytest.raises(ValueError, match='local_obstacle_safety'):
            cls(NATIVE, BOUNDS, variant='neutral', local_obstacle_safety=bad)


def test_opt_out_preserves_factory_signature_and_filtered_default():
    old = RevisionedR3ConEvidenceMap(NATIVE, BOUNDS)
    disabled = RevisionedR3ConEvidenceMap(NATIVE, BOUNDS, local_obstacle_safety=False)
    assert old._options == disabled._options
    assert old._kwargs.keys() == disabled._kwargs.keys()
    assert 'local_obstacle_safety' not in old._kwargs
    enabled = RevisionedR3ConEvidenceMap(NATIVE, BOUNDS, variant='neutral', local_obstacle_safety=True)
    assert enabled._kwargs['local_obstacle_safety'] is enabled._options['local_obstacle_safety'] is True
    for cls in (R3ConEvidence, RevisionedR3ConEvidenceMap):
        with pytest.raises(ValueError, match='neutral'):
            cls(NATIVE, BOUNDS, local_obstacle_safety=True)


def test_native_floor_boundary_and_c_order_are_exact(native):
    module, make = native
    voxel = make()
    origin, size, dim = voxel.bbox[0].numpy(), voxel.size.numpy(), voxel.dim.numpy()
    points = torch.tensor([[.0, .0, .0], [.1, .2, .3], [.79999, .79999, .59999],
        [.8, .2, .3], [-.00001, 0, 0], [.1, .2, .3]], dtype=torch.float32)
    keys, valid = voxel._voxelize(points)
    expected = torch.unique(voxel.to_linear_indices(keys[valid]), sorted=True).numpy()
    for operand in (points, points.numpy()):
        ids = surface_hit_cell_ids(operand, origin, size, dim)
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(ids, np.unique(np.ravel_multi_index(keys[valid].numpy().T, tuple(dim))))
        with pytest.raises(ValueError): ids.flags.writeable = True


def test_native_positive_hits_equal_reused_pcd_with_roll_and_all_ray_codes(endpoint_native):
    namespace, _ = endpoint_native
    source = snapshot(count=1)
    values = source.arrays[('str', 's0')]
    angle = .47
    values['pose_c2w_cv'][:3, :3] = [[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]]
    source.metadata['estimated_gravity_direction'] = [0., -.3, -.95]
    model = R3ConEvidence(NATIVE, BOUNDS, variant='neutral', device='cpu', local_obstacle_safety=True)
    model._load = lambda path, rgb=False: source.array_for_path(path)
    frame = model.prepare_snapshot(source.to_legacy_snapshot())[0]
    model._new_native_stack()
    codes = model.coded_depth(frame)
    np.testing.assert_array_equal(codes, [[1., -2.], [2., -1.]])
    dataframe = model.dataframe(frame, coded_depth=codes)
    pcd = namespace['compute_valid_point_cloud'](dataframe)
    clipped = pcd[((pcd >= torch.tensor(BOUNDS[0])) & (pcd < torch.tensor(BOUNDS[1]))).all(dim=1)]
    voxel = model.voxel_map
    # Disable only free-ray evidence in this contract so changed native log odds
    # identify actual native positive hit cells independently of the new helper.
    voxel._get_frustum_mask = lambda *a: (torch.zeros_like(voxel.unexplored_mask), None)
    before = voxel.voxel_lo.clone()
    model._local_obstacle_frame = frame
    model._update_frame(frame, coded_depth=codes)
    expected = torch.nonzero(voxel.voxel_lo > before).flatten().numpy()
    np.testing.assert_array_equal(model.raw_obstacles['hit_cell_ids'], expected)
    np.testing.assert_array_equal(surface_hit_cell_ids(clipped.numpy(), voxel.bbox[0].numpy(), voxel.size.numpy(), voxel.dim.numpy()), expected)
    np.testing.assert_allclose(model.raw_obstacles['pose_c2w_cv'], frame.pose_c2w_cv)
    np.testing.assert_allclose(frame.pose_c2w_cv,
        gravity_alignment(source.metadata['estimated_gravity_direction']) @ values['pose_c2w_cv'])
    assert not np.allclose(frame.pose_c2w_cv[:3, :3], np.eye(3))


def test_descriptor_is_owned_depth_alias_and_original_measurement_identity():
    pose = np.eye(4); pose[0, 3] = 1.5
    frame = EvidenceFrame('frame:9', 7., pose, np.ones((1,3,3), np.uint8),
        np.ones((1,3), np.float32), np.zeros((1,3)), False, {'depth': 4})
    codes = np.array([[1., -1., -2.]], np.float32)
    ids = np.array([0, 7], np.int64)
    obs = local_obstacle_observation(frame, codes, ids, np.diag([2.,3.,1.]), [0,0,0], [1,1,1], [2,2,2])
    assert obs['depth'] is obs['coded_depth']
    assert obs['source_id'] == 'frame:9' and obs['time_s'] == 7. and obs['payload_revision'] == {'depth': 4}
    codes[:] = 99; ids[:] = 6; pose[:] = 0; frame.payload_revision['depth'] = 100
    np.testing.assert_array_equal(obs['coded_depth'], [[1., -1., -2.]])
    np.testing.assert_array_equal(obs['hit_cell_ids'], [0,7])
    np.testing.assert_array_equal(obs['intrinsics_px'], [2.,3.,0.,0.])
    assert obs['pose_c2w_cv'][0,3] == 1.5 and obs['payload_revision']['depth'] == 4
    for key in ('coded_depth','depth','hit_cell_ids','pose_c2w_cv','intrinsics_px','grid_origin','grid_size','grid_dim'):
        with pytest.raises(ValueError): obs[key].flags.writeable = True


def test_only_newest_frame_extraction_and_geometry_reuse_preserve_timestamp(endpoint_native):
    _, calls = endpoint_native
    maps = RevisionedR3ConEvidenceMap(NATIVE, BOUNDS, variant='neutral', device='cpu', local_obstacle_safety=True)
    source = snapshot()
    maps.update(source)
    observation = maps.evidence.raw_obstacles
    assert len(calls) == 2 and observation['source_id'] == 's1' and observation['time_s'] == 1.
    assert observation['payload_revision'] == maps.evidence.frames['s1'].payload_revision
    phases = maps.evidence.diagnostics['map_phase_timing']['phases']
    assert phases['local_obstacle_endpoint_extract']['call_count'] == 1
    assert phases['local_obstacle_descriptor_copy']['call_count'] == 1
    newer = replace(source, metadata=dict(source.metadata, revision=2, current_pose_time_s=10.),
                    manifest_sha256='manifest2', manifest_path='/manifest2')
    result = maps.update(newer)
    assert result['mode'] == 'reuse' and len(calls) == 2
    assert maps.evidence.raw_obstacles is observation and observation['time_s'] == 1.
    assert maps.evidence.current_pose_time_s == 10.


def test_missing_latest_capture_fails_map_transaction(endpoint_native, monkeypatch):
    maps = RevisionedR3ConEvidenceMap(NATIVE, BOUNDS, variant='neutral', device='cpu', local_obstacle_safety=True)
    maps.update(snapshot())
    original = maps.evidence
    monkeypatch.setattr(R3ConEvidence, '_update_frame', lambda *a, **k: dict(metric_accepted=0,metric_rejected=0,surface_points=0))
    with pytest.raises(ValueError, match='not captured'):
        maps.update(snapshot(2))
    assert maps.evidence is original and maps.committed_derived_revision == 1


def test_capture_preserves_native_occupancy_and_default_raw_descriptor(endpoint_native):
    source = snapshot()
    models = []
    for enabled in (False, True):
        maps = RevisionedR3ConEvidenceMap(NATIVE, BOUNDS, variant='neutral', device='cpu', local_obstacle_safety=enabled)
        maps.update(source)
        models.append(maps.evidence)
    old, current = models
    for name in ('voxel_lo', 'unexplored_mask', 'valid_mask', 'free_mask', 'occ_mask'):
        assert torch.equal(getattr(old.voxel_map, name), getattr(current.voxel_map, name))
    assert old.raw_obstacles['depth_encoding'] == 'measured_camera_z_meters'
    assert 'coded_depth' not in old.raw_obstacles and old.raw_obstacles['depth'][0,1] == 0
    assert 'local_obstacle_endpoint_extract' not in old.diagnostics['map_phase_timing']['phases']


@pytest.mark.parametrize('bad_codes', [np.array([[0.]], np.float32), np.array([[np.nan]], np.float32)])
def test_invalid_codes_cannot_publish_clearance_descriptor(bad_codes):
    frame = EvidenceFrame('s', 1., np.eye(4), np.zeros((1,1,3), np.uint8),
        np.ones((1,1), np.float32), np.zeros((1,1)), False, 1)
    with pytest.raises(ValueError, match='coded depth'):
        local_obstacle_observation(frame, bad_codes, np.empty(0,np.int64), [1,1,0,0], [0,0,0], [1,1,1], [2,2,2])
