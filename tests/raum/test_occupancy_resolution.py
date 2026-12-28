"""Explicit occupancy resolution reaches native config and immutable setup only."""
from pathlib import Path
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from raum.planning.evidence import (R3ConEvidence, occupancy_grid_contract,
    occupancy_voxel_config, validate_occupancy_resolution)
from raum.planning.revisioned_map import RevisionedR3ConEvidenceMap
from raum.planning.room_map import CapturedRoomMap
from raum.policy import room, unified
from raum.policy.joint import RaumJointAgent
from test_map_timing import cpu_native, snapshot
from test_margin_reuse import native

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT/'third_party/r3con'
SMALL_BOUNDS = [[-1., -1., -1.], [1., 1., 1.]]


@pytest.mark.parametrize('value', [True, np.bool_(False), 0., -.1, float('nan'), float('inf'), -.0, '0.1', [.1]*3])
def test_invalid_option_rejected_before_native_or_old_constructor(value):
    with pytest.raises(ValueError, match='occupancy_resolution_m'):
        validate_occupancy_resolution(value)
    with pytest.raises(ValueError, match='occupancy_resolution_m'):
        R3ConEvidence(NATIVE, SMALL_BOUNDS, occupancy_resolution_m=value)
    with pytest.raises(ValueError, match='occupancy_resolution_m'):
        RevisionedR3ConEvidenceMap(NATIVE, SMALL_BOUNDS, occupancy_resolution_m=value)
    # Invalid current-method values fail before inherited required kwargs/client init.
    with pytest.raises(ValueError, match='occupancy_resolution_m'):
        unified.RaumUnifiedAgent(occupancy_resolution_m=value)


@pytest.mark.parametrize('requested, nominal, dimensions', [(None, .2, (10, 10, 10)), (.1, .1, (20, 20, 20))])
def test_actual_native_cpu_grid_and_prepared_table_use_same_config(native, monkeypatch, requested, nominal, dimensions):
    module, _ = native
    import torch
    mapper_path = NATIVE/'config/mapper/incremental.yaml'
    original_bytes = mapper_path.read_bytes()
    original_loader = OmegaConf.__dict__['load']
    base = OmegaConf.load(mapper_path).voxel_map
    effective = occupancy_voxel_config(base, requested)
    actual = module.VoxelMap(effective, np.asarray(SMALL_BOUNDS, dtype=np.float32), torch.device('cpu'), None)
    agent = unified.RaumUnifiedAgent.__new__(unified.RaumUnifiedAgent)
    agent._occupancy_resolution_m = requested
    agent.planner_owner = threading.get_ident()
    agent.planner_timing_policy = 'roi_timing_graph_keys_v1'
    records = []
    agent._record = records.append
    agent.planning_volume_m = SMALL_BOUNDS  # explicit planning bounds (module VOLUME is only the default)
    # This is the actual immutable preparation helper called after dependency setup.
    agent._prepare_declared_grid(NATIVE)
    header, table = agent.prepared_grid_cache.header, agent.prepared_graph_key_table
    assert table.dimensions == dimensions == tuple(actual.dim.tolist())
    np.testing.assert_array_equal(header['keys_numeric'], actual.voxel_indices.numpy())
    np.testing.assert_array_equal(header['centers'], actual.voxel_centers.numpy())
    np.testing.assert_array_equal(header['size'], actual.size.numpy())
    assert effective.map_resolution == [nominal]*3
    assert effective.safety_margin == base.safety_margin == .3
    assert base.map_resolution == [.2]*3  # Owned config override cannot mutate source.
    assert mapper_path.read_bytes() == original_bytes
    assert OmegaConf.__dict__['load'] is original_loader
    grid = records[0]['receipt']['occupancy_grid']
    assert grid['dimensions'] == list(dimensions)
    assert grid['option_source'] == ('native_mapper_config' if requested is None else 'explicit_occupancy_resolution_m')
    assert grid['requested_resolution_m'] == requested
    # Resolution changes never establish any observation in this empty native map.
    assert actual.unexplored_mask.all() and not actual.occ_mask.any() and not actual.free_mask.any()
    assert R3ConEvidence(NATIVE, SMALL_BOUNDS, occupancy_resolution_m=requested).voxel_size == .05


def test_explicit_option_survives_each_immutable_map_replay(cpu_native):
    maps = CapturedRoomMap(NATIVE, SMALL_BOUNDS, occupancy_resolution_m=np.float64(.1))
    assert maps._kwargs['occupancy_resolution_m'] == maps._options['occupancy_resolution_m'] == .1
    assert type(maps._kwargs['occupancy_resolution_m']) is float
    maps.update(snapshot())
    first = maps.evidence
    maps.update(snapshot(2))
    assert maps.evidence is not first
    assert first.occupancy_resolution_m == maps.evidence.occupancy_resolution_m == .1
    assert maps._kwargs['voxel_size'] == maps._options['voxel_size'] == .05
    assert maps.diagnostics['committed']


def test_omitted_option_preserves_historical_factory_kwargs_and_signature_fields():
    old = RevisionedR3ConEvidenceMap(NATIVE, SMALL_BOUNDS)
    explicit = RevisionedR3ConEvidenceMap(NATIVE, SMALL_BOUNDS, occupancy_resolution_m=.1)
    assert 'occupancy_resolution_m' not in old._kwargs
    assert 'occupancy_resolution_m' not in old._options
    assert explicit._options != old._options
    assert RaumJointAgent._planning_map_options(object()) == {}
    config = SimpleNamespace(map_resolution=[.2, .3, .4], safety_margin=.3)
    copied = occupancy_voxel_config(config)
    assert copied is not config and copied.map_resolution == config.map_resolution
    copied.map_resolution[0] = 99.
    assert config.map_resolution == [.2, .3, .4]


@pytest.mark.parametrize('requested', [None, .1])
@pytest.mark.parametrize('gaussian', [False, True])
def test_unified_consumes_option_and_passes_it_only_to_map_factory(monkeypatch, requested, gaussian):
    inherited = []
    def base_init(self, **options):
        inherited.append(options)
        self.config = dict(native_worker_path=str(ROOT/'src/raum/native/abi312_v1/native_terminal_worker.py'),
            repo_root=str(NATIVE), device='cpu', variant='neutral', seed=1, gaussian_surface=gaussian)
        self.context = None
        self.started = False
        self.records = []
        def record(row):
            json.dumps(row, allow_nan=False)
            self.records.append(row)
        self._record = record
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, '__init__', base_init)
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, 'prepare_planning',
        lambda self: setattr(self, 'planner_owner', threading.get_ident()))
    resets = []
    monkeypatch.setattr(unified.RaumCurrentPoseAgent, 'reset', lambda self, **kwargs: resets.append(kwargs))
    agent = unified.RaumUnifiedAgent(occupancy_resolution_m=requested, gaussian_surface=gaussian)
    agent.prepared_graph_key_table = object()  # Deliberately cannot cross JSON.
    assert 'occupancy_resolution_m' not in inherited[0]
    assert 'occupancy_resolution_m' not in agent.config
    agent._unified_reset_request = dict(seed=1, task=None)
    calls = []
    agent.maps_class = lambda **options: calls.append(options) or SimpleNamespace()
    agent.planner_class = lambda **options: SimpleNamespace()
    monkeypatch.chdir(Path.cwd())  # Restore the process cwd after unified's owned setup.
    agent.prepare_planning()
    assert calls[0].get('occupancy_resolution_m') == requested
    assert ('occupancy_resolution_m' in calls[0]) == (requested is not None)
    assert agent.records[-1]['planning_map_options'] == agent._planning_map_options()
    assert ('prepared_graph_key_table' in calls[0]) is gaussian
    if gaussian:
        assert calls[0]['prepared_graph_key_table'] is agent.prepared_graph_key_table
    assert 'prepared_graph_key_table' not in agent.records[-1]['planning_map_options']
    assert resets == [dict(seed=1, task=None)]
    assert agent._unified_prepared


def test_declared_grid_setup_requires_its_planner_owner():
    agent = unified.RaumUnifiedAgent.__new__(unified.RaumUnifiedAgent)
    agent.planner_owner = -1
    with pytest.raises(RuntimeError, match='planner owner'):
        agent._prepare_declared_grid(NATIVE)


def test_native_fractional_kernel_loses_positive_axis_margin(native):
    """Preserve the concrete blocker; the baseline native function stays intact."""
    from scipy.ndimage import binary_dilation
    module, _ = native
    kernel = module.VoxelMap._create_spherical_structuring_element(1.5)
    assert kernel.shape == (4, 4, 4)
    occupied = np.zeros((9, 9, 9), bool)
    occupied[4, 4, 4] = True
    offsets = np.argwhere(binary_dilation(occupied, structure=kernel)) - 4
    assert all(set(offsets[:, axis]) == {-1, 0} for axis in range(3))


@pytest.mark.parametrize('resolution', [.1, .2, .24])
def test_shared_navigation_margin_uses_actual_grid_and_conservative_centered_native_dilation(native, resolution):
    import torch
    module, _ = native
    cfg = occupancy_voxel_config(OmegaConf.load(NATIVE/'config/mapper/incremental.yaml').voxel_map, resolution)
    voxel = module.VoxelMap(cfg, np.asarray(SMALL_BOUNDS, np.float32), torch.device('cpu'), None)
    owner = R3ConEvidence(NATIVE, SMALL_BOUNDS, device='cpu', occupancy_resolution_m=resolution)
    owner.voxel_map, owner._gaussian_surface = voxel, object()
    receipt = owner._prepare_navigation_margin(cfg)
    radius = receipt['safety_kernel_radius_cells']
    kernel = voxel.occ_structure_element
    assert kernel.shape == tuple(receipt['safety_kernel_shape']) == (2*radius+1,)*3
    assert all(np.array_equal(kernel, np.flip(kernel, axis)) for axis in range(3))
    assert np.all(np.asarray(receipt['safety_kernel_axis_reach_m']) >= cfg.safety_margin)
    if resolution == .2:
        assert radius == 2 and kernel.sum() == 33
    dimensions = np.asarray(voxel.dim.tolist())
    center = dimensions//2
    coordinates = voxel.voxel_indices.numpy().reshape(*dimensions, 3)
    results = []
    for shift in (np.zeros(3, int), np.array([1, -1, 0])):
        point = center + shift
        voxel.voxel_lo[:] = -4.5
        voxel.voxel_lo[np.ravel_multi_index(tuple(point), dimensions)] = 4.5
        voxel.unexplored_mask[:] = False
        voxel.unexplored_mask[0] = True
        voxel.voxel_lo[0] = 0.
        free = voxel.free_mask_w_margin.numpy().reshape(*dimensions)
        blocked = voxel.free_mask.numpy().reshape(*dimensions) & ~free
        actual = {tuple(row-point) for row in np.argwhere(blocked)} | {(0, 0, 0)}
        results.append(actual)
        distance = np.linalg.norm((coordinates-point)*voxel.size.numpy(), axis=-1)
        assert not free[distance <= cfg.safety_margin].any()
        assert not free.flat[0] and voxel.unexplored_mask[0]
    assert results[0] == results[1]  # Actual native/SciPy inflation translates exactly.


@pytest.mark.parametrize('surface,explicit', [(False, True), (True, False), (False, False)])
def test_shared_margin_does_not_change_historical_native_kernel(native, surface, explicit):
    import torch
    module, _ = native
    cfg = OmegaConf.load(NATIVE/'config/mapper/incremental.yaml').voxel_map
    voxel = module.VoxelMap(cfg, np.asarray(SMALL_BOUNDS, np.float32), torch.device('cpu'), None)
    owner = R3ConEvidence(NATIVE, SMALL_BOUNDS, device='cpu', occupancy_resolution_m=.2 if explicit else None)
    owner.voxel_map, owner._gaussian_surface = voxel, object() if surface else None
    original = voxel.occ_structure_element
    assert owner._prepare_navigation_margin(cfg) == {}
    assert voxel.occ_structure_element is original


@pytest.mark.parametrize('damage', ['even', 'eroded', 'invalid_margin'])
def test_shared_margin_rejects_invalid_kernel_before_installation(native, damage):
    import torch
    module, _ = native
    cfg = OmegaConf.load(NATIVE/'config/mapper/incremental.yaml').voxel_map
    voxel = module.VoxelMap(cfg, np.asarray(SMALL_BOUNDS, np.float32), torch.device('cpu'), None)
    owner = R3ConEvidence(NATIVE, SMALL_BOUNDS, device='cpu', occupancy_resolution_m=.2)
    owner.voxel_map, owner._gaussian_surface = voxel, object()
    original = voxel.occ_structure_element
    if damage == 'even':
        voxel._create_spherical_structuring_element = lambda radius: original
    elif damage == 'eroded':
        voxel._create_spherical_structuring_element = lambda radius: np.pad(np.ones((1, 1, 1), bool), radius)
    else:
        cfg.safety_margin = -1.
    with pytest.raises(ValueError, match='shared navigation safety'):
        owner._prepare_navigation_margin(cfg)
    assert voxel.occ_structure_element is original


def test_half_cell_kernel_keeps_margin_to_any_point_of_an_occupied_cell(native):
    import torch
    module, _ = native
    cfg = occupancy_voxel_config(OmegaConf.load(NATIVE/'config/mapper/incremental.yaml').voxel_map, .2)
    cfg.safety_margin = [.25] * 3  # body radius 0.15 m + planning clearance 0.1 m
    voxel = module.VoxelMap(cfg, np.asarray(SMALL_BOUNDS, np.float32), torch.device('cpu'), None)
    owner = R3ConEvidence(NATIVE, SMALL_BOUNDS, device='cpu', occupancy_resolution_m=.2,
                          safety_margin_m=.25, safety_kernel_policy='half_cell_v1')
    owner.voxel_map, owner._gaussian_surface = voxel, object()
    receipt = owner._prepare_navigation_margin(cfg)
    kernel = voxel.occ_structure_element
    assert receipt['safety_kernel_policy'] == 'half_cell_v1' and receipt['safety_kernel_radius_cells'] == pytest.approx(1.75)
    assert kernel.shape == (3, 3, 3) and kernel.all()  # every face, edge and corner neighbour
    # A usable centre two cells away keeps >= 0.25 m to the nearest point of the occupied cell.
    size = .2
    nearest = np.linalg.norm(np.maximum(np.abs(np.array([2, 0, 0])) - .5, 0) * size)
    assert nearest >= .25
    with pytest.raises(ValueError, match='kernel policy'):
        R3ConEvidence(NATIVE, SMALL_BOUNDS, device='cpu', safety_kernel_policy='round_v1')
