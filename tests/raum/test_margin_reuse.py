"""Real native CPU mask math, same-call reuse, and unsupported-state fallback."""
import builtins
from collections import defaultdict
from pathlib import Path
import sys
from types import CodeType, FunctionType, ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.ndimage import binary_dilation, generate_binary_structure

from raum.planning import navigation
from raum.planning.metrics import PhaseRecorder
from raum.planning.room_planner import NativeBoundary


@pytest.fixture
def native(monkeypatch):
    path=Path(__file__).resolve().parents[2]/'third_party/r3con/mapping/voxel_map.py'
    module_code=compile(path.read_bytes(),str(path),'exec',dont_inherit=True)
    module=ModuleType('mapping.voxel_map')
    module.__file__=str(path)
    module.__dict__.update(__builtins__=builtins.__dict__,np=np,torch=torch,defaultdict=defaultdict,
        binary_dilation=binary_dilation,generate_binary_structure=generate_binary_structure)
    monkeypatch.setitem(sys.modules,module.__name__,module)
    # Execute only the two class bodies, retaining the *full module compiler*
    # context, without importing or executing native/CUDA dependencies.
    for code in module_code.co_consts:
        if isinstance(code,CodeType) and code.co_name in ('VoxelMap','VoxelGrpah'):
            module.__dict__[code.co_name]=builtins.__build_class__(
                FunctionType(code,module.__dict__),code.co_name)
    cfg=SimpleNamespace(min_gaussian_per_voxel=5,safety_margin=.3,map_resolution=[.1]*3)
    def make():
        voxel=module.VoxelMap(cfg,[[0,0,0],[.8,.8,.6]],torch.device('cpu'),None)
        voxel.voxel_lo[:]=-4.5
        voxel.voxel_lo[0]=4.5
        voxel.unexplored_mask[:]=False
        voxel.voxel_lo[200]=0.
        voxel.unexplored_mask[200]=True
        return voxel
    return module,make


def owner(voxel,robot=None):
    planner=SimpleNamespace(get_robot_space=lambda v:torch.zeros_like(v.unexplored_mask) if robot is None else robot,
        fibonaccisphere=SimpleNamespace(points=np.ones((1,3)),fov_mask=np.ones((1,1),bool)))
    return SimpleNamespace(_evidence=SimpleNamespace(voxel_map=voxel),_planner=planner,
        _grid_cache=navigation.GridCache(),_catalog_phases=PhaseRecorder(),
        neighbor_policy='canonical_keys_v1',room_runtime_policy='strict_v1')


def test_actual_native_margin_once_same_graph_masks_and_unknown(native):
    module,make=native
    baseline,actual=make(),make()
    assert navigation.native_margin_reuse_supported(actual)
    robot=torch.zeros_like(baseline.unexplored_mask)
    robot[0]=robot[200]=True  # Native allowance is not free-space observation.
    baseline.update_graph(robot)
    expected_margin=baseline.free_mask_w_margin.numpy()
    calls=[]
    code=module.VoxelMap.free_mask_w_margin.fget.__code__
    previous=sys.getprofile()
    try:
        sys.setprofile(lambda frame,event,arg: calls.append(1)
            if event=='call' and frame.f_code is code else None)
        current=owner(actual,robot)
        result=NativeBoundary().prepare(current,np.eye(4))
    finally:
        sys.setprofile(previous)
    assert len(calls)==1
    assert current._catalog_phases.annotations['native_margin_reused_within_prepare'] is True
    np.testing.assert_array_equal(result['margin'],expected_margin)
    np.testing.assert_array_equal(result['free'],baseline.free_mask.numpy())
    np.testing.assert_array_equal(result['occupied'],baseline.occ_mask.numpy())
    assert result['unexplored'][200] and not result['free'][200]
    assert actual.graph.previous_traversable_mask.reshape(-1)[200]
    assert result['occupied'][0] and not result['free'][0]
    assert list(actual.graph.dense_graph.items())==list(baseline.graph.dense_graph.items())
    np.testing.assert_array_equal(actual.graph.previous_traversable_mask,
                                  baseline.graph.previous_traversable_mask)


def test_no_reuse_of_previous_call_after_map_changes(native):
    _,make=native
    voxel=make();current=owner(voxel)
    first=NativeBoundary().prepare(current,np.eye(4))['margin'].copy()
    voxel.voxel_lo[:]=4.5
    current._catalog_phases=PhaseRecorder()
    result=NativeBoundary().prepare(current,np.eye(4))
    assert current._catalog_phases.annotations['native_margin_reused_within_prepare'] is False
    assert first.any() and not result['margin'].any()


def test_custom_wrapper_and_live_property_binding_do_not_gain_reuse(native,monkeypatch):
    module,make=native
    voxel=make();original=voxel.update_graph;calls=[]
    def custom(robot):
        calls.append(True)
        return original(robot)
    voxel.update_graph=custom
    assert not navigation.native_margin_reuse_supported(voxel)
    current=owner(voxel)
    NativeBoundary().prepare(current,np.eye(4))
    assert calls==[True]
    assert not current._catalog_phases.annotations['native_margin_reused_within_prepare']
    voxel=make()
    getter=module.VoxelMap.free_mask_w_margin.fget
    monkeypatch.setattr(module.VoxelMap,'free_mask_w_margin',property(lambda self:getter(self)))
    assert not navigation.native_margin_reuse_supported(voxel)


def test_class_graph_update_override_preserves_second_native_margin(native,monkeypatch):
    module,make=native
    voxel=make();original=module.VoxelGrpah.update_graph
    # Authenticate first, then change the live class after its source was cached.
    assert navigation.native_margin_reuse_supported(voxel)
    def changed(graph,mask):
        original(graph,mask)
        voxel.voxel_lo[:]=4.5
    monkeypatch.setattr(module.VoxelGrpah,'update_graph',changed)
    assert not navigation.native_margin_reuse_supported(voxel)
    current=owner(voxel)
    result=NativeBoundary().prepare(current,np.eye(4))
    assert not current._catalog_phases.annotations['native_margin_reused_within_prepare']
    assert not result['margin'].any()


@pytest.mark.parametrize('bad',['dtype','shape'])
def test_bad_prepared_masks_fail_before_graph_commit(native,bad):
    _,make=native
    voxel=make();margin=voxel.free_mask_w_margin;robot=torch.zeros_like(margin)
    margin=margin.float() if bad=='dtype' else margin[:-1]
    with pytest.raises(ValueError,match='aligned boolean'):
        navigation.update_native_graph(voxel,robot,margin_mask=margin)
    assert not voxel.graph.dense_graph and voxel.graph.previous_traversable_mask is None
    assert '_add_edges_bulk' not in vars(voxel.graph)
