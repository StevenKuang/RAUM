"""Native class-body CPU contracts; no CUDA imports, renderer or proxy algorithm."""
import builtins
import copy
from collections import defaultdict
from pathlib import Path
import sys
import threading
from types import CodeType,FunctionType,ModuleType,SimpleNamespace
import numpy as np
import pytest
import torch
from scipy.ndimage import binary_dilation,generate_binary_structure
from raum.planning.native_navigation import NativeNavigationHistory

GAUGE=('episode','native:1',3)


@pytest.fixture
def native(monkeypatch):
    path=Path(__file__).resolve().parents[2]/'third_party/r3con/mapping/voxel_map.py'
    code=compile(path.read_bytes(),str(path),'exec',dont_inherit=True)
    module=ModuleType('mapping.voxel_map');module.__file__=str(path)
    module.__dict__.update(__builtins__=builtins.__dict__,np=np,torch=torch,defaultdict=defaultdict,
                          binary_dilation=binary_dilation,generate_binary_structure=generate_binary_structure)
    monkeypatch.setitem(sys.modules,module.__name__,module)
    # Same bounded real-native class-body fixture as the maintained navigation suites.
    # Execute original compiled class bodies; do not import CUDA dependencies or replace methods.
    for item in code.co_consts:
        if isinstance(item,CodeType) and item.co_name in ('VoxelMap','VoxelGrpah'):
            module.__dict__[item.co_name]=builtins.__build_class__(FunctionType(item,module.__dict__),item.co_name)
    def make(offset=0.,unknown=False):
        cfg=SimpleNamespace(min_gaussian_per_voxel=5,safety_margin=0.,map_resolution=[1.,1.,1.])
        voxel=module.VoxelMap(cfg,[[offset,0.,0.],[offset+3.,3.,2.]],torch.device('cpu'),None)
        voxel.voxel_lo[:]=0. if unknown else -4.5;voxel.unexplored_mask[:]=unknown
        voxel.update_graph(torch.zeros(len(voxel.voxel_lo),dtype=torch.bool))
        return SimpleNamespace(voxel_map=voxel)
    return module,make


def test_native_graph_and_all_mutable_arrays_private_masks_shared(native):
    module,make=native;evidence=make();source=evidence.voxel_map
    before=copy.deepcopy(source.graph);observations={k:getattr(source,k).clone() for k in ('voxel_lo','unexplored_mask','valid_mask')}
    request,receipt=NativeNavigationHistory().checkout(evidence,gauge_identity=GAUGE)
    assert type(request) is module.VoxelMap and type(request.graph) is module.VoxelGrpah
    assert request.update_graph.__func__ is module.VoxelMap.update_graph
    assert request.graph.update_graph.__func__ is module.VoxelGrpah.update_graph
    assert receipt['reset'] and receipt['reset_reason']=='initial'
    assert request.graph is not source.graph
    for key,value in vars(source.graph).items():
        if isinstance(value,np.ndarray):assert not np.shares_memory(value,getattr(request.graph,key))
    for node in source.graph.dense_graph:
        assert request.graph.dense_graph[node] is not source.graph.dense_graph[node]
    newmask=request.graph.previous_traversable_mask.copy();newmask[0,0,0]=False
    request.graph.update_graph(newmask)
    assert source.graph.dense_graph==before.dense_graph
    np.testing.assert_array_equal(source.graph.previous_traversable_mask,before.previous_traversable_mask)
    for key,value in observations.items():
        assert getattr(request,key) is getattr(source,key)
        assert torch.equal(getattr(source,key),value)


def test_owned_history_continues_across_fresh_same_grid_cache(native):
    _,make=native;history=NativeNavigationHistory();first,r=history.checkout(make(),gauge_identity=GAUGE)
    changed=first.graph.previous_traversable_mask.copy();changed[0,0,0]=False;first.graph.update_graph(changed)
    second,r=history.checkout(make(),gauge_identity=GAUGE)
    assert second.graph is first.graph and r['incremental_history_reused'] and not r['reset']
    assert not second.graph.previous_traversable_mask[0,0,0]
    # The genuine native method restores the changed cell from the latest shared observations.
    second.update_graph(torch.zeros(len(second.voxel_lo),dtype=torch.bool))
    assert second.graph.previous_traversable_mask.all()


@pytest.mark.parametrize('change',['gauge','grid'])
def test_real_gauge_or_grid_change_resets_from_new_source_graph(native,change):
    _,make=native;history=NativeNavigationHistory();first,_=history.checkout(make(),gauge_identity=GAUGE)
    changed=first.graph.previous_traversable_mask.copy();changed[0,0,0]=False;first.graph.update_graph(changed)
    evidence=make(offset=1. if change=='grid' else 0.)
    second,r=history.checkout(evidence,gauge_identity=GAUGE if change=='grid' else (*GAUGE[:2],4))
    assert r['reset'] and second.graph is not first.graph and second.graph is not evidence.voxel_map.graph
    assert second.graph.previous_traversable_mask.all()
    assert second.graph.dense_graph==evidence.voxel_map.graph.dense_graph


def test_wrong_thread_rejected_before_graph_mutation(native):
    _,make=native;history=NativeNavigationHistory();evidence=make();first,_=history.checkout(evidence,gauge_identity=GAUGE);errors=[]
    def worker():
        try:history.checkout(evidence,gauge_identity=GAUGE)
        except RuntimeError as error:errors.append(str(error))
    thread=threading.Thread(target=worker);thread.start();thread.join()
    assert len(errors)==1 and 'owner thread' in errors[0]
    again,r=history.checkout(evidence,gauge_identity=GAUGE)
    assert again.graph is first.graph and r['checkout']==2


def test_native_robot_allowance_does_not_create_observed_free(native):
    _,make=native;evidence=make(unknown=True);source=evidence.voxel_map
    request,r=NativeNavigationHistory().checkout(evidence,gauge_identity=GAUGE)
    request.update_graph(torch.ones(len(request.voxel_lo),dtype=torch.bool))
    assert len(request.graph.dense_graph)>0 and not source.graph.dense_graph
    assert not request.free_mask.any() and not source.free_mask.any()
    assert request.unexplored_mask.all() and source.unexplored_mask.all()
    assert request.voxel_lo is source.voxel_lo and r['observation_arrays_copied']==0
