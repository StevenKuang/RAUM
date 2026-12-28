"""Real native CPU mask math, same-call reuse, and unsupported-state fallback."""
import builtins
from collections import defaultdict
from pathlib import Path
import sys
from types import CodeType, FunctionType, ModuleType, SimpleNamespace, MappingProxyType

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


from copy import copy
from raum.planning import navigation_cache as CACHE

SOURCE=('episode','estimator',0,7,'manifest')


def clone(voxel):
    result=copy(voxel);result.graph=copy(voxel.graph)
    return result


def requested(bundle,voxel,robot):
    current=clone(voxel)
    request=CACHE.request_navigation(bundle,current,robot,source_identity=SOURCE)
    current.graph.dense_graph=request.graph
    return current,request,CACHE.navigation_data(request)


def assert_graph(actual,expected):
    assert set(actual)==set(expected)
    for key in expected:
        assert actual[key]==tuple(expected[key])
        assert [type(w) for _,w in actual[key]]==[type(w) for _,w in expected[key]]


def test_random_allowances_exact_fresh_native_rows_and_immutable_completed_map(native):
    _,make=native
    voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    base=tuple(bundle.graph.items());original=voxel.graph.dense_graph
    rng=np.random.default_rng(41)
    for _ in range(8):
        robot=rng.random(len(voxel.voxel_lo))<.08
        fresh=make();fresh.update_graph(torch.from_numpy(robot))
        current,request,data=requested(bundle,voxel,robot)
        assert_graph(request.graph,fresh.graph.dense_graph)
        nav=CACHE.consume_navigation(request,data)
        assert CACHE.prepared_components(nav,nav['catalog_adjacency'])==(request.components,request.component_of)
        assert voxel.graph.dense_graph is original
        assert tuple(bundle.graph.items())==base
        with pytest.raises(TypeError):request.graph[(0,0,0)]=()
        with pytest.raises(ValueError,match='consumed'):CACHE.consume_navigation(request,data)


def test_isolated_observed_activation_and_components(native):
    _,make=native
    voxel=make();voxel.voxel_lo[:]=0;voxel.unexplored_mask[:]=True
    # Only one observed margin cell, initially absent from native graph.
    middle=tuple(int(x)//2 for x in voxel.dim)
    index=(middle[0]*int(voxel.dim[1])+middle[1])*int(voxel.dim[2])+middle[2]
    voxel.voxel_lo[index]=-4.5;voxel.unexplored_mask[index]=False
    bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    assert not bundle.graph
    robot=np.zeros(len(voxel.voxel_lo),bool)
    _,request,data=requested(bundle,voxel,robot)
    nav=CACHE.consume_navigation(request,data)
    assert not nav['margin'].any() and not request.components
    robot[index+1]=True
    _,request,data=requested(bundle,voxel,robot)
    nav=CACHE.consume_navigation(request,data)
    assert nav['margin'][index]
    assert request.components==(frozenset((middle,)),)
    assert request.catalog.neighbors[middle]==frozenset()


@pytest.mark.parametrize('field',CACHE._VOXEL)
def test_actual_map_content_mutation_fails_closed(native,field):
    _,make=native
    voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    current=clone(voxel)
    value=getattr(current,field)
    if hasattr(value,'clone'):
        value=value.clone();value.reshape(-1)[0]=not bool(value.reshape(-1)[0]) if value.dtype==torch.bool else value.reshape(-1)[0]+1
    elif isinstance(value,np.ndarray):
        value=value.copy();value.reshape(-1)[0]=not bool(value.reshape(-1)[0]) if value.dtype==bool else value.reshape(-1)[0]+1
    else:value=value+.01
    setattr(current,field,value)
    with pytest.raises(ValueError,match='content changed'):
        CACHE.request_navigation(bundle,current,np.zeros(len(voxel.voxel_lo),bool),source_identity=SOURCE)


@pytest.mark.parametrize('field',CACHE._GRAPH)
def test_graph_inputs_mutation_fails_closed(native,field):
    _,make=native
    voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    current=clone(voxel);value=getattr(current.graph,field).copy();value.reshape(-1)[0]+=1
    setattr(current.graph,field,value)
    with pytest.raises(ValueError,match='content changed'):
        CACHE.request_navigation(bundle,current,np.zeros(len(voxel.voxel_lo),bool),source_identity=SOURCE)


def test_wrong_source_bundle_field_live_binding_and_instance_override(native,monkeypatch):
    module,make=native
    voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    with pytest.raises(ValueError):CACHE.validate_bundle(bundle,SOURCE[:-1]+('wrong',))
    old=bundle.masks;object.__setattr__(bundle,'masks',dict(old))
    with pytest.raises(ValueError):CACHE.validate_bundle(bundle,SOURCE)
    object.__setattr__(bundle,'masks',old)
    current=clone(voxel);current.update_graph=lambda x:None
    with pytest.raises(ValueError,match='binding changed'):
        CACHE.request_navigation(bundle,current,np.zeros(len(voxel.voxel_lo),bool),source_identity=SOURCE)
    monkeypatch.setattr(module.VoxelMap,'free_mask',property(lambda self:torch.ones_like(self.valid_mask)))
    with pytest.raises(ValueError,match='binding changed'):
        CACHE.request_navigation(bundle,clone(voxel),np.zeros(len(voxel.voxel_lo),bool),source_identity=SOURCE)


def native_path_planner():
    import heapq
    import time
    path=Path(__file__).resolve().parents[2]/'third_party/r3con/planning/utils.py'
    module_code=compile(path.read_bytes(),str(path),'exec',dont_inherit=True)
    namespace=dict(__builtins__=builtins.__dict__,__name__='native_cpu_path_fixture',np=np,heapq=heapq,time=time)
    code=next(c for c in module_code.co_consts if isinstance(c,CodeType) and c.co_name=='PathPlanner')
    return builtins.__build_class__(FunctionType(code,namespace),'PathPlanner')()


def test_actual_native_goal_search_paths_distances_and_ties(native):
    _,make=native;voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    planner=native_path_planner();rng=np.random.default_rng(113)
    for _ in range(5):
        robot=rng.random(len(voxel.voxel_lo))<.07
        current,request,_=requested(bundle,voxel,robot)
        fresh=make();fresh.update_graph(torch.from_numpy(robot))
        members=sorted(request.graph)
        start=voxel.voxel_centers[bundle.table.lookup[members[0]]].numpy()
        selected=rng.choice(len(members),size=20,replace=False)
        goals=np.array([voxel.voxel_centers[bundle.table.lookup[members[i]]].numpy() for i in selected])
        assert planner.search_goal(start,goals,current)==planner.search_goal(start,goals,fresh)


@pytest.mark.parametrize('change',['data','mapping','catalog','thread','postrequest_state'])
def test_request_references_and_consumption_thread_fail_closed(native,change):
    _,make=native;voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    current,request,data=requested(bundle,voxel,np.zeros(len(voxel.voxel_lo),bool))
    if change=='data':data['free']=data['free'].copy()
    elif change=='mapping':current.graph.dense_graph=dict(request.graph)
    elif change=='catalog':object.__setattr__(request.catalog,'neighbors',MappingProxyType(dict(request.catalog.neighbors)))
    elif change=='postrequest_state':current.voxel_lo=current.voxel_lo.clone();current.voxel_lo[0]+=1
    if change=='thread':
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            with pytest.raises(ValueError):pool.submit(CACHE.consume_navigation,request,data).result()
    else:
        with pytest.raises(ValueError):CACHE.consume_navigation(request,data)
    with pytest.raises(ValueError):CACHE.consume_navigation(request,data)


def test_prepared_component_tamper_and_request_cancellation(native):
    _,make=native;voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    original=tuple(bundle.graph.items())
    def cancel(name):
        if name.endswith('delta_rows'):raise TimeoutError('deadline')
    robot=np.ones(len(voxel.voxel_lo),bool)
    with pytest.raises(TimeoutError):CACHE.request_navigation(bundle,clone(voxel),robot,source_identity=SOURCE,check=cancel)
    assert tuple(bundle.graph.items())==original
    _,request,data=requested(bundle,voxel,robot)
    nav=CACHE.consume_navigation(request,data);catalog=nav['catalog_adjacency']
    nav['margin']=nav['margin'].copy()
    assert CACHE.prepared_components(nav,catalog) is None


def test_observed_navigation_and_current_ownership_match_fresh(native):
    from raum.planning.room_planner import observed_navigation,current_place_ownership
    _,make=native;voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    rng=np.random.default_rng(171)
    for _ in range(4):
        robot=rng.random(len(voxel.voxel_lo))<.1
        _,request,data=requested(bundle,voxel,robot)
        cached=CACHE.consume_navigation(request,data)
        fresh=make();fresh.update_graph(torch.from_numpy(robot))
        old=dict(data,free=fresh.free_mask.numpy(),margin=fresh.free_mask_w_margin.numpy(),
            occupied=fresh.occ_mask.numpy(),unexplored=fresh.unexplored_mask.numpy(),
            frontier=fresh.frontier_mask.numpy(),graph=fresh.graph.dense_graph)
        old.pop('_prepared_navigation')
        expected=observed_navigation(old)
        for field in ('raw','occupied','margin','frontier','robot_space','occupied_all'):
            np.testing.assert_array_equal(cached[field],expected[field])
        assert cached['robot_prior_or_unknown_count']==expected['robot_prior_or_unknown_count']
        for index in (0,200,301):
            pose=np.eye(4);pose[:3,3]=voxel.voxel_centers[index].numpy()
            assert current_place_ownership(cached,pose)==current_place_ownership(expected,pose)


def test_source_file_change_and_catalog_field_tampering_fail_closed(native,monkeypatch):
    _,make=native;voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    old=Path.read_bytes
    def changed(path):
        result=old(path)
        return result+b'\n# changed\n' if str(path).endswith('mapping/voxel_map.py') else result
    monkeypatch.setattr(Path,'read_bytes',changed)
    with pytest.raises(ValueError,match='source changed'):
        CACHE.request_navigation(bundle,clone(voxel),np.zeros(len(voxel.voxel_lo),bool),source_identity=SOURCE)
    monkeypatch.setattr(Path,'read_bytes',old)
    object.__setattr__(bundle.catalog,'nodes',frozenset())
    with pytest.raises(ValueError):CACHE.validate_bundle(bundle,SOURCE)


def test_allowance_between_isolated_observed_places_remains_ambiguous(native):
    from raum.planning.room_planner import observed_navigation,current_place_ownership
    _,make=native;voxel=make();voxel.voxel_lo[:]=0;voxel.unexplored_mask[:]=True
    dim=tuple(map(int,voxel.dim))
    ids=[np.ravel_multi_index(key,dim) for key in ((2,3,3),(4,3,3))]
    voxel.voxel_lo[ids]=-4.5;voxel.unexplored_mask[ids]=False
    bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    robot=np.zeros(len(voxel.voxel_lo),bool);middle=np.ravel_multi_index((3,3,3),dim);robot[middle]=True
    _,request,data=requested(bundle,voxel,robot)
    nav=CACHE.consume_navigation(request,data)
    assert request.components==(frozenset(((2,3,3),)),frozenset(((4,3,3),)))
    fresh=clone(voxel);fresh.graph=type(voxel.graph)(voxel.size.numpy(),voxel.dim.numpy(),voxel.voxel_indices.numpy())
    fresh.update_graph(torch.from_numpy(robot))
    plain=dict(data,graph=fresh.graph.dense_graph);plain.pop('_prepared_navigation')
    expected=observed_navigation(plain)
    pose=np.eye(4);pose[:3,3]=voxel.voxel_centers[middle].numpy()
    result=current_place_ownership(nav,pose)
    assert result==current_place_ownership(expected,pose)
    assert result['reason']=='ambiguous_premerge_observed_components'


def test_native_boundary_full_cached_request_chain_preserves_completed_wrappers(native):
    from raum.planning.room_planner import observed_navigation,current_place_ownership
    _,make=native;voxel=make();bundle=CACHE.prepare_navigation(voxel,source_identity=SOURCE)
    original_graph=voxel.graph.dense_graph
    original_rows=tuple((key,tuple(row)) for key,row in original_graph.items())
    calls=[]
    for camera_index in (301,200,0):
        current=clone(voxel);robot=torch.zeros_like(current.unexplored_mask);robot[camera_index]=True
        planner=SimpleNamespace(get_robot_space=lambda v:robot,
            fibonaccisphere=SimpleNamespace(points=np.ones((1,3)),fov_mask=np.ones((1,1),bool)))
        owner=SimpleNamespace(_evidence=SimpleNamespace(voxel_map=current,navigation_cache=bundle),
            _planner=planner,_catalog_phases=PhaseRecorder(),room_runtime_policy='strict_v1',
            local_obstacle_safety=True,_local_safety_receipt={'admitted':True},
            _context=dict(metadata=dict(episode_id=SOURCE[0],estimator_instance_id=SOURCE[1],
                estimator_gauge_generation=SOURCE[2]),revision=SOURCE[3],manifest_sha256=SOURCE[4]))
        def local(header,pose,allowance,occupied):
            assert header is bundle.header and occupied is bundle.masks['occupied']
            calls.append(camera_index)
            return allowance.copy()
        owner._prepare_local_obstacles=local
        pose=np.eye(4);pose[:3,3]=voxel.voxel_centers[camera_index].numpy()
        data=NativeBoundary().prepare(owner,pose)
        assert owner._catalog_phases.annotations['prepared_gaussian_navigation']
        assert data['graph'] is current.graph.dense_graph
        nav=observed_navigation(data)
        assert CACHE.prepared_components(nav,nav['catalog_adjacency']) is not None
        actual=current_place_ownership(nav,pose)
        fresh=make();fresh.update_graph(robot)
        plain=dict(data,graph=fresh.graph.dense_graph);plain.pop('_prepared_navigation')
        assert actual==current_place_ownership(observed_navigation(plain),pose)
        assert voxel.graph.dense_graph is original_graph
        assert tuple((key,tuple(row)) for key,row in original_graph.items())==original_rows
    assert calls==[301,200,0]


def test_incremental_preparation_equals_full_preparation(native,monkeypatch):
    """Reused rows and neighbour sets give the identical bundle and native graph (order included)."""
    from raum.planning import graph_keys as KEYS
    module,_=native
    used=[];original=KEYS._reused_rows
    monkeypatch.setattr(KEYS,'_reused_rows',lambda *a:used.append(original(*a)) or used[-1])
    cfg=SimpleNamespace(min_gaussian_per_voxel=5,safety_margin=.1,map_resolution=[.1]*3)
    def voxel_with(occupied,unexplored):
        voxel=module.VoxelMap(cfg,[[0,0,0],[1.6,1.6,.8]],torch.device('cpu'),None)
        voxel.voxel_lo[:]=-4.5;voxel.voxel_lo[torch.as_tensor(occupied)]=4.5
        voxel.unexplored_mask[:]=torch.as_tensor(unexplored);voxel.voxel_lo[torch.as_tensor(unexplored)]=0.
        return voxel
    probe=voxel_with(np.zeros(2048,bool),np.zeros(2048,bool))
    geometry=dict(keys=CACHE._array(probe.voxel_indices),centers=CACHE._array(probe.voxel_centers),
                  origin=CACHE._array(probe.bbox)[0],size=CACHE._array(probe.size))
    header,_,_=navigation.GridCache().geometry(geometry)
    table=KEYS.prepare_graph_key_table(header)
    rng=np.random.default_rng(3)
    count=len(probe.voxel_lo)
    occupied=rng.random(count)<.02;unexplored=rng.random(count)<.2
    previous=CACHE.prepare_navigation(voxel_with(occupied,unexplored),table,source_identity=SOURCE)
    for step in range(6):
        occupied=occupied^(rng.random(count)<.004);unexplored=unexplored&~(rng.random(count)<.1)
        full_voxel,reused_voxel=voxel_with(occupied,unexplored),voxel_with(occupied,unexplored)
        full=CACHE.prepare_navigation(full_voxel,table,source_identity=SOURCE)
        reused=CACHE.prepare_navigation(reused_voxel,table,source_identity=SOURCE,previous=previous)
        assert list(reused_voxel.graph.dense_graph.items())==list(full_voxel.graph.dense_graph.items())
        assert list(reused.graph.items())==list(full.graph.items())
        assert [type(w) for row in reused.graph.values() for _,w in row]==[type(w) for row in full.graph.values() for _,w in row]
        assert all(reused.graph[key][i][0] is table.native_keys[table.lookup[target]]
                   for key in reused.graph for i,(target,_) in enumerate(reused.graph[key]))
        assert np.array_equal(reused.observed_margin,full.observed_margin) and np.array_equal(reused.isolated,full.isolated)
        assert list(reused.catalog.neighbors.items())==list(full.catalog.neighbors.items())
        assert reused.components==full.components and list(reused.component_of.items())==list(full.component_of.items())
        assert len(full.graph)>100 and len(full.components)>=1
        # The reuse path ran (no fallback) and kept earlier edge tuples for unchanged rows.
        kept=sum(bool(row) and key in previous.graph and row[0] is previous.graph[key][0]
                 for key,row in reused.graph.items())
        assert used[-1] is not None and 0<kept<len(reused.graph)
        previous=reused
