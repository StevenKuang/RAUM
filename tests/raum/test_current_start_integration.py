"""Current-cell prior plumbing with immutable evidence and real native CPU graphs."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.episode import AgentMotionModel
from raum.planning import navigation as nav, navigation_cache as cache
from raum.planning import room_planner as room
from raum.planning.metrics import PhaseRecorder

# Reuse the existing held native class-body fixture; it executes CPU graph math,
# never imports a renderer, CUDA binding, estimator or substitute graph algorithm.
SPEC = importlib.util.spec_from_file_location('current_start_native_cpu_fixture',
    Path(__file__).with_name('test_navigation_cache.py'))
NATIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NATIVE)
native = NATIVE.native


def frozen(value, dtype=None):
    value = np.asarray(value,dtype=dtype)
    return np.frombuffer(value.tobytes(),dtype=value.dtype).reshape(value.shape)


def header():
    return dict(origin=np.zeros(3),size=np.full(3,.2),dim=np.full(3,7,dtype=np.int64))


def cell(key=(3,3,3)):
    return int(np.ravel_multi_index(key,(7,7,7)))


def mask(*ids):
    values=np.zeros(343,bool);values[list(ids)]=True;return values


def pose(key=(3,3,3)):
    result=np.eye(4);result[:3,3]=(np.asarray(key)+.5)*.2;return result


def observation(h,current,hits):
    depth=frozen(np.full((4,4),-2,np.float32))
    return dict(source_id='rgb-current',payload_revision=7,time_s=1.,episode_id='episode',
        gravity_transform=frozen(np.eye(4)),pose_c2w_cv=frozen(current),
        intrinsics_px=frozen([4.,4.,2.,2.]),coded_depth=depth,depth=depth,
        depth_encoding='native_surface_positive_free_-1_unknown_-2',
        hit_cell_ids=frozen(sorted(hits),np.int64),grid_origin=frozen(h['origin']),
        grid_size=frozen(h['size']),grid_dim=frozen(h['dim']))


def owner(*,enabled=True,current=None,h=None,hits=()):
    current=pose() if current is None else current
    h=header() if h is None else h
    value=object.__new__(room.RoomOnlinePolicy)
    value._room_init(local_obstacle_safety=True,current_start_prior=enabled)
    value._context=dict(now=1.01,revision=7,manifest_sha256='a'*64,
        metadata=dict(episode_id='episode',estimator_instance_id='estimator',estimator_gauge_generation=0))
    value._evidence=SimpleNamespace(current_pose=current,gravity_transform=np.eye(4),
        raw_obstacles=observation(h,current,hits))
    value._local_now=lambda:1.01
    value._local_safety_clock_scope='explicit_CPU_contract_clock'
    value._catalog_phases=PhaseRecorder()
    value.neighbor_policy='original_v1'
    return value


@pytest.mark.parametrize('value',[None,0,1,'true',np.bool_(True)])
def test_invalid_flag_and_dependency_fail_before_native_constructor(value):
    with pytest.raises(ValueError,match='current_start_prior'):
        room.RoomOnlinePolicy(current_start_prior=value)
    with pytest.raises(ValueError,match='current_start_prior'):
        object.__new__(room.RoomOnlinePolicy)._room_init(current_start_prior=value)


def test_default_and_local_safety_dependency():
    value=object.__new__(room.RoomOnlinePolicy);value._room_init()
    assert value.current_start_prior is False and value._current_start_prior is None
    with pytest.raises(ValueError,match='requires'):
        value._room_init(current_start_prior=True)


def test_prepare_admits_only_current_cell_and_keeps_native_masks_and_ledger():
    occupied=mask(cell(),cell((4,3,3)));prior=mask(cell(),cell((4,3,3)),cell((3,4,3)))
    original=occupied.copy(),prior.copy()
    value=owner(hits=[cell(),cell((3,4,3))])
    result=value._prepare_local_obstacles(header(),value._evidence.current_pose,prior,occupied)
    assert np.flatnonzero(result).tolist()==[cell()]
    assert value._current_start_prior.cell_id==cell()
    assert value._local_obstacle_ledger.cell_ids.tolist()==[cell(),cell((3,4,3))]
    np.testing.assert_array_equal(occupied,original[0]);np.testing.assert_array_equal(prior,original[1])
    receipt=value._local_safety_receipt['allowance']['current_start_prior']
    assert not receipt['observed_free'] and not receipt['contributes_observed_region']
    old=owner(enabled=False)
    with pytest.raises(ValueError,match='native_occupied'):
        old._prepare_local_obstacles(header(),old._evidence.current_pose,prior,occupied)


@pytest.mark.parametrize('change',['revision','manifest','gauge','source_time','evidence_pose','context_object'])
def test_prior_rejects_changed_context_source_pose_or_gauge(change):
    value=owner()
    value._context['pose_context']=dict(kind='retained_native',source_id='rgb-current',source_index=1,
        time_s=1.,host_revision=8,native_revision=7,native_manifest_sha256='a'*64,
        geometry_signature='geometry',anchor=dict(controller_anchor_id='sensor-1',measurement_time_s=1.,motion_generation=0))
    value._prepare_local_obstacles(header(),value._evidence.current_pose,mask(cell()),mask())
    if change=='revision':value._context['revision']+=1
    elif change=='manifest':value._context['manifest_sha256']='b'*64
    elif change=='gauge':value._context['metadata']['estimator_gauge_generation']+=1
    elif change=='source_time':value._context['pose_context']['time_s']+=.1
    elif change=='context_object':value._context=dict(value._context)
    else:
        changed=value._evidence.current_pose.copy();changed[:2,:2]=[[0.,-1.],[1.,0.]]
        value._evidence.current_pose=changed
    with pytest.raises(ValueError):value._validated_start_prior(header())


def test_new_accept_invalidates_prior_and_prepare_leaves_no_old_cell_trail():
    value=owner();occupied=mask(cell(),cell((6,3,3)))
    value._prepare_local_obstacles(header(),value._evidence.current_pose,mask(cell()),occupied)
    snapshot=SimpleNamespace(metadata=dict(value._context['metadata']),revision=8,manifest_sha256='b'*64)
    value.accept_revision(snapshot,{},1.01,[])
    assert value._current_start_prior is None
    with pytest.raises(ValueError):value._validated_start_prior(header())
    value._evidence.current_pose=pose((6,3,3))
    result=value._prepare_local_obstacles(header(),value._evidence.current_pose,
        mask(cell(),cell((6,3,3))),occupied)
    assert not result[cell()] and result[cell((6,3,3))]


def navigation(*,occupied_root=True,hit_portal=False,two_components=False,root_free=False):
    # Aligned logical ownership fixture; actual native graph equivalence has a
    # separate test below. No fixture claims sensor/physical clearance.
    h=header();keys=np.indices(tuple(h['dim'])).reshape(3,-1).T
    center=(keys+.5)*h['size'];root=(3,3,3);right=(4,3,3);left=(2,3,3)
    free=mask(cell(right),cell(left)) if two_components else mask(cell(right))
    if root_free:free[cell()]=True
    occupied=mask(cell()) if occupied_root else mask()
    robot=mask(cell())
    graph={root:[(right,1.)],right:[(root,1.)]}
    if two_components:graph[root].append((left,1.));graph[left]=[(root,1.)]
    data=dict(keys=keys,centers=center,origin=h['origin'],size=h['size'],free=free,
        margin=free.copy(),occupied=occupied,unexplored=~(free|occupied),frontier=mask(),
        robot_space=robot,graph=graph)
    result=room.observed_navigation(data)
    identity=('episode','estimator',0,7,'a'*64,None)
    result['start_prior']=nav.make_current_start_prior(h,pose(),identity)
    result['start_prior_identity']=identity
    result['local_hit_ids']=(cell(right),) if hit_portal else ()
    return result


def test_occupied_root_ownership_uses_nonroot_observed_portal_without_new_free_credit():
    data=navigation();raw=data['raw'].copy();margin=data['margin'].copy();occupied=data['occupied_all'].copy()
    result=room.current_place_ownership(data,pose())
    assert result['admitted'] and result['entry_keys']==[[4,3,3]]
    assert result['association_mode']=='current_start_prior_ownership_only'
    assert result['current_start_prior']['contributes_observed_region'] is False
    np.testing.assert_array_equal(data['raw'],raw);np.testing.assert_array_equal(data['margin'],margin)
    np.testing.assert_array_equal(data['occupied_all'],occupied)


def test_recent_hit_observed_portal_is_not_an_entrance_and_ambiguity_still_rejects():
    result=room.current_place_ownership(navigation(hit_portal=True),pose())
    assert not result['admitted'] and result['reason']=='no_observed_margin_free_entrance'
    result=room.current_place_ownership(navigation(two_components=True),pose())
    assert not result['admitted'] and result['reason']=='ambiguous_premerge_observed_components'


def test_genuine_direct_free_evidence_retained_and_invalid_prior_rejected():
    data=navigation(occupied_root=False,root_free=True)
    result=room.current_place_ownership(data,pose())
    assert result['admitted'] and result['association_mode']=='direct_observed_cell'
    data['start_prior_identity']=('changed',)
    assert not room.current_place_ownership(data,pose())['admitted']


def test_real_route_uses_same_prior_and_rejects_neighbour_obstacle_and_reentry():
    value=owner(hits=[cell()]);value.motion=AgentMotionModel()
    current=value._evidence.current_pose;target=current.copy();target[0,3]+=.2
    value._prepare_local_obstacles(header(),current,mask(cell()),mask(cell()))
    value._native_route=lambda *_:[target]
    value._route_is_free=lambda _:True
    assert value.route(target,[[3,3,3],[4,3,3]],0,0)['feasible']
    value._local_safety_native_occupied[cell((4,3,3))]=True
    result=value.route(target,[[3,3,3],[4,3,3]],0,0)
    assert not result['feasible'] and 'native_occupied' in result['rejection']
    value._local_safety_native_occupied[cell((4,3,3))]=False
    value._native_route=lambda *_:[target,current]
    result=value.route(target,[[3,3,3],[4,3,3],[3,3,3]],0,0)
    assert not result['feasible'] and 'recontact' in result['rejection']
    value._native_route=lambda *_:[target]
    value._route_is_free=lambda _:False
    assert value.route(target,[[3,3,3],[4,3,3]],0,0)['rejection']=='native smoothed route leaves free graph'
    value._context['revision']+=1
    value._native_route=lambda *_:pytest.fail('changed-context route reached native interpolation')
    with pytest.raises(ValueError,match='identity_mismatch'):
        value.route(target,[[3,3,3],[4,3,3]],0,0)


@pytest.mark.parametrize('camera_index',[0,301])
def test_prior_cached_and_fresh_full_native_graphs_equal_without_completed_cache_mutation(native,camera_index):
    import torch
    _,make=native;voxel=make()
    voxel.voxel_lo[1]=4.5  # Occupied neighbour remains blocked, even in robot sphere.
    source=('episode','estimator',0,7,'a'*64)
    bundle=cache.prepare_navigation(voxel,source_identity=source)
    original=tuple(bundle.graph.items());original_graph=voxel.graph.dense_graph
    arrays={name:getattr(voxel,name).numpy().copy() for name in
            ('voxel_lo','free_mask','occ_mask','unexplored_mask')}
    h=dict(origin=voxel.bbox[0].numpy(),size=voxel.size.numpy(),dim=voxel.dim.numpy())
    current=np.eye(4);current[:3,3]=voxel.voxel_centers[camera_index].numpy()
    robot=torch.linalg.norm(voxel.voxel_centers-torch.from_numpy(current[:3,3]),dim=1)<.3
    results=[]
    for cached in (False,True):
        value=owner(current=current.copy(),h=h,hits=[camera_index,1])
        private=NATIVE.clone(voxel)
        value._evidence.voxel_map=private
        if cached:value._evidence.navigation_cache=bundle
        value._planner=SimpleNamespace(get_robot_space=lambda v:robot,
            fibonaccisphere=SimpleNamespace(points=np.ones((1,3)),fov_mask=np.ones((1,1),bool)))
        results.append(room.NativeBoundary().prepare(value,current))
        assert value._current_start_prior.cell_id==camera_index
        assert not results[-1]['robot_space'][1]
        key=tuple(voxel.voxel_indices[camera_index].numpy())
        assert key in results[-1]['graph']
        if camera_index==0:
            assert key not in bundle.graph and arrays['occ_mask'][camera_index]
    NATIVE.assert_graph(results[1]['graph'],results[0]['graph'])
    for field in ('free','margin','occupied','unexplored','robot_space'):
        np.testing.assert_array_equal(results[0][field],results[1][field])
    assert tuple(bundle.graph.items())==original and voxel.graph.dense_graph is original_graph
    for name,before in arrays.items():np.testing.assert_array_equal(getattr(voxel,name).numpy(),before)
