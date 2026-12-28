"""CPU contracts for an explicit envelope without invented free-space evidence."""
import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from activebench.api import MethodInfo
from raum.planning import room_planner as room
from raum.planning.operational_volume import (
    normalize_planning_volume, is_default_planning_volume, within_planning_volume)
from raum.planning.evidence import occupancy_grid_contract

DEFAULT=[[-10.,-10.,-4.],[10.,10.,4.]]
WIDE=[[-20.,-20.,-4.],[20.,20.,4.]]


def test_default_copy_boundaries_and_expansion_without_GT():
    a=normalize_planning_volume();b=normalize_planning_volume()
    assert a==b==DEFAULT and a is not b and a[0]is not b[0]
    a[0][0]=-99
    assert normalize_planning_volume()==DEFAULT
    assert is_default_planning_volume(None)and not is_default_planning_volume(WIDE)
    assert within_planning_volume([-10,-10,-4],DEFAULT)
    assert not within_planning_volume([10,0,0],DEFAULT)
    assert not within_planning_volume([12,0,0],DEFAULT)and within_planning_volume([12,0,0],WIDE)
    assert not within_planning_volume([0,0,4],WIDE)
    assert not within_planning_volume([np.nan,0,0],WIDE)
    assert not within_planning_volume([True,0,0],WIDE)


@pytest.mark.parametrize('value',[True,False,[[False,-10,-4],[10,10,4]],[[0,0,0],[0,2,3]],
    [[0,0,0],[-1,2,3]],[[0,0,np.nan],[1,2,3]],[[0,0,0],[1,np.inf,3]],[[0,0],[1,2]],
    [[0,0,0]], [['-10',-10,-4],[10,10,4]]])
def test_invalid_volume_refused(value):
    with pytest.raises(ValueError):normalize_planning_volume(value)


def test_occupancy_geometry_changes_fourfold_but_unknown_is_not_free():
    cfg=SimpleNamespace(map_resolution=[.2,.2,.2])
    old,new=[occupancy_grid_contract(v,cfg,.2)for v in (DEFAULT,WIDE)]
    assert old['dimensions']==[100,100,40]and new['dimensions']==[200,200,40]
    source=Path(__file__).resolve().parents[2]/'third_party/r3con/mapping/voxel_map.py'
    owner=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef)and n.name=='VoxelMap')
    body=[n for n in owner.body if isinstance(n,ast.FunctionDef)and n.name in
          ('voxel_states','free_mask','occ_mask','unknown_mask','inverse_log_odds')]
    tree=ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='CpuVoxel',bases=[],keywords=[],body=body,decorator_list=[])],type_ignores=[]))
    scope={'torch':torch};exec(compile(tree,str(source),'exec'),scope)
    voxel=scope['CpuVoxel']();voxel.voxel_lo=torch.zeros(8);voxel.valid_mask=torch.ones(8,dtype=torch.bool)
    voxel.free_thres=.2;voxel.occ_thres=.8
    assert voxel.unknown_mask.all()and not voxel.free_mask.any() # Actual native inverse-log-odds predicates.


def test_wide_catalog_uses_actual_bbox_and_preserves_default_guard():
    class NativeBoundaryReached(Exception):pass
    def run(volume,bbox,x):
        policy=object.__new__(room.RoomOnlinePolicy);policy.planning_volume_m=volume
        current=np.eye(4);current[0,3]=x
        policy._evidence=SimpleNamespace(current_pose=current,voxel_map=SimpleNamespace(bbox=np.asarray(bbox)))
        policy._context={};policy._qualification=lambda:None
        policy._catalog_phases=SimpleNamespace(call=lambda label,function,*args:function(*args))
        policy._unqualified=lambda reason,*args:reason
        def prepare(*args):raise NativeBoundaryReached
        policy._native=SimpleNamespace(prepare=prepare)
        return policy._catalog_impl(goal_proposal=True)
    assert run(DEFAULT,DEFAULT,12)=='estimated_pose_outside_declared_operational_prior'
    assert run(WIDE,DEFAULT,12)=='planning_volume_actual_grid_mismatch'
    with pytest.raises(NativeBoundaryReached):run(WIDE,WIDE,12)
    with pytest.raises(NativeBoundaryReached):run(DEFAULT,DEFAULT,0)


def test_wide_unknown_cells_do_not_supply_candidate_goals(monkeypatch):
    from test_map_proposals import nav_grid
    nav=nav_grid();nav['origin'][0]=12.;nav['centers'][:,0]+=12.
    unknown=nav['keys_numeric'][:,0]>=4;nav['margin'][unknown]=False
    nav['unexplored']=unknown.copy()
    monkeypatch.setattr(room,'segment_rooms',lambda nav,z:(np.ones(len(nav['centers']),int),dict(room_count=1)))
    monkeypatch.setattr(room,'room_floor_ceiling',lambda *args:(0.,2.5))
    monkeypatch.setattr(room,'_dump_navigation',lambda *args:None)
    current=np.eye(4);current[:3,3]=[12.25,.25,.75]
    rows=room.global_proposals(nav,dict(regions=[],current_region_id='r'),current)['rows']
    assert rows and all(12<r['xyz'][0]<14 for r in rows)
    assert all(nav['margin'][nav['lookup'][tuple(r['voxel_key'])]]for r in rows)


def test_info_keeps_exact_default_and_discloses_nondefault(monkeypatch):
    original=MethodInfo('original',required_priors=['configured_operational_volume_20x20x8m'])
    monkeypatch.setattr(room.RaumAgent,'info',lambda self:original)
    policy=object.__new__(room.RoomOnlinePolicy);policy.planning_volume_m=DEFAULT
    assert policy.info()is original
    policy.planning_volume_m=WIDE;info=policy.info()
    assert info.name==original.name and '20x20x8m'not in str(info.required_priors)
    assert '-20.0' in info.required_priors[0]and '20.0'in info.required_priors[0]
