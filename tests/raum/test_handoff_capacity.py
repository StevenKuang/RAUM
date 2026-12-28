"""Capacity contracts; synthetic pins isolate accounting, CPU probe authenticates recordings."""
import copy
import gc
from dataclasses import replace
from types import SimpleNamespace

import pytest

from activebench.realtime_protocol import StateRef, StatePublication, PlanningAnchor
from raum.perception.current_pose import CompositeHandoff, SCHEMA, _mint
from raum.policy import current_pose
from test_gaussian_cache import snapshots, cache, main_agent
from test_snapshot_deadline import loader_boundary


@pytest.mark.parametrize('gaussian,explicit,expected',[
    (True, None,128), (False,None,32), (True,512,512), (False,512,512), (True,1024,1024), (True,8192,8192)])
def test_capacity_defaults_and_option_is_consumed_before_parent(monkeypatch,gaussian,explicit,expected):
    seen=[]
    def parent(self,**options):
        seen.append(options)
        self.config=dict(episode_id='synthetic',gaussian_surface=gaussian)
    monkeypatch.setattr(current_pose.RaumRoomAgent,'__init__',parent)
    options={} if explicit is None else dict(snapshot_handoff_max_bytes=explicit*1024**2)
    owner=current_pose.RaumCurrentPoseAgent(**options)
    assert 'snapshot_handoff_max_bytes' not in seen[0]
    for registry in (owner.pending_snapshot_handoff,owner.snapshot_handoff):
        assert registry.max_bytes==expected*1024**2 and registry.max_revisions==4


@pytest.mark.parametrize('value',[None,True,False,0,-1,1.0,'512',8*1024**3+1])
def test_invalid_capacity_fails_before_parent_or_native(monkeypatch,value):
    monkeypatch.setattr(current_pose.RaumRoomAgent,'__init__',lambda *a,**k:pytest.fail('parent initialized'))
    with pytest.raises(ValueError,match='snapshot_handoff_max_bytes'):
        current_pose.RaumCurrentPoseAgent(snapshot_handoff_max_bytes=value)


def mint(snapshot,revision):
    path='/synthetic/composite-%d.json'%revision
    publication=StatePublication(StateRef(revision,1.,2.,3.,path),PlanningAnchor('sensor',1.,0),
        1,SCHEMA,'a'*64,True).to_dict()
    # The store-private minter substitutes only composite disk authentication.
    # Geometry is a genuine production JointStateStore snapshot.
    pin=_mint(snapshot,dict(T_world_camera=snapshot.metadata['current_pose_c2w_cv'],time_s=1.),
        publication,path,'a'*64,revision,'synthetic',64)
    return publication,pin


def test_retired_holder_pressure_release_and_exact_identity(snapshots):
    publication,pin=mint(snapshots(),1)
    measuring=CompositeHandoff('synthetic');assert measuring.bind(publication,pin)
    size=measuring.stats()['live_pin_bytes'];measuring.clear()
    registry=CompositeHandoff('synthetic',max_revisions=1,max_bytes=size)
    assert registry.bind(publication,pin)
    registry.discard(publication)
    assert registry.stats()['externally_held_bytes']==size
    pub2,pin2=mint(pin.geometry_snapshot,2)
    assert not registry.bind(pub2,pin2)  # Discarded old pin is still externally owned.
    assert registry.lookup(pub2) is None
    bad=copy.deepcopy(publication);bad['payload_sha256']='b'*64
    with pytest.raises(ValueError):registry.bind(bad,pin)
    with pytest.raises(ValueError):registry.bind(publication,replace(pin))
    del pin;gc.collect()
    assert registry.stats()['live_pin_bytes']==0
    assert registry.bind(pub2,pin2)
    assert registry.stats()['live_pin_bytes']<=size


def test_lookup_diagnostics_are_captured_under_lock_and_not_after_fallback(cache,snapshots,monkeypatch):
    owner,request,state,records,_,action,_=main_agent(cache,snapshots(),monkeypatch)
    counter=[1]
    def stats():
        assert owner.condition._is_owned()
        return dict(overflow=counter[0])
    lookup=owner.snapshot_handoff.lookup
    owner.snapshot_handoff=SimpleNamespace(lookup=lookup,stats=stats)
    owner.pending_snapshot_handoff=SimpleNamespace(stats=stats)
    original=owner._resolve_planning_snapshot
    def resolve(*args):
        counter[0]=99
        return original(*args)
    owner._resolve_planning_snapshot=resolve
    owner.plan({},state_ref=state,request=request)  # A cold map may independently hover.
    phase=next(r for r in records if r.get('phase')=='immutable_snapshot_load')
    assert phase['success'] and phase['snapshot_handoff']==dict(hit=True,pending=dict(overflow=1),ready=dict(overflow=1))


def test_original_loader_deadline_loss_includes_lookup_miss(cache,snapshots,monkeypatch):
    owner,request,state,records,_,_,_,clock=loader_boundary(cache,snapshots,monkeypatch)
    original=copy.deepcopy(request)
    def load(publication,*,check_cancel):
        clock[0]=owner._planning_deadline(request)
        check_cancel()
    owner._composite_reader=SimpleNamespace(load=load)
    owner.plan({},state_ref=state,request=request)
    phase=next(r for r in records if r.get('phase')=='immutable_snapshot_load')
    assert not phase['success'] and phase['deadline_loss']
    assert phase['snapshot_handoff']==dict(hit=False,pending=None,ready=None)
    assert request==original
