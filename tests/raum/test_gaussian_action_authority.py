"""Synthetic authority tests; composite verification/handoff are CPU stand-ins.

These exercise the real unified capture and action gates. Publisher/store byte
authentication and runtime execution are separate contracts.
"""
import copy
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from raum.perception import current_pose
from raum.policy.unified import RaumUnifiedAgent, RaumCurrentPoseAgent


def native(revision, generation=0, instance='episode:native:one'):
    return SimpleNamespace(episode_id='episode',revision=revision,
        metadata={'estimator_gauge_generation':generation,'estimator_instance_id':instance})


def composite(snapshot, host_revision=None):
    pose = np.eye(4)
    pose[:3,:3] = [[1,0,0],[0,0,-1],[0,1,0]]
    pose[:3,3] = [1.5,-2.,3.]
    return SimpleNamespace(geometry_snapshot=snapshot,host_revision=host_revision or snapshot.revision,
        pose_context={'T_world_camera':pose.tolist(),'time_s':2.25,'native_revision':snapshot.revision,
                      'anchor_source_id':'original-source'},
        publication={'received_context':{'epoch_monotonic_s':100.,'deadline_monotonic_s':220.}})


@pytest.fixture
def authority(monkeypatch):
    accepted = set()
    monkeypatch.setattr(current_pose,'is_validated_composite',lambda pin:id(pin) in accepted)
    forwarded = []
    stored = {}
    def handoff(self, publication, pin):
        forwarded.append((publication,pin))
        self.publications[pin.host_revision] = publication
        stored[id(publication)] = pin
        return 'synthetic-handoff'
    monkeypatch.setattr(RaumCurrentPoseAgent,'_capture_validated_snapshot',handoff)
    owner = RaumUnifiedAgent.__new__(RaumUnifiedAgent)
    owner.config={'gaussian_surface':True}
    owner.condition=threading.Condition()
    owner.publications={}
    owner.snapshot_handoff=SimpleNamespace(lookup=lambda publication:stored.get(id(publication)))
    owner._latest_native_identity=None
    owner.maps=SimpleNamespace(committed_snapshot=None)
    owner._active_pose_pin=None
    def capture(pin, ready=True):
        accepted.add(id(pin))
        publication={'ready_for_planning':ready,'host_revision':pin.host_revision}
        assert owner._capture_validated_snapshot(publication,pin)=='synthetic-handoff'
        return publication
    return owner,capture,forwarded


def test_new_generation_not_ready_revokes_old_ready_map_authority(authority):
    owner,capture,forwarded=authority
    old=composite(native(3)); capture(old)
    owner.maps.committed_snapshot=old.geometry_snapshot
    owner._active_pose_pin=old
    assert owner._map_action_qualified()
    new=composite(native(4,generation=1)); capture(new,ready=False)
    # The ready-depth selector still returns the old source. It cannot confer
    # authority after the authenticated estimator moved to a new generation.
    assert owner._latest_local_snapshot() is old.geometry_snapshot
    assert owner._latest_native_identity==(4,('episode','episode:native:one',1))
    assert not owner._map_action_qualified()
    assert len(forwarded)==2


@pytest.mark.parametrize('different',[{'generation':1},{'instance':'episode:native:two'}])
@pytest.mark.parametrize('mismatch',['map','request','both'])
def test_latest_map_and_request_must_all_share_instance_and_generation(authority,different,mismatch):
    owner,capture,_=authority
    latest=composite(native(5)); capture(latest)
    other=composite(native(4,**different))
    owner.maps.committed_snapshot=other.geometry_snapshot if mismatch in ('map','both') else latest.geometry_snapshot
    owner._active_pose_pin=other if mismatch in ('request','both') else latest
    assert not owner._map_action_qualified()
    owner.maps.committed_snapshot=latest.geometry_snapshot
    owner._active_pose_pin=latest
    assert owner._map_action_qualified()


def test_older_native_prediction_cannot_roll_back_newer_identity(authority):
    owner,capture,_=authority
    new=composite(native(9,generation=1),host_revision=20); capture(new,ready=False)
    previous=owner._latest_native_identity
    # Host prediction publication can be newer while its native base is older.
    old_prediction=composite(native(8,generation=0),host_revision=21)
    capture(old_prediction,ready=True)
    assert owner._latest_native_identity==previous
    assert owner._latest_local_snapshot() is old_prediction.geometry_snapshot
    owner.maps.committed_snapshot=old_prediction.geometry_snapshot
    owner._active_pose_pin=old_prediction
    assert not owner._map_action_qualified()


def test_failed_authority_never_rewrites_original_request_anchor_or_time(authority):
    owner,capture,_=authority
    original=composite(native(2)); capture(original)
    context=copy.deepcopy(original.pose_context)
    timing=copy.deepcopy(original.publication)
    owner._active_pose_pin=original
    owner.maps.committed_snapshot=original.geometry_snapshot
    latest=composite(native(3,generation=1)); capture(latest,ready=False)
    for _ in range(2):
        assert not owner._map_action_qualified()
    assert owner._active_pose_pin is original
    assert owner.maps.committed_snapshot is original.geometry_snapshot
    assert original.pose_context==context and original.publication==timing
    assert original.pose_context['time_s']==2.25
    assert original.pose_context['T_world_camera'][1][2]==-1


def test_unauthenticated_pin_cannot_change_authority_or_enter_handoff(authority):
    owner,_,forwarded=authority
    with pytest.raises(ValueError,match='authenticated composite'):
        owner._capture_validated_snapshot({'ready_for_planning':False},composite(native(99,generation=9)))
    assert owner._latest_native_identity is None and not forwarded


def test_historical_default_retains_super_handoff_without_new_action_gate(authority):
    owner,_,forwarded=authority
    owner.config={'gaussian_surface':False}
    # Deliberately no native gauge or authenticated identity in historical mode.
    pin=SimpleNamespace(host_revision=1)
    assert owner._capture_validated_snapshot({'ready_for_planning':False},pin)=='synthetic-handoff'
    assert forwarded[-1][1] is pin and owner._latest_native_identity is None
    assert owner._map_action_qualified()
