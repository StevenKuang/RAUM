"""Real main-plan loader cancellation; reuse authenticated-byte CPU map fixture."""
import copy
import time
from types import SimpleNamespace

import pytest

from activebench.api import AgentAction
from raum.planning import revisioned_map
from raum.policy import joint
from test_gaussian_cache import cache, snapshots, main_agent, eventually


def loader_boundary(cache, snapshots, monkeypatch):
    snapshot = snapshots()
    owner,request,state,records,planned,action,pin = main_agent(cache,snapshot,monkeypatch)
    clock = [time.monotonic()]
    monkeypatch.setattr(joint,'time',SimpleNamespace(monotonic=lambda:clock[0]))
    monkeypatch.setattr(revisioned_map,'time',SimpleNamespace(monotonic=lambda:clock[0]))
    owner.snapshot_handoff = SimpleNamespace(lookup=lambda publication:None)
    return owner,request,state,records,planned,action,pin,clock


def test_owned_exception_keeps_original_deadline_and_phase():
    deadline=time.monotonic()-1.
    with pytest.raises(revisioned_map.DerivedMapDeadline) as caught:
        revisioned_map.RevisionedR3ConEvidenceMap._check_deadline(deadline,'current_pose_load')
    assert isinstance(caught.value,TimeoutError)
    assert caught.value.phase=='current_pose_load'
    assert caught.value.deadline_monotonic_s==deadline


def test_real_loader_expiry_keeps_map_and_pin_uncommitted_then_next_request_works(cache,snapshots,monkeypatch):
    owner,request,state,records,planned,action,pin,clock=loader_boundary(cache,snapshots,monkeypatch)
    maps,builder=cache
    original=copy.deepcopy(request)
    evidence_before=maps.evidence
    revision_before=maps.committed_derived_revision
    def load(publication,*,check_cancel):
        clock[0]=owner._planning_deadline(request)
        check_cancel()  # Actual current-pose callback -> actual owned map check.
        pytest.fail('expired loader returned a partial pin')
    owner._composite_reader=SimpleNamespace(load=load)
    response=owner.plan({},state_ref=state,request=request)
    assert response.to_dict()==AgentAction.hover(.2).to_dict()
    assert request==original and not planned and owner.error is None
    assert owner._active_pose_pin is None and owner._room_active_request is None
    assert maps.evidence is evidence_before and maps.committed_derived_revision==revision_before
    assert maps._current_pose_pin is None and maps._pending is None and maps._thread is None
    assert not any(r['event']=='native_map_update_begin' for r in records)
    error=owner._diagnostics['deadline_error']
    assert owner._diagnostics['deadline_loss'] and error['phase']=='current_pose_load'
    assert error['deadline_monotonic_s']==owner._planning_deadline(original)
    loss=next(r for r in records if r.get('phase')=='immutable_snapshot_load')
    assert loss['deadline_loss'] and not loss['success']

    # Warm a completed cache independently, then deliver a fresh original pin.
    from raum.planning.gaussian_map import GaussianCachePending
    with pytest.raises(GaussianCachePending):
        maps.update_composite(pin,clock[0]+1.)
    eventually(lambda:1 in builder.release);builder.release[1].set()
    eventually(lambda:maps._complete is not None)
    newer=snapshots()
    fresh,request2,state2,_,_,_,pin2=main_agent(cache,newer,monkeypatch)
    owner.publications=fresh.publications
    owner.delivered_anchors=fresh.delivered_anchors
    owner.snapshot_handoff=fresh.snapshot_handoff
    owner._latest_native_identity=fresh._latest_native_identity
    request2=dict(request2,request_id='fresh-after-deadline',submitted_monotonic_s=clock[0]+.01)
    clock[0]+=.01
    assert owner.plan({},state_ref=state2,request=request2) is action
    assert planned[-1][1] is pin2 and owner.error is None
    assert owner._active_pose_pin is None and owner._room_active_request is None


@pytest.mark.parametrize('kind,late',[
    ('plain_timeout',False),('plain_timeout',True),('integrity',True),('native',True),
    ('owned_early',False),('owned_wrong_deadline',True),
])
def test_snapshot_boundary_does_not_mask_unrelated_or_forged_failures(cache,snapshots,monkeypatch,kind,late):
    owner,request,state,records,planned,_,_,clock=loader_boundary(cache,snapshots,monkeypatch)
    deadline=owner._planning_deadline(request)
    errors=dict(plain_timeout=TimeoutError('ordinary IO timeout'),integrity=ValueError('corrupt source SHA'),
        native=RuntimeError('native solver failure'),
        owned_early=revisioned_map.DerivedMapDeadline(deadline,'forged_before_expiry'),
        owned_wrong_deadline=revisioned_map.DerivedMapDeadline(deadline-.5,'wrong_authority'))
    error=errors[kind]
    def load(publication,*,check_cancel):
        if late:clock[0]=deadline+.1
        raise error
    owner._composite_reader=SimpleNamespace(load=load)
    with pytest.raises(type(error)) as caught:
        owner.plan({},state_ref=state,request=request)
    assert caught.value is error
    assert owner._active_pose_pin is None and owner._room_active_request is None
    assert owner.maps.evidence is None and owner.maps.committed_derived_revision is None
    assert not planned and not any(r['event']=='native_map_update_begin' for r in records)
