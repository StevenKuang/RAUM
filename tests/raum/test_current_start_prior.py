"""The current camera is one request-owned control prior, never map evidence."""
from dataclasses import FrozenInstanceError, replace
import json

import numpy as np
import pytest

from raum.planning import navigation as nav


IDENTITY=('episode', 'estimator', ('gauge', 3), 47, 'manifest-sha', ('pose', 1.))


def header():
    return dict(origin=np.zeros(3),size=np.ones(3),dim=np.array([6,6,6]))


def pose(position=(2.25,2.25,2.25)):
    result=np.eye(4);result[:3,3]=position
    # Nontrivial roll must remain bound even though the cell uses translation.
    angle=.31;c,s=np.cos(angle),np.sin(angle)
    result[:3,:3]=[[1,0,0],[0,c,-s],[0,s,c]]
    return result


def frozen(value,dtype=None):
    value=np.asarray(value,dtype=dtype)
    return np.frombuffer(value.tobytes(),dtype=value.dtype).reshape(value.shape)


def cell(key=(2,2,2)):
    return int(np.ravel_multi_index(key,(6,6,6)))


def mask(*ids):
    result=np.zeros(216,bool);result[list(ids)]=True
    return result


def ledger(*hits):
    h=header();depth=frozen(np.full((4,4),-2,np.float32))
    observation=dict(source_id='estimated-depth',payload_revision=170,time_s=1.,
        episode_id='episode',gravity_transform=frozen(np.eye(4)),pose_c2w_cv=frozen(pose()),
        intrinsics_px=frozen([2.,2.,2.,2.]),coded_depth=depth,depth=depth,
        depth_encoding='native_surface_positive_free_-1_unknown_-2',
        hit_cell_ids=frozen(sorted(hits),np.int64),grid_origin=frozen(h['origin']),
        grid_size=frozen(h['size']),grid_dim=frozen(h['dim']))
    result=nav.LocalObstacleLedger()
    assert result.update(observation,h,1.01)['admitted']
    return result


def prior(position=(2.25,2.25,2.25)):
    return nav.make_current_start_prior(header(),pose(position),IDENTITY)


def test_prior_is_immutable_and_binds_full_pose_grid_and_nested_identity():
    h=header();p=pose();identity=('episode',['nested',47])
    start=nav.make_current_start_prior(h,p,identity)
    assert start.cell_id==cell() and start.cell==(2,2,2) and start.position==(2.25,)*3
    assert start.validate(h,p,identity) is None
    with pytest.raises(FrozenInstanceError):start.cell_id=cell((3,2,2))
    p[0,3]+=1;h['origin'][0]+=1;identity[1][1]=48
    # The immutable receipt and binding do not follow mutable caller storage.
    assert start.position==(2.25,)*3
    with pytest.raises(ValueError,match='grid_mismatch'):start.validate(h)
    with pytest.raises(ValueError,match='pose_mismatch'):start.validate(header(),p)
    with pytest.raises(ValueError,match='identity_mismatch'):start.validate(header(),identity=identity)
    changed_roll=pose();changed_roll[:3,:3]=np.eye(3)
    with pytest.raises(ValueError,match='pose_mismatch'):start.validate(header(),changed_roll)
    changed_dim=header();changed_dim['dim'][0]+=1
    with pytest.raises(ValueError,match='grid_mismatch'):start.validate(changed_dim)
    receipt=start.receipt();json.dumps(receipt,allow_nan=False)
    assert not receipt['observed_free'] and not receipt['contributes_observed_region']
    receipt['cell'][0]=99
    assert start.cell==(2,2,2)


@pytest.mark.parametrize('kind',['outside','nonfinite','not_se3','identity'])
def test_invalid_factory_inputs_fail(kind):
    p=pose();identity=IDENTITY
    if kind=='outside':p[0,3]=6.
    elif kind=='nonfinite':p[0,3]=np.nan
    elif kind=='not_se3':p[0,0]=2.
    else:identity=['not-a-tuple']
    with pytest.raises(ValueError):nav.make_current_start_prior(header(),p,identity)


@pytest.mark.parametrize('fields',[dict(cell_id=cell((3,2,2))),dict(cell=(3,2,2)),
                                    dict(position=(3.25,2.25,2.25))])
def test_replacing_public_fields_cannot_expand_single_cell_permission(fields):
    altered=replace(prior(),**fields)
    evidence=ledger()
    with pytest.raises(ValueError,match='fields_mismatch'):
        evidence.filter_allowance(mask(),mask(),header(),1.02,start_prior=altered)
    with pytest.raises(ValueError,match='fields_mismatch'):
        evidence.check_route([altered.position],mask(),header(),1.02,start_prior=altered)


def test_only_start_is_added_after_ordinary_filter_and_shared_evidence_is_unchanged():
    neighbor=cell((3,2,2));other=cell((2,3,2));safe=cell((1,2,2))
    evidence=ledger(cell(),other);state=evidence._state
    occupied=mask(cell(),neighbor);robot=mask(neighbor,other,safe)
    expected_robot=robot.copy();expected_occupied=occupied.copy()
    ordinary,old=evidence.filter_allowance(robot,occupied,header(),1.02)
    assert ordinary.sum()==1 and 'current_start_prior' not in old
    allowed,receipt=evidence.filter_allowance(robot,occupied,header(),1.02,start_prior=prior())
    assert set(np.flatnonzero(allowed))=={cell(),safe}
    assert receipt['output_allowance_count']==2
    assert receipt['current_start_prior']['applied']
    np.testing.assert_array_equal(robot,expected_robot)
    np.testing.assert_array_equal(occupied,expected_occupied)
    assert evidence._state is state and evidence.cell_ids.tolist()==[cell(),other]


def test_stale_missing_or_changed_ledger_cannot_admit_start():
    evidence=ledger(cell());p=prior()
    for source,now in [(evidence,4.),(nav.LocalObstacleLedger(),1.02)]:
        allowed,receipt=source.filter_allowance(mask(),mask(cell()),header(),now,start_prior=p)
        assert not allowed.any() and not receipt['admitted']
        assert not receipt['current_start_prior']['applied']
        assert not source.check_route([p.position],mask(cell()),header(),now,start_prior=p)['admitted']
    def invalidate(stage):
        if stage.endswith('allowance_complete'):
            evidence._state=tuple(list(evidence._state))
    allowed,receipt=evidence.filter_allowance(mask(),mask(cell()),header(),1.02,invalidate,start_prior=p)
    assert not allowed.any() and receipt['reason']=='local_ledger_changed_during_allowance'


@pytest.mark.parametrize('points',[
    [(2.25,2.25,2.25)],
    [(2.25,2.25,2.25)]*3,
    [(2.25,2.25,2.25),(2.8,2.8,2.8),(3.5,2.5,2.5)],
    [(2.25,2.25,2.25),(3.,2.5,2.5),(3.,2.8,2.5),(3.5,2.8,2.5)],
])
def test_initial_residence_repeats_and_departure_are_allowed(points):
    evidence=ledger(cell());occupied=mask(cell())
    result=evidence.check_route(points,occupied,header(),1.02,start_prior=prior())
    assert result['admitted'] and result['current_start_prior']['applied']
    assert result['native_occupied_conflict_count']==result['local_hit_conflict_count']==0
    assert not evidence.check_route(points,occupied,header(),1.02)['admitted']


@pytest.mark.parametrize('contact',[(2.25,2.25,2.25),(3.,2.5,2.5),(3.,3.,2.5),(3.,3.,3.)])
def test_departure_then_reentry_or_face_edge_corner_recontact_fails(contact):
    # An outside waypoint distinguishes a genuine departure from initial boundary residence.
    points=[(2.25,2.25,2.25),(4.5,4.5,4.5),contact,(4.5,4.5,4.5)]
    result=ledger(cell()).check_route(points,mask(),header(),1.02,start_prior=prior())
    assert not result['admitted'] and result['reason']=='current_start_prior_route_recontact'


@pytest.mark.parametrize('source',['native','local'])
@pytest.mark.parametrize('neighbor',[(1,2,2),(1,1,2),(1,1,1)])
def test_start_face_edge_corner_neighbors_keep_closed_contact_checks(source,neighbor):
    position=(2.,2.,2.);neighbor_id=cell(neighbor)
    evidence=ledger(neighbor_id) if source=='local' else ledger()
    occupied=mask(neighbor_id) if source=='native' else mask()
    result=evidence.check_route([position,(2.5,2.5,2.5)],occupied,header(),1.02,
                                start_prior=prior(position))
    assert not result['admitted'] and neighbor_id in result['conflict_cell_ids']
    assert result['reason']==('native_occupied_route_supercover' if source=='native'
                              else 'recent_local_hit_route_supercover')


def test_full_smoothed_segment_obstacle_and_exact_start_checks_remain():
    evidence=ledger(cell((3,2,2)));p=prior()
    result=evidence.check_route([p.position,(4.5,2.5,2.5)],mask(),header(),1.02,start_prior=p)
    assert not result['admitted'] and result['reason']=='recent_local_hit_route_supercover'
    moved=list(p.position);moved[0]=np.nextafter(moved[0],np.inf)
    result=evidence.check_route([moved],mask(),header(),1.02,start_prior=p)
    assert not result['admitted'] and result['reason']=='current_start_prior_route_start_mismatch'
    with pytest.raises(ValueError,match='invalid_current_start_prior'):
        evidence.filter_allowance(mask(),mask(),header(),1.02,start_prior=object())


def test_route_capacity_and_outer_grid_boundary_remain_fail_closed():
    evidence=ledger();p=prior()
    result=evidence.check_route([p.position,(6.,2.25,2.25)],mask(),header(),1.02,start_prior=p)
    assert not result['admitted'] and result['reason']=='local_route_touches_outside_grid'
    evidence.max_route_cells=2
    result=evidence.check_route([p.position,(4.5,2.25,2.25)],mask(),header(),1.02,start_prior=p)
    assert not result['admitted'] and 'capacity' in result['reason']
