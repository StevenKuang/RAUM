import json
import threading
import time

import pytest

from raum.planning.goal_protocol import GoalSet, GoalWorker, ProposalJob, goal_identity_compatible


def job(name, *, identity=('map', 1), now=None):
    now = time.monotonic() if now is None else now
    return ProposalJob(name, identity, (*identity, name), now, now+2., now+20., {})


def wait_for(predicate):
    deadline = time.monotonic()+2.
    while not predicate() and time.monotonic() < deadline:
        time.sleep(.001)
    assert predicate()


def test_read_preserves_expiry_and_returns_independent_values():
    batch = GoalSet('g', ('map', 1), ('input', 1), 8., 9., 11.,
        b'{"goals":[{"gain":1}]}')
    first = batch.read(('map', 1), 9.)
    first['goals'][0]['gain'] = 99
    assert batch.read(('map', 1), 10.99)['goals'][0]['gain'] == 1
    assert batch.read(('map', 1), 11.) is None
    assert batch.read(('map', 2), 9.) is None
    assert batch.read(('map', 1), 8.9) is None
    assert batch.read(('map', 1), float('nan')) is None


def test_pending_replaces_input_without_parallel_planner_calls():
    entered, release = threading.Event(), threading.Event()
    calls, owners = [], []
    def compute(value):
        calls.append(value.job_id)
        owners.append(threading.get_ident())
        if value.job_id == 'first':
            entered.set()
            assert release.wait(1.)
        return {'goals': [{'gain': 1.}]}
    closed = []
    worker = GoalWorker(compute, close_owner=lambda: closed.append(threading.get_ident()))
    try:
        assert worker.submit(job('first'))
        assert entered.wait(1.)
        assert worker.submit(job('replaced'))
        assert worker.submit(job('last'))
        release.set()
        wait_for(lambda: worker.published == 2)
        assert calls == ['first', 'last']
        assert len(set(owners)) == 1
        assert owners[0] != threading.get_ident()
        result = worker.read(('map', 1))
        assert result['proposal_id'] == 'last'
        assert result['expires_monotonic_s'] <= result['completed_monotonic_s']+2.
    finally:
        release.set()
        receipt = worker.close(time.monotonic()+2.)
    assert closed == [owners[0]]
    assert receipt['clean_exit'] and receipt['replaced_pending'] == 1


@pytest.mark.parametrize('bad', [
    {'action': {}}, {'feasible': True}, {'full_execution_s': 0.}, {'gain': float('nan')},
])
def test_invalid_or_executable_result_never_becomes_a_proposal(bad):
    worker = GoalWorker(lambda _: {'goals': [bad]})
    try:
        worker.submit(job('invalid'))
        wait_for(lambda: worker.failed == 1)
        assert worker.read(('map', 1)) is None
    finally:
        receipt = worker.close(time.monotonic()+2.)
    assert receipt['published'] == 0


def test_original_computation_deadline_is_not_reset_at_consumption():
    clock = [10.]
    def compute(_):
        clock[0] = 12.
        return {'goals': []}
    worker = GoalWorker(compute, clock=lambda: clock[0])
    worker.submit(job('late', now=10.))
    wait_for(lambda: worker.failed == 1)
    assert worker.read(('map', 1)) is None
    worker.close(14.)
    assert worker.last_failure['type'] == 'TimeoutError'


def test_stop_during_compute_prevents_late_publication():
    entered, release = threading.Event(), threading.Event()
    def compute(_):
        entered.set()
        assert release.wait(1.)
        return {'goals': []}
    worker = GoalWorker(compute)
    worker.submit(job('in-flight'))
    assert entered.wait(1.)
    worker.stop_admission()
    assert not worker.submit(job('after-stop'))
    release.set()
    receipt = worker.close(time.monotonic()+2.)
    assert receipt['published'] == 0


def test_duplicate_input_does_not_renew_expired_goal():
    clock = [10.]
    worker = GoalWorker(lambda _: {'goals': []}, clock=lambda: clock[0])
    original = job('same', now=10.)
    worker.submit(original)
    wait_for(lambda: worker.published == 1)
    clock[0] = 12.
    assert worker.read(('map', 1)) is None
    # A reread/re-submit of the same source must not mint a new completion.
    assert not worker.submit(job('same', now=12.))
    assert worker.published == 1
    worker.close(14.)


def test_job_cannot_grant_more_than_the_maximum_goal_job_deadline():
    ProposalJob('x', ('map', 1), ('input', 1), 1., 6., 9., {})  # goal_job_deadline_s 5
    with pytest.raises(ValueError):
        ProposalJob('x', ('map', 1), ('input', 1), 1., 9.01, 20., {})


def test_unqualified_new_input_preserves_a_still_valid_proposal():
    def compute(value):
        return dict(goals=[{'gain': 1.}], qualification={'admitted': value.job_id == 'valid'})
    finalized = []
    worker = GoalWorker(compute, finalize=lambda value, accepted: finalized.append((value.job_id, accepted)))
    try:
        worker.submit(job('valid'))
        wait_for(lambda: worker.published == 1)
        worker.submit(job('stale'))
        wait_for(lambda: worker.abstained == 1 and len(finalized) == 2)
        assert worker.read(('map', 1))['proposal_id'] == 'valid'
        assert finalized == [('valid', True), ('stale', False)]
    finally:
        worker.close(time.monotonic()+2.)


def test_publication_rejection_rolls_back_provisional_policy():
    clock = [10.]
    state = {'consumed': 0}
    def compute(_):
        state['consumed'] = 1
        clock[0] = 12.
        return {'goals': []}
    finalized = []
    def finalize(value, accepted):
        finalized.append(accepted)
        if not accepted:
            state['consumed'] = 0
    worker = GoalWorker(compute, finalize=finalize, clock=lambda: clock[0])
    worker.submit(job('late', now=10.))
    wait_for(lambda: worker.failed == 1 and finalized)
    assert finalized == [False] and state['consumed'] == 0
    assert worker.read(('map', 1)) is None
    worker.close(14.)


def test_owner_cleanup_failure_is_not_a_clean_shutdown():
    def broken_close():
        raise RuntimeError('injected owner close failure')
    worker = GoalWorker(lambda _: {'goals': []}, close_owner=broken_close)
    worker.submit(job('valid'))
    wait_for(lambda: worker.published == 1)
    with pytest.raises(RuntimeError, match='injected owner close failure'):
        worker.close(time.monotonic()+2.)
    assert worker.close_failure['type'] == 'RuntimeError'


def map_identity(revision=10):
    return ('episode', 'estimator', 3, revision, f'{revision:064x}', f'{revision+1:064x}', 'a'*64)


def test_historical_read_keeps_original_identity_expiry_and_independent_payload():
    old, current = map_identity(), map_identity(11)
    batch = GoalSet('g', old, ('input', 1), 8., 9., 11.,
        json.dumps(dict(goals=[dict(gain=1)], dependency_identity=old, expires_monotonic_s=11)).encode())
    assert batch.read(current, 9.) is None
    first = batch.read(current, 9., map_policy='historical_score_v1')
    first['dependency_identity'][0] = 'changed'; first['goals'][0]['gain'] = 99
    again = batch.read(current, 10.99, map_policy='historical_score_v1')
    assert again['dependency_identity'] == list(old) and again['goals'][0]['gain'] == 1
    assert again['expires_monotonic_s'] == batch.expires_monotonic_s == 11.
    assert batch.read(current, 11., map_policy='historical_score_v1') is None
    assert batch.read(current, 8.99, map_policy='historical_score_v1') is None
    assert goal_identity_compatible(old, old, map_policy='historical_score_v1')


@pytest.mark.parametrize('field,value', [(0,'other-episode'),(1,'other-estimator'),(2,4),(6,'b'*64),
    (3,9),(3,True),(4,'bad-sha')])
def test_historical_read_cannot_cross_basis_future_or_malformed_identity(field, value):
    current = list(map_identity(11)); current[field] = value
    assert not goal_identity_compatible(map_identity(), current, map_policy='historical_score_v1')


@pytest.mark.parametrize('field', [4,5])
def test_same_revision_different_content_is_immutable_conflict(field):
    current = list(map_identity()); current[field] = 'f'*64
    assert not goal_identity_compatible(map_identity(), current, map_policy='historical_score_v1')


def test_historical_worker_read_changes_only_completed_consumer_eligibility():
    clock = [10.]; old, current = map_identity(), map_identity(11)
    worker = GoalWorker(lambda _: {'goals': []}, clock=lambda: clock[0])
    try:
        worker.submit(job('old-map', identity=old, now=10.))
        wait_for(lambda: worker.published == 1)
        assert worker.read(current) is None
        result = worker.read(current, map_policy='historical_score_v1')
        assert result['dependency_identity'] == list(old)
        assert result['completed_monotonic_s'] == 10. and result['expires_monotonic_s'] == 12.
        clock[0] = 12.
        assert worker.read(current, map_policy='historical_score_v1') is None
        assert worker.submitted == worker.published == 1
    finally:
        worker.close(14.)


def test_unknown_policy_and_incomplete_historical_identity_do_not_relax_exact_mode():
    with pytest.raises(ValueError, match='unknown goal map policy'):
        goal_identity_compatible(map_identity(), map_identity(11), map_policy='typo')
    assert not goal_identity_compatible(('map',1), ('map',2), map_policy='historical_score_v1')


@pytest.mark.parametrize('lifetime',[True,False,None,'8',float('nan'),float('inf'),-float('inf'),1.999,8.001,0,-2,10**1000])
def test_score_lifetime_rejects_invalid_or_out_of_bounds_values(lifetime):
    with pytest.raises(ValueError,match='goal_score_lifetime_s'):
        GoalWorker(lambda _: {'goals': []},goal_score_lifetime_s=lifetime)


@pytest.mark.parametrize('explicit',[False,True])
def test_default_score_lifetime_preserves_payload_events_and_original_timestamps(explicit):
    clock=[10.];events=[];kwargs={'goal_score_lifetime_s':2.} if explicit else {}
    worker=GoalWorker(lambda _: {'goals': []},clock=lambda:clock[0],record=events.append,**kwargs)
    try:
        assert type(worker.goal_score_lifetime_s) is float and worker.goal_score_lifetime_s==2.
        worker.submit(job('default-score',now=10.));wait_for(lambda:worker.published==1)
        wait_for(lambda:any(e['event']=='goal_proposal_end' for e in events))
        result=worker.read(('map',1))
        assert 'goal_score_lifetime_s' not in result
        assert all('goal_score_lifetime_s' not in e for e in events)
        assert result['completed_monotonic_s']==10. and result['expires_monotonic_s']==12.
        clock[0]=11.9;assert worker.read(('map',1))['expires_monotonic_s']==12.
        clock[0]=12.;assert worker.read(('map',1)) is None
    finally:worker.close(14.)


def test_extended_score_lifetime_does_not_renew_or_extend_job_computation_deadline():
    clock=[10.];events=[]
    def compute(value):
        assert value.created_monotonic_s==10. and value.deadline_monotonic_s==12.
        clock[0]=11.;return {'goals': []}
    worker=GoalWorker(compute,clock=lambda:clock[0],record=events.append,goal_score_lifetime_s=8)
    try:
        assert type(worker.goal_score_lifetime_s) is float
        worker.submit(job('extended-score',now=10.));wait_for(lambda:worker.published==1)
        wait_for(lambda:any(e['event']=='goal_proposal_end' for e in events))
        value=worker.read(('map',1));assert value['completed_monotonic_s']==11. and value['expires_monotonic_s']==19.
        assert value['goal_score_lifetime_s']==8.
        end=next(e for e in events if e['event']=='goal_proposal_end')
        assert end['goal_score_lifetime_s']==8. and end['completed_monotonic_s']==11. and end['expires_monotonic_s']==19.
        clock[0]=18.99;assert worker.read(('map',1))['expires_monotonic_s']==19.
        assert worker.completed.created_monotonic_s==10.
        clock[0]=19.;assert worker.read(('map',1)) is None
        with pytest.raises(ValueError,match='bounded goal'):
            ProposalJob('still-bounded',('map',1),('input',1),10.,19.,30.,{})
    finally:worker.close(21.)


def test_extended_score_lifetime_is_capped_by_original_episode_deadline():
    clock=[10.]
    def compute(_):clock[0]=11.;return {'goals': []}
    worker=GoalWorker(compute,clock=lambda:clock[0],goal_score_lifetime_s=8.)
    try:
        worker.submit(ProposalJob('episode-cap',('map',1),('input',1),10.,12.,14.,{}));wait_for(lambda:worker.published==1)
        assert worker.read(('map',1))['expires_monotonic_s']==14.
        clock[0]=14.;assert worker.read(('map',1)) is None
    finally:worker.close(16.)


def test_extended_score_lifetime_never_rescues_late_computation():
    clock=[10.];events=[]
    def compute(_):clock[0]=13.;return {'goals': []}
    worker=GoalWorker(compute,clock=lambda:clock[0],record=events.append,goal_score_lifetime_s=8.)
    try:
        worker.submit(job('late-compute',now=10.));wait_for(lambda:worker.failed==1)
        wait_for(lambda:any(e['event']=='goal_proposal_end' for e in events))
        assert worker.published==0 and worker.completed is None
        assert worker.read(('map',1)) is None
        end=next(e for e in events if e['event']=='goal_proposal_end')
        assert end['success'] is False and end['goal_score_lifetime_s']==8.
    finally:worker.close(15.)
