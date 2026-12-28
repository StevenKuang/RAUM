"""CPU refusal-memory contracts: immutable evidence and real owner/admission boundaries."""
import copy

import numpy as np
import pytest

from raum.planning.goal_refusals import make_basis,make_refusal_record,filter_refused_goals
from recipes import WORKING_RECIPE


def pose(x=0.,y=0.,z=0.):
    value=np.eye(4);value[:3,3]=[x,y,z];return value


def basis(episode='episode',estimator='estimator',generation=1,gravity=None):
    return make_basis(episode,estimator,generation,np.eye(4) if gravity is None else gravity)


def goal(name,x):return dict(goal_id=name,target_pose_c2w_cv=pose(x).tolist())


def record():
    return make_refusal_record(basis(),pose(),pose(2.),
        dict(anchor_id='sensor-10',reference_time_s=1.,state_ref=None),
        ['episode','map-sha',1],1.)


def test_refusal_withholds_new_and_committed_before_route_limit_without_mutation():
    candidates=[goal('refused',2.1),goal('fresh',4.)];committed=goal('committed',2.2)
    before=copy.deepcopy((candidates,committed));records=(record(),);serialized=records[0]
    assert isinstance(serialized,bytes)
    fresh,kept,receipt=filter_refused_goals(candidates,committed,records,basis(),pose(),2.)
    assert [g['goal_id'] for g in fresh]==['fresh'] and kept is None
    assert (candidates,committed)==before and records==(serialized,)


def test_all_withheld_remains_empty_not_restored_as_fallback():
    fresh,committed,_=filter_refused_goals([goal('a',2.1)],goal('b',2.2),
        (record(),),basis(),pose(),2.)
    assert fresh==[] and committed is None


@pytest.mark.parametrize('change',['episode','estimator','gauge','gravity','new_start','expired'])
def test_refusal_inapplicable_after_basis_start_or_ttl_change(change):
    kwargs={};current=pose();now=2.
    if change=='episode':kwargs['episode']='another'
    elif change=='estimator':kwargs['estimator']='another'
    elif change=='gauge':kwargs['generation']=2
    elif change=='gravity':
        gravity=np.eye(4);gravity[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];kwargs['gravity']=gravity
    elif change=='new_start':current=pose(.501)
    elif change=='expired':now=16.1
    fresh,_,_=filter_refused_goals([goal('retry',2.)],None,(record(),),basis(**kwargs),current,now)
    assert len(fresh)==1


def test_fixed_distance_and_time_bounds_without_new_obstacle_evidence():
    candidates=[goal('inside',2.399),goal('outside',2.401)]
    fresh,_,_=filter_refused_goals(candidates,None,(record(),),basis(),pose(.499),15.9)
    assert [g['goal_id'] for g in fresh]==['outside']


def test_empty_snapshot_preserves_disabled_candidate_population():
    candidates=[goal('a',2.),goal('b',3.)];committed=goal('c',4.)
    fresh,kept,_=filter_refused_goals(candidates,committed,(),basis(),pose(),2.)
    assert fresh==candidates and kept==committed


def test_invalid_basis_is_not_spatial_evidence():
    assert make_basis(None,'estimator',1,np.eye(4)) is None
    bad=np.eye(4);bad[0,0]=np.nan
    assert make_basis('episode','estimator',1,bad) is None
    fresh,_,_=filter_refused_goals([goal('a',2.)],None,(record(),),None,pose(),2.)
    assert len(fresh)==1


@pytest.fixture
def agent(tmp_path,request):
    import yaml
    from pathlib import Path
    from raum.agent import build
    root=Path(__file__).resolve().parents[2]
    options=yaml.safe_load((root/WORKING_RECIPE).read_text())['method_options']
    options.update(output_dir=str(tmp_path/'agent'),episode_id='episode',
                   goal_refusal_memory='recent_refusal_v1')
    if hasattr(request,'param') and request.param is None:
        options.pop('goal_refusal_memory',None)
    value=build(options)
    try:yield value
    finally:
        value.close_streaming();value.close_planning()


def issued(agent,request='request'):
    source=dict(anchor_id='sensor-10',reference_time_s=1.,state_ref=None)
    metadata=dict(basis=list(basis()),start_pose=pose().tolist(),target_pose=pose(2.).tolist(),
                  dependency_identity=['episode','map-sha',1],source_ref=copy.deepcopy(source))
    agent._room_issued[request]=dict(request=dict(submitted_monotonic_s=101.),row=dict(
        refusal_memory_basis=metadata,region_id='A'),source_ref=source,terminal=False,
        accepted=False,started=False,command_id=None)
    return dict(feedback_id=agent.last_feedback_id+1,event='command_rejected',request_id=request,
                command_id='command-'+request,source_ref=copy.deepcopy(source),episode_time_s=2.,
                reason='collision_proposal_refused')


@pytest.mark.parametrize('agent',[None],indirect=True)
def test_default_none_keeps_authenticated_refusal_behavior_without_memory(agent):
    assert agent.goal_refusal_memory=='none' and '-refusal_' not in agent.info().name
    feedback=issued(agent);agent.on_action_feedback(feedback)
    assert agent._room_issued['request']['terminal'] is True
    assert agent._goal_refusals==()


def test_malformed_record_cannot_become_spatial_evidence_or_crash():
    import json
    valid=json.loads(record());bad=copy.deepcopy(valid);bad['target_pose']=[[0]]
    malformed=json.dumps(bad).encode()
    fresh,committed,_=filter_refused_goals([goal('a',2.)],goal('b',2.1),
        (b'not JSON',malformed),basis(),pose(),2.)
    assert len(fresh)==1 and committed is not None


@pytest.fixture
def admission_helpers():
    # Reuse the existing compact injected native graph; exercise the real
    # admission routine instead of rebuilding its geometry/safety algorithm.
    import importlib.util
    from pathlib import Path
    path=Path(__file__).with_name('test_goal_actions.py')
    spec=importlib.util.spec_from_file_location('refusal_admission_helpers',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def setup_refused_admission(monkeypatch,helper):
    import json
    from types import SimpleNamespace
    value,calls,request=helper.admission_fixture(monkeypatch)
    value.goal_refusal_memory='recent_refusal_v1';value.goal_candidates='global'
    request['episode_id']='episode'
    snapshot=SimpleNamespace(metadata=dict(estimator_instance_id='estimator',estimator_gauge_generation=3))
    b=make_basis('episode','estimator',3,np.eye(4))
    value._goal_refusal_records=(make_refusal_record(b,helper.target(.9),helper.target(),
        dict(anchor_id='sensor-new',reference_time_s=1.,state_ref=None),request['dependency_identity'],1.),)
    return value,calls,request,snapshot


def test_actual_admission_all_withheld_does_not_append_committed_or_route(monkeypatch,admission_helpers):
    h=admission_helpers;value,calls,request,snapshot=setup_refused_admission(monkeypatch,h)
    batch=h.batch();value._committed_goal=copy.deepcopy(batch['goals'][0])
    value._committed_goal['goal_id']='old-committed'
    receipt,_,_=value.admit_goals(snapshot,value._evidence,{},None,1.1,request,batch)
    assert receipt['room_choice']['selected_row'] is None
    assert receipt['rows']==[] and calls.count('path')==0
    assert receipt['goal_refusal_memory']['committed_withheld']
    assert value._committed_goal is None


def test_actual_admission_filters_before_candidate_limit_and_carries_original_metadata(monkeypatch,admission_helpers):
    h=admission_helpers;value,calls,request,snapshot=setup_refused_admission(monkeypatch,h)
    raw=[h.proposal(gain=10.-i,index=i) for i in range(4)]
    raw[-1]['target_pose_c2w_cv']=h.target(2.5).tolist()
    batch=h.batch(raw);before=copy.deepcopy(batch)
    receipt,_,_=value.admit_goals(snapshot,value._evidence,{},None,1.1,request,batch)
    assert receipt['room_choice']['selected_row'] is not None
    assert receipt['goal_refusal_memory']['withheld']==3
    selected=next(r for r in receipt['rows'] if int(r['row_id'])==receipt['room_choice']['selected_row'])
    metadata=selected['refusal_memory_basis']
    assert metadata['target_pose']==h.target(2.5).tolist()
    assert metadata['source_ref']['anchor_id']==request['anchor_id']
    assert metadata['start_pose']==h.target(.9).tolist()
    assert batch==before
