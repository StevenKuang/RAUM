"""Actual policy-owner boundaries for the additive estimated-frame workspace prior."""
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.agent import build
from raum.policy import goal_actions as policy
from raum.policy.goal_process import ChildGoalOwner, map_kwargs_digest
from raum.policy.joint import RaumJointAgent
from raum.planning.operational_volume import normalize_planning_volume
from recipes import WORKING_RECIPE

ROOT=Path(__file__).resolve().parents[2]
CUSTOM=[[-20.,-15.,-6.],[20.,15.,6.]]


@pytest.fixture(params=[None,CUSTOM])
def agent(tmp_path,request):
    options=yaml.safe_load((ROOT/WORKING_RECIPE).read_text())['method_options']
    options.update(output_dir=str(tmp_path/'agent'),episode_id='episode')
    options.pop('planning_volume_m',None)  # the recipe's volume; None tests the built-in default
    options['admission_owner']='host_v1'  # child goal options as with planner_process_v1 (test_planner_admission.py)
    if request.param is not None:options['planning_volume_m']=copy.deepcopy(request.param)
    value=build(options)
    try:yield value
    finally:value.close_streaming();value.close_planning()


def test_actual_fast_slow_owners_and_info_keep_default_payload_absent(agent,monkeypatch):
    custom=agent.planning_volume_m==CUSTOM
    assert ('planning_volume_m' in agent.config)==custom
    assert ('planning_volume_v1' in agent.info().name)==custom
    assert ('explicit_estimated_gravity_frame_planning_volume_m' in agent.info().required_priors)==custom
    seen=[]
    class Boundary(Exception):pass
    def constructor(**kwargs):seen.append(kwargs);raise Boundary
    monkeypatch.setattr(agent,'room_planner_type',constructor)
    with pytest.raises(Boundary):agent.planner_class()
    agent.planner=SimpleNamespace(speed=.35,yaw_rate=.5,pitch_rate=.5,close=lambda:None)
    monkeypatch.setattr(policy,'GoalActionPlanner',constructor)
    job=SimpleNamespace(payload=dict(snapshot=None,evidence=None,accepted={},local_observation=None,context={},pin=None))
    with pytest.raises(Boundary):agent._compute_goal_job(job)
    assert len(seen)==2
    for kwargs in seen:
        assert ('planning_volume_m' in kwargs)==custom
        assert normalize_planning_volume(kwargs.get('planning_volume_m'))==agent.planning_volume_m


def test_room_current_pose_and_unified_entry_names_keep_one_identity(agent):
    from raum.policy.room import RaumRoomAgent
    from raum.policy.current_pose import RaumCurrentPoseAgent, NAME as CURRENT_NAME
    from raum.policy.unified import RaumUnifiedAgent, NAME as UNIFIED_NAME
    custom=agent.planning_volume_m==CUSTOM
    for cls in (RaumRoomAgent,RaumCurrentPoseAgent,RaumUnifiedAgent):
        info=cls.info(agent)
        assert info.name.count('-planning_volume_v1')==int(custom)
        assert ('explicit_estimated_gravity_frame_planning_volume_m' in info.required_priors)==custom
    if not custom:
        assert RaumCurrentPoseAgent.info(agent).name==CURRENT_NAME+'-'+agent.config['bootstrap_policy']
        assert RaumUnifiedAgent.info(agent).name==UNIFIED_NAME+'-'+agent.config['bootstrap_policy']


def test_child_init_and_actual_setup_restore_volume_before_grid(agent,monkeypatch):
    captured=[];original=agent._goal_worker
    agent._goal_worker=SimpleNamespace(start=lambda init,**kwargs:(captured.append(init) or 12345))
    try:agent._start_goal_process()
    finally:agent._goal_worker=original
    init=copy.deepcopy(captured[0]);custom=agent.planning_volume_m==CUSTOM
    assert ('planning_volume_m' in init['goal_options'])==custom
    init['config']['device']='cpu';owner=ChildGoalOwner(out=None)
    class GridBoundary(Exception):pass
    def grid_boundary(root):raise GridBoundary
    monkeypatch.setattr(owner,'_prepare_declared_grid',grid_boundary)
    before=list(sys.path)
    try:
        with pytest.raises(GridBoundary):owner.setup(init)
        assert owner.planning_volume_m==agent.planning_volume_m
        assert owner._planning_volume_options()==agent._planning_volume_options()
    finally:
        sys.path[:]=before
        if owner._journal is not None:owner._journal.close()


def test_real_declared_grid_receives_same_volume(agent,monkeypatch):
    import threading
    from raum.planning import grid_setup
    agent.planner_owner=threading.get_ident()
    captured=[]
    class PrimeBoundary(Exception):pass
    def prime(cache,volume,resolution):captured.append(volume);raise PrimeBoundary
    monkeypatch.setattr(grid_setup,'prime_declared_grid',prime)
    with pytest.raises(PrimeBoundary):agent._prepare_declared_grid(agent.config['repo_root'])
    assert captured==[agent.planning_volume_m]


def test_three_real_map_constructor_boundaries_use_same_volume():
    # Execute only the real construction statements; native setup is outside this CPU contract.
    for path in ['joint.py','unified.py','goal_process.py']:
        tree=ast.parse((ROOT/'src/raum/policy'/path).read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='maps' for t in n.targets) and isinstance(n.value,ast.Call) and any(k.arg=='volume' for k in n.value.keywords))
        for volume in [None,CUSTOM]:
            expected=normalize_planning_volume(volume);seen=[]
            def constructor(**kwargs):seen.append(kwargs);return SimpleNamespace(_kwargs=kwargs)
            owner=SimpleNamespace(config=dict(repo_root='unused',device='cpu',variant='neutral'),planning_volume_m=expected,
                                  maps_class=constructor,prepared_graph_key_table=None,_planning_map_options=lambda:{},_record=lambda r:None)
            scope=dict(self=owner,normalize_planning_volume=normalize_planning_volume,map_options={},init={'map_options':{}},GaussianRoomMap=constructor)
            exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),scope)
            assert seen[0]['volume']==expected
            different=dict(seen[0],volume=np.array(expected)+1)
            assert map_kwargs_digest(seen[0])!=map_kwargs_digest(different)


@pytest.mark.parametrize('volume',[CUSTOM,[[0,0,0],[0,1,1]],[[0,0,float('nan')],[1,1,2]],[[True,0,0],[2,2,2]]])
def test_plain_joint_rejects_before_initialization(tmp_path,volume):
    output=tmp_path/'must-not-exist'
    with pytest.raises((ValueError,TypeError)):
        RaumJointAgent(planning_volume_m=volume,output_dir=str(output))
    assert not output.exists()


def test_child_malformed_volume_rejected_before_filesystem(tmp_path):
    output=tmp_path/'must-not-exist';owner=ChildGoalOwner(out=None)
    with pytest.raises(ValueError):owner.setup(dict(config={},goal_options={'planning_volume_m':[[0,0,0],[0,1,1]]},output_dir=str(output)))
    assert not output.exists()


def test_actual_child_context_guard_refuses_volume_mismatch():
    tree=ast.parse((ROOT/'src/raum/policy/goal_process.py').read_text())
    guard=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='actual != expected')
    code=compile(ast.Module(body=[guard],type_ignores=[]),'goal_process.py','exec')
    expected=map_kwargs_digest(dict(volume=normalize_planning_volume(None)))
    exec(code,dict(actual=expected,expected=expected))
    with pytest.raises(ValueError,match='map options differ'):
        exec(code,dict(actual=map_kwargs_digest(dict(volume=CUSTOM)),expected=expected))
