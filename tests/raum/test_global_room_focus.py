"""CPU scoring and real planner-owner option boundaries for global room focus."""
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from raum.planning import room_planner as room
from raum.planning.goal_actions import GoalActionPlanner,ranked_goals
from raum.policy import goal_actions as policy
from recipes import WORKING_RECIPE

ROOT=Path(__file__).resolve().parents[2]


def score_row(focus,in_room,utility,index):
    pose=np.eye(4);pose[0,3]=index+1.
    gain,multiplier=room.global_goal_gain(utility,0.,in_room,False,focus)
    return dict(position_id=index,heading_id=0,target_pose_c2w_cv=pose.tolist(),priority_class='static',
                region_id='A' if in_room else 'B',gain=gain),multiplier


def test_same_candidate_heading_native_gains_flip_cross_room_ranking_only_by_factor():
    legacy=[];uniform=[]
    for index,(current,utility) in enumerate([(True,2.),(False,6.)]):
        old,old_multiplier=score_row('legacy5_v1',current,utility,index)
        new,new_multiplier=score_row('uniform_v1',current,utility,index)
        assert {k:v for k,v in old.items() if k!='gain'}=={k:v for k,v in new.items() if k!='gain'}
        assert old_multiplier==(5. if current else 1.) and new_multiplier==1.
        legacy.append(old);uniform.append(new)
    assert ranked_goals(legacy,by_gain_only=True)[0]['position_id']==0
    assert ranked_goals(uniform,by_gain_only=True)[0]['position_id']==1


def test_map_driven_has_no_legacy_boost_and_actual_default_receipt_block_unchanged():
    assert room.global_goal_gain(2.,3.,True,True,'legacy5_v1')==(5.,1.)
    assert room.global_goal_gain(2.,3.,True,True,'uniform_v1')==(5.,1.)
    assert GoalActionPlanner().global_room_focus=='legacy5_v1'
    path=ROOT/'src/raum/planning/room_planner.py'
    tree=ast.parse(path.read_text())
    # Execute the real metadata/gain override block without a full native map.
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
              and "global_room_focus" in ast.unparse(n.test) and "uniform_v1" in ast.unparse(n.test))
    code=compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec')
    old=dict(gain=10.,position_id=0,heading_id=0,gain_semantics='r3con_panoramic_utility_room_focus')
    for focus in ['legacy5_v1','uniform_v1']:
        route=copy.deepcopy(old)
        scope=dict(self=SimpleNamespace(global_room_focus=focus),global_goals=True,route=route,
            utility=np.array([2.]),index=0,near=None,heading=0,proposal=dict(in_current_room=True),
            global_goal_gain=room.global_goal_gain,NEAR_WEIGHT=room.NEAR_WEIGHT)
        exec(code,scope)
        if focus=='legacy5_v1':assert route==old
        else:assert route['gain']==2. and route['room_gain_multiplier']==1. and route['raw_unfocused_utility']==2.


@pytest.fixture(params=['legacy5_v1','uniform_v1'])
def agent(tmp_path,request):
    from raum.agent import build
    options=yaml.safe_load((ROOT/WORKING_RECIPE).read_text())['method_options']
    options.update(output_dir=str(tmp_path/'agent'),episode_id='episode',goal_candidates='global')
    # Host admission: the child goal options are the same with planner_process_v1, whose own
    # payload (and the prepared planner it needs) test_planner_admission.py covers.
    options['admission_owner']='host_v1'
    if request.param!='legacy5_v1':options['global_room_focus']=request.param
    value=build(options)
    try:yield value
    finally:value.close_streaming();value.close_planning()


def test_actual_agent_info_fast_and_slow_constructor_delivery(agent,monkeypatch):
    focus=agent.global_room_focus
    assert ('room_focus_uniform_v1' in agent.info().name)==(focus=='uniform_v1')
    assert 'global_room_focus' not in agent.config  # never an estimator option
    seen=[]
    class BoundaryReached(Exception):pass
    def constructor(**kwargs):seen.append(kwargs);raise BoundaryReached
    monkeypatch.setattr(agent,'room_planner_type',constructor)
    with pytest.raises(BoundaryReached):agent.planner_class()
    agent.planner=SimpleNamespace(speed=.35,yaw_rate=.5,pitch_rate=.5,close=lambda:None)
    monkeypatch.setattr(policy,'GoalActionPlanner',constructor)
    job=SimpleNamespace(payload=dict(snapshot=None,evidence=None,accepted={},local_observation=None,context={},pin=None))
    with pytest.raises(BoundaryReached):agent._compute_goal_job(job)
    assert len(seen)==2
    for kwargs in seen:
        assert kwargs.get('global_room_focus','legacy5_v1')==focus
        if focus=='legacy5_v1':assert 'global_room_focus' not in kwargs


def test_optional_child_payload_and_real_child_owner_keep_focus(agent,monkeypatch):
    from raum.policy.goal_process import ChildGoalOwner
    captured=[];original=agent._goal_worker
    agent._goal_worker=SimpleNamespace(start=lambda init,**kwargs:(captured.append(init) or 12345))
    try:agent._start_goal_process()
    finally:agent._goal_worker=original
    init=captured[0];focus=agent.global_room_focus
    assert init['goal_options'].get('global_room_focus','legacy5_v1')==focus
    if focus=='legacy5_v1':assert 'global_room_focus' not in init['goal_options']
    # Actual child setup deserializes the option; stop at the declared native
    # grid boundary after its CPU probe, without importing/launching a renderer.
    init=copy.deepcopy(init);init['config']['device']='cpu';owner=ChildGoalOwner(out=None)
    class GridBoundary(Exception):pass
    def grid_boundary(root):raise GridBoundary
    monkeypatch.setattr(owner,'_prepare_declared_grid',grid_boundary)
    before=list(sys.path)
    try:
        with pytest.raises(GridBoundary):owner.setup(init)
        assert getattr(owner,'global_room_focus','legacy5_v1')==focus
        assert owner._compute_goal_job.__func__ is policy.RaumGoalActionAgent._compute_goal_job
    finally:
        sys.path[:]=before
        if owner._journal is not None:owner._journal.close()


def test_uniform_rejects_nonglobal_and_unknown_policies(tmp_path):
    from raum.agent import build
    with pytest.raises(ValueError,match='global'):
        GoalActionPlanner(global_room_focus='uniform_v1',goal_candidates='room')
    options=yaml.safe_load((ROOT/WORKING_RECIPE).read_text())['method_options']
    options.update(output_dir=str(tmp_path/'agent'),episode_id='episode',goal_candidates='room',global_room_focus='uniform_v1')
    with pytest.raises(ValueError,match='global'):build(options)
    with pytest.raises(ValueError,match='global_room_focus'):GoalActionPlanner(global_room_focus='guess')
