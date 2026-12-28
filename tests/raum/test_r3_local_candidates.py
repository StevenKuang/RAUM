"""CPU contracts for real local pool sampling and bounded goal handoff."""
import copy

import numpy as np
import pytest

from raum.planning import room_planner as room
from raum.planning.goal_actions import GoalActionPlanner
from recipes import WORKING_RECIPE


def nav_pool(monkeypatch):
    # A supported corridor, one blocked cell, one disconnected free cell and
    # one reachable but unsupported column. No synthetic obstacle clearing.
    free=[(i,0,1) for i in range(6)]+[(0,1,1),(0,3,1),(0,-1,1)]
    floors=[(i,0,-1) for i in range(6)]+[(0,1,-1),(0,3,-1)]
    keys=free+floors;lookup={key:i for i,key in enumerate(keys)}
    margin=np.array([key in free and key!=(0,1,1) for key in keys])
    occupied=np.array([key in floors for key in keys])
    numeric=np.array(keys);centers=(numeric+.5)*.5
    graph={key:None for key in keys}
    def neighbors(graph,key,lookup):
        return [tuple(np.add(key,offset)) for offset in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
                if tuple(np.add(key,offset)) in lookup]
    nav=dict(keys=keys,keys_numeric=numeric,lookup=lookup,graph=graph,centers=centers,
             margin=margin,occupied_all=occupied,robot_space=None,origin=np.zeros(3),size=np.full(3,.5),
             neighbor_parser=neighbors)
    topology=dict(regions=[dict(region_id='A',cells=free)],current_region_id='A')
    current=np.eye(4);current[:3,3]=centers[lookup[(0,0,1)]]
    # Room segmentation is outside this sampler contract; BFS/support/margin
    # and radius filtering execute the maintained implementation unchanged.
    monkeypatch.setattr(room,'segment_rooms',lambda *a:(np.ones(len(keys),int),dict(room_count=1)))
    monkeypatch.setattr(room,'room_floor_ceiling',lambda *a:(0.,2.5))
    monkeypatch.setattr(room,'_dump_navigation',lambda *a:None)
    return nav,topology,current


def test_local_pool_obeys_actual_connectivity_support_margin_and_radius(monkeypatch):
    nav,topology,current=nav_pool(monkeypatch)
    slate=room.r3con_local_proposals(nav,topology,current,np.random.default_rng(7))
    allowed={(i,0,1) for i in range(5)}
    assert len(slate['rows'])==50 and slate['sampling']['eligible_count']==5
    assert all(tuple(row['voxel_key']) in allowed for row in slate['rows'])
    assert all(np.linalg.norm(np.asarray(row['xyz'])-current[:3,3])<=2. for row in slate['rows'])
    assert len({row['position_id'] for row in slate['rows']})==50
    assert len({row['row_id'] for row in slate['rows']})==50


def test_one_eligible_cell_is_sampled_50_times_not_deduplicated(monkeypatch):
    nav,topology,current=nav_pool(monkeypatch)
    nav['margin'][:]=False;nav['margin'][nav['lookup'][(1,0,1)]]=True
    nav['robot_space']=np.zeros(len(nav['keys']),bool);nav['robot_space'][nav['lookup'][(0,0,1)]]=True
    slate=room.r3con_local_proposals(nav,topology,current,np.random.default_rng(1))
    assert len(slate['rows'])==50
    assert slate['sampling']['unique_count']==1 and slate['sampling']['duplicate_count']==49
    assert {tuple(row['voxel_key']) for row in slate['rows']}=={(1,0,1)}


def test_empty_supported_pool_never_fabricates_positions(monkeypatch):
    nav,topology,current=nav_pool(monkeypatch);nav['margin'][:]=False
    slate=room.r3con_local_proposals(nav,topology,current,np.random.default_rng(1))
    assert slate['rows']==[] and slate['sampling']['sampled_count']==0


def test_legacy_default_and_nonglobal_combination_remain_explicit(monkeypatch):
    assert GoalActionPlanner().goal_proposals=='farthest_v1'
    with pytest.raises(ValueError,match='global'):
        GoalActionPlanner(goal_proposals='r3con_local50_v1',goal_candidates='room')


def load_helpers(filename,name):
    import importlib.util
    from pathlib import Path
    path=Path(__file__).with_name(filename)
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def test_real_native_adapter_accepts_all_50_and_actual_catalog_ranks_before_top48(monkeypatch):
    from types import SimpleNamespace
    nav,topology,current=nav_pool(monkeypatch)
    slate=room.r3con_local_proposals(nav,topology,current,np.random.default_rng(2))
    positions=np.repeat(np.eye(4)[None],50,axis=0)
    positions[:,:3,3]=[row['xyz'] for row in slate['rows']]
    seen=[]
    def opaque_native_queries(poses):
        # Renderer boundary is CPU-injected; each slot, including duplicates,
        # actually reaches the adapter and receives a distinct opaque utility.
        records=[];utilities=[]
        for slot,p in enumerate(poses):
            seen.append(p.detach().numpy().copy());records.append({'slot':slot});utilities.append(float(slot+1))
        return records,dict(utility=np.array(utilities))
    records,output=room.NativeBoundary().query(SimpleNamespace(query_positions=opaque_native_queries),positions)
    assert len(seen)==len(records)==50 and np.allclose(np.array(seen),positions)
    h=load_helpers('test_goal_actions.py','local50_goal_helpers');planner=h.owner()
    planner.goal_candidates='global';planner.goal_proposals='r3con_local50_v1'
    def bind(*args,**kwargs):planner._goal_stage_context=dict(_effective_deadline_monotonic_s=1e12)
    monkeypatch.setattr(planner,'_bind_stage',bind)
    rows=[]
    for slot,utility in enumerate(output['utility']):
        row=h.proposal(gain=float(utility),index=slot)
        target=np.eye(4);target[:3,3]=positions[slot,:3,3]
        row['target_pose_c2w_cv']=target.tolist();rows.append(row)
    # Native scoring is opaque; exercise real goal_catalog rank/handoff logic
    # on its full 50-row receipt, not a pre-ranked or pre-truncated result.
    monkeypatch.setattr(planner,'_catalog_impl',lambda **kwargs:(dict(
        qualification=dict(admitted=True),goals=copy.deepcopy(rows),native_query_count=len(records),
        room_choice=dict(receipt={})),{},{}))
    receipt,_,_=planner.goal_catalog(None,SimpleNamespace(gravity_transform=np.eye(4)),{},None,1.,
                                    dict(dependency_identity=['episode','map',1]))
    assert len(receipt['goals'])==48
    assert [row['gain'] for row in receipt['goals']]==list(map(float,range(50,2,-1)))
    handoff=receipt['candidate_handoff']
    assert (handoff['internal_count'],handoff['queried_positions'],handoff['published_count'],handoff['omitted_count'])==(50,50,48,2)
    assert [row['gain'] for row in handoff['omitted_rows']]==[2.,1.]
    assert receipt['proposal_grants_action_authority'] is False
    assert all(not ({'action','feasible','full_execution_s','native_path_se3'} & row.keys()) for row in receipt['goals'])


def test_original_worker_rejects_49_row_handoff_without_capacity_expansion():
    import time
    from raum.planning.goal_protocol import GoalWorker
    h=load_helpers('test_goal_protocol.py','local50_worker_helpers')
    worker=GoalWorker(lambda _:{'goals':[{'gain':1.} for _ in range(49)]})
    try:
        worker.submit(h.job('over-cap'))
        h.wait_for(lambda:worker.failed==1)
        assert worker.published==0 and worker.read(('map',1)) is None
        assert 'capacity' in worker.last_failure['message']
    finally:worker.close(time.monotonic()+2.)


def test_legacy_position_default_stays_12_and_returns_original_contract(monkeypatch):
    import inspect
    nav,topology,current=nav_pool(monkeypatch)
    assert inspect.signature(room.global_proposals).parameters['count'].default==12
    default=room.global_proposals(nav,topology,current)
    explicit=room.global_proposals(nav,topology,current,count=12)
    assert default==explicit and len(default['rows'])<=12 and 'sampling' not in default


@pytest.mark.parametrize('override',[dict(goal_candidates='room'),dict(goal_production_policy='rpc_v1')])
def test_actual_agent_rejects_unsupported_local50_combinations(tmp_path,override):
    import yaml
    from pathlib import Path
    from raum.agent import build
    root=Path(__file__).resolve().parents[2]
    options=yaml.safe_load((root/WORKING_RECIPE).read_text())['method_options']
    options.update(output_dir=str(tmp_path/'agent'),episode_id='episode',goal_proposals='r3con_local50_v1',
                   goal_candidates='global',goal_production_policy='ready_state_v1')
    options.update(override)
    with pytest.raises(ValueError,match='global|ready_state'):build(options)


def test_actual_agent_names_explicit_global_ready_variant_without_starting_native(tmp_path):
    import yaml
    from pathlib import Path
    from raum.agent import build
    root=Path(__file__).resolve().parents[2]
    options=yaml.safe_load((root/WORKING_RECIPE).read_text())['method_options']
    options.update(output_dir=str(tmp_path/'agent'),episode_id='episode',goal_proposals='r3con_local50_v1',
                   goal_candidates='global',goal_production_policy='ready_state_v1')
    agent=build(options)
    try:
        assert agent.goal_proposals=='r3con_local50_v1' and not agent.started
        assert 'r3con_local50_v1' in agent.info().name
        worker=agent._goal_worker  # in-process thread or goal process, neither started
        assert getattr(worker,'thread',None) is None and getattr(worker,'process',None) is None
    finally:agent.close_streaming();agent.close_planning()
