"""CPU owner/clock contracts. Composite handoff/attestation are stand-ins.

Local preparation uses the production CPU frontend-depth adapter; map kernels
and estimator byte authentication remain separate qualified boundaries.
"""
import copy
import hashlib
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.api import AgentAction
from raum.perception import current_pose
from raum.planning.gaussian_map import gauge_identity
from raum.planning.goal_protocol import GoalWorker
from raum.policy import goal_actions as production
from raum.policy.unified import RaumUnifiedAgent


class Pins:
    def __init__(self):
        self.values = {}
    def bind(self, publication, pin):
        self.values[publication['state_ref']['revision']] = pin
    def lookup(self, publication):
        return self.values.get(publication['state_ref']['revision'])
    def discard(self, publication):
        self.values.pop(publication['state_ref']['revision'], None)


class Maps:
    def __init__(self):
        self.offers = []
        self.completed = None
    def offer_composite(self, pin, **kwargs):
        self.offers.append(pin)
        return dict(reason='queued')
    def completed_context(self, pin):
        if self.completed and gauge_identity(self.completed[0]) == gauge_identity(pin.geometry_snapshot):
            return self.completed
    def bind_episode_deadline(self, deadline):
        self.deadline = deadline
    def update_composite(self, pin, deadline, *, offer):
        assert offer is False
        self.read_request = pin, deadline
        return {'read_only': True}


@pytest.fixture
def owner(monkeypatch):
    valid = lambda pin: isinstance(pin, SimpleNamespace) and getattr(pin, 'synthetic_authenticated', False)
    monkeypatch.setattr(current_pose, 'is_validated_composite', valid)
    monkeypatch.setattr(production, 'is_validated_composite', valid)
    agent = object.__new__(production.RaumGoalActionAgent)
    now = time.monotonic()
    agent.config = dict(episode_id='episode', gaussian_surface=True,
        bootstrap_policy='vertical_cycle_040_020_4s_cw_v1', native_pose_publication_policy='frontend_pose_commit_v1')
    agent.context = dict(epoch_monotonic_s=now-10., deadline_monotonic_s=now+20.)
    agent.condition = threading.Condition()
    agent.goal_production_policy = 'ready_state_v1'
    agent.goal_map_policy = 'historical_score_v1'
    agent.bootstrap_only = False
    agent.takeoff_goal = {'terminal': 'command_completed'}
    agent.ever_ready = True
    agent.stop = False; agent.error = None
    agent.latest_motion_generation = 0
    agent._latest_native_identity = None
    agent.publications = {}
    agent.pending_snapshot_handoff = Pins(); agent.snapshot_handoff = Pins()
    agent.maps = Maps()
    agent._goal_sequence = 0; agent._goal_dependency_current = None
    agent._goal_feedback = (); agent._goal_feedback_generation = 0
    agent._room_completed_commands = []
    agent._goal_slow_planner = None
    agent._committed_pose_pin = lambda: pytest.fail('slow producer borrowed an active RPC')
    agent._active_pose_pin = None
    records = []; forwarded = []
    agent._record = records.append
    agent.callbacks = {'state': forwarded.append}
    agent._fail = lambda message: setattr(agent, 'error', message)
    jobs = []
    agent._goal_worker = SimpleNamespace(submit=lambda job: jobs.append(job) or True,
        condition=threading.Condition(), pending=None, last_failure=None)
    def publish(revision, gauge=0, *, missing=False, ready=True, latest=True):
        pose = np.eye(4); pose[:3,:3] = [[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]
        pose[0,3] = revision*.1
        snapshot = SimpleNamespace(episode_id='episode', revision=revision, manifest_sha256=f'{revision:064x}',
            geometry_signature=f'{revision+100:064x}', keyframes=[],
            metadata=dict(estimator_instance_id='episode:native', estimator_gauge_generation=gauge,
                input_watermark_s=10.+revision*.01))
        arrays = dict(pose_c2w_cv=pose.copy(), depth=np.full((2,2),2.,np.float32),
            depth_valid=np.ones((2,2),bool), prepared_rgb=np.full((2,2,3),128,np.uint8),
            static_weight=np.ones((2,2),np.float32), intrinsics_px=np.array([2.,2.,.5,.5]))
        descriptors = {k:{'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for k,v in arrays.items()}
        local = dict(time_s=10., input_watermark_s=10.+revision*.01, target_joint_revision=revision,
            commit_revision=revision, source_id='rgb-local', arrays=arrays,
            descriptor=dict(sha256=f'{revision+200:064x}', uncertainty_observed=True, arrays=descriptors))
        pin = SimpleNamespace(synthetic_authenticated=True, episode_id='episode', geometry_snapshot=snapshot,
            pose_context=dict(T_world_camera=pose.tolist(), time_s=10., received_input_watermark_s=11.),
            local_observation=local, host_revision=revision, manifest_sha256=f'{revision+300:064x}')
        pub = dict(state_ref=dict(revision=revision), payload_sha256=pin.manifest_sha256,
            planning_anchor=dict(controller_anchor_id='sensor-1', measurement_time_s=10., motion_generation=0),
            ready_for_planning=ready)
        if latest:
            agent._latest_native_identity = revision, gauge_identity(snapshot)
        if not missing:
            agent.pending_snapshot_handoff.bind(pub, pin)
        agent._published(pub)
        return pin, pub
    agent.publish = publish; agent.jobs = jobs; agent.records = records; agent.forwarded = forwarded
    yield agent
    if isinstance(agent._goal_worker, GoalWorker):
        agent._goal_worker.close(time.monotonic()+2.)


def complete(agent, pin):
    evidence = SimpleNamespace(gravity_transform=np.eye(4), current_pose=np.eye(4), current_pose_time_s=1.,
        metric_map=SimpleNamespace(query='original'), voxel_map=SimpleNamespace(graph=SimpleNamespace()),
        occupancy_grid=dict(bounds=[[-5.,-5.,-5.],[5.,5.,5.]],effective_size_m=[1.,1.,1.],dimensions=[10,10,10]),
        diagnostics={'source':pin.geometry_snapshot.revision})
    agent.maps.completed = pin.geometry_snapshot, evidence, {}, dict(completed_monotonic_s=time.monotonic())
    return evidence


def test_real_publication_path_produces_without_any_action_rpc(owner):
    first, _ = owner.publish(1)
    assert owner.maps.offers == [first] and not owner.jobs
    evidence = complete(owner, first)
    current, pub = owner.publish(2)
    assert len(owner.forwarded) == 2 and len(owner.jobs) == 1
    job = owner.jobs[0]
    assert job.payload['completed'][1] is evidence
    assert job.payload['pin'] is current and job.payload['selected_local'][1] is current
    assert 'request' not in job.payload and 'local_observation' not in job.payload
    assert job.deadline_monotonic_s <= job.created_monotonic_s+2.
    receipt = owner.records[-1]
    assert receipt['submitted'] and receipt['trigger_kind'] == 'ready_publication'
    assert receipt['payload_sha256'] == pub['payload_sha256']
    assert receipt['cache_read_monotonic_s'] >= receipt['cache_completed_monotonic_s']
    assert owner._active_pose_pin is None and owner.maps.offers == [first,current]


def test_actual_bootstrap_gate_not_original_ready_argument_controls_production(owner):
    owner.ever_ready = False
    owner.takeoff_goal = {'terminal':'running'}
    owner.continuous_scan = None; owner.panorama_counts = {'completed':0}
    owner.full_scan_terminal_time_s = 0.; owner.full_scan_publication_floor = 0
    _, original = owner.publish(1)
    assert original['ready_for_planning'] is True
    assert owner.publications[1]['ready_for_planning'] is False
    assert not owner.maps.offers and not owner.jobs
    assert not any(r['event']=='goal_producer_trigger' for r in owner.records)


def test_missing_ready_pin_is_counted_without_disk_fallback(owner):
    owner.publish(1, missing=True)
    assert not owner.maps.offers and not owner.jobs
    assert owner.records[-1]['result_reason'] == 'ready_handoff_pin_missing'


def test_old_gauge_publication_cannot_regress_producer_or_offer(owner):
    newer, _ = owner.publish(3, gauge=1)
    before = list(owner.maps.offers)
    owner.publish(2, gauge=0, latest=False)
    assert owner.maps.offers == before and before == [newer]
    assert owner.records[-1]['result_reason'] == 'latest_coordinate_generation_mismatch'


def test_post_cutoff_and_not_ready_never_offer(owner):
    owner.publish(1, ready=False)
    assert not owner.maps.offers
    owner.context['deadline_monotonic_s'] = time.monotonic()-1.
    owner.publish(2)
    assert not owner.maps.offers and not owner.jobs
    assert owner.records[-1]['event'] == 'postdeadline_state_diagnostic_only'


def test_ready_rpc_reads_cache_and_goal_without_production(owner):
    pin, _ = owner.publish(1)
    owner._active_pose_pin = pin
    before = list(owner.maps.offers)
    assert owner._update_planning_map(pin.geometry_snapshot, time.monotonic()+1.) == {'read_only':True}
    assert owner.maps.offers == before
    evidence = object()
    request = dict(reference_time_s=10., request_id='rpc-1')
    planner = object.__new__(production.GoalAdmissionPlanner)
    planner.context_provider = lambda: (pin.geometry_snapshot,evidence,{},10.,[],request)
    planner.current_pose_pin_provider = lambda: pin
    planner._evidence = evidence; planner.goal_agent = owner
    owner._goal_worker.read = lambda *args,**kwargs: None
    owner._submit_goal_job = lambda *args: pytest.fail('ready RPC submitted a goal')
    # Dependency construction is already covered by the real producer above.
    from unittest.mock import patch
    with patch.object(production,'dependency_identity',return_value=('current',)):
        assert planner._plan(10.).to_dict()['kind'] == 'hover'
    assert not owner.jobs


def test_feedback_snapshot_is_immutable_and_feedback_does_not_submit(owner, monkeypatch):
    command = dict(action_id='done-1', source_ref={'reference_time_s':3.})
    monkeypatch.setattr(RaumUnifiedAgent,'on_action_feedback',
        lambda self, feedback: self._room_completed_commands.append(command) if feedback=='complete' else None)
    owner.on_action_feedback('complete')
    frozen = owner._goal_feedback
    command['source_ref']['reference_time_s'] = 99.
    owner.on_action_feedback('accepted')
    assert owner._goal_feedback is frozen and owner._goal_feedback_generation == 1
    assert json.loads(frozen[0])['source_ref']['reference_time_s'] == 3.
    assert not owner.jobs and not owner.maps.offers


class SlowPlanner:
    def __init__(self, agent):
        self.agent = agent
        self.entered = threading.Event(); self.release = threading.Event(); self.second = threading.Event()
        self.calls = []; self.commits = []
    def goal_catalog(self, snapshot, evidence, accepted, pin, now, context):
        self.calls.append((pin, snapshot, evidence, context, self.local_observation_provider(None)))
        if len(self.calls) == 1:
            self.entered.set()
            assert self.release.wait(1.)
        context['cancel_check']()
        if len(self.calls) == 2:
            self.second.set()
        evidence.metric_map.query = 'private worker mutation'
        return ({'goals':[{'goal_id':'pure'}]},None,None)
    def finish_goal_catalog(self, *, commit):
        self.commits.append(commit)
    def close(self):
        pass


def running_owner(owner):
    seed, _ = owner.publish(1)
    evidence = complete(owner, seed)
    planner = SlowPlanner(owner)
    owner._goal_slow_planner = planner
    owner._goal_worker = GoalWorker(owner._compute_goal_job, record=owner._record,
        finalize=owner._finalize_goal_job, close_owner=owner._close_goal_owner)
    return evidence, planner


def test_same_gauge_pending_replacement_cannot_starve_running_job_or_mutate_inputs(owner):
    evidence, planner = running_owner(owner)
    first, _ = owner.publish(2)
    assert planner.entered.wait(1.)
    owner.publish(3); latest, _ = owner.publish(4)
    with owner._goal_worker.condition:
        assert owner._goal_worker.pending.payload['pin'] is latest
        assert owner._goal_worker.running.payload['pin'] is first
        assert owner._goal_worker.replaced == 1
    planner.release.set(); assert planner.second.wait(1.)
    with owner._goal_worker.condition:
        assert owner._goal_worker.condition.wait_for(lambda: owner._goal_worker.running is None, timeout=1.)
    assert [row[0] for row in planner.calls] == [first,latest]
    assert owner._goal_worker.published == 2 and planner.commits == [True,True]
    assert evidence.metric_map.query == 'original' and evidence.current_pose_time_s == 1.
    for pin,snapshot,view,context,raw in planner.calls:
        assert context['started_monotonic_s'] < context['deadline_monotonic_s'] <= context['started_monotonic_s']+2.
        assert view.current_pose_time_s == pin.pose_context['time_s'] == raw['time_s'] == 10.
        assert np.array_equal(view.current_pose,np.asarray(pin.pose_context['T_world_camera']))
        assert raw['provider']['host_revision'] == pin.host_revision
        assert not raw['depth'].flags.writeable
    assert planner.local_observation_provider is None


def test_cross_gauge_running_job_rolls_back_instead_of_publishing(owner):
    _, planner = running_owner(owner)
    owner.publish(2); assert planner.entered.wait(1.)
    owner.publish(3,gauge=1)
    planner.release.set()
    with owner._goal_worker.condition:
        assert owner._goal_worker.condition.wait_for(lambda: owner._goal_worker.running is None, timeout=1.)
    assert owner._goal_worker.published == 0 and planner.commits == [False]
    assert owner._goal_worker.last_failure['type'] == 'TimeoutError'


def test_materialization_integrity_failure_is_not_silent_worker_retry(owner):
    _, planner = running_owner(owner)
    owner._materialize_local_observation = lambda *args: (_ for _ in ()).throw(ValueError('wrong source binding'))
    owner.publish(2)
    with owner._goal_worker.condition:
        assert owner._goal_worker.condition.wait_for(lambda: owner._goal_worker.failed == 1, timeout=1.)
    assert 'ready goal operand integrity failure' in owner.error
    assert owner._goal_worker.published == 0


def test_completion_during_callback_uses_actual_cache_read_time(owner):
    first, _ = owner.publish(1)
    complete(owner, first)
    def finish_at_read(pin):
        source, evidence, accepted, _ = owner.maps.completed
        return source, evidence, accepted, dict(completed_monotonic_s=time.monotonic())
    owner.maps.completed_context = finish_at_read
    owner.publish(2)
    receipt = owner.records[-1]
    assert receipt['submitted']
    assert receipt['offered_monotonic_s'] < receipt['cache_completed_monotonic_s'] <= receipt['cache_read_monotonic_s']
    assert receipt['cache_completed_to_producer_read_s'] >= 0.


def test_stop_releases_pending_and_records_its_exact_unstarted_identity(owner):
    import weakref
    _, planner = running_owner(owner)
    owner.publish(2); assert planner.entered.wait(1.)
    owner.publish(3)
    with owner._goal_worker.condition:
        pending = owner._goal_worker.pending
        ref, identity = weakref.ref(pending), pending.job_id
    owner._stop_goal_admission('test original cutoff')
    del pending
    assert ref() is None and owner._goal_worker.pending is None
    assert owner.records[-1]['event'] == 'goal_producer_pending_cancelled'
    assert owner.records[-1]['job_id'] == identity
    planner.release.set()
    owner._goal_worker.close(time.monotonic()+1.)
    # The job rolls back, then close_owner idempotently clears provisional state.
    assert owner._goal_worker.published == 0 and planner.commits == [False,False]


def test_observable_frontier_drops_space_below_the_floor_and_beyond_walls():
    import numpy as np
    import torch
    from types import SimpleNamespace
    from raum.planning.room_planner import observable_unexplored, _ExploreView
    dim = (6, 6, 8)  # x, y, z; 1 m voxels, floor surface at z index 2, camera at z 4.5
    xs, ys, zs = np.meshgrid(*[np.arange(n) + .5 for n in dim], indexing='ij')
    centers = torch.tensor(np.stack([xs, ys, zs], -1).reshape(-1, 3), dtype=torch.float32)
    state = np.full(dim, 'u', object)
    state[1:5, 1:5, 3:6] = 'f'          # observed free room
    state[1:5, 1:5, 2] = 'o'            # floor
    state[1:5, 1:5, 6] = 'o'            # ceiling
    state[2, 2, 2] = 'u'                # a gap in the estimated floor
    state[1:5, 0, 3:6] = 'u'            # unobserved wall strip: a real frontier
    flat = state.reshape(-1)
    vm = SimpleNamespace(dim=torch.tensor(dim), voxel_centers=centers,
        unexplored_mask=torch.tensor(flat == 'u'), free_mask=torch.tensor(flat == 'f'), occ_mask=torch.tensor(flat == 'o'))
    mask, receipt = observable_unexplored(vm, 4.5)
    keep = mask.numpy().reshape(dim)
    assert keep[2, 2, 2]                 # the floor gap itself borders free space
    assert not keep[2, 2, :2].any()      # space below it is never observable
    assert keep[1:5, 0, 3:6].all()       # unobserved wall strip next to the room
    assert not keep[:, :, 7].any()       # above the ceiling
    assert receipt['observable'] == int(keep.sum()) < receipt['unexplored']
    view = _ExploreView(SimpleNamespace(voxel_centers=centers), mask)
    assert view.unexplored_mask is mask and view.voxel_centers is centers


def test_parallax_gate_drops_hover_turn_keyframes_only():
    import numpy as np
    from types import SimpleNamespace
    from raum.planning.evidence import parallax_unsupported
    def frame(i, x, yaw):
        pose = np.eye(4); c, s = np.cos(yaw), np.sin(yaw)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]; pose[0, 3] = x
        return SimpleNamespace(source_id='kf%02d' % i, time_s=float(i), pose_c2w_cv=pose)
    flight = [frame(i, .2 * i, 0.) for i in range(5)]                                   # 0.2 m apart
    hover = [frame(5 + i, .8 + .01 * (i % 2), .3 * i) for i in range(9)]               # turning in place
    resumed = [frame(14 + i, .8 + .2 * (i + 1), 0.) for i in range(4)]
    dropped = parallax_unsupported(flight + hover + resumed, .05)
    # Hover keyframes far from the flight segments are dropped; those within three
    # keyframes of translation keep support from it.
    assert {'kf08', 'kf09', 'kf10'} <= dropped
    assert not dropped & {f.source_id for f in flight + resumed}
    assert parallax_unsupported(flight, .05) == frozenset()
