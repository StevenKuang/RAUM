"""CPU contracts across real native publication, host, rays and GS dispatch."""
import ast
import time
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from activebench.realtime_protocol import PlanningAnchor, StatePublication, StateRef
from raum.perception.handoff import SnapshotHandoff
from raum.perception.joint_client import JointNativeWorkerClient, NativeWorkerError
from raum.perception.joint_state import JointStateStore
from raum.planning.evidence import R3ConEvidence, depth_ray_codes
from recipes import WORKING_RECIPE

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT/'native'
NEW = 'native_solver_bounds_unknown'
OLD = 'native_zero_disparity_unknown_v1'
STRICT = 'strict_positive_v1'


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, FORK/file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publisher = load('_saturated_depth_publisher', 'native_joint_state.py')
worker = load('_saturated_depth_worker', 'native_worker.py')


class IdentitySE3:
    def __init__(self, value):
        assert torch.equal(value, torch.tensor([0., 0., 0., 0., 0., 0., 1.]))
    def inv(self): return self
    def matrix(self): return torch.eye(4)


@pytest.fixture(autouse=True)
def cpu_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, 'native_joint_state', publisher)
    monkeypatch.setitem(sys.modules, 'lietorch', SimpleNamespace(SE3=IdentitySE3))


def publish(tmp_path, disparity, policy=NEW):
    values = np.array(disparity, np.float32).reshape(1, -1)
    h, w = values.shape
    owner = worker.NativeWorker()
    owner.fill_current_pose = False
    owner.depth_validity_policy = policy
    owner.preset, owner.online_gaussian_mapping = 'activebench_frontend_only_v1', False
    owner.tracked_source_indices = {0}
    owner.joint_publisher = publisher.ComponentPublisher(tmp_path, 'episode', depth_validity_policy=policy)
    video = SimpleNamespace(counter=SimpleNamespace(value=1), poses=torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]),
        velos_w=torch.zeros(1, 3), biass_w=torch.zeros(1, 6), tstamp=torch.tensor([0.]),
        disps=torch.tensor(values)[None], images=torch.zeros(1, 3, h*8, w*8, dtype=torch.uint8),
        intrinsics=torch.tensor([[2., 2., .5, .5]]), wd=w*8, ht=h*8, IMU_initialized=True,
        Rwg=np.eye(3), init_g=[0., 0., -9.81], solver_stats={'inertial_ba_steps': 1},
        dynamics=SimpleNamespace(config={}, observed=torch.tensor([True]),
                                 weights=lambda *a, **k: torch.ones(1, h, w)))
    owner.slam = SimpleNamespace(video=video, pgba=False, _gs_parallel=False,
                                gsmapping=False, args=SimpleNamespace(gsmapping=False))
    source = dict(source_id='rgb-0', source_index=0, time=1.)
    receipt = owner.publish_joint_completed([source], source, np.array([[1.01, 0., 0., 0., 0., 0., 0.]]))
    snapshot = JointStateStore(tmp_path, 'episode', depth_validity_policy=policy).load(
        receipt['manifest_path'], receipt['manifest_sha256'])
    assert torch.equal(video.disps, torch.tensor(values)[None]), 'Publication changed solver state'
    return snapshot, receipt, owner


def publication(pin):
    meta = pin.metadata
    return StatePublication(StateRef(pin.revision, 1., meta['completed_monotonic_s'],
        meta['completed_monotonic_s']+.01, pin.manifest_path), PlanningAnchor('rgb-0', 1., 0),
        0, meta['schema'], pin.manifest_sha256, False).to_dict()


def test_real_worker_mixed_saturation_becomes_unknown_and_handoff_keeps_identity(tmp_path):
    lower = np.float32(.001)
    values = [0., .0005, lower, np.nextafter(lower, np.float32(np.inf)), 2.,
              np.nextafter(np.float32(10), np.float32(0)), 10., 11.]
    pin, receipt, _ = publish(tmp_path, values)
    depth, mask = pin.component('rgb-0', 'depth'), pin.component('rgb-0', 'depth_valid')
    assert mask.tolist() == [[False, False, False, True, True, True, False, False]]
    assert np.array_equal(depth[mask], np.reciprocal(np.array(values, np.float32).reshape(1, -1)[mask]))
    assert np.array_equal(depth[~mask], np.zeros(5, np.float32)) and not np.signbit(depth[~mask]).any()
    assert pin.metadata['valid_depth_pixel_count'] == 3 and pin.metadata['unknown_depth_pixel_count'] == 5
    view = pin.to_legacy_snapshot()
    evidence = R3ConEvidence(FORK.parent/'third_party/r3con', [[-10., -10., -4.], [10., 10., 4.]], variant='neutral')
    evidence._load = lambda path, rgb=False: pin.array_for_path(path)
    frame, = evidence.prepare_snapshot(view)
    codes = depth_ray_codes(frame.depth, frame.static_weight, True, 'neutral', (0., 5.), depth_valid=frame.depth_valid)
    assert (codes[~mask] == -2).all() and codes[0, 3] == -1 and codes[0, 4] == .5
    handoff = SnapshotHandoff('episode')
    pub = publication(pin)
    assert handoff.bind(pub, pin) and handoff.lookup(pub) is pin
    with pytest.raises(ValueError, match='authenticated'):
        handoff.bind(pub, replace(pin, metadata=dict(pin.metadata, depth_validity_policy=OLD)))
    for wrong_policy in (OLD, STRICT):
        with pytest.raises(ValueError, match='boundary|policy'):
            JointStateStore(tmp_path, 'episode', depth_validity_policy=wrong_policy).load(receipt['manifest_path'])


def test_all_saturated_is_archived_but_never_becomes_free_or_planning_map(tmp_path):
    pin, _, owner = publish(tmp_path, [.001, 10., 0.])
    assert pin.metadata['valid_depth_pixel_count'] == 0
    assert not pin.component('rgb-0', 'depth_valid').any()
    assert (depth_ray_codes(pin.component('rgb-0', 'depth'), np.ones((1, 3)), True,
        'neutral', (0., 5.), depth_valid=pin.component('rgb-0', 'depth_valid')) == -2).all()
    evidence = R3ConEvidence(FORK.parent/'third_party/r3con', [[-10., -10., -4.], [10., 10., 4.]])
    evidence._load = lambda path, rgb=False: pin.array_for_path(path)
    with pytest.raises(ValueError, match='all-invalid'):
        evidence.prepare_snapshot(pin.to_legacy_snapshot())
    assert owner.slam.video.disps[0, 0, 0] == torch.tensor(.001)


@pytest.mark.parametrize('policy', [OLD, STRICT])
def test_old_policies_preserve_positive_solver_bounds(tmp_path, policy):
    pin, _, _ = publish(tmp_path, [.001, 2., 10.], policy)
    assert np.array_equal(pin.component('rgb-0', 'depth'), np.reciprocal(np.array([[.001, 2., 10.]], np.float32)))
    if policy == OLD:
        assert pin.component('rgb-0', 'depth_valid').all()
    else:
        assert 'depth_validity_policy' not in pin.metadata and 'depth_valid' not in pin.arrays[('str', 'rgb-0')]


def test_old_zero_policy_still_accepts_every_positive_disparity(tmp_path):
    pin, _, _ = publish(tmp_path, [0., .0005, .001, 10., 20.], OLD)
    assert pin.component('rgb-0', 'depth_valid').tolist() == [[False, True, True, True, True]]
    with pytest.raises(FloatingPointError):
        publish(tmp_path/'strict', [0.], STRICT)


def test_publisher_host_and_evidence_reject_self_consistent_false_saturation_claim(tmp_path):
    pin, receipt, owner = publish(tmp_path/'old', [.001, 2., 10.], OLD)
    path = Path(receipt['manifest_path'])
    metadata = json.loads(path.read_text())
    metadata['depth_validity_policy'] = NEW
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='solver-saturated'):
        JointStateStore(tmp_path/'old', 'episode', depth_validity_policy=NEW).load(path)
    legacy = pin.to_legacy_snapshot()
    legacy['depth_validity_policy'] = NEW
    evidence = R3ConEvidence(FORK.parent/'third_party/r3con', [[-10., -10., -4.], [10., 10., 4.]])
    evidence._load = lambda path, rgb=False: pin.array_for_path(path)
    with pytest.raises(ValueError, match='solver-saturated'):
        evidence.prepare_snapshot(legacy)
    row = dict(metadata['keyframes'][0])
    row.pop('components')
    row['arrays'] = {name: pin.component('rgb-0', name) for name in pin.arrays[('str', 'rgb-0')]}
    writer = publisher.ComponentPublisher(tmp_path/'new', 'episode', depth_validity_policy=NEW)
    with pytest.raises(ValueError, match='solver-saturated'):
        writer.publish(metadata, [row])


@pytest.mark.parametrize('policy', [NEW, OLD, STRICT])
@pytest.mark.parametrize('bad', [-.1, np.nan, np.inf])
def test_actual_publication_rejects_invalid_native_disparity(tmp_path, policy, bad):
    with pytest.raises(FloatingPointError):
        publish(tmp_path, [bad, 2.], policy)


def test_actual_gs_dispatch_uses_same_conversion_for_full_resolution_supervision():
    tree = ast.parse((FORK/'estimator/estimator.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Estimator')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'call_gs')
    namespace = dict(torch=torch, time=time, np=np)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(FORK/'estimator/estimator.py'), 'exec'), namespace)
    disparity = torch.tensor([[[0., .001, .002, 2., 10.]]])
    packets = []
    video = SimpleNamespace(IMU_initialized=True, solver_stats={'visual_ba_steps': 1, 'inertial_ba_steps': 1},
        counter=SimpleNamespace(value=1), poses=torch.zeros(1, 7), disps_up=disparity.clone(),
        kf_source_indices={0: 0}, kf_stamps={0: 1.}, tstamp=torch.tensor([0.]),
        images=torch.zeros(1, 3, 1, 5), normals=torch.zeros(1, 3, 1, 5), intrinsics=torch.ones(1, 4), dynamics=None)
    owner = SimpleNamespace(gsmapping=True, shared_surface=True, video=video,
        surface_context=dict(native_revision=1, depth_validity_policy=NEW), _surface_ba_steps=None,
        surface_source_lookup={0: dict(source_id='rgb-0')}, config={}, _gs_error=None,
        gs=SimpleNamespace(live_preview=False, _map_generation=0, process_track_data=packets.append))
    for policy in (NEW, OLD):
        owner.surface_context['depth_validity_policy'] = policy
        namespace['call_gs'](owner, torch.tensor([0]))
        expected, valid = publisher.disparity_depth(disparity.numpy(), policy)
        assert np.array_equal(packets[-1]['depths'].numpy(), expected)
        assert packets[-1]['depth_valid_pixel_counts'] == [int(valid.sum())]
        assert packets[-1]['depth_unknown_pixel_counts'] == [int((~valid).sum())]
        assert torch.equal(video.disps_up, disparity)


@pytest.mark.parametrize('reported', [OLD, STRICT, 'unrecognized'])
def test_rpc_negotiation_requires_exact_requested_policy(tmp_path, reported):
    client = JointNativeWorkerClient.__new__(JointNativeWorkerClient)
    client.output_dir, client.config_path, client.buffer, client.seed = tmp_path, 'unused', 32, 1
    client.depth_validity_policy, client.rgb_timing_policy, client.rgb_queue_policy = NEW, 'uniform_10hz_v1', 'fifo'
    client.motion_policy, client.kinematic_export_policy, client.preset = 'none', 'none', 'activebench_frontend_only_v1'
    client.init_timeout_s = 1.
    client.episode_id = 'episode'
    response = dict(depth_validity_policy=reported, component_schema='raum_joint_components_v2',
                    capabilities={'estimated_valid_depth_mask_v1': True})
    client._request = lambda *a, **k: response
    with pytest.raises(NativeWorkerError, match='depth validity negotiation'):
        client._initialize(dict(synthesis='causal_delayed_centered_v2', config={'frequency': 100}))


@pytest.mark.parametrize('policy', [None, OLD, NEW, STRICT, 'unrecognized'])
def test_room_keeps_old_default_and_only_explicit_new_policy(monkeypatch, policy):
    from raum.policy.room import RaumRoomAgent, RaumJointAgent
    seen = {}
    monkeypatch.setattr(RaumJointAgent, '__init__', lambda self, **options: seen.update(options))
    options = {} if policy is None else dict(depth_validity_policy=policy)
    if policy in (STRICT, 'unrecognized'):
        with pytest.raises(ValueError, match='depth validity policy'):
            RaumRoomAgent(**options)
    else:
        RaumRoomAgent(**options)
        assert seen['depth_validity_policy'] == (OLD if policy is None else policy)
    assert yaml.safe_load((ROOT/WORKING_RECIPE).read_text())['method_options']['depth_validity_policy'] == NEW
