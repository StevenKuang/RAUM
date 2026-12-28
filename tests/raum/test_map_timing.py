"""CPU contracts for replay operands, capture provenance and timed rollback."""
import copy
import json
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from raum.perception.joint_state import JointSnapshot
from raum.planning.evidence import R3ConEvidence, depth_ray_codes
from raum.planning.metrics import AcceptedCapture, PhaseRecorder
from raum.planning.room_map import CapturedRoomMap, _immutable_arrays


def snapshot(revision=1, count=2):
    paths, arrays, records = {}, {}, []
    for i in range(count):
        sid = 's' + str(i)
        pose = np.eye(4)
        pose[0, 3] = revision * .01 + i
        values = dict(pose_c2w_cv=pose, intrinsics_px=np.array([2., 2., .5, .5]),
            prepared_rgb=np.ones((2, 2, 3), np.uint8), depth=np.array([[1., 0.], [2., 8.]], np.float32),
            static_weight=np.array([[.9, .1], [.3, .8]], np.float32),
            depth_valid=np.array([[True, False], [True, True]]))
        components = {}
        for name, value in values.items():
            path = '/pinned/' + sid + '/' + name
            paths[path] = value
            components[name] = dict(path=path, revision=revision)
        records.append(dict(source_id=sid, source_index=i, time_s=float(i),
            image_size=[2, 2], uncertainty_observed=True, components=components))
        arrays[('str', sid)] = values
    metadata = dict(episode_id='cpu-fixture', revision=revision, metric_initialized=True,
        inertial_ba_steps=3, image_size=[2, 2], keyframes=records, input_watermark_s=10.,
        current_pose_time_s=9., current_pose_c2w_cv=np.eye(4).tolist(),
        estimated_gravity_direction=[0., 0., -1.], tracking_watermark_s=9., imu_watermark_s=10.,
        depth_validity_policy='native_zero_disparity_unknown_v1')
    return JointSnapshot(metadata, arrays, 'geometry' + str(revision), 'manifest' + str(revision),
                         '/manifest' + str(revision), {}, paths)


def stub_submodule(monkeypatch, name, stub):
    """Stub a submodule for every import form, then restore both bindings.

    ``import pkg.sub as alias`` resolves ``getattr(pkg, 'sub')`` before
    ``sys.modules``. Once any earlier test or code path really imported
    ``pkg.sub``, the loaded parent package keeps the real submodule as an
    attribute, so a ``sys.modules`` entry alone does not reach that import form.
    """
    monkeypatch.setitem(sys.modules, name, stub)
    parent, _, child = name.rpartition('.')
    if parent in sys.modules:
        monkeypatch.setattr(sys.modules[parent], child, stub, raising=False)


@pytest.fixture
def cpu_native(monkeypatch):
    """No native integration claim: exact wrapper boundary with mutable operands."""
    torch = pytest.importorskip('torch')
    operations = SimpleNamespace(get_visible_points=lambda *args, **kwargs: dict(
        hidden_points=np.array([0]), normaliz_ray_points=np.array([[0., 0., 1.]], np.float32),
        dist_points=np.array([1.], np.float32)))
    class Metrics:
        def update_all(self, data):
            self.last = data
    # CapturedRoomMap.update wraps whatever `import utils.operations as operations`
    # returns; frame_update below calls this stub, so both must be the same object.
    stub_submodule(monkeypatch, 'utils.operations', operations)
    stub_submodule(monkeypatch, 'mapping.renderability', SimpleNamespace(PointMetrics=Metrics))
    calls = []
    def reset(self):
        self.hash_map = [0]
        self.metric_map = Metrics()
    def frame_update(self, frame, *, coded_depth=None):
        calls.append((frame.source_id, frame.pose_c2w_cv.copy(), coded_depth.copy()))
        out = dict(pixel_contrib=np.array([[0, 0]], np.int64))
        data = operations.get_visible_points(out)
        self.metric_map.update_all(data)
        return dict(metric_accepted=1, metric_rejected=0, surface_points=1)
    monkeypatch.setattr(R3ConEvidence, '_new_native_stack', reset)
    monkeypatch.setattr(R3ConEvidence, '_update_frame', frame_update)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    return calls


@pytest.fixture
def operations_already_bound(monkeypatch):
    """State left by any earlier real `utils.operations` import (e.g. a CUDA render test)."""
    bound = SimpleNamespace(get_visible_points=lambda *args, **kwargs: pytest.fail('earlier module reached'))
    parent = sys.modules.get('utils')
    if parent is None:
        parent = ModuleType('utils')
        parent.__path__ = []
        monkeypatch.setitem(sys.modules, 'utils', parent)
    monkeypatch.setattr(parent, 'operations', bound, raising=False)
    return parent, bound


def test_cpu_stub_reaches_alias_import_after_an_earlier_real_import(operations_already_bound, cpu_native):
    """Was order dependent: the wrapper landed on the bound module, not the called stub."""
    parent, bound = operations_already_bound
    model = CapturedRoomMap('third_party/r3con', [[-6, -6, -1], [6, 6, 4]])
    assert model.update(snapshot())['mode'] == 'full_replay'
    assert model.accepted['accepted_source_id'].tolist() == ['s0', 's1']
    assert parent.operations is sys.modules['utils.operations'] is not bound
    # The room map restored the wrapped stub function after the update.
    assert parent.operations.get_visible_points.__qualname__.startswith('cpu_native.')


def test_revised_history_replayed_and_capture_stays_immutable(cpu_native):
    model = CapturedRoomMap('third_party/r3con', [[-6, -6, -1], [6, 6, 4]])
    first, revised = snapshot(), snapshot(2, 3)
    result = model.update(first)
    old_accepted = model.accepted
    assert result['mode'] == 'full_replay'
    assert old_accepted['accepted_source_id'].tolist() == ['s0', 's1']
    model.update(revised)
    assert [row[0] for row in cpu_native] == ['s0', 's1', 's0', 's1', 's2']
    assert cpu_native[2][1][0, 3] != cpu_native[0][1][0, 3]
    np.testing.assert_array_equal(cpu_native[0][2], [[1., -2.], [-2., -1.]])
    assert model.accepted['accepted_source_id'].tolist() == ['s0', 's1', 's2']
    assert old_accepted['accepted_source_id'].tolist() == ['s0', 's1']
    with pytest.raises(ValueError):
        old_accepted['accepted_static_weight'].flags.writeable = True
    assert model.diagnostics['map_phase_timing']['phases']['frame_update']['call_count'] == 3
    assert model.diagnostics['room_capture_timing']['added_cuda_synchronizations'] == 0
    json.dumps(model.diagnostics, allow_nan=False)


def test_export_failure_rolls_back_map_and_accepted_pin(cpu_native, monkeypatch):
    import raum.planning.room_map as room_module
    model = CapturedRoomMap('third_party/r3con', [[-6, -6, -1], [6, 6, 4]])
    model.update(snapshot())
    evidence, accepted, committed = model.evidence, model.accepted, model.committed_snapshot
    def fail(arrays):
        raise ValueError('injected capture export failure')
    monkeypatch.setattr(room_module, '_immutable_arrays', fail)
    with pytest.raises(ValueError, match='injected capture'):
        model.update(snapshot(2, 3))
    assert model.evidence is evidence and model.accepted is accepted
    assert model.committed_snapshot is committed and model.committed_derived_revision == 1
    assert model.diagnostics['committed'] is False
    assert model.diagnostics['room_capture_committed'] is False
    assert model.diagnostics['room_capture_timing']['phases']['accepted_capture_export']['call_count'] == 1


def test_capture_freezes_frame_context_and_enforces_exact_update_identity():
    frame = SimpleNamespace(source_id='s', time_s=1., uncertainty_observed=True,
        static_weight=np.array([[.7]], np.float32), pose_c2w_cv=np.eye(4))
    capture = AcceptedCapture([dict(source_id='s', source_index=8)])
    data = dict(hidden_points=np.array([2]), normaliz_ray_points=np.array([[1., 0., 0.]], np.float32),
                dist_points=np.array([2.], np.float32))
    visible = capture.visible_wrapper(lambda out: data)
    update = capture.update_wrapper(lambda metric, operands: None)
    with capture.frame_context(frame):
        frame.static_weight[:] = .1
        frame.pose_c2w_cv[:3, 3] = 99.
        visible(dict(pixel_contrib=np.array([[0, 0]])))
        with pytest.raises(ValueError, match='exact accepted'):
            update(None, dict(data))
        update(None, data)
    arrays = _immutable_arrays(capture.export())
    np.testing.assert_array_equal(arrays['accepted_camera_xyz'], [[0., 0., 0.]])
    np.testing.assert_allclose(arrays['accepted_static_weight'], [.7])
    assert arrays['accepted_source_index'].tolist() == [8]


def test_coded_depth_reuse_matches_policies_and_does_not_mutate_source():
    source = snapshot()
    original = {k: v.copy() for k, v in source.arrays[('str', 's0')].items()}
    for policy in ('none', 'exact_zero_unknown_v1'):
        model = R3ConEvidence('third_party/r3con', [[-6,-6,-1],[6,6,4]], device='cpu', rgb_ray_policy=policy)
        model._load = lambda path, rgb=False: source.array_for_path(path)
        frame = model.prepare_snapshot(source.to_legacy_snapshot())[0]
        model.intrinsic = np.eye(3)
        model._xy_ray = np.zeros((4, 1, 2))
        codes = model.coded_depth(frame)
        dataframe = model.dataframe(frame, coded_depth=codes)
        np.testing.assert_array_equal(dataframe['depth'][0].numpy(), codes)
        expected = depth_ray_codes(frame.depth, frame.static_weight, True, 'filtered',
            rgb=frame.rgb, rgb_ray_policy=policy, depth_valid=frame.depth_valid)
        np.testing.assert_array_equal(codes, expected)
    for key, value in original.items():
        np.testing.assert_array_equal(source.arrays[('str', 's0')][key], value)


def test_timing_records_failure_and_deadline_message_has_actual_scope():
    timing = PhaseRecorder()
    with pytest.raises(ValueError):
        with timing.phase('failed'):
            raise ValueError('failure')
    assert timing.receipt()['phases']['failed']['call_count'] == 1
    assert timing.receipt()['intervals'][0]['completed'] is False
    model = R3ConEvidence('third_party/r3con', [[-1,-1,-1],[1,1,1]])
    with pytest.raises(RuntimeError, match='map update deadline exhausted at test.*remaining_s='):
        model._check_deadline(time.monotonic() - 1., 'test')
    assert model.diagnostics['deadline_exhaustion']['phase'] == 'test'


def test_real_frame_path_uses_exact_cpu_codes_without_depth_roundtrip(monkeypatch):
    torch = pytest.importorskip('torch')
    from raum.planning.evidence import contributor_mask
    source = snapshot(count=1)
    model = R3ConEvidence('third_party/r3con', [[-6,-6,-1],[6,6,4]], device='cpu')
    model._load = lambda path, rgb=False: source.array_for_path(path)
    frame = model.prepare_snapshot(source.to_legacy_snapshot())[0]
    model.intrinsic = torch.eye(3)
    model._xy_ray = torch.zeros((4, 1, 2))
    codes = model.coded_depth(frame)
    points = torch.tensor([[.01, 0., 1.], [.01, 0., 2.]])
    out = dict(contrib=torch.tensor([0, 1]), pixel_contrib=torch.tensor([[0, 0], [0, 1]]))
    expected = contributor_mask(points.numpy(), out['contrib'].numpy(), out['pixel_contrib'].numpy(),
                                frame.pose_c2w_cv, codes)
    class Hash:
        offset, R, new_num_voxels = 128, 256, 2
        points = torch.tensor([[.01, 0., 1.], [.01, 0., 2.]])
        opacities = scales = rotations = colors = None
        def __len__(self): return 2
        def voxelize_points(self, values): return torch.floor(values)
        def update(self, values): self.updated = values.clone()
    model.hash_map = Hash()
    metric_calls, voxel_calls = [], []
    model.metric_map = SimpleNamespace(add_new_points=lambda n: None,
                                      update_all=lambda data: metric_calls.append(data))
    model.voxel_map = SimpleNamespace(update=lambda dataframe: voxel_calls.append(dataframe))
    model.observer = SimpleNamespace(render_simple=lambda *a: out)
    operations = SimpleNamespace(compute_valid_point_cloud=lambda dataframe: points,
        get_visible_points=lambda out, *a: dict(hidden_points=out['contrib']))
    monkeypatch.setitem(sys.modules, 'utils.operations', operations)
    original_cpu = torch.Tensor.cpu
    def guarded_cpu(tensor, *args, **kwargs):
        if tensor.shape == (2, 2) and tensor.dtype == torch.float32:
            raise AssertionError('redundant depth CPU roundtrip')
        return original_cpu(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'cpu', guarded_cpu)
    result = model._update_frame(frame, coded_depth=codes)
    assert result == dict(metric_accepted=int(expected.sum()), metric_rejected=int((~expected).sum()), surface_points=2)
    np.testing.assert_array_equal(metric_calls[0]['hidden_points'].numpy(), [0])
    np.testing.assert_array_equal(voxel_calls[0]['depth'][0].numpy(), codes)
    assert model._map_timing.receipt()['phases']['frame_voxel_update']['call_count'] == 1
