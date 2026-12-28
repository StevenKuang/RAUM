"""Causal metric admission at the actual Python/projection boundaries, on CPU."""
import ast
import importlib.util
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

FORK = Path(__file__).resolve().parents[2] / 'native'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CPUSE3:
    """Matrix group facade only; production pinhole and projective math run intact."""
    def __init__(self, data):
        if data.shape[-2:] == (4, 4):
            self.matrix = data
        else:
            shape = data.shape[:-1]
            self.matrix = torch.eye(4, dtype=data.dtype).repeat(*shape, 1, 1)
            self.matrix[..., :3, :3] = torch.as_tensor(
                Rotation.from_quat(data[..., 3:].reshape(-1, 4).numpy()).as_matrix(),
                dtype=data.dtype).reshape(*shape, 3, 3)
            self.matrix[..., :3, 3] = data[..., :3]

    def __getitem__(self, index):
        return CPUSE3(self.matrix[index])

    def inv(self):
        return CPUSE3(torch.linalg.inv(self.matrix))

    def __mul__(self, other):
        if isinstance(other, CPUSE3):
            return CPUSE3(self.matrix @ other.matrix)
        return (self.matrix @ other[..., None])[..., 0]


pm = load_module('depth_seed_postmetric', FORK / 'native_post_metric.py')
pinhole = load_module('depth_seed_pinhole', FORK / 'estimator/geom/pinhole.py')
projection_scope = dict(torch=torch, SE3=CPUSE3, Sim3=type('UnusedSim3', (), {}),
    proj_pinhole=pinhole.proj_pinhole, iproj_pinhole=pinhole.iproj_pinhole)
projection_tree = ast.parse((FORK / 'estimator/geom/projective_ops.py').read_text())
exec(compile(ast.Module(body=[n for n in projection_tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))],
    type_ignores=[]), str(FORK / 'estimator/geom/projective_ops.py'), 'exec'), projection_scope)
tree = ast.parse((FORK / 'estimator/track_frontend.py').read_text())
namespace = dict(torch=torch, post_metric=pm, math=math, time=time,
    lietorch=NS(SE3=CPUSE3), pops=NS(projective_transform=projection_scope['projective_transform']))
prior_tree = ast.parse((FORK / 'estimator/mono_priors.py').read_text())
exec(compile(ast.Module(body=[n for n in prior_tree.body if isinstance(n, ast.FunctionDef)
    and n.name == 'prior_scale'], type_ignores=[]), str(FORK / 'estimator/mono_priors.py'), 'exec'), namespace)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
    and n.name == 'seed_current_metric_disparity'], type_ignores=[]),
    str(FORK / 'estimator/track_frontend.py'), 'exec'), namespace)
seed_current, prior_scale = namespace['seed_current_metric_disparity'], namespace['prior_scale']
PRIOR = torch.tensor([[4., 1., .25, 1.]] * 4, dtype=torch.float64)


def start_entry(video, source=20, stamp=2., proof=None):
    pm.begin_track(video, pm.Settings('completed_balanced_v1', 'post_metric_completed_0p5s_v1', .5),
        source, stamp, proof)
    pm.motion_threshold(video, source, stamp)
    pm.record_admission(video, source, stamp, dict(input_source_index=source, input_time_s=stamp), 1.)
    pm.note_frontend(video, 'regular_update')


def fixture(previous=None, prior=None, current_prior=None, active=True, prediction=True):
    previous = .1 * PRIOR if previous is None else torch.as_tensor(previous, dtype=torch.float64)
    prior = PRIOR if prior is None else torch.as_tensor(prior, dtype=torch.float64)
    current_prior = PRIOR if current_prior is None else torch.as_tensor(current_prior, dtype=torch.float64)
    video = NS(IMU_initialized=active, solver_stats={'inertial_ba_steps': 3 if active else 0},
        _activebench_postmetric_episode_id='seed-test', disable_mono=False,
        disps=torch.stack([previous, torch.full_like(previous, previous.mean())]),
        disps_prior=torch.stack([prior, current_prior]), kf_source_indices={0:10, 1:20}, kf_stamps={0:1., 1:2.},
        poses=torch.tensor([[0., 0, 0, 0, 0, 0, 1]] * 2, dtype=torch.float64),
        intrinsics=torch.tensor([[4., 5., 1., 2.]] * 2, dtype=torch.float64))
    proof = dict(revision=7, manifest_sha256='a' * 64, input_source_index=15, input_time_s=1.5,
        metric_initialized=True, finite_state_status=True, inertial_ba_steps=3,
        episode_id='seed-test', native_child_pid=os.getpid()) if active else None
    start_entry(video, proof=proof)
    if prediction:
        bind_prediction(video)
    return video, NS(online_surface_only=True)


def bind_prediction(video):
    video._activebench_last_imu_prediction = dict(entry=pm._state(video)['entry'],
        source_index=20, time_s=2., slot=1, previous_source_index=10, previous_time_s=1., previous_slot=0,
        pose=video.poses[1].clone(), previous_pose=video.poses[0].clone(), pose_overridden=False)


def finish_regular(video):
    for index in pm.phase_indices(video, 'first', 4):
        before = pm.regular_before(video)
        video.solver_stats['inertial_ba_steps'] += 1
        pm.record_regular(video, 'first', index, ['inertial'], index > 1, before)
    pm.note_culling(video, True)
    return pm.finish_track(video)


@pytest.mark.parametrize('factor', [.5, 1., 4.])
def test_scale_equivariance_prior_shape_and_bounded_same_entry_receipt(factor):
    video, args = fixture(.1 * PRIOR * factor)
    old_seed = float(video.disps[1].mean())
    seed_current(video, args, 1)
    torch.testing.assert_close(video.disps[1], .1 * factor * PRIOR)
    row = finish_regular(video)['keyframe_seed']
    assert row['support_count'] == row['overlap_support_count'] == row['current_prior_support_count'] == 16
    assert row['input_seed'] == old_seed and row['scale'] == pytest.approx(.1 * factor)
    assert row['prior_scale'] == pytest.approx(row['scale'])
    assert row['new_seed'] == pytest.approx(float(video.disps[1].median()))
    assert row['seed_min'] == pytest.approx(.025 * factor)
    assert row['seed_max'] == pytest.approx(.4 * factor)
    assert (row['current_source_index'], row['previous_source_index']) == (20, 10)
    assert (row['prediction_source_index'], row['prediction_time_s'], row['prediction_slot']) == (20, 2., 1)
    assert row['predicted_pose_w2c'] == video.poses[1].tolist()
    assert row['previous_completed_revision'] == 7 and row['previous_completed_inertial_ba_steps'] == 3
    assert row['previous_completed_native_child_pid'] == os.getpid()
    assert row['applied'] and row['skip_reason'] is None and row['wall_time_s'] >= 0



def test_native_schur_limiting_case_preserves_shape_across_six_metric_admissions():
    """Actual scale Schur system at zero parallax; no geometric-quality claim."""
    chol = load_module('depth_seed_chol', FORK / 'estimator/geom/chol.py')
    y, x = torch.meshgrid(torch.linspace(0, 1-1e-6, 4, dtype=torch.float64),
        torch.linspace(0, 1-1e-6, 4, dtype=torch.float64), indexing='ij')
    x, y = x.flatten(), y.flatten()
    j = torch.stack([(1-x)*(1-y), x*(1-y), (1-x)*y, x*y], dim=-1)
    jp, alpha = PRIOR.flatten()[:, None] * j, .01
    for repaired in (False, True):
        previous = .1 * PRIOR
        for _ in range(6):
            video, args = fixture(previous)
            if repaired:
                seed_current(video, args, 1)
                assert pm._state(video)['keyframe_seed']['applied']
            disparity = video.disps[1].flatten().clone()
            scale = prior_scale(disparity, PRIOR.flatten())
            residual = disparity - scale * PRIOR.flatten()
            _, dz, _, valid = chol.schur_solve_mono_prior(
                torch.full((1, 1, 16), alpha, dtype=torch.float64), (-alpha * residual)[None, None],
                (alpha * jp.T @ jp)[None, None, None], (-alpha * jp.T)[None, None, None],
                (alpha * jp.T @ residual)[None, None], return_success=True)
            previous = (disparity + dz[0, 0]).reshape_as(PRIOR)
            assert bool(valid.all())
            torch.testing.assert_close(previous, scale * PRIOR, rtol=1e-12, atol=1e-12)
        expected = 1. if repaired else float(PRIOR.mean()/PRIOR.median())**6
        assert float(previous.median() / .1) == pytest.approx(expected, abs=1e-10)


def test_output_is_not_clipped_and_scale_overflow_is_fatal_before_commit():
    video, args = fixture()
    video.disps_prior[1, 0, 0] = 1000
    seed_current(video, args, 1)
    row = pm._state(video)['keyframe_seed']
    assert row['applied'] and row['seed_max'] == pytest.approx(100.)
    assert row['seed_strict_bound_support_count'] == 15
    video, args = fixture(current_prior=torch.full_like(PRIOR, 1e-320))
    before = video.disps.clone()
    with pytest.raises(ValueError, match='invalid aligned keyframe seed'):
        seed_current(video, args, 1)
    assert torch.equal(video.disps, before)


@pytest.mark.parametrize('count,applied', [(19, False), (20, True)])
def test_five_percent_distinct_destination_threshold(count, applied):
    previous = torch.full((20, 20), .2, dtype=torch.float64)
    prior = torch.zeros_like(previous)
    prior.flatten()[torch.linspace(0, 399, count).long()] = 1
    video, args = fixture(previous, prior, torch.ones_like(prior))
    seed_current(video, args, 1)
    row = pm._state(video)['keyframe_seed']
    assert row['required_support_count'] == 20
    assert row['overlap_support_count'] == count and row['applied'] is applied


def test_extent_boundary_is_inclusive():
    previous = torch.full((8, 8), .2, dtype=torch.float64)
    prior = torch.zeros_like(previous); prior[:, :3] = 1
    video, args = fixture(previous, prior, torch.ones_like(prior))
    seed_current(video, args, 1)
    row = pm._state(video)['keyframe_seed']
    assert row['overlap_x_span'] == 2 and row['applied']

def reference_projection(video):
    """Independent Euclidean ray projection and nearest-surface reference."""
    prev = video.disps[0].numpy()
    h, w = prev.shape
    transforms = CPUSE3(video.poses).matrix.numpy()
    relative = transforms[1] @ np.linalg.inv(transforms[0])
    k0, k1 = video.intrinsics.numpy()
    zbuffer = np.zeros((h, w))
    raw_count = 0
    for y in range(h):
        for x in range(w):
            d = prev[y, x]
            if not (.001 < d < 10 and video.disps_prior[0, y, x] > 0):
                continue
            point = relative @ np.array([(x-k0[2])/k0[0]/d, (y-k0[3])/k0[1]/d, 1/d, 1])
            # The existing native projection's MIN_DEPTH applies to homogeneous Z.
            if point[2] * d <= .2:
                continue
            u, v = k1[0]*point[0]/point[2]+k1[2], k1[1]*point[1]/point[2]+k1[3]
            if 0 <= u <= w-1 and 0 <= v <= h-1:
                raw_count += 1
                yi, xi = int(np.rint(v)), int(np.rint(u))
                zbuffer[yi, xi] = max(zbuffer[yi, xi], 1/point[2])
    return torch.tensor(zbuffer, dtype=torch.float64), raw_count


@pytest.mark.parametrize('rotation,translation', [([.1, -.18, .12], [.15, -.08, .2]),
    ([0, .15, 0], [0, 0, .7]), ([0, 0, 0], [0, 0, 2.])])
def test_actual_native_projection_full_se3_asymmetric_intrinsics_and_zbuffer(rotation, translation):
    y, x = torch.meshgrid(torch.arange(12), torch.arange(16), indexing='ij')
    prior = 1 + x.double()/9 + y.double()/15
    video, args = fixture(.2 * prior, prior, prior.flip(1))
    video.intrinsics = torch.tensor([[12., 10., 6.3, 4.1], [10., 11., 7.1, 5.8]], dtype=torch.float64)
    video.poses[1] = torch.tensor([*translation, *Rotation.from_euler('xyz', rotation).as_quat()])
    bind_prediction(video)
    zbuffer, raw = reference_projection(video)
    overlap = zbuffer > 0
    expected_scale = (zbuffer[overlap]/video.disps_prior[1][overlap]).median()
    seed_current(video, args, 1)
    row = pm._state(video)['keyframe_seed']
    assert row['applied'] and row['projected_support_count'] == raw
    assert row['unique_destination_count'] == int(overlap.sum())
    assert row['scale'] == pytest.approx(float(expected_scale), abs=1e-12)
    torch.testing.assert_close(video.disps[1], video.disps_prior[1] * expected_scale)
    if translation[2] == 2.:
        assert row['projected_support_count'] > row['unique_destination_count']  # nearest surface wins collisions


@pytest.mark.parametrize('case', ['count', 'xspan', 'yspan', 'disjoint', 'behind'])
def test_insufficient_count_extent_disjoint_and_behind_skip_without_scalar_fallback(case):
    previous = torch.full((10, 10), .2, dtype=torch.float64)
    video, args = fixture(previous, torch.ones_like(previous), torch.ones_like(previous))
    if case == 'count':
        video.disps_prior[0].zero_(); video.disps_prior[0, :3, :5] = 1
    elif case == 'xspan':
        video.disps_prior[0].zero_(); video.disps_prior[0, :, :1] = 1  # below the 10% width floor
    elif case == 'yspan':
        video.disps_prior[0].zero_(); video.disps_prior[0, :2] = 1
    elif case == 'disjoint':
        video.poses[1, 0] = 1000
    elif case == 'behind':
        video.poses[1, 2] = -100
    bind_prediction(video)
    before = video.disps.clone()
    seed_current(video, args, 1)
    row = finish_regular(video)['keyframe_seed']
    assert not row['applied'] and row['skip_reason'] == 'insufficient_projected_overlap'
    assert torch.equal(video.disps, before) and row['new_seed'] is None


def test_solver_bounds_and_positive_source_prior_exclude_rays_before_projection():
    previous = torch.full((8, 8), .2, dtype=torch.float64)
    previous[0, :4] = torch.tensor([0., .001, 10., 10.1], dtype=torch.float64)
    prior = torch.ones_like(previous); prior[0, 4] = 0
    video, args = fixture(previous, prior, prior)
    seed_current(video, args, 1)
    row = pm._state(video)['keyframe_seed']
    assert row['support_count'] == row['overlap_support_count'] == 59 and row['applied']
    assert row['scale'] == pytest.approx(.2)
    # An absent destination prior retains the original input, not projected free space.
    assert video.disps[1, 0, 4] == previous.mean()


@pytest.mark.parametrize('missing,reason', [('current', 'current_monocular_prior_absent'),
    ('previous', 'previous_monocular_prior_absent'), ('prediction', 'causal_imu_prediction_absent')])
def test_missing_inputs_are_explicit_unapplied_receipts(missing, reason):
    video, args = fixture(prediction=missing != 'prediction')
    if missing != 'prediction': video.disps_prior[int(missing == 'current')].zero_()
    before = video.disps.clone()
    seed_current(video, args, 1)
    row = finish_regular(video)['keyframe_seed']
    assert not row['applied'] and row['new_seed'] is None and row['skip_reason'] == reason
    assert torch.equal(video.disps, before)


@pytest.mark.parametrize('operand', ['disparity', 'previous_prior', 'current_prior', 'current_disparity', 'poses', 'intrinsics'])
@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -.1])
def test_invalid_state_is_integrity_error_even_outside_support(operand, bad):
    video, args = fixture()
    if operand in ('poses', 'intrinsics'):
        if bad == -.1 and operand == 'poses':
            video.poses[1, 6] = 0
        else: getattr(video, operand).flatten()[0] = bad
    else:
        target = video.disps[int(operand == 'current_disparity')] if 'disparity' in operand else video.disps_prior[int(operand == 'current_prior')]
        target.flatten()[0] = bad
    with pytest.raises(ValueError, match='invalid .*keyframe seed'):
        seed_current(video, args, 1)


@pytest.mark.parametrize('field,bad', [('source_index', 21), ('time_s', 3.), ('slot', 0),
    ('previous_source_index', 9), ('previous_time_s', .5), ('previous_slot', 2), ('pose_overridden', True),
    ('entry', None), ('pose', None), ('previous_pose', None)])
def test_prediction_identity_is_authenticated(field, bad):
    video, args = fixture()
    video._activebench_last_imu_prediction[field] = bad
    with pytest.raises(ValueError, match='prediction'):
        seed_current(video, args, 1)


@pytest.mark.parametrize('mutated', ['pose', 'previous_pose', 'actual_pose'])
def test_prediction_clone_and_actual_pose_cannot_be_modified(mutated):
    video, args = fixture()
    if mutated == 'actual_pose': video.poses[1, 0] += .1
    else: video._activebench_last_imu_prediction[mutated][0] += .1
    with pytest.raises(ValueError, match='prediction pose differs'):
        seed_current(video, args, 1)


@pytest.mark.parametrize('inactive', ['standalone', 'missing_owner_flag', 'no_entry', 'warmup', 'mono_disabled'])
def test_inactive_paths_are_bitwise_unchanged(inactive):
    video, args = fixture(active=inactive != 'warmup')
    if inactive == 'standalone': args.online_surface_only = False
    elif inactive == 'missing_owner_flag': args = NS()
    elif inactive == 'no_entry': video._activebench_postmetric_entry = video._activebench_postmetric_execution = None
    elif inactive == 'mono_disabled': video.disable_mono = True
    before = video.disps.clone()
    seed_current(video, args, 1)
    assert torch.equal(video.disps, before)
    state = pm._state(video)
    assert state is None or state.get('keyframe_seed') is None


def test_metric_flag_without_completed_actual_ba_does_not_activate_seed():
    video, args = fixture(active=False)
    pm._state(video)['finished'] = True
    video.IMU_initialized = True
    start_entry(video)
    before = video.disps.clone()
    seed_current(video, args, 1)
    assert torch.equal(video.disps, before) and not pm._state(video)['entry'].active
    assert pm._state(video).get('keyframe_seed') is None


def test_seed_rejects_wrong_entry_identity_late_and_duplicate_calls():
    video, args = fixture()
    video.kf_source_indices[1] = 21
    with pytest.raises(ValueError, match='source differs'): seed_current(video, args, 1)
    video.kf_source_indices[1] = 20
    pm._state(video)['regular_updates'].append({})
    with pytest.raises(ValueError, match='must precede'): seed_current(video, args, 1)
    pm._state(video)['regular_updates'].clear()
    seed_current(video, args, 1)
    with pytest.raises(ValueError, match='exactly once'): seed_current(video, args, 1)


@pytest.mark.parametrize('path', ['no_frontend_update', 'visual_initialization'])
def test_nonregular_next_entry_cannot_inherit_seed(path):
    video, args = fixture()
    seed_current(video, args, 1); finish_regular(video)
    proof = dict(revision=8, manifest_sha256='b'*64, input_source_index=20, input_time_s=2.,
        metric_initialized=True, finite_state_status=True, inertial_ba_steps=video.solver_stats['inertial_ba_steps'],
        episode_id='seed-test', native_child_pid=os.getpid())
    start_entry(video, 30, 3., proof)
    pm.note_frontend(video, path)
    assert pm.finish_track(video)['keyframe_seed'] is None


def test_nonregular_report_rejects_injected_stale_seed():
    video, _ = fixture()
    pm.note_frontend(video, 'no_frontend_update'); pm._state(video)['keyframe_seed'] = {'applied': True}
    with pytest.raises(ValueError, match='nonregular frontend inherited keyframe seed'): pm.finish_track(video)


def test_actual_frontend_seeds_before_graph_selection_prior_scale_and_first_ba():
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrackFrontend')
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '__update')
    events = []; video, args = fixture()
    def check_seed(event):
        torch.testing.assert_close(video.disps[1], .1 * PRIOR); events.append(event)
    def align(disparity, prior):
        check_seed('prior_scale'); return prior_scale(disparity, prior)
    class FirstBAReached(Exception): pass
    def first_ba(*a, **kw):
        check_seed('first_ba'); raise FirstBAReached
    scope = dict(namespace, prior_scale=align)
    test_class = ast.ClassDef(name='FrontendUnderTest', bases=[], keywords=[], body=[method], decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[test_class], type_ignores=[])),
        str(FORK / 'estimator/track_frontend.py'), 'exec'), scope)
    frontend = scope['FrontendUnderTest']()
    frontend.video, frontend.args, frontend.t1 = video, args, 1
    frontend.graph = NS(corr=None, add_proximity_factors=lambda *a, **kw: check_seed('graph'))
    frontend.frontend_window, frontend.frontend_radius, frontend.frontend_nms, frontend.frontend_thresh = 4, 2, 2, 16.
    frontend.first_pure_tracking = frontend.fast_after_imu = False
    frontend.imu_late_init_from, frontend.iters1 = 0, 4
    frontend.imu_init_after_s = None  # count-triggered IMU initialization (original)
    frontend._FrontendUnderTest__graph_update = first_ba
    video.dscales = torch.ones(2, dtype=torch.float64)
    with pytest.raises(FirstBAReached): frontend._FrontendUnderTest__update(False)
    assert events == ['graph', 'prior_scale', 'first_ba'] and float(video.dscales[1]) == pytest.approx(.1)


# Execute the actual setter and IMU predictor with CPU tensors and a calibrated
# preintegration facade. No CUDA kernels, real IMU integrator, or native BA claim.
depth_tree = ast.parse((FORK / 'estimator/depth_video.py').read_text())
depth_owner = next(n for n in depth_tree.body if isinstance(n, ast.ClassDef) and n.name == 'DepthVideo')
depth_methods = [n for n in depth_owner.body if isinstance(n, ast.FunctionDef)
    and n.name in ('__item_setter', 'init_next_pose')]
for method in depth_methods: method.decorator_list = []
depth_cls = ast.ClassDef(name='DepthUnderTest', bases=[], keywords=[], body=depth_methods, decorator_list=[])
depth_scope = dict(torch=torch, np=np, inverse_depth_prior=lambda d:1/d)
exec(compile(ast.fix_missing_locations(ast.Module(body=[depth_cls], type_ignores=[])),
    str(FORK / 'estimator/depth_video.py'), 'exec'), depth_scope)


def setter_fixture(monkeypatch, active=True, owner=True, index=1, initialized=True, override=None):
    monkeypatch.setitem(sys.modules, 'native_post_metric', pm)
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda tensor, *a, **kw:tensor)
    source, args = fixture(active=active, prediction=False)
    video = depth_scope['DepthUnderTest']()
    video.__dict__.update(source.__dict__)
    video.IMU_initialized = initialized
    video.poses = video.poses.float()
    video.disps, video.disps_prior, video.intrinsics = video.disps.float(), video.disps_prior.float(), video.intrinsics.float()
    video.args = NS(online_surface_only=owner); video.IMU_poseinit_after = 20
    video.counter = NS(value=1); video.ensure_capacity = lambda n:None
    video.tstamp = torch.zeros(2); video.images = torch.zeros(2, 3, 4, 4)
    video.imus = np.ones((2, 7)); video.Rwg = np.eye(3); video.use_imu_cpp = True
    video.Tcb = NS(matrix=lambda:torch.eye(4))
    video.velos_w = torch.zeros(2, 3); video.biass_w = torch.zeros(2, 6)
    preint = NS(dT=1., g=np.zeros(3), cov=np.eye(9)*1e-8,
        get_updated_dP=lambda:np.array([.1, .2, .3]), get_updated_dV=lambda:np.array([.01, .02, .03]),
        get_updated_dR_log=lambda:np.array([.03, .05, .07]))
    video.preints = {(0, 1):preint}; video._DepthUnderTest__preintegrate = lambda i:None
    calls = []
    predictor = video.init_next_pose
    def actual_predict(i, use_uncer):
        calls.append((i, use_uncer)); predictor(i, use_uncer=use_uncer)
    video.init_next_pose = actual_predict
    item = (20, torch.zeros(3, 4, 4), override, None, None, None, None, 0., 0., 0., 2.)
    video.fmaps = video.nets = video.inps = torch.zeros(2)
    return video, item, calls


def test_actual_initialized_imu_prediction_before_legacy_index20_and_seed_binding(monkeypatch):
    video, item, calls = setter_fixture(monkeypatch)
    video._DepthUnderTest__item_setter(1, item)
    assert calls == [(1, True)]
    receipt = video._activebench_last_imu_prediction
    assert receipt['pose'].data_ptr() != video.poses[1].data_ptr()
    expected_rotation = Rotation.from_rotvec([.03, .05, .07]).inv()
    np.testing.assert_allclose(Rotation.from_quat(video.poses[1, 3:].numpy()).as_matrix(),
        expected_rotation.as_matrix(), atol=1e-7)
    np.testing.assert_allclose(video.poses[1, :3].numpy(), -expected_rotation.apply([.1, .2, .3]), atol=1e-7)
    seed_current(video, video.args, 1)  # authenticated real prediction, even if overlap is insufficient
    assert pm._state(video)['keyframe_seed']['prediction_slot'] == 1


@pytest.mark.parametrize('active,owner,initialized', [(False, True, False), (False, True, True), (True, False, True)])
def test_predictor_default_inactive_and_uninitialized_below20_unchanged(monkeypatch, active, owner, initialized):
    video, item, calls = setter_fixture(monkeypatch, active, owner, initialized=initialized)
    before = video.poses.clone(); video._DepthUnderTest__item_setter(1, item)
    assert calls == [] and torch.equal(video.poses, before)


@pytest.mark.parametrize('bad', ['no_preint', 'bad_cov', 'bad_dt', 'bad_gravity', 'bad_pose', 'bad_velocity'])
def test_early_prediction_requires_real_preintegration_and_finite_initialized_state(monkeypatch, bad):
    video, item, calls = setter_fixture(monkeypatch)
    if bad == 'no_preint': video.preints.clear()
    elif bad == 'bad_cov': video.preints[(0, 1)].cov = np.array([0.])
    elif bad == 'bad_dt': video.preints[(0, 1)].dT = float('nan')
    elif bad == 'bad_gravity': video.Rwg = None
    elif bad == 'bad_pose': video.poses[0, 6] = 0
    elif bad == 'bad_velocity': video.velos_w[0, 0] = float('nan')
    with pytest.raises(ValueError, match='IMU prediction'): video._DepthUnderTest__item_setter(1, item)
    assert not calls


def test_item_pose_override_cannot_earn_authenticated_seed(monkeypatch):
    video, item, calls = setter_fixture(monkeypatch, override=torch.tensor([0.,0,0,0,0,0,1]))
    video._DepthUnderTest__item_setter(1, item)
    assert calls == [(1, True)]
    with pytest.raises(ValueError, match='prediction source/slot'): seed_current(video, video.args, 1)


@pytest.mark.parametrize('initialized,expected_calls', [(True, [(20, True)]), (False, [])])
def test_standalone_legacy_index20_threshold_is_preserved(monkeypatch, initialized, expected_calls):
    video, item, calls = setter_fixture(monkeypatch, active=False, owner=False, initialized=initialized)
    video.counter.value = 20
    video.kf_source_indices, video.kf_stamps = {19:10}, {19:1.}
    video.preints = {(19, 20):video.preints[(0, 1)]}
    for name in ('poses', 'disps', 'disps_prior', 'intrinsics', 'images', 'velos_w', 'biass_w'):
        value = getattr(video, name)
        setattr(video, name, value[:1].repeat(21, *([1] * (value.ndim-1))))
    video.tstamp = torch.zeros(21)
    video.fmaps = video.nets = video.inps = torch.zeros(21)
    video._DepthUnderTest__item_setter(20, item)
    assert calls == expected_calls
    assert not hasattr(video, '_activebench_last_imu_prediction')
