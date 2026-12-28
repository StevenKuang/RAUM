"""seed_concentration_gate (stage gate 1): CPU contracts.

The fork's pure decision, gauge-generation history, option validation and the actual seed_current_metric_disparity
are executed from the fork's AST on CPU stand-ins: the production pinhole/projective math and native_post_metric run
intact, the SE3 group is a matrix facade (as tests/raum/test_depth_initialization.py). The default 'none' is
compared bitwise with the pre-change function (a byte copy in the test fixtures). No CUDA, no BA and no claim about
the GPU replay or flights (stage gates 2-3).
"""
import ast
import importlib.util
import io
import math
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch
import yaml
from scipy.spatial.transform import Rotation

from activebench.configuration import expand_text

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / 'native'
SOURCE = FORK / 'estimator/track_frontend.py'
GATE_NAMES = ('SEED_CONCENTRATION_GATES', 'SEED_CONCENTRATION_V1', 'seed_concentration_gate_setting',
              'seed_reference_scale', 'seed_concentration_decision', 'seed_gate_history', 'seed_gate_text')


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
                Rotation.from_quat(data[..., 3:].reshape(-1, 4).numpy()).as_matrix(), dtype=data.dtype).reshape(*shape, 3, 3)
            self.matrix[..., :3, 3] = data[..., :3]

    def __getitem__(self, index):
        return CPUSE3(self.matrix[index])

    def inv(self):
        return CPUSE3(torch.linalg.inv(self.matrix))

    def __mul__(self, other):
        if isinstance(other, CPUSE3):
            return CPUSE3(self.matrix @ other.matrix)
        return (self.matrix @ other[..., None])[..., 0]


pm = load_module('seed_gate_postmetric', FORK / 'native_post_metric.py')
pinhole = load_module('seed_gate_pinhole', FORK / 'estimator/geom/pinhole.py')
projection = dict(torch=torch, SE3=CPUSE3, Sim3=type('UnusedSim3', (), {}),
                  proj_pinhole=pinhole.proj_pinhole, iproj_pinhole=pinhole.iproj_pinhole)
projection_tree = ast.parse((FORK / 'estimator/geom/projective_ops.py').read_text())
exec(compile(ast.Module(body=[n for n in projection_tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))],
                        type_ignores=[]), str(FORK / 'estimator/geom/projective_ops.py'), 'exec'), projection)
CLOCK = NS(monotonic=lambda: 123.)   # receipts compare whole, wall_time_s included


def frontend_namespace(path, names):
    tree = ast.parse(path.read_text())
    scope = dict(torch=torch, post_metric=pm, math=math, time=CLOCK, lietorch=NS(SE3=CPUSE3),
                 pops=NS(projective_transform=projection['projective_transform']))
    prior_tree = ast.parse((FORK / 'estimator/mono_priors.py').read_text())
    exec(compile(ast.Module(body=[n for n in prior_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prior_scale'],
                            type_ignores=[]), str(FORK / 'estimator/mono_priors.py'), 'exec'), scope)
    selected = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
                or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
    assert {getattr(n, 'name', None) or n.targets[0].id for n in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return scope


NEW = frontend_namespace(SOURCE, GATE_NAMES + ('seed_current_metric_disparity',))
decide, reference, setting = NEW['seed_concentration_decision'], NEW['seed_reference_scale'], NEW['seed_concentration_gate_setting']
V1 = NEW['SEED_CONCENTRATION_V1']
SETTINGS = pm.Settings('completed_balanced_v1', 'post_metric_completed_0p5s_v1', .5)
H = W = 20
y_, x_ = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing='ij')
PRIOR = 1 + x_ / 19 + y_ / 38                     # MoGe-like inverse depth, 1 .. 2.5
NEAR = y_ < 11                                     # 220 of 400 pixels: a near occluder over 55 % of the overlap
GENERATION = 5


# ---- the pure decision ----------------------------------------------------------------------------------------------

def test_thresholds_are_the_plan_values():
    assert V1 == dict(concentration_band=math.log(1.5), min_concentration=.7, max_log_scale_jump=math.log(6.),
                      min_reference_scales=3)
    assert NEW['SEED_CONCENTRATION_GATES'] == ('none', 'v1')


@pytest.mark.parametrize('outliers,accepted', [(3, True), (4, False)])
def test_concentration_is_the_fraction_within_log_1_5_and_rejects_below_0_7(outliers, accepted):
    ratio = torch.tensor([1.] * (10 - outliers) + [10.] * outliers)
    row = decide(ratio, 1., [])
    assert row['concentration'] == pytest.approx((10 - outliers) / 10)
    assert row['accepted'] is accepted and row['decision'] == ('accepted' if accepted else 'rejected')
    assert row['reason'] == (None if accepted else 'low_concentration')
    assert row['ref'] is None and row['ref_count'] == 0 and row['log_scale_to_ref'] is None


@pytest.mark.parametrize('value,inside', [(1.49, True), (1.51, False), (1 / 1.49, True), (1 / 1.51, False)])
def test_concentration_band_is_symmetric_in_log(value, inside):
    ratio = torch.tensor([2.] * 7 + [2. * value] * 3, dtype=torch.float32)   # float32 as on the device
    assert decide(ratio, 2., [])['concentration'] == pytest.approx(1. if inside else .7)


def test_reference_is_the_true_median_of_at_least_three_scales():
    assert reference([]) is None and reference([1., 2.]) is None
    assert reference([3., 1., 2.]) == 2. and reference([10., 1., 3., 2.]) == 2.5
    assert decide(torch.ones(5), 1., [1., 2.])['ref'] is None


@pytest.mark.parametrize('scale,accepted', [(6., True), (6.0001, False), (1 / 5.999, True), (1 / 6.0001, False)])
def test_scale_jump_beyond_6x_of_the_reference_rejects_a_concentrated_seed(scale, accepted):
    row = decide(torch.full((8,), scale), scale, [1., 1., 1.])
    assert row['concentration'] == 1. and row['ref'] == 1. and row['ref_count'] == 3
    assert row['log_scale_to_ref'] == pytest.approx(abs(math.log(scale)))
    assert row['accepted'] is accepted and row['reason'] == (None if accepted else 'scale_jump')


def test_both_reasons_are_reported():
    ratio = torch.tensor([.05] * 6 + [1.] * 4)
    row = decide(ratio, .05, [1., 1.1, .9])
    assert row['reason'] == 'low_concentration+scale_jump' and row['decision'] == 'rejected'


@pytest.mark.parametrize('ratio,scale', [(torch.ones(0), 1.), (torch.ones(3), 0.), (torch.ones(3), -1.),
                                         (torch.ones(3), float('inf')), (torch.ones(3), float('nan'))])
def test_empty_overlap_or_invalid_scale_are_errors(ratio, scale):
    with pytest.raises(ValueError, match='seed concentration gate'):
        decide(ratio, scale, [])


def test_nonfinite_or_nonpositive_ratios_count_outside_the_band():
    ratio = torch.tensor([1.] * 6 + [float('inf'), 0., float('nan'), -1.])
    row = decide(ratio, 1., [])
    assert row['concentration'] == pytest.approx(.6) and row['reason'] == 'low_concentration'


def test_history_follows_the_gauge_generation():
    video = NS(dynamics_geometry_generation=3)
    history = NEW['seed_gate_history'](video)
    assert history == dict(gauge_generation=3, scales=[], resets=0)
    history['scales'] += [1., 2., 3.]
    assert NEW['seed_gate_history'](video) is history
    video.dynamics_geometry_generation = 5           # the metric rescale and the IMU initialisation (+2)
    assert NEW['seed_gate_history'](video) == dict(gauge_generation=5, scales=[], resets=1)
    for bad in (True, -1, 5.):
        video.dynamics_geometry_generation = bad
        with pytest.raises(ValueError, match='gauge generation'):
            NEW['seed_gate_history'](video)


# ---- option ---------------------------------------------------------------------------------------------------------

def test_option_values():
    assert setting({}) == 'none' and setting(dict(seed_concentration_gate='none')) == 'none'
    assert setting(dict(seed_concentration_gate='v1')) == 'v1'
    for bad in ('V1', 'v2', '', None, True, 1, ['v1']):
        with pytest.raises(ValueError, match='seed_concentration_gate'):
            setting(dict(seed_concentration_gate=bad))


def frontend_init_statements():
    tree = ast.parse(SOURCE.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrackFrontend')
    init = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    picked = [n for n in init.body if 'seed_concentration_gate' in ast.unparse(n)]
    assert [type(n) for n in picked] == [ast.Assign, ast.If]
    assert ast.unparse(picked[0]) == 'self.video.seed_concentration_gate = seed_concentration_gate_setting(config)'
    return picked


@pytest.mark.parametrize('config,disable_mono,expected', [({}, True, 'none'), (dict(seed_concentration_gate='v1'), False, 'v1'),
                                                         (dict(seed_concentration_gate='v1'), True, None)])
def test_actual_frontend_init_declares_the_option_on_the_video(config, disable_mono, expected):
    """The TrackFrontend.__init__ statements (Tracking.frontend section) put the validated value on the video."""
    scope = dict(NEW)
    function = ast.parse('def init_under_test(self, config):\n    pass\n').body[0]
    function.body = frontend_init_statements()
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(SOURCE), 'exec'), scope)
    frontend = NS(video=NS(disable_mono=disable_mono))
    if expected is None:
        with pytest.raises(ValueError, match='requires the monocular prior'):
            scope['init_under_test'](frontend, config)
    else:
        scope['init_under_test'](frontend, config)
        assert frontend.video.seed_concentration_gate == expected


# ---- the actual seed on CPU ------------------------------------------------------------------------------------------

def proof(video, revision, source, stamp, tracked=0):
    row = dict(revision=revision, manifest_sha256='%064x' % revision, input_source_index=source, input_time_s=stamp,
               metric_initialized=True, finite_state_status=True, inertial_ba_steps=video.solver_stats['inertial_ba_steps'],
               episode_id='seed-gate-test', native_child_pid=os.getpid())
    if tracked:   # Publication.per_batch last_selected_v1: an earlier (bridge) frame of the batch did not publish
        row.update(tracked_since_commit=tracked, entry_inertial_ba_steps=video.solver_stats['inertial_ba_steps'],
                   entry_metric_initialized=True)
    return row


def begin(video, source, stamp, previous_proof):
    pm.begin_track(video, SETTINGS, source, stamp, previous_proof)
    pm.motion_threshold(video, source, stamp)
    pm.record_admission(video, source, stamp, dict(input_source_index=source, input_time_s=stamp), 1.)
    pm.note_frontend(video, 'regular_update')
    assert pm._state(video)['entry'].active


def bind_prediction(video):
    video._activebench_last_imu_prediction = dict(entry=pm._state(video)['entry'],
        source_index=video.kf_source_indices[1], time_s=video.kf_stamps[1], slot=1,
        previous_source_index=video.kf_source_indices[0], previous_time_s=video.kf_stamps[0], previous_slot=0,
        pose=video.poses[1].clone(), previous_pose=video.poses[0].clone(), pose_overridden=False)


def make_video(previous, prior=None, current_prior=None, gate=None, history=None, generation=GENERATION, tracked=0,
               prediction=True):
    previous = torch.as_tensor(previous, dtype=torch.float64).clone()
    prior = (PRIOR if prior is None else torch.as_tensor(prior, dtype=torch.float64)).clone()
    current_prior = (PRIOR if current_prior is None else torch.as_tensor(current_prior, dtype=torch.float64)).clone()
    video = NS(IMU_initialized=True, solver_stats={'inertial_ba_steps': 3}, _activebench_postmetric_episode_id='seed-gate-test',
               disable_mono=False, disps=torch.stack([previous, torch.full_like(previous, previous.mean())]),
               disps_prior=torch.stack([prior, current_prior]), kf_source_indices={0: 10, 1: 20}, kf_stamps={0: 1., 1: 2.},
               poses=torch.tensor([[0., 0, 0, 0, 0, 0, 1]] * 2, dtype=torch.float64),
               intrinsics=torch.tensor([[20., 20., 9.5, 9.5]] * 2, dtype=torch.float64),
               dynamics_geometry_generation=generation)
    if gate is not None:
        video.seed_concentration_gate = gate
    if history is not None:
        video._seed_concentration_history = dict(gauge_generation=GENERATION, scales=list(history), resets=0)
    begin(video, 20, 2., proof(video, 7, 15, 1.5, tracked))
    if prediction:
        bind_prediction(video)
    return video


def seed(video, scope=NEW):
    output = io.StringIO()
    with redirect_stdout(output):
        scope['seed_current_metric_disparity'](video, NS(online_surface_only=True), 1)
    return pm._state(video)['keyframe_seed'], output.getvalue()


def finish_regular(video):
    for index in pm.phase_indices(video, 'first', 4):
        before = pm.regular_before(video)
        video.solver_stats['inertial_ba_steps'] += 1
        pm.record_regular(video, 'first', index, ['inertial'], False, before)
    pm.note_culling(video, False)
    for index in pm.phase_indices(video, 'second', 2):
        before = pm.regular_before(video)
        video.solver_stats['inertial_ba_steps'] += 1
        pm.record_regular(video, 'second', index, ['inertial'], False, before)
    return pm.finish_track(video)


def flat(video):
    return torch.full_like(PRIOR, float(video.disps[0].mean()))


TWO_POPULATIONS = PRIOR * torch.where(NEAR, .05, 1.09)   # previous disparity / current prior: 0.05 on 55 %, 1.09 on 45 %


def cases():
    """Fixture builders for the bit-identity check: every branch of the seed."""
    def moved(**kw):
        video = make_video(.2 * PRIOR, PRIOR, PRIOR.flip(1), **kw)
        video.intrinsics = torch.tensor([[20., 19., 9.3, 9.8], [19., 21., 9.6, 9.1]], dtype=torch.float64)
        video.poses[1] = torch.tensor([.05, -.03, .1, *Rotation.from_euler('xyz', [.05, -.08, .04]).as_quat()])
        bind_prediction(video)
        return video

    def overlap(**kw):
        prior = torch.zeros_like(PRIOR)
        prior[:3, :5] = 1
        return make_video(.2 * PRIOR, prior, PRIOR, **kw)
    return dict(clean=lambda **kw: make_video(.3 * PRIOR, **kw),
                moge_off_3x=lambda **kw: make_video(PRIOR, PRIOR, PRIOR / 3, **kw),
                two_populations=lambda **kw: make_video(TWO_POPULATIONS, **kw),
                jump=lambda **kw: make_video(PRIOR, PRIOR, PRIOR / 10, **kw),
                insufficient_overlap=overlap, moved=moved,
                no_prediction=lambda **kw: make_video(.3 * PRIOR, prediction=False, **kw),
                no_previous_prior=lambda **kw: make_video(.3 * PRIOR, torch.zeros_like(PRIOR), **kw),
                no_current_prior=lambda **kw: make_video(.3 * PRIOR, PRIOR, torch.zeros_like(PRIOR), **kw))


def test_unknown_gate_value_on_the_video_is_an_integrity_error():
    video = make_video(.3 * PRIOR, gate='v2')
    with pytest.raises(ValueError, match='invalid seed concentration gate'):
        seed(video)


def test_low_concentration_alone_rejects_without_a_scale_jump():
    video = make_video(PRIOR * torch.where(NEAR, .5, 1.), gate='v1', history=[1., 1., 1.])
    gate = seed(video)[0]['concentration_gate']
    assert gate['reason'] == 'low_concentration' and gate['log_scale_to_ref'] == pytest.approx(math.log(2.))


def test_a_concentrated_scale_jump_beyond_6x_is_rejected():
    video = make_video(PRIOR, PRIOR, PRIOR / 10, gate='v1', history=[1., 1., 1.])
    row, _ = seed(video)
    gate = row['concentration_gate']
    assert gate['concentration'] == 1. and gate['reason'] == 'scale_jump' and gate['candidate_scale'] == pytest.approx(10.)
    assert torch.equal(video.disps[1], (PRIOR / 10) * 1.)


@pytest.mark.parametrize('case,reason', [('insufficient_overlap', 'insufficient_projected_overlap'),
    ('no_prediction', 'causal_imu_prediction_absent'), ('no_previous_prior', 'previous_monocular_prior_absent')])
def test_unaligned_keyframes_start_from_prior_times_reference(case, reason):
    video = cases()[case](gate='v1', history=[.7, .8, .9, 1.])
    row, out = seed(video)
    gate = row['concentration_gate']
    assert not row['applied'] and row['skip_reason'] == reason
    assert gate['decision'] == 'not_evaluated' and gate['reason'] == reason and gate['concentration'] is None
    assert gate['ref'] == pytest.approx(.85) and gate['fallback'] == 'prior_times_reference'
    assert torch.equal(video.disps[1], PRIOR * gate['ref']) and gate['fallback_scale'] == gate['ref']
    assert out.startswith('[SEED] keyframe 1 source 20 2.00 s: NOT_EVALUATED ' + reason)


def test_fallback_scales_only_valid_prior_pixels():
    current = PRIOR.clone()
    current[:, :4] = 0
    video = make_video(.2 * PRIOR, torch.zeros_like(PRIOR), current, gate='v1', history=[2., 2., 2.])
    fill = flat(video)
    row, _ = seed(video)
    assert row['concentration_gate']['fallback_support_count'] == H * (W - 4)
    assert torch.equal(video.disps[1], torch.where(current > 0, current * 2., fill))


def test_absent_current_prior_keeps_the_flat_fill():
    video = cases()['no_current_prior'](gate='v1', history=[1., 1., 1.])
    fill = flat(video)
    row, out = seed(video)
    assert row['skip_reason'] == 'current_monocular_prior_absent'
    assert row['concentration_gate']['fallback'] == 'previous_mean_fill' and torch.equal(video.disps[1], fill) and out == ''


def test_the_frame_after_a_per_batch_bridge_runs_the_same_seed_and_fallback():
    """Publication.per_batch last_selected_v1 tracks [bridge, latest]: the bridge enters with the last publication's
    proof (tracked_since_commit 0, the path of every other v1 test here; its report is never published) and the
    publishing frame after it with tracked_since_commit 1. That frame takes the same seed and fallback."""
    prior = torch.zeros_like(PRIOR)
    prior[:3, :5] = 1
    video = make_video(.2 * PRIOR, prior, PRIOR, gate='v1', history=[1., 1., 1.], tracked=1)
    assert pm._state(video)['entry'].previous_completed_proof.tracked_since_commit == 1
    row, _ = seed(video)
    assert row['skip_reason'] == 'insufficient_projected_overlap'
    assert row['concentration_gate']['fallback'] == 'prior_times_reference' and torch.equal(video.disps[1], PRIOR * 1.)


def test_reference_resets_on_a_gauge_change():
    video = make_video(TWO_POPULATIONS, gate='v1', history=[1., 1., 1.], generation=GENERATION + 2)
    fill = flat(video)
    row, _ = seed(video)
    gate = row['concentration_gate']
    assert gate['gauge_generation'] == GENERATION + 2 and gate['ref'] is None and gate['ref_count'] == 0
    assert gate['decision'] == 'rejected' and gate['reason'] == 'low_concentration'
    assert gate['fallback'] == 'previous_mean_fill' and torch.equal(video.disps[1], fill)
    assert video._seed_concentration_history == dict(gauge_generation=GENERATION + 2, scales=[], resets=1)


def advance(video, current_prior, revision):
    """The next keyframe on the same video: the frontend's slot shift, flat fill (TrackFrontend.__update) and the
    completed proof of the last track."""
    report = finish_regular(video)
    video.disps[0], video.disps_prior[0] = video.disps[1].clone(), video.disps_prior[1].clone()
    video.disps[1] = video.disps[0].mean()
    video.disps_prior[1] = current_prior
    source, stamp = video.kf_source_indices[1], video.kf_stamps[1]
    video.kf_source_indices, video.kf_stamps = {0: source, 1: source + 10}, {0: stamp, 1: stamp + .5}
    begin(video, source + 10, stamp + .5, proof(video, revision, source, stamp))
    bind_prediction(video)
    return report


def test_hover_sequence_rejects_the_bimodal_seed_and_recovers_the_chain():
    """Three clean seeds build ref; the run-06 bimodal overlap is rejected and seeded at prior x ref; the next
    keyframe aligns to that keyframe at the reference scale (none would carry 0.05 x)."""
    video = make_video(PRIOR, gate='v1')
    reports = []
    for revision, scale in zip((8, 9, 10), (1., 1.25, .8)):
        row, _ = seed(video)
        assert row['applied'] and row['concentration_gate']['decision'] == 'accepted'
        reports.append(advance(video, PRIOR / scale, revision))
    assert video._seed_concentration_history['scales'] == pytest.approx([1., 1., 1.25])
    # The person fills the view: the predecessor's disparity is the same surface, the current prior sees a near group.
    video.disps_prior[1] = PRIOR * torch.where(NEAR, 1 / .05, 1.)
    row, _ = seed(video)
    assert row['concentration_gate']['reason'] == 'low_concentration+scale_jump'
    expected_ref = 1.
    torch.testing.assert_close(video.disps[1], video.disps_prior[1] * expected_ref, rtol=0, atol=0)
    reports.append(advance(video, PRIOR * torch.where(NEAR, 1 / .05, 1.), 11))
    assert reports[-1]['keyframe_seed']['concentration_gate']['fallback'] == 'prior_times_reference'   # in the report
    row, _ = seed(video)
    assert row['applied'] and row['scale'] == pytest.approx(expected_ref)
    assert video._seed_concentration_history['scales'] == pytest.approx([1., 1., 1.25, 1.])
    assert all(r['keyframe_seed']['concentration_gate']['policy'] == 'seed_concentration_gate_v1' for r in reports)


def test_receipt_text_handles_absent_values():
    row = dict(current_slot=3, current_source_index=40, current_time_s=4.25, concentration_gate=dict(
        decision='not_evaluated', reason='causal_imu_prediction_absent', concentration=None, candidate_scale=None,
        ref=None, ref_count=1, gauge_generation=2, fallback='previous_mean_fill'))
    assert NEW['seed_gate_text'](row) == ('[SEED] keyframe 3 source 40 4.25 s: NOT_EVALUATED causal_imu_prediction_absent '
                                          '(c n/a, scale n/a, ref n/a of 1, generation 2) -> previous_mean_fill')
