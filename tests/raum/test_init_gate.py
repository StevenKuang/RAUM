"""Initialization acceptance gate (init_gate_v1): CPU contracts.

The gate's module-level logic and the TrackFrontend attempt methods are executed from the fork's AST on
synthetic CPU stand-ins (no CUDA, no native BA claim): decisions on the measured good/failed signatures,
bit-exact rollback, re-arm/failed transitions, the manifest field contract, defaults-off on the inherited
fork configs, and the journal rows. The three initializer stages themselves run only in the GPU replays.
"""
import ast
import copy
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import yaml
from recipes import WORKING_NATIVE_CONFIG

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / 'native'
SOURCE = FORK / 'estimator/track_frontend.py'
HELPERS = ('INIT_GATE_DEFAULTS', 'INIT_STATUSES', 'INIT_JOURNAL_NAME', 'INIT_ROW_BULK', 'INIT_PREINT_SCALE', 'init_gate_settings',
           'initial_initialization_state', 'camera_centers', 'sim3_consistency', 'gravity_angle_deg',
           'preint_window_residuals', 'snapshot_initializer_state', 'restore_initializer_state', 'init_gate_decision',
           '_finite_json', 'InitializationJournal', 'init_row_text', 'WINDOW_SELECT_DEFAULTS', 'leading_outlier_drop', 'WARMUP_DEFAULTS', 'WARMUP_CHECK_DEFAULTS', 'warmup_settings', 'warmup_statistics')
METHODS = ('_initialization_state', '_initialization_deadline', '_begin_initialization_attempt',
           '_finish_initialization_attempt', '__update')
GOOD = dict(stage_log_ratio=math.log(1.007), window_consistency=.005, chi2_before=120., chi2_after=80.,
            gravity_deg_change=.3, finite_state=True, max_speed_m_s=.5)
# Measured on a 300 s flight on apartment_1 at D0: joint/inertial-only scale 0.624/0.49 = 1.27,
# window Sim(3) residual 10.2 % of the extent.
FAILED = dict(GOOD, stage_log_ratio=math.log(1.273), window_consistency=.102)


def namespace():
    tree = ast.parse(SOURCE.read_text())
    selected = [n for n in tree.body if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in HELPERS)
                or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in HELPERS for t in n.targets))]
    assert {getattr(n, 'name', None) or n.targets[0].id for n in selected} == set(HELPERS)
    scope = dict(torch=torch, np=np, math=math, json=json, time=__import__('time'), Path=Path)
    mono = ast.parse((FORK / 'estimator/mono_priors.py').read_text())
    exec(compile(ast.Module(body=[n for n in mono.body if isinstance(n, ast.FunctionDef) and n.name == 'prior_scale'], type_ignores=[]), 'mono_priors.py', 'exec'), scope)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), 'exec'), scope)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrackFrontend')
    methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert {n.name for n in methods} == set(METHODS)
    node = ast.ClassDef(name='Frontend', bases=[], keywords=[], body=methods, decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(SOURCE), 'exec'), scope)
    return scope


NS_ = namespace()
GATE = NS_['init_gate_settings'](dict(init_gate=dict(enabled=True)))


def resolved_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    parent = cfg.pop('inherit_from', None)

    def merge(base, child):
        for k, v in child.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                merge(base[k], v)
            else:
                base[k] = v
        return base
    return merge(resolved_config(FORK / parent), cfg) if parent else cfg


class Integrator:
    """IMU preintegration stand-in with the imu.IMUIntegrator interface the gate uses."""
    def __init__(self, error):
        self.error = np.asarray(error, dtype=np.float64)
        self.info = np.eye(9)
        self.bias = None

    def set_new_bias(self, bias):
        self.bias = np.array(bias, copy=True)

    def compute_error(self, T0, T1, V0, V1, Rwg, scale=1):
        return self.error * scale


class Pose:
    def __init__(self, matrix):
        self.m = matrix

    def inv(self):
        return Pose(torch.linalg.inv(self.m))

    def matrix(self):
        return self.m


class Poses:
    def __getitem__(self, index):
        return Pose(torch.eye(4, dtype=torch.float64))


def video_fixture(n=24, t1=20, dynamics=True, pgobuf=True):
    g = torch.Generator().manual_seed(7)
    preints = {(i - 1, i): Integrator(torch.rand(9, generator=g).tolist()) for i in range(1, t1)}
    video = NS(IMU_initialized=False, Rwg=None, init_g=np.array([0., 0., -9.81]), fixed_mean_bias=None, preints=preints,
               poses=torch.cat([torch.rand(n, 3, generator=g), torch.tensor([[0., 0., 0., 1.]] * n)], 1),
               disps=torch.rand(n, 4, 5, generator=g), disps_up=torch.rand(n, 8, 10, generator=g),
               dscales=torch.rand(n, 2, 2, generator=g), velos_w=torch.rand(n, 3, generator=g), biass_w=torch.rand(n, 6, generator=g),
               kf_stamps={i: 10. + .4 * i for i in range(n)}, kf_source_indices={i: 4 * i for i in range(n)},
               dynamics_geometry_generation=3, counter=NS(value=t1))
    video.dynamics = NS(uncertainties=torch.rand(n, 4, 5, generator=g), observed=torch.zeros(n, dtype=torch.bool), theta=torch.rand(4, generator=g)) if dynamics else None
    video.pgobuf = NS(rel_N=NS(value=5), rel_poses=torch.rand(8, 7, generator=g), rel_covs=torch.rand(8, 6, generator=g)) if pgobuf else None
    return video


def frontend_fixture(tmp_path, gate=None, video=None, t1=20, t0=14, init_after_s=18.):
    frontend = NS_['Frontend']()
    video = video if video is not None else video_fixture(t1=t1)
    frontend.__dict__.update(video=video, t1=t1, scale=1., imu_init_window_start=t0, imu_init_after_s=init_after_s,
                             imu_late_init_from=t1, warmup=10, init_gate=gate,
                             init_journal=NS_['InitializationJournal'](tmp_path))
    video.initialization = NS_['initial_initialization_state'](gate)
    return frontend, video


def simulate_stages(frontend, video, attempt, stats, scale2=.49, scale3=.624):
    """Mutate everything the three stages, upsample, reintegrate_all and rescale write, as the GPU path does,
    then hand the gate the attempt statistics."""
    t1 = frontend.t1
    attempt['Rwg_stage1'] = np.eye(3)
    attempt['scale_stage2'] = scale2
    video.velos_w[:t1] += 1.
    video.biass_w[:t1] -= 1.
    video.preints = {(i - 1, i): Integrator(np.ones(9)) for i in range(1, t1)}   # reintegrate_all
    attempt['stage2_exit'] = dict(edges=t1 - 1 - frontend.imu_init_window_start, chi2=stats['chi2_before'], chi2_edges=[], position_rms_m=.01)
    video.poses[:t1, :3] *= 1.5
    video.disps[:t1] /= 1.5
    video.disps_up[:t1] /= 1.5
    video.dscales[:t1] /= 1.5
    if video.dynamics is not None:
        video.dynamics.uncertainties[:t1] += .5
        video.dynamics.observed[:t1] = True
        video.dynamics.theta += 1.
    if video.pgobuf is not None:
        video.pgobuf.rel_poses[:5] *= 2.
        video.pgobuf.rel_covs[:5] *= 4.
    video.Rwg = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    video.dynamics_geometry_generation += 2
    attempt['stage3_exit'] = dict(edges=attempt['stage2_exit']['edges'], chi2=stats['chi2_after'], chi2_edges=[], position_rms_m=.01)
    attempt['scale_stage3'] = scale3
    frontend.scale = scale3


def run_attempt(frontend, video, stats, scale2=.49, scale3=.624):
    """One synthetic attempt through the real _begin/_finish methods; the window Sim(3) residual and the
    gravity/speed statistics are taken from `stats` by patching the pure helpers for this call."""
    gate = frontend.init_gate
    attempt = frontend._begin_initialization_attempt(frontend.imu_init_window_start, gate)
    simulate_stages(frontend, video, attempt, stats, scale2, scale3)
    original = dict(sim3=NS_['sim3_consistency'], gravity=NS_['gravity_angle_deg'], decision=NS_['init_gate_decision'])
    NS_['sim3_consistency'] = lambda a, b: (scale3, stats['window_consistency'], 1.)
    NS_['gravity_angle_deg'] = lambda a, b, g: stats['gravity_deg_change']
    captured = io.StringIO()
    try:
        with redirect_stdout(captured):
            row = frontend._finish_initialization_attempt(attempt, gate)
    finally:
        NS_['sim3_consistency'], NS_['gravity_angle_deg'] = original['sim3'], original['gravity']
    return row, captured.getvalue()


def state_bytes(video):
    arrays = {k: getattr(video, k).clone() for k in ('poses', 'disps', 'disps_up', 'dscales', 'velos_w', 'biass_w')}
    if video.dynamics is not None:
        arrays.update(d_unc=video.dynamics.uncertainties.clone(), d_obs=video.dynamics.observed.clone(), d_theta=video.dynamics.theta.clone())
    if video.pgobuf is not None:
        arrays.update(p_poses=video.pgobuf.rel_poses.clone(), p_covs=video.pgobuf.rel_covs.clone())
    return arrays


# ---- settings: absent on the inherited fork configs, PLAN defaults in the recipe ----------------------

def test_inherited_fork_configs_leave_the_gate_absent():
    configs = sorted((FORK / 'config').glob('*.yaml'))
    assert configs
    for path in configs:
        frontend = resolved_config(path).get('Tracking', {}).get('frontend', {})
        assert 'init_gate' not in frontend, path
        assert NS_['init_gate_settings'](frontend) is None, path


def test_recipe_enables_the_gate_with_the_plan_defaults():
    frontend = resolved_config(ROOT / WORKING_NATIVE_CONFIG)['Tracking']['frontend']
    gate = NS_['init_gate_settings'](frontend)
    assert gate['enabled'] is True and gate['enforce'] is True
    assert gate['max_stage_log_ratio'] == pytest.approx(math.log(1.10), abs=1e-3)
    assert (gate['max_window_residual'], gate['max_gravity_deg'], gate['max_speed_m_s']) == (.03, 5., 3.)
    assert (gate['retry_min_s'], gate['max_attempts'], gate['deadline_s'], gate['max_chi2_ratio']) == (4., 3, None, 1.)
    assert gate['max_window_residual_pre'] is None
    assert gate['window_select'] == dict(outlier_factor=3., max_drop_kf=8, min_window_kf=16)


def test_window_select_defaults_off_and_validated():
    assert NS_['init_gate_settings'](dict(init_gate=dict()))['window_select'] is None
    assert NS_['init_gate_settings'](dict(init_gate=dict(window_select={})))['window_select'] == NS_['WINDOW_SELECT_DEFAULTS']
    for bad in (dict(outlier_factor=1.), dict(max_drop_kf=0), dict(min_window_kf='16'), dict(unknown=1), 'on'):
        with pytest.raises(ValueError, match='window_select'):
            NS_['init_gate_settings'](dict(init_gate=dict(window_select=bad)))


def test_leading_outlier_drop_on_the_failed_and_good_signatures():
    select = NS_['WINDOW_SELECT_DEFAULTS']
    # initrobust-apartment_1-d0-300-01 attempt 1 (initialization-attempts.jsonl): edges 0-4 and 6 outliers.
    failed = [0.076, 0.535, 0.328, 0.052, 0.058, 0.017, 0.089, 0.003, 0.014, 0.008, 0.002, 0.006, 0.007, 0.006,
              0.005, 0.007, 0.003, 0.001, 0.003, 0.005, 0.002]
    drop, median = NS_['leading_outlier_drop'](failed, select)
    assert drop == 7 and median == pytest.approx(0.006, abs=1e-3)
    # interior_0044 replay (good): no edge above 3x the median.
    good = [0.002, 0.003, 0.002, 0.001, 0.002, 0.005, 0.003, 0.005, 0.005, 0.003, 0.001, 0.001, 0.0004, 0.001,
            0.001, 0.001, 0.0004]
    assert NS_['leading_outlier_drop'](good, select)[0] == 0
    # Only the leading run counts: an outlier beyond max_drop_kf never drops anything by itself.
    late = [0.001] * 12 + [1.0] + [0.001] * 5
    assert NS_['leading_outlier_drop'](late, select)[0] == 0
    assert NS_['leading_outlier_drop']([0.5, 0.001, 0.001], select)[0] == 1
    assert NS_['leading_outlier_drop']([float('nan'), 0.001, 0.001], select) == (0, None)
    assert NS_['leading_outlier_drop']([0.1, 0.1], select) == (0, None)


@pytest.mark.parametrize('value', [dict(enabled=False), None])
def test_disabled_or_absent_gate_is_today(value):
    assert NS_['init_gate_settings'](dict(init_gate=value) if value is not None else {}) is None


@pytest.mark.parametrize('value', [dict(enabled='yes'), dict(unknown=1), dict(max_attempts=0), dict(retry_min_s=-1.),
                                   dict(max_window_residual=float('nan')), dict(deadline_s=False), 'on'])
def test_invalid_gate_settings_are_rejected(value):
    with pytest.raises(ValueError, match='init_gate'):
        NS_['init_gate_settings'](dict(init_gate=value))


# ---- decisions -----------------------------------------------------------------------------------------

def test_decision_accepts_the_good_signature_and_rejects_the_failed_run():
    assert NS_['init_gate_decision'](GATE, GOOD) == (True, [])
    accepted, reasons = NS_['init_gate_decision'](GATE, FAILED)
    assert not accepted and reasons == ['stage_ratio', 'window_consistency']
    # Each remaining check alone.
    assert NS_['init_gate_decision'](GATE, dict(GOOD, chi2_after=121.))[1] == ['chi2_not_decreased']
    assert NS_['init_gate_decision'](GATE, dict(GOOD, gravity_deg_change=6.))[1] == ['gravity']
    assert NS_['init_gate_decision'](GATE, dict(GOOD, max_speed_m_s=3.5))[1] == ['speed']
    assert NS_['init_gate_decision'](GATE, dict(GOOD, finite_state=False))[1] == ['state_nonfinite']
    assert NS_['init_gate_decision'](GATE, dict(GOOD, stage_log_ratio=float('nan'), chi2_after=None))[1] == ['stage_ratio_nonfinite', 'chi2_nonfinite']
    pre = dict(GATE, max_window_residual_pre=.05)
    assert NS_['init_gate_decision'](pre, dict(GOOD, window_residual_pre=.08))[1] == ['window_consistency_pre']
    assert NS_['init_gate_decision'](pre, GOOD)[1] == ['window_consistency_pre_nonfinite']


def test_sim3_consistency_recovers_a_similarity_and_flags_a_deformed_window():
    g = torch.Generator().manual_seed(3)
    source = torch.rand(23, 3, generator=g, dtype=torch.float64)
    angle = .7
    R = torch.tensor([[math.cos(angle), -math.sin(angle), 0.], [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]], dtype=torch.float64)
    target = 3.81 * (R @ source.T).T + torch.tensor([1., -2., .5], dtype=torch.float64)
    scale, residual, extent = NS_['sim3_consistency'](source, target)
    assert scale == pytest.approx(3.81, rel=1e-9) and residual < 1e-9 and extent > 0
    deformed = target.clone()
    deformed[:8] *= .5   # the failed run: the first window keyframes at half the scale of the rest
    _, residual, _ = NS_['sim3_consistency'](source, deformed)
    assert residual > .03


def test_camera_centers_match_the_inverse_pose():
    from scipy.spatial.transform import Rotation
    q = Rotation.from_euler('xyz', [.3, -.2, 1.1]).as_quat()
    t = np.array([.5, -1., 2.])
    pose = torch.tensor([*t, *q], dtype=torch.float32)[None]
    expected = -Rotation.from_quat(q).as_matrix().T @ t
    assert np.allclose(NS_['camera_centers'](pose)[0].numpy(), expected, atol=1e-6)


def test_gravity_angle_between_rotations():
    Rz = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])   # about the gravity axis: no change
    assert NS_['gravity_angle_deg'](np.eye(3), Rz, [0., 0., -9.81]) == pytest.approx(0.)
    Rx = np.array([[1., 0., 0.], [0., math.cos(.1), -math.sin(.1)], [0., math.sin(.1), math.cos(.1)]])
    assert NS_['gravity_angle_deg'](np.eye(3), Rx, [0., 0., -9.81]) == pytest.approx(math.degrees(.1))
    assert math.isnan(NS_['gravity_angle_deg'](np.eye(3), np.full((3, 3), np.nan), [0., 0., -9.81]))


def test_preint_window_residuals_follow_the_ba_chi2_formula():
    errors = [np.arange(9, dtype=float) * .1 * (k + 1) for k in range(3)]
    preints = {(14 + k, 15 + k): Integrator(e) for k, e in enumerate(errors)}
    velos = torch.zeros(1, 18, 3)
    biases = torch.arange(18 * 6, dtype=torch.float32).reshape(1, 18, 6)
    out = NS_['preint_window_residuals'](14, 18, Poses(), velos, biases, preints, np.eye(3), 2.)
    assert out['edges'] == 3
    expected = [1e-5 * float((2. * e) @ (2. * e)) for e in errors]
    assert out['chi2_edges'] == pytest.approx(expected) and out['chi2'] == pytest.approx(sum(expected))
    assert out['position_rms_m'] == pytest.approx(math.sqrt(np.mean([np.sum((2. * e[6:9]) ** 2) for e in errors])))
    for k in range(3):   # the bias of the edge start was set before the error evaluation
        assert np.array_equal(preints[(14 + k, 15 + k)].bias, biases[0, 14 + k].numpy())


# ---- rollback, re-arm, transitions ---------------------------------------------------------------------

def test_rejection_restores_every_snapshot_array_bit_for_bit(tmp_path):
    frontend, video = frontend_fixture(tmp_path, gate=GATE)
    before = state_bytes(video)
    preints_before, objects = video.preints, dict(video.preints)
    row, text = run_attempt(frontend, video, FAILED)
    assert row['decision'] == 'rejected' and row['reasons'] == ['stage_ratio', 'window_consistency']
    assert video.IMU_initialized is False and video.Rwg is None and frontend.scale == 1.
    for name, value in state_bytes(video).items():
        assert torch.equal(value, before[name]), name
    assert video.preints == objects and all(video.preints[k] is objects[k] for k in objects)   # the pre-attempt integrators
    for (i, j), inter in video.preints.items():   # re-biased with the restored biases of the edge start
        assert np.array_equal(inter.bias, video.biass_w[i].numpy())
    assert video.initialization['status'] == 'rejected' and video.initialization['attempts'] == 1
    assert video.initialization['next_attempt_after_s'] == pytest.approx(video.kf_stamps[19] + 4.)
    assert frontend.imu_init_after_s == video.initialization['next_attempt_after_s'] and frontend.imu_late_init_from == 10**9
    assert video.dynamics_geometry_generation == 5   # monotone gauge counter: never rewound
    assert text.startswith('[INIT] attempt 1 at keyframe time 17.6 s (window kf 14..19, 6 keyframes)') and 'REJECTED (stage_ratio, window_consistency)' in text
    assert 'next attempt after 21.6 s' in text


def test_acceptance_commits_the_metric_flag_without_restoring(tmp_path):
    frontend, video = frontend_fixture(tmp_path, gate=GATE)
    before = state_bytes(video)
    row, text = run_attempt(frontend, video, GOOD, scale2=3.75, scale3=3.81)
    assert row['decision'] == 'accepted' and row['reasons'] == [] and row['audit_decision'] == 'accepted'
    assert video.IMU_initialized is True and video.initialization['status'] == 'accepted'
    assert video.initialization['next_attempt_after_s'] is None and frontend.scale == 3.81
    assert not torch.equal(video.poses, before['poses'])   # the attempt's state stays committed
    assert row['stage_ratio'] == pytest.approx(3.81 / 3.75) and row['chi2_ratio'] == pytest.approx(80. / 120.)
    assert 'ACCEPTED' in text and 'audit' not in text


def test_audit_mode_never_changes_the_state_but_records_the_would_be_rejection(tmp_path):
    audit = dict(GATE, enforce=False)
    frontend, video = frontend_fixture(tmp_path, gate=audit)
    row, text = run_attempt(frontend, video, FAILED)
    assert row['decision'] == 'accepted' and row['reasons'] == [] and row['enforced'] is False
    assert row['audit_decision'] == 'rejected' and row['audit_reasons'] == ['stage_ratio', 'window_consistency']
    assert video.IMU_initialized is True and video.initialization['status'] == 'accepted'
    assert '[audit: would reject: stage_ratio, window_consistency]' in text


def test_three_rejections_fail_the_initialization_and_disarm_the_trigger(tmp_path):
    frontend, video = frontend_fixture(tmp_path, gate=GATE)
    rows = []
    for attempt in range(3):
        frontend.t1 = 20 + attempt   # a later keyframe each time
        frontend.imu_late_init_from = frontend.t1
        rows.append(run_attempt(frontend, video, FAILED)[0])
    assert [r['status'] for r in rows] == ['rejected', 'rejected', 'failed']
    assert [r['attempts'] for r in rows] == [1, 2, 3]
    assert rows[1]['next_attempt_after_s'] == pytest.approx(video.kf_stamps[20] + 4.) and rows[2]['next_attempt_after_s'] is None
    assert frontend.imu_init_after_s is None and frontend.imu_late_init_from == 10**9
    assert video.IMU_initialized is False and video.initialization['status'] == 'failed'
    journal = [json.loads(line) for line in (tmp_path / NS_['INIT_JOURNAL_NAME']).read_text().splitlines()]
    assert [r['index'] for r in journal] == [0, 1, 2] and all(r['schema'] == 'initialization_attempt_v1' for r in journal)


def test_deadline_marks_failed_before_a_rearmed_attempt(tmp_path):
    gate = dict(GATE, deadline_s=30.)
    frontend, video = frontend_fixture(tmp_path, gate=gate)
    run_attempt(frontend, video, FAILED)
    assert video.initialization['status'] == 'rejected'
    captured = io.StringIO()
    with redirect_stdout(captured):
        assert frontend._initialization_deadline(29.9, gate) is False
        assert frontend._initialization_deadline(30., gate) is True
    assert video.initialization['status'] == 'failed' and frontend.imu_init_after_s is None
    assert video.initialization['last_attempt']['decision'] == 'deadline'
    assert '[INIT] deadline 30.0 s passed' in captured.getvalue()
    rows = [json.loads(line) for line in (tmp_path / NS_['INIT_JOURNAL_NAME']).read_text().splitlines()]
    assert [r['decision'] for r in rows] == ['rejected', 'deadline']


def test_rearmed_time_trigger_fires_at_the_first_keyframe_after_the_retry_time():
    class SeedReached(Exception):
        pass

    def stop(*args):
        raise SeedReached
    scope = dict(NS_, post_metric=NS(note_frontend=lambda *a: None), seed_current_metric_disparity=stop)
    tree = ast.parse(SOURCE.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrackFrontend')
    methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in ('__update', '_initialization_state', '_initialization_deadline')]
    node = ast.ClassDef(name='Trigger', bases=[], keywords=[], body=methods, decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(SOURCE), 'exec'), scope)

    def trigger(stamp, rearm, gate=GATE):
        frontend = scope['Trigger']()
        frontend.video = NS(IMU_initialized=False, kf_stamps=torch.full((64,), stamp),
                            initialization=dict(status='rejected', attempts=1, last_attempt=None, next_attempt_after_s=rearm))
        frontend.args, frontend.t1, frontend.warmup, frontend.imu_late_init_from = None, 30, 10, 10**9
        frontend.imu_init_after_s, frontend.imu_init_window_start, frontend.init_gate = rearm, 14, gate
        with pytest.raises(SeedReached):
            frontend._Trigger__update(False)
        return frontend.imu_late_init_from, frontend.video.initialization['status']
    assert trigger(21.5, 22.) == (10**9, 'rejected')   # before the re-arm time: no attempt
    assert trigger(22.3, 22.) == (31, 'rejected')      # the first keyframe at or after it re-triggers
    assert trigger(31., 22., dict(GATE, deadline_s=30.)) == (10**9, 'failed')   # past the deadline: failed, never triggered


# ---- publication contract ------------------------------------------------------------------------------

def worker_metadata():
    path = FORK / 'native_worker.py'
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == 'initialization_metadata')
                or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'INITIALIZATION_STATUSES' for t in n.targets))]
    assert len(selected) == 2
    scope = dict(copy=copy)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return scope['initialization_metadata']


def joint_validator():
    path = FORK / 'native_joint_state.py'
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == 'validate_initialization')
                or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'INITIALIZATION_STATUSES' for t in n.targets))]
    assert len(selected) == 2
    scope = dict(math=math)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return scope['validate_initialization']


def test_manifest_field_contract_through_the_worker_and_the_publisher(tmp_path):
    metadata, validate = worker_metadata(), joint_validator()
    frontend, video = frontend_fixture(tmp_path, gate=GATE)
    pending = metadata(video)
    assert pending == dict(status='pending', attempts=0, last_attempt=None, next_attempt_after_s=None)
    validate(pending, False)
    run_attempt(frontend, video, FAILED)
    rejected = metadata(video)
    assert set(rejected) == {'status', 'attempts', 'last_attempt', 'next_attempt_after_s'}
    assert rejected['status'] == 'rejected' and rejected['attempts'] == 1
    assert rejected['last_attempt']['decision'] == 'rejected' and rejected['last_attempt']['scale_stage3'] == .624
    assert not set(rejected['last_attempt']) & set(NS_['INIT_ROW_BULK']) and rejected['next_attempt_after_s'] == pytest.approx(21.6)
    journal = [json.loads(line) for line in (tmp_path / NS_['INIT_JOURNAL_NAME']).read_text().splitlines()]
    assert journal[-1]['window_source_indices'] == [4 * i for i in range(14, 20)] and len(journal[-1]['window_positions_after']) == 6
    assert journal[-1]['window_times_s'] == pytest.approx([10. + .4 * i for i in range(14, 20)])
    validate(rejected, False)
    json.dumps(rejected, allow_nan=False)
    frontend.t1, frontend.imu_late_init_from = 21, 21
    run_attempt(frontend, video, GOOD, 3.75, 3.81)
    accepted = metadata(video)
    assert accepted['status'] == 'accepted' and accepted['attempts'] == 2 and accepted['next_attempt_after_s'] is None
    validate(accepted, True)
    with pytest.raises(ValueError, match='initialization'):
        validate(accepted, False)
    with pytest.raises(ValueError, match='initialization'):
        validate(dict(rejected, status='accepted'), False)
    with pytest.raises(ValueError, match='initialization'):
        validate(dict(accepted, extra=1), True)
    validate(None, True)   # older natives without the field
    # The worker refuses a status that disagrees with the metric flag.
    video.IMU_initialized = False
    with pytest.raises(ValueError, match='disagree'):
        metadata(video)
    assert metadata(NS(IMU_initialized=True)) == dict(status='accepted', attempts=1, last_attempt=None, next_attempt_after_s=None)


def test_journal_rows_are_finite_json_with_the_decision_fields(tmp_path):
    journal = NS_['InitializationJournal'](tmp_path)
    row = journal.write(attempt=1, decision='accepted', window_consistency=float('nan'), nested=dict(v=float('inf')), arr=np.array([1., np.nan]))
    assert row['window_consistency'] is None and row['nested']['v'] is None and row['arr'] == [1., None]
    lines = (tmp_path / NS_['INIT_JOURNAL_NAME']).read_text().splitlines()
    parsed = json.loads(lines[0])
    assert parsed['schema'] == 'initialization_attempt_v1' and parsed['index'] == 0 and parsed['decision'] == 'accepted'
    assert NS_['InitializationJournal'](None).write(attempt=2, decision='rejected')['index'] == 0   # no output dir: no file


def test_initializer_branch_keeps_the_window_guard_first():
    """The existing imu_init_window contract (the guard precedes every state access) still holds."""
    tree = ast.parse(SOURCE.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TrackFrontend')
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '__graph_update')
    branch = next(n for n in ast.walk(method) if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                  and isinstance(n.test.left, ast.Name) and n.test.left.id == 'mode')
    source = ast.unparse(branch)
    assert source.index('leaves no initialization window') < source.index('_begin_initialization_attempt')
    assert source.index('_begin_initialization_attempt') < source.index('InitializeGravityDirectionDynamic')
    assert source.index('InitializeFullInertialBA') < source.index('_finish_initialization_attempt(attempt, gate)')
    assert 'self.video.IMU_initialized = True' not in source   # the commit now lives in _finish_initialization_attempt


# ---- warmup_v1 (visual warmup levers) -----------------------------------------------------------------------

def test_warmup_settings_absent_or_all_defaults_is_today():
    assert NS_['warmup_settings']({}) is None
    assert NS_['warmup_settings'](dict(warmup=None)) is None
    assert NS_['warmup_settings'](dict(warmup={})) is None
    assert NS_['warmup_settings'](dict(warmup=dict(prior_init=False, normalize='mean_depth'))) is None
    w = NS_['warmup_settings'](dict(warmup=dict(prior_init=True, mono_from_iter=0, normalize='keep', check={})))
    assert w['prior_init'] is True and w['mono_from_iter'] == 0 and w['normalize'] == 'keep'
    assert w['check'] == NS_['WARMUP_CHECK_DEFAULTS']
    for bad in (dict(prior_init=1), dict(mono_from_iter=9), dict(normalize='metric'), dict(check=dict(max_retries=0)),
                dict(check=dict(max_unit_m=-1.)), dict(unknown=True), 'on'):
        with pytest.raises(ValueError, match='warmup'):
            NS_['warmup_settings'](dict(warmup=bad))


def test_warmup_statistics_measures_prior_consistency():
    prior = torch.full((10, 6, 8), .25)                      # metric prior: depth 4 m everywhere
    good = prior * 4.                                         # vision disparity 1 (mean depth 1 m) consistent: r = 4
    s = NS_['warmup_statistics'](good, prior)
    assert s['valid'] == 10 and s['log_spread'] == pytest.approx(0.) and s['unit_m'] == pytest.approx(4.)
    bad = good.clone(); bad[:3] *= 8.                         # compressed prefix: r = 32 on three keyframes
    s = NS_['warmup_statistics'](bad, prior)
    assert s['log_spread'] == pytest.approx(math.log(8.)) and s['unit_m'] == pytest.approx(4.)
    s = NS_['warmup_statistics'](good, torch.zeros_like(prior))
    assert s['log_spread'] is None and s['valid'] == 0
