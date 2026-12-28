"""CPU contracts for retained temporal coverage and stable source identity."""
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / 'native/estimator'


def source_callable(filename, name, class_name=None):
    tree = ast.parse((ROOT / filename).read_text())
    nodes = tree.body if class_name is None else next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / filename), 'exec'), namespace)
    return namespace[name]


coverage = source_callable('track_frontend.py', 'preserve_temporal_coverage')
threshold = source_callable('motion_filter.py', '_temporal_threshold_at_entry', 'MotionFilter')


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('gap', [.1, 1., 2.99, 3., 10.])
def test_historical_native_culling_is_unchanged(native, gap):
    assert coverage(native, None, gap) is native
    assert coverage(native, {'active': False, 'effective_gap_threshold_s': 3}, gap) is native
    for threshold_s in (1., .5):
        assert coverage(native, {'active': True, 'effective_gap_threshold_s': threshold_s}, gap) is native
        assert coverage(native, {'active': True, 'preserve_coverage': False,
                                'effective_gap_threshold_s': threshold_s}, gap) is native


def test_only_active_interval_violation_blocks_culling_without_permanent_protection():
    entry = dict(active=True, preserve_coverage=True, effective_gap_threshold_s=1.)
    assert coverage(True, entry, 1.0001) is False
    assert coverage(True, entry, 1.) is True
    assert coverage(True, entry, .8) is True
    assert coverage(False, entry, .8) is False
    assert coverage(True, entry, .5) is True


def test_admission_entry_is_frozen_before_ba_changes_initialization_flags():
    video = SimpleNamespace(IMU_initialized=False, solver_stats={'inertial_ba_steps': 0})
    owner = SimpleNamespace(video=video, post_metric_settings=None, preserve_temporal_coverage=True,
        post_metric_temporal_policy='post_metric_1s_v1',
        post_metric_temporal=dict(active_track_total=0, first_activation=None))
    assert threshold(owner, 100, 1.) == 3
    frozen = video.motion_admission_temporal
    video.IMU_initialized = True
    video.solver_stats['inertial_ba_steps'] = 2
    assert coverage(True, frozen, 2.) is True
    assert threshold(owner, 101, 1.1) == 1
    assert coverage(True, video.motion_admission_temporal, 2.) is False
    assert frozen['input_source_index'] == 100 and frozen['active'] is False


def test_actual_penultimate_replacement_moves_host_identity_and_timestamp_together():
    replace = source_callable('depth_video.py', 'rm_and_reintegrate', 'DepthVideo')
    video = SimpleNamespace(kf_stamps={0:1., 1:2., 2:3.},
        kf_source_indices={0:10, 1:20, 2:30},
        velos_w=torch.arange(9).reshape(3,3).clone(),
        biass_w=torch.arange(18).reshape(3,6).clone(), imus=None)
    replace(video, 1)
    assert video.kf_source_indices[1] == 30 and video.kf_stamps[1] == 3.
    assert 2 not in video.kf_source_indices
    assert video.velos_w[1].tolist() == [6,7,8]
    assert video.biass_w[1].tolist() == [12,13,14,15,16,17]


def test_operand_revision_and_phase_are_bound_at_each_call():
    update = source_callable('depth_video.py', 'update_dynamics', 'DepthVideo')
    calls = []
    video = SimpleNamespace(dynamics_geometry_revision=7, dynamics_geometry_generation=2,
        kf_source_indices={0:50, 2:80}, kf_stamps={0:.2, 2:1.7},
        dynamics=SimpleNamespace(update=lambda *args, **kw: calls.append(kw['diagnostic_context'])))
    for phase in ('visual_ba_after_solve', 'inertial_ba_after_solve', 'inertial_initializer_before_solve'):
        update(video, None, None, None, None, None, phase=phase)
    assert [r['geometry_revision'] for r in calls] == [8,9,10]
    assert all(r['geometry_generation'] == 2 for r in calls)
    assert [r['phase'] for r in calls] == ['visual_ba_after_solve', 'inertial_ba_after_solve', 'inertial_initializer_before_solve']
    assert calls[0]['slot_sources'][2] == 80
