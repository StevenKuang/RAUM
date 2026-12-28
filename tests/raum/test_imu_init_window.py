"""Opt-in inertial initialization window start (native estimator Tracking.frontend.imu_init_window_start_kf).

Executes the actual TrackFrontend methods from the maintained fork on CPU stand-ins;
no CUDA kernels or native BA claim.
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

FORK = Path(__file__).resolve().parents[2] / 'native'
TREE = ast.parse((FORK / 'estimator/track_frontend.py').read_text())
OWNER = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'TrackFrontend')


class SeedReached(Exception):
    pass


def frontend_class(*names, **scope):
    methods = [n for n in OWNER.body if isinstance(n, ast.FunctionDef) and n.name in names]
    test_class = ast.ClassDef(name='FrontendUnderTest', bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = dict(torch=torch, **scope)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[test_class], type_ignores=[])),
                 str(FORK / 'estimator/track_frontend.py'), 'exec'), namespace)
    return namespace['FrontendUnderTest']


def trigger(window_start, t1):
    """Run __update up to the first-keyframe seed; return the resulting init trigger."""
    def stop(*args):
        raise SeedReached
    pm = NS(note_frontend=lambda *a: None)
    frontend = frontend_class('__update', post_metric=pm, seed_current_metric_disparity=stop)()
    frontend.video = NS(IMU_initialized=False, kf_stamps=torch.full((64,), 30.))
    frontend.args, frontend.t1, frontend.warmup, frontend.imu_late_init_from = None, t1, 10, 10**9
    frontend.imu_init_after_s, frontend.imu_init_window_start = 21., window_start
    with pytest.raises(SeedReached):
        frontend._FrontendUnderTest__update(False)
    return frontend.imu_late_init_from


def test_time_trigger_waits_for_a_full_window_after_the_start():
    assert trigger(0, 10) == 11  # original: first keyframe after warmup and the time
    assert trigger(14, 20) == 10**9  # window [14, 21) would hold only 7 keyframes
    assert trigger(14, 24) == 25


def test_initializer_refuses_a_window_without_keyframes():
    frontend = frontend_class('__graph_update')()
    frontend.t1, frontend.imu_init_window_start = 16, 14
    frontend.video = None  # the guard precedes every state access
    with pytest.raises(ValueError, match='imu_init_window_start_kf'):
        frontend._FrontendUnderTest__graph_update(8, t0=1, mode='initial_inertial')
