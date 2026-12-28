"""Calibration equality across machines (raum.calibration).

The platform's focal length differs by one ulp between the workstation and the cluster's AVX-512
nodes (numpy tan); a real calibration change must still be refused.
"""
import copy
import math

import numpy as np
import pytest

from raum.calibration import FLOAT_REL_TOL, max_relative_difference, same_calibration
from recipes import WORKING_RECIPE

WORKSTATION_FX = 415.69219381653056   # numpy tan without AVX-512 (Intel Core Ultra 9 285K)
CLUSTER_FX = 415.6921938165306        # numpy tan with AVX-512 (AMD EPYC 9555, H200 nodes)
CAMERA = dict(width=640, height=480, fx=WORKSTATION_FX, fy=WORKSTATION_FX, cx=319.5, cy=239.5)
IMU = dict(synthesis='causal_delayed_centered_v2', imu_is_si_seconds=True, sensor_frame='camera_opencv',
           T_camera_body=np.eye(4).tolist(), gravity_world_m_s2=[0.0, -9.81, 0.0], seed=0,
           config=dict(frequency=100, accelerometer_noise_density=0.002, gyroscope_noise_density=0.0002),
           delivery_latency_s=0.01, frequency_hz=100)


def test_the_two_measured_focal_lengths_are_one_ulp_apart_and_the_same_calibration():
    assert WORKSTATION_FX != CLUSTER_FX
    assert math.nextafter(WORKSTATION_FX, math.inf) == CLUSTER_FX
    cluster = dict(CAMERA, fx=CLUSTER_FX, fy=CLUSTER_FX)
    assert same_calibration(cluster, CAMERA) and same_calibration(CAMERA, cluster)
    assert 0 < max_relative_difference(cluster, CAMERA) < 2e-16


def test_everything_exact_equality_accepts_is_still_accepted():
    for value in (CAMERA, IMU, [1, 2.0, 'a', None, True], {'a': {'b': [0.0, -0.0]}}, 100, 100.0, 'x', None):
        assert same_calibration(value, copy.deepcopy(value))
    assert same_calibration(100, 100.0) and same_calibration(0.0, -0.0)  # as with ==


@pytest.mark.parametrize('change', [
    dict(fx=0.5 * 640 / math.tan(0.5 * math.radians(75.1781789379499 + 0.001))),  # 0.001 deg field of view
    dict(fx=WORKSTATION_FX * (1 + 10 * FLOAT_REL_TOL)),
    dict(width=641), dict(height=479), dict(cx=320.0),
])
def test_a_real_camera_change_is_refused(change):
    assert not same_calibration(dict(CAMERA, **change), CAMERA)


@pytest.mark.parametrize('mutate', [
    lambda c: c['config'].update(accelerometer_noise_density=0.0021),
    lambda c: c.update(frequency_hz=200),
    lambda c: c.update(seed=1),
    lambda c: c.update(synthesis='causal_backward_v1'),
    lambda c: c.update(imu_is_si_seconds=False),
    lambda c: c['gravity_world_m_s2'].append(0.0),
    lambda c: c.update(extra=None),
    lambda c: c.pop('seed'),
    lambda c: c['T_camera_body'][0].__setitem__(3, 1e-9),
])
def test_a_real_imu_change_is_refused(mutate):
    changed = copy.deepcopy(IMU)
    mutate(changed)
    assert not same_calibration(changed, IMU) and not same_calibration(IMU, changed)


@pytest.mark.parametrize('a, b', [
    (True, 1), (1, True), (False, 0), (True, 1.0),
    ([1.0], (1.0,)), ({'a': 1}, [('a', 1)]),
    (math.nan, math.nan), (math.inf, 1e308), ('1', 1), (None, 0.0), (640, 640.0000001),
])
def test_types_and_non_finite_values_stay_strict(a, b):
    assert not same_calibration(a, b)


def test_integers_compare_exactly_even_when_large():
    assert not same_calibration(10**17, 10**17 + 1)


def _begin_context(config, camera):
    from raum.ports import motion, realtime_protocol as rt
    imu = copy.deepcopy(config['initial_calibration'])
    imu.pop('intrinsics_px')
    return dict(protocol='realtime_wall_v1', epoch_monotonic_s=100., deadline_monotonic_s=220.,
        input_contract=dict(mode='minimal', rgb='simulator', intrinsics='simulator_calibration',
            pose='withheld', depth='withheld', imu='causal_executed_kinematic_sensor', oracle_services={}),
        calibrations={'calibrated-imu-v1': dict(camera_intrinsics=camera, imu_calibration=imu)},
        embodiment=rt.embodiment_limits(motion.AgentMotionModel(body_radius=.15)))
