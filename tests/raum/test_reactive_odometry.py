"""reactive/odometry.py (sections 4.1-4.3 of the reactive layer's design).

Synthetic IMU (constant velocity, turns, hover with a biased commit velocity): the chain against analytic poses,
re-seed revisions keep the old revisions, the sigma_v innovation estimator and the consistency check, the 0.01 s hold
and the refusal beyond 0.02 s, agreement with imu_prediction.predict_imu_pose where a native base exists, the chain's
pose record through the contract validator, and anchor-offset placement equal to the platform's resolve_action_frame.
"""
import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from raum.reactive import contract as C
from raum.reactive import odometry as O

NOISE = dict(gyroscope_noise_density=.0002, accelerometer_noise_density=.002, gyroscope_random_walk=1e-5,
             accelerometer_random_walk=4e-4, frequency=100.)
G_WORLD = np.array([0., 9.81, 0.])          # estimator world: OpenCV-like (y down), gravity +y


def rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


class Trajectory:
    """Analytic camera trajectory in the world: R(t) = R0 exp(t w_body), p(t) = p0 + v t + a t^2 / 2."""

    def __init__(self, R0=np.eye(3), p0=(0., 0., 0.), v=(0., 0., 0.), a=(0., 0., 0.), w=(0., 0., 0.)):
        self.R0, self.p0 = np.asarray(R0, float), np.asarray(p0, float)
        self.v, self.a, self.w = np.asarray(v, float), np.asarray(a, float), np.asarray(w, float)

    def R(self, t):
        return self.R0 @ O.so3_exp(self.w * t)

    def p(self, t):
        return self.p0 + self.v * t + .5 * self.a * t * t

    def vel(self, t):
        return self.v + self.a * t

    def T(self, t):
        return O.se3(self.R(t), self.p(t))

    def rows(self, n):
        out = []
        for k in range(n):
            t = k / 100.
            out.append([t, *self.w, *(self.R(t).T @ (self.a - G_WORLD))])
        return np.asarray(out)


def packets(traj, t_end, *, start=0, dt=.1, extra_lag_rows=0):
    """10 Hz packets at k * 0.1 + 0.0008 s with the rows available by then (last row t - 0.01 s)."""
    rows = traj.rows(int(t_end * 100) + 5)
    out, sent = [], 0
    for i in range(start, int(round(t_end / dt)) + 1):
        t = i * dt + .0008
        last = int(math.floor(t * 100 + 1e-9)) - 1 - extra_lag_rows
        new = rows[sent:last + 1]
        sent = max(sent, last + 1)
        out.append(SimpleNamespace(sequence=i, measurement_time_s=t, new_imu=new, controller_anchor_id='anchor:%d' % i,
                                   source_id=C.source_id_for(i), motion_generation=0))
    return out


def commit(traj, t, revision, *, v_bias=(0., 0., 0.), metric=True, bg=(0., 0., 0.), ba=(0., 0., 0.)):
    return dict(commit_revision=revision, source_time_s=t, source_id='stream:%06d' % int(round(t * 10)),
                metric_initialized=metric, T_world_camera=traj.T(t).tolist(),
                velocity_world_body_m_s=(traj.vel(t) + np.asarray(v_bias)).tolist(), gyro_bias_body_rad_s=list(bg),
                acc_bias_body_m_s2=list(ba), gravity_world_m_s2=G_WORLD.tolist())


def run(traj, t_end, commits, *, latency_s=.3, **kw):
    """Packets in order; each commit (keyframe time t_c) arrives ``latency_s`` after its keyframe packet."""
    chain = O.OdometryChain(imu_noise=NOISE, **kw)
    results, todo = {}, sorted(commits, key=lambda c: c[0])
    for pk in packets(traj, t_end):
        results[pk.sequence] = chain.add_packet(pk)
        while todo and todo[0][0] + latency_s <= pk.measurement_time_s + 1e-9:
            _, c = todo.pop(0)
            res = chain.apply_commit(c)
            results.setdefault('commits', []).append(res)
            for pose in res.reposed:
                results[pose.sequence] = O.PacketResult('posed', pose, pose.hold_s)
    return chain, results


def rot_err_deg(Ra, Rb):
    return math.degrees(math.acos(max(-1., min(1., (np.trace(Ra.T @ Rb) - 1) / 2))))


# -------------------------------------------------------------------------------------------------
# Chain against analytic motion
# -------------------------------------------------------------------------------------------------

def test_no_translation_before_the_first_metric_commit_and_non_metric_commits_ignored():
    traj = Trajectory(v=(.3, 0., .2))
    chain = O.OdometryChain(imu_noise=NOISE)
    pks = packets(traj, 1.)
    for pk in pks[:5]:
        assert chain.add_packet(pk).status == 'unavailable'
    assert chain.apply_commit(commit(traj, .2008, 1, metric=False)).status == 'ignored_not_metric'
    assert not chain.metric
    with pytest.raises(C.ReactiveContractError) as error:
        chain.anchor_pose('anchor:2')
    assert error.value.code == 'anchor_unavailable'
    first = chain.apply_commit(commit(traj, .2008, 2))
    assert first.status == 'first' and chain.metric
    # packets after t_c are posed by the first commit; earlier ones stay unposed
    assert [p.sequence for p in first.reposed] == [2, 3, 4]
    assert chain.pose(1) is None and chain.pose(2) is not None
    np.testing.assert_allclose(chain.T_odo_world, np.eye(4), atol=1e-12)   # odo = world of the first commit


@pytest.mark.parametrize('kind', ['constant_velocity', 'turn', 'accelerating_turn_with_roll'])
def test_chain_follows_analytic_motion(kind):
    if kind == 'constant_velocity':
        traj = Trajectory(R0=rot_y(.4), p0=(1., -.5, 2.), v=(.4, -.1, .3))
    elif kind == 'turn':
        traj = Trajectory(R0=rot_y(-.3), p0=(0., -1., 0.), v=(.2, 0., .1), w=(0., math.radians(60.), 0.))
    else:
        traj = Trajectory(R0=rot_x(.2) @ rot_y(.5), v=(.1, .05, .3), a=(.3, -.1, .2),
                          w=(math.radians(10.), math.radians(45.), math.radians(-8.)))
    chain, results = run(traj, 2.0, [(.5008, commit(traj, .5008, 1))])
    errs_t, errs_r = [], []
    for seq in range(5, 21):
        res = results[seq]
        assert res.status == 'posed'
        t = res.pose.measurement_time_s
        errs_t.append(np.linalg.norm(res.pose.T_odo_camera[:3, 3] - traj.p(t)))
        errs_r.append(rot_err_deg(res.pose.T_odo_camera[:3, :3], traj.R(t)))
        assert res.pose.hold_s == pytest.approx(t - res.pose.imu_end_s)
        assert res.pose.hold_s <= .011
    # 1.5 s of propagation: the averaged-row discretisation (predict_imu_pose's: the accelerometer rotated with the
    # attitude at the step start) and the 0.01 s hold are the only error terms; measured 6.4 mm for the aggressive
    # case (45 deg/s yaw, roll and pitch rates, 0.4 m/s^2), sub-millimetre otherwise
    assert max(errs_t) < (1e-2 if kind == 'accelerating_turn_with_roll' else 1e-3), errs_t
    assert max(errs_r) < .05, errs_r


def test_reseed_keeps_old_revisions_immutable():
    traj = Trajectory(v=(.3, 0., .1), w=(0., .3, 0.))
    chain = O.OdometryChain(imu_noise=NOISE)
    pks = packets(traj, 2.)
    for pk in pks[:3]:
        chain.add_packet(pk)
    chain.apply_commit(commit(traj, .2008, 1, v_bias=(.2, 0., 0.)))         # biased first velocity
    for pk in pks[3:15]:
        chain.add_packet(pk)
    before = {seq: chain.pose_revisions(seq) for seq in range(2, 15)}
    snapshot = {seq: [r.T_odo_camera.copy() for r in revs] for seq, revs in before.items()}
    res = chain.apply_commit(commit(traj, .9008, 2))                           # corrected velocity at 0.9 s
    assert res.status == 'seeded' and res.innovation_m_s == pytest.approx(.2, abs=.01)
    assert {p.sequence for p in res.reposed} == set(range(9, 15))
    for seq in range(2, 15):
        revs = chain.pose_revisions(seq)
        assert revs[:len(before[seq])] == before[seq]                         # same immutable objects
        for old, arr in zip(revs, snapshot[seq]):
            assert np.array_equal(old.T_odo_camera, arr) and not old.T_odo_camera.flags.writeable
        if seq >= 9:
            assert len(revs) == len(before[seq]) + 1
            assert revs[-1].pose_revision > revs[-2].pose_revision and revs[-1].base_commit_revision == 2
        else:
            assert len(revs) == len(before[seq])
    # the re-seeded chain drifts less than the biased one (velocity corrected at 0.9 s)
    late = chain.pose(14)
    assert np.linalg.norm(late.T_odo_camera[:3, 3] - (traj.p(late.measurement_time_s) + np.array([.2 * .7, 0, 0]))) \
        < .01                                                                  # the 0.2 m/s error up to 0.9 s stays
    assert chain.apply_commit(commit(traj, .5008, 3)).status == 'ignored_not_newer'


def test_hold_up_to_two_rows_and_refusal_beyond():
    traj = Trajectory(v=(.2, 0., 0.))
    chain = O.OdometryChain(imu_noise=NOISE)
    rows = traj.rows(400)
    chain.add_packet(SimpleNamespace(sequence=0, measurement_time_s=.1, new_imu=rows[:10], controller_anchor_id='a0',
                                     source_id='stream:000000', motion_generation=0))
    chain.apply_commit(commit(traj, .1, 1))
    ok = chain.add_packet(SimpleNamespace(sequence=1, measurement_time_s=.2, new_imu=rows[10:20],
                                          controller_anchor_id='a1', source_id='stream:000001', motion_generation=0))
    assert ok.status == 'posed' and ok.pose.hold_s == pytest.approx(.01) and ok.pose.imu_end_s == pytest.approx(.19)
    edge = chain.add_packet(SimpleNamespace(sequence=2, measurement_time_s=.31, new_imu=rows[20:30],
                                            controller_anchor_id='a2', source_id='stream:000002', motion_generation=0))
    assert edge.status == 'posed' and edge.pose.hold_s == pytest.approx(.02)
    late = chain.add_packet(SimpleNamespace(sequence=3, measurement_time_s=.4 + .0008, new_imu=rows[30:37],
                                            controller_anchor_id='a3', source_id='stream:000003', motion_generation=0))
    assert late.status == 'refused_hold' and late.pose is None and late.hold_s > .02
    # the next complete packet continues from the integrated core (holds never accumulate)
    nxt = chain.add_packet(SimpleNamespace(sequence=4, measurement_time_s=.5, new_imu=rows[37:49],
                                           controller_anchor_id='a4', source_id='stream:000004', motion_generation=0))
    assert nxt.status == 'posed'
    np.testing.assert_allclose(nxt.pose.T_odo_camera[:3, 3], traj.p(.5), atol=1e-6)
    with pytest.raises(C.ReactiveContractError) as error:   # rows beyond availability (t - 0.01) are refused
        chain.add_packet(SimpleNamespace(sequence=5, measurement_time_s=.505, new_imu=rows[49:51],
                                         controller_anchor_id='a5', source_id=None, motion_generation=0))
    assert error.value.code == 'imu_availability'


def test_sigma_v_innovation_estimator_bootstrap_then_p95():
    traj = Trajectory()                                   # hovering
    chain = O.OdometryChain(imu_noise=NOISE)
    pks = packets(traj, 8.)
    biases = [.0, .3, -.1, .2, .05, .4, .1, .0, .25, .15, .35, .05, .2]
    k = 0
    for pk in pks:
        chain.add_packet(pk)
        if pk.sequence % 5 == 1 and k < len(biases):
            chain.apply_commit(commit(traj, pk.measurement_time_s, k + 1, v_bias=(biases[k], 0., 0.)))
            k += 1
            if k <= 10:
                assert chain.sigma_v_m_s == pytest.approx(chain.sigma_v_bootstrap)
    innovations = [r['innovation_m_s'] for r in chain.receipts if r['innovation_m_s'] is not None]
    assert len(innovations) == 12
    # the hover: each innovation is the difference of consecutive commit velocities
    np.testing.assert_allclose(innovations, np.abs(np.diff(biases)), atol=2e-3)
    assert chain.sigma_v_m_s == pytest.approx(float(np.percentile(innovations[-30:], 95)))
    assert chain.sigma_t(1.) == pytest.approx(chain.sigma_v_m_s + .5 * chain.sigma_a)


@pytest.mark.parametrize('enabled', [False, True])
def test_consistency_check_raises_sigma_v_for_the_base(enabled):
    traj = Trajectory()
    chain = O.OdometryChain(imu_noise=NOISE, consistency_check=enabled)
    pks = packets(traj, 2.)
    for pk in pks[:3]:
        chain.add_packet(pk)
    chain.apply_commit(commit(traj, .2008, 1))
    for pk in pks[3:8]:
        chain.add_packet(pk)
    res = chain.apply_commit(commit(traj, .7008, 2, v_bias=(.47, 0., 0.)), commanded_velocity_odo=np.zeros(3))
    for pk in pks[8:12]:
        chain.add_packet(pk)
    pose = chain.pose(11)
    if enabled:
        assert res.consistency['raised'] and res.consistency['difference_m_s'] == pytest.approx(.47, abs=1e-6)
        assert pose.sigma_v_m_s == pytest.approx(.47, abs=1e-6)
    else:
        assert res.consistency is None and pose.sigma_v_m_s == pytest.approx(chain.sigma_v_bootstrap)


def test_commanded_velocity_from_a_plan_reference():
    plan = SimpleNamespace(samples_anchor_cv=np.array([[0, 0, 0, 0], [0, 0, .5, 1.], [0, 0, .5, 2.]], float),
                           started_s=10., end_s=2.)
    T = O.se3(rot_y(math.pi / 2), np.zeros(3))
    np.testing.assert_allclose(O.commanded_velocity_odo(plan, T, 10.5), T[:3, :3] @ [0, 0, .5], atol=1e-9)
    np.testing.assert_allclose(O.commanded_velocity_odo(plan, T, 11.5), 0., atol=1e-9)
    np.testing.assert_allclose(O.commanded_velocity_odo(plan, T, 13.), 0., atol=1e-9)


# -------------------------------------------------------------------------------------------------
# Agreement with predict_imu_pose (a complete native base)
# -------------------------------------------------------------------------------------------------

def _native_base(traj, t, calibration, *, bg, ba):
    from raum.perception import imu_prediction as P
    base = dict(schema=P.BASE_SCHEMA, native_revision=3, episode_id='ep', native_child_pid=1234, keyframe_slot=4,
                source_id='stream:%06d' % 7, source_index=7, source_time_s=t, input_watermark_s=t + .3,
                inertial_ba_steps=5, T_world_camera=traj.T(t).tolist(),
                velocity_world_body_m_s=traj.vel(t).tolist(), gyro_bias_body_rad_s=list(bg),
                acc_bias_body_m_s2=list(ba), T_camera_body=np.eye(4).tolist(), R_world_gravity=np.eye(3).tolist(),
                gravity_initial_m_s2=G_WORLD.tolist(), gravity_world_m_s2=G_WORLD.tolist(),
                calibration_sha256=P.calibration_sha256(calibration),
                noise={k: calibration['config'][k] for k in P.NOISE_KEYS},
                native_options=dict(use_uniform_imu_weights=False, fix_bias_after_init=False, imu_is_si_seconds=True),
                state_storage_dtype='float32', native_aux_dtypes={k: 'float64' for k in P.AUX_KEYS},
                base_covariance_available=False, convention=P.CONVENTION)
    return base


def test_agreement_with_predict_imu_pose_where_a_native_base_exists():
    from raum.perception import imu_prediction as P
    calibration = dict(sensor_frame='camera_opencv', time_unit='seconds', gyro_unit='rad/s', accel_unit='m/s^2',
                       imu_is_si_seconds=True, T_camera_body=np.eye(4).tolist(), config=dict(NOISE))
    bg, ba = (1e-3, -2e-3, 5e-4), (.01, -.02, .005)
    traj = Trajectory(R0=rot_x(.1) @ rot_y(.7), p0=(.3, -1., 2.), v=(.2, .05, -.3), a=(.1, .2, -.1),
                      w=(.2, .9, -.1))
    rows = traj.rows(300)
    rows[:, 1:4] += bg                                    # biased sensor; the commit carries the biases
    rows[:, 4:7] += ba
    t_base, t_target = 1.0, 2.4                          # on the grid: interior branches only
    chain = O.OdometryChain(imu_noise=NOISE)
    chain.add_packet(SimpleNamespace(sequence=0, measurement_time_s=1.01, new_imu=rows[:101], controller_anchor_id='a',
                                     source_id='stream:000000', motion_generation=0))
    chain.apply_commit(commit(traj, t_base, 1, bg=bg, ba=ba))
    chain.add_packet(SimpleNamespace(sequence=1, measurement_time_s=2.5, new_imu=rows[101:250], controller_anchor_id='b',
                                     source_id='stream:000001', motion_generation=0))
    T_chain, v_chain = chain.state_at(t_target)
    base = _native_base(traj, t_base, calibration, bg=bg, ba=ba)
    pred = P.predict_imu_pose(base, np.ascontiguousarray(rows[100:241]), target_time_s=t_target,
                              calibration=calibration)
    np.testing.assert_allclose(T_chain, np.asarray(pred['T_world_camera']), atol=1e-9)
    np.testing.assert_allclose(v_chain, np.asarray(pred['velocity_world_body_m_s']), atol=1e-9)
    # and both follow the analytic trajectory closely
    assert np.linalg.norm(T_chain[:3, 3] - traj.p(t_target)) < 1e-2


# -------------------------------------------------------------------------------------------------
# Contract pose record and anchors
# -------------------------------------------------------------------------------------------------

def test_chain_pose_record_passes_the_contract_validator():
    traj = Trajectory(v=(.2, 0., .3), w=(0., .5, 0.))
    chain, results = run(traj, 1.5, [(.3008, commit(traj, .3008, 1))])
    pose = results[12].pose
    episode, instance, epoch = 'ep-odo', C.make_stream_instance_id(1, 50.), 50.
    model = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64,
                 num_tokens=1600, precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)
    K = C.prepared_intrinsics((415.69219381653056, 415.69219381653056, 319.5, 239.5))
    t = pose.measurement_time_s
    done = epoch + t + .09
    identity = dict(episode_id=episode, stream_instance_id=instance, sequence=12, source_id=C.source_id_for(12),
                    measurement_time_s=t, controller_anchor_id=pose.controller_anchor_id, motion_generation=0,
                    rgb_sha256=hashlib.sha256(b'x').hexdigest())
    clocks = dict(availability_monotonic_s=epoch + t + .03, host_ack_monotonic_s=epoch + t + .04,
                  child_received_monotonic_s=epoch + t + .045, mailbox_wait_s=.001, read_decode_s=.003,
                  inference_started_monotonic_s=done - .03, inference_completed_monotonic_s=done,
                  gpu_inference_s=.028, dropped_since_previous=0)
    scale = dict(value=1., lower=math.exp(-.02), sigma_stat=.01, sigma_s=.01, lower_bound_sigmas=2.,
                 shape_margin=.05, method='s3_ba_reprojection_v1', commit_revision=1,
                 commit_source_id='stream:000003', commit_host_forwarded_monotonic_s=epoch + .5, n_points=900,
                 n_cells=60, n_occluded_rejected=0, grid_convention='stride8_offset0_v1', guard_status='ok')
    header = C.make_frame_header(identity=identity, clocks=clocks, model=model, scale=scale,
                                 pose=pose.contract_pose(), prepared_intrinsics=K)
    arrays = C.depth_pyramid(np.full((400, 536), 2., np.float32))
    frame = C.frame_from_parts(header, arrays, revision=1, published_monotonic_s=done + .001)
    expectation = C.ReactiveExpectation(episode_id=episode, stream_instance_id=instance, epoch_monotonic_s=epoch,
                                        model_identity=model, prepared_intrinsics=K)
    valid = C.validate_reactive_frame(frame, expectation=expectation, consumption_monotonic_s=done + .01,
                                      commits={1: epoch + .5})
    np.testing.assert_allclose(valid.T_odo_camera, pose.T_odo_camera, atol=1e-12)


def test_anchor_table_bounds():
    traj = Trajectory(v=(.1, 0., 0.))
    chain, results = run(traj, 8., [(.1008, commit(traj, .1008, 1))], anchor_table=64)
    newest = max(k for k in results if isinstance(k, int))
    assert chain.anchor_pose('anchor:%d' % newest).sequence == newest
    assert chain.anchor_pose('anchor:%d' % (newest - 63)).sequence == newest - 63
    with pytest.raises(C.ReactiveContractError) as error:
        chain.anchor_pose('anchor:%d' % (newest - 64))
    assert error.value.code == 'anchor_unavailable'


@pytest.mark.parametrize('seed', range(5))
def test_anchor_offset_placement_equals_resolve_action_frame(seed):
    """4.2 / test 3: T_odo(anchor) inv(current) route equals the platform's resolution of the camera-frame
    waypoints at the anchor's true pose, on synthetic chains (odo = the platform world here)."""
    from activebench.api import AgentAction, resolve_action_frame
    from activebench.common.camera import CameraPose
    from activebench.convention import pose_to_c2w_cv
    rng = np.random.default_rng(seed)
    true_anchor = CameraPose.from_xyz_yaw_pitch(rng.uniform(-3, 3, 3), yaw=float(rng.uniform(-3, 3)),
                                                pitch=float(rng.uniform(-.4, .4)))
    T_anchor = pose_to_c2w_cv(true_anchor)                                  # the chain's anchor pose
    # the planner's frame and its (wrong) estimate of the anchor pose: any SE(3) with roll
    G = O.se3(O.so3_exp(rng.normal(size=3)), rng.normal(size=3))
    current = G @ O.se3(O.so3_exp(rng.normal(size=3) * .05), rng.normal(size=3) * .2)
    route_world = [dict(t=.1 * k, c2w=(current @ O.se3(O.so3_exp(rng.normal(size=3) * .1),
                                                       [.1 * k, -.02 * k, .3 * k])).tolist()) for k in range(1, 9)]
    samples = C.plan_samples_anchor_cv(current, route_world)
    placed, taus = O.place_samples(T_anchor, samples)
    waypoints = [CameraPose.from_xyz_yaw_pitch(s[:3], yaw=0., pitch=0.) for s in samples]
    action = AgentAction.trajectory(waypoints, capture_mode='last', frame='camera', times=list(taus))
    resolved = resolve_action_frame(action, true_anchor)
    np.testing.assert_allclose(placed, np.array([w.position for w in resolved.waypoints]), atol=1e-9)
    # full poses and the planner <- odo transform implied by the same relation
    poses_cv, _ = O.anchor_poses_cv(current, route_world)
    np.testing.assert_allclose(O.place_poses(T_anchor, poses_cv)[:, :3, 3], placed, atol=1e-9)
    T_po = O.planner_from_odo(current, T_anchor)
    np.testing.assert_allclose(placed @ T_po[:3, :3].T + T_po[:3, 3],
                               np.array([np.asarray(s['c2w'])[:3, 3] for s in route_world]), atol=1e-9)


def test_chain_cost_per_packet_and_per_reseed():
    """G7 material (reported): per packet propagation and a re-seed re-propagating ~1 s."""
    import time
    traj = Trajectory(v=(.3, 0., .2), w=(0., .4, 0.))
    chain = O.OdometryChain(imu_noise=NOISE)
    pks = packets(traj, 30.)
    chain.add_packet(pks[0])
    chain.apply_commit(commit(traj, .0008, 1))
    per_packet, per_seed = [], []
    for pk in pks[1:]:
        t0 = time.perf_counter()
        chain.add_packet(pk)
        per_packet.append(time.perf_counter() - t0)
        if pk.sequence % 4 == 0 and pk.sequence > 12:
            t0 = time.perf_counter()
            chain.apply_commit(commit(traj, pks[pk.sequence - 10].measurement_time_s, pk.sequence))
            per_seed.append(time.perf_counter() - t0)
    assert np.percentile(per_packet, 90) < .005 and np.percentile(per_seed, 90) < .02


# -------------------------------------------------------------------------------------------------
# Rerun 1: declared sigma_a, the IMU log buffer, pre-metric gravity and the anchor/state table material
# -------------------------------------------------------------------------------------------------

def test_sigma_a_declared_default_and_first_pass_selectable():
    assert O.SIGMA_A_DECLARED == .005 and O.SIGMA_A_FIRST_PASS == .05
    traj = Trajectory(v=(.2, 0., .1))
    new, results = run(traj, 1., [(.2008, commit(traj, .2008, 1))])
    old, results_old = run(traj, 1., [(.2008, commit(traj, .2008, 1))], sigma_a=O.SIGMA_A_FIRST_PASS)
    assert new.sigma_a == .005 and results[8].pose.sigma_a_m_s2 == .005
    assert old.sigma_a == .05 and results_old[8].pose.sigma_a_m_s2 == .05
    np.testing.assert_array_equal(results[8].pose.T_odo_camera, results_old[8].pose.T_odo_camera)


def test_imu_log_buffer_grows_without_changing_poses():
    traj = Trajectory(v=(.3, 0., .2), w=(0., .4, 0.))
    chain, results = run(traj, 25., [(.5008, commit(traj, .5008, 1)), (12.0008, commit(traj, 12.0008, 2))])
    assert len(chain.imu_rows) == 2500 and not chain.imu_rows.flags.writeable
    np.testing.assert_array_equal(chain.imu_rows, traj.rows(2600)[:2500])
    pose = results[240].pose                          # after two buffer growths (1024 -> 2048 -> 4096 rows)
    np.testing.assert_allclose(pose.T_odo_camera[:3, 3], traj.p(pose.measurement_time_s), atol=2e-3)
    early = chain.imu_rows
    pk = SimpleNamespace(sequence=999, measurement_time_s=25.0008, new_imu=traj.rows(2600)[2500:2500],
                         controller_anchor_id='x', source_id=None, motion_generation=0)
    chain.add_packet(pk)
    np.testing.assert_array_equal(early, chain.imu_rows[:len(early)])


@pytest.mark.parametrize('kind', ['hover_tilted', 'yawing_with_roll', 'vertical_climb'])
def test_pre_metric_gravity_direction_from_the_accelerometer(kind):
    if kind == 'hover_tilted':
        traj = Trajectory(R0=rot_x(.4) @ rot_y(.3))
    elif kind == 'yawing_with_roll':
        traj = Trajectory(R0=rot_x(-.2), w=(math.radians(15.), math.radians(60.), math.radians(-10.)))
    else:                                              # accelerating straight up (world -y): along gravity
        traj = Trajectory(R0=rot_x(.25), v=(0., -.3, 0.), a=(0., -1.5, 0.), w=(0., math.radians(30.), 0.))
    chain = O.OdometryChain(imu_noise=NOISE)
    for pk in packets(traj, 1.5):
        res = chain.add_packet(pk)
        assert res.status == 'unavailable'           # no metric commit: no translation
    seq = 15
    out = chain.camera_relative(seq)
    t = out['time_s']
    expected_up = traj.R(t).T @ np.array([0., -1., 0.])
    assert out['kind'] == O.POSE_KIND_CAMERA_RELATIVE and out['translation'] is None
    assert out['rows_used'] == 49 and out['hold_s'] == pytest.approx(.0108, abs=1e-6)   # rows 1.01 .. 1.49 s
    err = math.degrees(math.acos(float(np.clip(out['up_camera'] @ expected_up, -1., 1.))))
    assert err < .05, err                            # rotation-compensated rows and the held last rate
    np.testing.assert_allclose(out['gravity_camera'], -out['up_camera'])
    if kind == 'vertical_climb':
        assert out['specific_force_m_s2'] == pytest.approx(9.81 + 1.5, abs=1e-6)
    # without rotation compensation the yawing case would be visibly tilted (the window spans 30 deg of yaw)
    if kind == 'yawing_with_roll':
        assert out['rotation_in_window_rad'] > math.radians(25.)
    assert chain.camera_relative(10 ** 6) is None


def test_pre_metric_gravity_reports_horizontal_acceleration_as_spread_and_norm():
    traj = Trajectory(a=(1., 0., 0.))                 # a horizontal push: the direction tilts by atan(1 / 9.81)
    out = O.gravity_up_camera(traj.rows(100), .9908)
    tilt = math.degrees(math.acos(float(out['up_camera'] @ np.array([0., -1., 0.]))))
    assert tilt == pytest.approx(math.degrees(math.atan(1. / 9.81)), abs=.05)
    assert out['specific_force_m_s2'] == pytest.approx(math.hypot(9.81, 1.), abs=1e-6)
    assert O.gravity_up_camera(np.zeros((0, 7)), 1.)['up_camera'] is None


def test_anchor_table_rows_and_state_now():
    traj = Trajectory(v=(.2, 0., .1), w=(0., .2, 0.))
    chain = O.OdometryChain(imu_noise=NOISE, anchor_table=8)
    pks = packets(traj, 2.)
    for pk in pks[:4]:
        chain.add_packet(pk)
    assert chain.state_now() is None
    rows = chain.anchor_table_rows()
    assert [r['sequence'] for r in rows] == [0, 1, 2, 3] and all(r['T_odo_camera'] is None for r in rows)
    chain.apply_commit(commit(traj, .2008, 1))
    for pk in pks[4:]:
        chain.add_packet(pk)
    rows = chain.anchor_table_rows()
    assert [r['sequence'] for r in rows] == list(range(13, 21))
    for r in rows:
        assert r['anchor_id'] == 'anchor:%d' % r['sequence'] and r['pose_revision'] == chain.revision
        np.testing.assert_array_equal(r['T_odo_camera'], chain.pose(r['sequence']).T_odo_camera)
        assert r['sigma_a_m_s2'] == O.SIGMA_A_DECLARED
    now = chain.state_now()
    assert now['time_s'] == pytest.approx((len(chain.imu_rows) - 1) / 100.)
    np.testing.assert_allclose(now['T_odo_camera'][:3, 3], traj.p(now['time_s']), atol=1e-3)
    np.testing.assert_allclose(now['velocity_odo_m_s'], traj.vel(now['time_s']), atol=1e-3)
    assert now['base_commit_revision'] == 1 and not now['T_odo_camera'].flags.writeable


# -------------------------------------------------------------------------------------------------
# Motion time (ZUPT-style sigma_t; 2026-11-06)
# -------------------------------------------------------------------------------------------------

def test_motion_time_accumulates_only_while_translating():
    """At rest (hover, chain speed < REST_SPEED_M_S, quiet accelerometer) the motion time stays constant; moving at
    0.3 m/s it grows with the time since the first seed and stays continuous across a re-seed; a hover whose commit
    velocity is biased (the BA hover tail) counts as moving, the conservative reading; the record carries it."""
    rest = Trajectory()
    chain, results = run(rest, 3., [(.3008, commit(rest, .3008, 1)), (1.5008, commit(rest, 1.5008, 2))])
    poses = [results[i].pose for i in range(5, 31) if results[i].pose is not None]
    assert poses and all(abs(p.motion_time_s) < 1e-9 for p in poses)
    assert chain.motion_time_at(2.9) == 0. and chain.state_now()['motion_time_s'] == 0.
    assert 'motion_time_s' in poses[-1].contract_pose()
    moving = Trajectory(v=(.3, 0., 0.))
    chain, results = run(moving, 3., [(.3008, commit(moving, .3008, 1)), (1.5008, commit(moving, 1.5008, 2))])
    poses = [results[i].pose for i in range(5, 31) if results[i].pose is not None]
    for pose in poses:
        assert pose.motion_time_s == pytest.approx(pose.measurement_time_s - .3008, abs=1e-6)
    assert chain.motion_time_at(2.5) == pytest.approx(2.5 - .3008, abs=1e-6)
    biased = Trajectory()
    chain, results = run(biased, 3., [(.3008, commit(biased, .3008, 1, v_bias=(.47, 0., 0.)))])
    assert results[25].pose.motion_time_s > 1.5


def test_motion_time_field_is_optional_and_bounded_in_the_contract():
    pose = dict(T_odo_camera=np.eye(4).tolist(), sigma_v_m_s=.01, sigma_a_m_s2=.005, sigma_R_rad=0., pose_revision=1,
                base_commit_revision=1, imu_end_s=.99, hold_s=.01)
    assert C.pose_kind(pose) == 'odo_v1' and C.pose_kind(dict(pose, motion_time_s=.5)) == 'odo_v1'
    with pytest.raises(C.ReactiveContractError):
        C.pose_kind(dict(pose, unknown_field=1))
    with pytest.raises(C.ReactiveContractError, match='motion_time_s'):
        C._check_pose(dict(pose, motion_time_s=2.), measurement_time_s=1., commits={1: 0.}, not_after_monotonic_s=1e9)
    C._check_pose(dict(pose, motion_time_s=.4), measurement_time_s=1., commits={1: 0.}, not_after_monotonic_s=1e9)
