"""reactive/planner_bridge.py: the planner child's layer decisions (synthetic geometry; contracts, not evidence).

Row decisions with the replay's rules (wall ahead -> shortened translation, open space -> full prefix, nothing
observed without a turn -> no_turn_uncertified, a start turn whose end view covers the translation -> turn_first,
anchor / layer unavailable), the take-over exemption along the executing command's certified prefix (never beyond
certified_m, never over newly observed occupancy, only for predicted_start rows of the same odo instance), and the
DecisionBanks pin lineage on a real contract ring file (picklable boundary values, bank reuse, instance reset).
Helpers are small copies of tests/raum/test_reactive_layer.py's.
"""
import hashlib
import json
import math
import pickle

import numpy as np
import pytest

from raum.reactive import contract as C
from raum.reactive import layer as L
from raum.reactive import odometry as O
from raum.reactive import planner_bridge as B

K = np.array(C.prepared_intrinsics((415.69219381653056, 415.69219381653056, 319.5, 239.5)))
W, H = C.PREPARED_SIZE
U, V = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
ROOM = [((0., 0., 6.), (0., 0., -1.)), ((0., 1.2, 0.), (0., -1., 0.)), ((0., -1.5, 0.), (0., 1., 0.)),
        ((3., 0., 0.), (-1., 0., 0.)), ((-3., 0., 0.), (1., 0., 0.)), ((0., 0., -6.), (0., 0., 1.))]
P0 = L.LayerParams()
R = P0.body_radius_m
EPISODE, INSTANCE, EPOCH = 'ep-bridge', C.make_stream_instance_id(78, 5.), 5.
MODEL = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64, num_tokens=1600,
             precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)
EXP = C.ReactiveExpectation(episode_id=EPISODE, stream_instance_id=INSTANCE, epoch_monotonic_s=EPOCH,
                            model_identity=MODEL, prepared_intrinsics=K)
PLANNER = O.se3(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), np.array([2., -1., .5]))  # planner <- odo


def render(T, boxes=(), planes=ROOM):
    Rm, t = T[:3, :3], T[:3, 3]
    d = np.dstack(((U - K[2]) / K[0], (V - K[3]) / K[1], np.ones_like(U))) @ Rm.T
    best = np.full((H, W), 50.)
    for lo, hi in boxes:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (lo - t) / d, (hi - t) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=2)
        tmax = np.nanmin(np.maximum(t1, t2), axis=2)
        hit = (tmax >= tmin) & (tmin > 0)
        best = np.where(hit & (tmin < best), tmin, best)
    for p, n in planes:
        p, n = np.asarray(p, float), np.asarray(n, float)
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = ((p - t) @ n) / (d @ n)
        best = np.where((tt > 0) & (tt < best), tt, best)
    return best.astype(np.float32)


def rot(yaw=0.):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def pose(t=(0., 0., 0.), yaw=0.):
    return O.se3(rot(yaw), np.asarray(t, float))


def frame(T, revision, tau, boxes=()):
    return L.BankFrame.from_depth(render(T, boxes), revision=revision, measurement_time_s=tau, T_odo_camera=T,
                                  K_prepared=K)


def approach(n=21, step=.05, boxes=(), end=0., yaw=0.):
    """n frames flying along +z, ending at z = end, 0.1 s apart (newest last)."""
    return [frame(pose((0., 0., end - (n - 1 - i) * step), yaw), i + 1, 10. + .1 * i, boxes) for i in range(n)]


def imu_end_for(t):
    return (int(math.floor(t * 100 + 1e-9)) - 1) / 100


def table_row(anchor_id, seq, t, T, *, sigma_v=0., sigma_a=0.):
    end = imu_end_for(t)
    return dict(anchor_id=anchor_id, sequence=seq, measurement_time_s=t, kind='odo_v1', T_odo_camera=np.asarray(T).tolist(),
                pose_revision=1, base_commit_revision=1, sigma_v_m_s=sigma_v, sigma_a_m_s2=sigma_a, sigma_R_rad=0.,
                imu_end_s=end, hold_s=t - end)


def table_state(rows, body, *, metric=True):
    end = rows[-1]['imu_end_s']
    return dict(time_s=end + .01, kind='odo_v1' if metric else 'camera_relative_v1',
                T_odo_camera=(pose(body) if metric else np.eye(4)).tolist(),
                velocity_odo_m_s=[0., 0., 0.] if metric else None, gravity_camera_unit=[0., 1., 0.], pose_revision=1,
                base_commit_revision=1 if metric else None, sigma_v_m_s=0., sigma_a_m_s2=0., sigma_R_rad=0.,
                imu_end_s=end)


def make_view(frames, *, anchor=None, body=(0., 0., 0.), metric=True, now_offset=.05):
    """A PinnedView over synthetic frames with a validated anchor/state table: the anchor 'sensor-a' is the newest
    frame's pose and time unless given as (T_odo_camera, time)."""
    newest = frames[-1]
    T_a, t_a = (newest.T_odo_camera, newest.tau) if anchor is None else anchor
    rows = [table_row('sensor-a', 1, t_a, T_a)]
    now = newest.tau + now_offset
    raw = C.table_from_parts(rows, table_state(rows, body, metric=metric), revision=1,
                             published_monotonic_s=EPOCH + now - .01)
    table = C.validate_table(raw, expectation=EXP, consumption_monotonic_s=EPOCH + now)
    pinned = C.PinnedBank(instance=INSTANCE, head_revision=newest.revision, published_monotonic_s=EPOCH + now - .02,
                          frames=(), pin_started_monotonic_s=0., pin_completed_monotonic_s=0., torn_retries=0,
                          expectation=EXP, table=table, table_revision=1)
    return B.PinnedView(bank=L.FrameBank(frames, params=P0, pinned=pinned), pinned=pinned, now_s=now)


def timed(points_odo, speed=.4, *, T_anchor=None, yaws=None):
    """routes.py-like timed_world in the planner frame for odo positions (the camera keeps its yaw), and the
    anchor's planner pose: planner = PLANNER . odo, so placement by the anchor recovers the odo positions."""
    pts = np.asarray(points_odo, float)
    arc = L.arc_length(pts)
    taus = arc / speed
    yaws = np.zeros(len(pts)) if yaws is None else yaws
    out = [dict(t=float(t), c2w=(PLANNER @ pose(p, y)).tolist()) for p, t, y in zip(pts, taus, yaws)]
    current = PLANNER @ (np.eye(4) if T_anchor is None else T_anchor)
    return out, current


def route(length=1.5, step=.05, start=(0., 0., 0.), direction=(0., 0., 1.)):
    n = int(round(length / step)) + 1
    return np.asarray(start, float) + np.outer(np.linspace(0., length, n), direction)


def decide(view, pts, *, T_anchor=None, anchor_id='sensor-a', **projection_extra):
    tw, current = timed(pts, T_anchor=view.anchor('sensor-a').T_odo_camera if T_anchor is None else T_anchor)
    executing = projection_extra.pop('executing', None)
    projection = dict(dict(timed_world=tw, turn_end_s=None, predicted_start=False), **projection_extra)
    return B.certify_row(view, anchor_id=anchor_id, current_c2w_cv=current, projection=projection,
                         executing=executing)


# -------------------------------------------------------------------------------------------------
# Row decisions (the replay's rules)
# -------------------------------------------------------------------------------------------------

def test_wall_ahead_translates_with_max_progress_short_of_the_wall():
    view = make_view(approach(boxes=[((-3., -2., 1.), (3., 2., 1.1))]))
    out = decide(view, route(1.5))
    assert out['kind'] == 'translate' and out['admitted'] and out['reason'] is None
    assert out['prefix_m'] == pytest.approx(1.5)
    assert 1. - R - .06 <= out['d_cert_m'] <= 1. - R, out['receipt']['counts']
    assert out['max_progress_m'] == out['d_cert_m'] == out['certified_m']
    assert out['first_state'] in L.BLOCKING or out['first_state'] in (L.MARGIN, L.UNCONFIRMED)
    assert out['admitted_samples_odo'].shape[1] == 3
    assert L.arc_length(out['admitted_samples_odo'])[-1] == pytest.approx(out['d_cert_m'])
    np.testing.assert_allclose(out['admitted_samples_odo'][0], 0., atol=1e-9)     # placed back into odo
    receipt = out['receipt']
    assert receipt['status'] == 'ok' and receipt['body_exempt_samples'] == 1 and receipt['takeover'] is None
    assert receipt['frames_used'] >= 2 and receipt['certify_wall_s'] > 0 and receipt['radius_m']['min'] >= R
    json.dumps(receipt)                                                              # loggable as is


def test_open_space_translates_the_full_prefix():
    out = decide(make_view(approach()), route(1.5))
    assert out['kind'] == 'translate' and out['d_cert_m'] == pytest.approx(1.5)
    assert out['max_progress_m'] is None and out['first_state'] is None and out['first_index'] is None
    assert L.arc_length(out['admitted_samples_odo'])[-1] == pytest.approx(1.5) and out['certified_m'] == pytest.approx(1.5)


def test_nothing_observed_and_no_turn_refuses_no_turn_uncertified():
    backwards = [frame(pose(yaw=math.pi), i + 1, 10. + .1 * i) for i in range(4)]
    out = decide(make_view(backwards), route(1.0))                                  # behind every camera
    assert out['kind'] == 'refuse' and not out['admitted'] and out['reason'] == 'no_turn_uncertified'
    assert out['d_cert_m'] == 0. and out['first_index'] == 1 and out['first_state'] == L.UNOBSERVED
    assert out['admitted_samples_odo'] is None and out['certified_m'] is None


def _turn_then_translate(yaw_end, climb=0.):
    """An in-place turn over 1.5 s, then 0.7 m along the turned heading (the layer test's row)."""
    timed_world = [dict(t=.1 * k, c2w=(PLANNER @ pose(yaw=yaw_end * min(1., k / 15.))).tolist()) for k in range(16)]
    direction = rot(yaw_end) @ np.array([0., -math.sin(climb), math.cos(climb)])
    for k in range(1, 15):
        timed_world.append(dict(t=1.5 + .125 * k, c2w=(PLANNER @ pose(direction * .05 * k, yaw_end)).tolist()))
    return timed_world


def test_start_turn_whose_end_view_covers_the_translation_turns_first():
    view = make_view(approach(n=4))                                                 # looking along +z
    tw = _turn_then_translate(math.radians(90.))
    out = B.certify_row(view, anchor_id='sensor-a', current_c2w_cv=PLANNER,
                        projection=dict(timed_world=tw, turn_end_s=1.5, predicted_start=False))
    assert out['kind'] == 'turn_first' and out['admitted'] and out['reason'] is None
    assert out['d_cert_m'] < .2 and out['turn_end_s'] == 1.5 and out['max_progress_m'] is None
    turn = out['receipt']['turn']
    assert turn['view_covers'] and turn['turn_inplace'] and not turn['mover_at_body']
    assert turn['r_nom'] == pytest.approx(R)                                         # sigma 0 anchor
    np.testing.assert_allclose(out['admitted_samples_odo'], 0., atol=1e-9)          # the turn alone, in place
    # the take-over heading's start turn is read when turn_end_s is absent (the replay's declared reading)
    heading = B.certify_row(view, anchor_id='sensor-a', current_c2w_cv=PLANNER,
                            projection=dict(timed_world=tw, turn_end_s=None, route_heading=dict(start_turn_s=1.5)))
    assert heading['kind'] == 'turn_first' and heading['receipt']['turn_source'] == 'start_turn_s'
    # a translation the turn-end view cannot cover (steep climb) is refused; so is a mover at the body
    steep = _turn_then_translate(math.radians(90.), climb=math.radians(75.))
    out = B.certify_row(view, anchor_id='sensor-a', current_c2w_cv=PLANNER,
                        projection=dict(timed_world=steep, turn_end_s=1.5))
    assert out['kind'] == 'refuse' and out['reason'] == 'uncertified_unobservable'
    crowded = make_view(approach(n=4, boxes=[((-.3, -.3, .1), (.3, .3, .2))]))     # 0.1 m in front of the camera
    out = B.certify_row(crowded, anchor_id='sensor-a', current_c2w_cv=PLANNER,
                        projection=dict(timed_world=tw, turn_end_s=1.5))
    assert out['reason'] == 'mover_at_body' and out['receipt']['turn']['body_nearest_m'] == pytest.approx(.1, abs=.02)


def test_missing_anchor_body_or_frames_refuse_with_their_reason():
    view = make_view(approach())
    out = decide(view, route(1.), anchor_id='sensor-gone')
    assert out['kind'] == 'refuse' and out['reason'] == 'anchor_unavailable'
    assert out['receipt']['anchor_error'] == 'anchor_unavailable' and out['prefix_m'] == pytest.approx(1.)
    no_body = make_view(approach(), metric=False)
    assert no_body.body_odo is None
    assert decide(no_body, route(1.))['reason'] == 'layer_unavailable'
    tw, current = timed(route(1.))
    assert B.certify_row(None, anchor_id='sensor-a', current_c2w_cv=current,
                         projection=dict(timed_world=tw))['reason'] == 'layer_unavailable'
    assert B.certify_row(view, anchor_id='sensor-a', current_c2w_cv=current,
                         projection=dict(timed_world=[]))['reason'] == 'no_timed_prefix'
    bad = [dict(tw[0], c2w=(2 * np.eye(4)).tolist())]
    assert B.certify_row(view, anchor_id='sensor-a', current_c2w_cv=current,
                         projection=dict(timed_world=bad))['reason'] == 'invalid_plan'
    tableless = B.PinnedView(bank=view.bank, pinned=None, now_s=view.now_s)
    with pytest.raises(C.ReactiveContractError) as error:
        tableless.anchor('sensor-a')
    assert error.value.code == 'anchor_unavailable' and tableless.body_odo is None
    assert B.certify_row(tableless, anchor_id='sensor-a', current_c2w_cv=current,
                         projection=dict(timed_world=tw))['reason'] == 'layer_unavailable'


# -------------------------------------------------------------------------------------------------
# Take-over exemption
# -------------------------------------------------------------------------------------------------

def _executing(cm_wall_z=.8):
    """The executing command: admitted on a bank looking along +z with a wall at z = cm_wall_z, so its certified
    prefix ends near cm_wall_z - r_body."""
    view = make_view(approach(boxes=[((-3., -2., cm_wall_z), (3., 2., cm_wall_z + .1))]))
    out = decide(view, route(1.5))
    assert out['kind'] == 'translate' and out['max_progress_m'] is not None
    return dict(samples_odo=out['admitted_samples_odo'], certified_m=out['certified_m'], instance=out['instance'])


def _blind_view():
    """Now: the body at z = 0.1 on the executing path; the newest frames look backwards (-z), so nothing ahead is
    observed."""
    frames = [frame(pose((0., 0., .1 + .02 * (5 - i)), yaw=math.pi), i + 1, 10. + .1 * i) for i in range(6)]
    return make_view(frames, body=(0., 0., .1))


def test_takeover_exemption_extends_d_cert_only_along_the_executing_certified_prefix():
    executing = _executing()
    cm = executing['certified_m']
    assert .55 <= cm <= .65 and L.arc_length(executing['samples_odo'])[-1] == pytest.approx(cm)
    view = _blind_view()
    row = route(1.3, start=(0., 0., .2))                                           # take-over at z = 0.2
    plain = decide(view, row, predicted_start=True)
    assert plain['reason'] == 'no_turn_uncertified' and plain['d_cert_m'] == 0.
    out = decide(view, row, predicted_start=True, executing=executing)
    assert out['kind'] == 'translate' and out['admitted']
    assert cm - .2 - .05 - 1e-9 <= out['d_cert_m'] <= cm - .2 + 1e-9                # never beyond certified_m
    assert out['max_progress_m'] == out['d_cert_m']
    receipt = out['receipt']
    assert receipt['layer_d_cert_m'] == 0. and receipt['takeover']['stop'] == 'certified_end'
    exempt = receipt['takeover_exempt_samples']
    assert exempt == out['first_index'] and receipt['counts'][L.EXEMPT] == exempt == receipt['takeover']['relabelled']
    assert receipt['takeover']['start_arc_m'] == pytest.approx(.2, abs=1e-6)
    # only predicted_start rows of the same odo instance are exempt
    assert decide(view, row, predicted_start=False, executing=executing)['reason'] == 'no_turn_uncertified'
    other = dict(executing, instance='stream:other')
    moved = decide(view, row, predicted_start=True, executing=other)
    assert moved['reason'] == 'no_turn_uncertified' and moved['receipt']['takeover']['stop'] == 'instance_changed'
    # a shorter certified prefix exempts less: below the floor the row is refused
    short = decide(view, row, predicted_start=True, executing=dict(executing, certified_m=.25))
    assert short['kind'] == 'refuse' and short['d_cert_m'] <= .05 + 1e-9
    # a row that leaves the executing path is exempt only while it stays within the start tolerance
    bend = np.vstack((route(.2, start=(0., 0., .2)), route(.5, start=(0., 0., .4), direction=(1., 0., 0.))[1:]))
    out = decide(view, bend, predicted_start=True, executing=executing)
    assert out['receipt']['takeover']['stop'] == 'diverges'
    assert .2 <= out['d_cert_m'] <= .2 + P0.start_tolerance_m + 1e-9
    # a take-over start off the certified prefix is never exempt
    off = decide(view, route(1., start=(.2, 0., .3)), predicted_start=True, executing=executing)
    assert off['receipt']['takeover']['stop'] == 'start_off_certified_prefix' and off['d_cert_m'] == 0.
    with pytest.raises(ValueError):
        decide(view, row, predicted_start=True, executing=dict(samples_odo=np.zeros((0, 3)), certified_m=.5))


def test_takeover_exemption_never_overrides_newly_observed_occupancy():
    """The executing command was certified to 1.2 m; a surface now seen at z = 0.6 stops the exemption at the
    first OCC sample: the new row is certified only up to the surface."""
    executing = dict(samples_odo=route(1.5), certified_m=1.2, instance=INSTANCE)
    view = make_view(approach(boxes=[((-.4, -.4, .6), (.4, .4, .7))]))
    out = decide(view, route(1.3, start=(0., 0., .2)), predicted_start=True, executing=executing)
    assert out['first_state'] in L.BLOCKING and out['receipt']['takeover']['stop'] == 'blocking'
    assert out['d_cert_m'] <= .6 - R - .2 + 1e-9
    assert out['receipt']['takeover_exempt_samples'] == out['first_index']


# -------------------------------------------------------------------------------------------------
# DecisionBanks on a real contract ring file
# -------------------------------------------------------------------------------------------------

def _publish(ring, seq, T, depth):
    """test_reactive_layer.py's frame publisher (s3-scaled odo frames naming commit 1)."""
    t = 10. + .1 * seq + .0008
    done = EPOCH + t + .09
    identity = dict(episode_id=EPISODE, stream_instance_id=INSTANCE, sequence=seq, source_id=C.source_id_for(seq),
                    measurement_time_s=t, controller_anchor_id='sensor-%d' % seq, motion_generation=0,
                    rgb_sha256=hashlib.sha256(b'%d' % seq).hexdigest())
    clocks = dict(availability_monotonic_s=EPOCH + t + .03, host_ack_monotonic_s=EPOCH + t + .04,
                  child_received_monotonic_s=EPOCH + t + .045, mailbox_wait_s=0., read_decode_s=.003,
                  inference_started_monotonic_s=done - .03, inference_completed_monotonic_s=done,
                  gpu_inference_s=.03, dropped_since_previous=0)
    scale = dict(value=1., lower=1., sigma_stat=0., sigma_s=0., lower_bound_sigmas=2., shape_margin=0.,
                 method='s3_ba_reprojection_v1', commit_revision=1, commit_source_id='stream:000000',
                 commit_host_forwarded_monotonic_s=EPOCH + 1., n_points=900, n_cells=60, n_occluded_rejected=0,
                 grid_convention='stride8_offset0_v1', guard_status='ok')
    end = math.floor(t * 100 + 1e-9) / 100 - .01
    pose_record = dict(T_odo_camera=T.tolist(), sigma_v_m_s=.005, sigma_a_m_s2=.005, sigma_R_rad=0., pose_revision=1,
                       base_commit_revision=1, imu_end_s=round(end, 2), hold_s=t - round(end, 2))
    header = C.make_frame_header(identity=identity, clocks=clocks, model=MODEL, scale=scale, pose=pose_record,
                                 prepared_intrinsics=K)
    ring.publish(header, C.depth_pyramid(depth), published_monotonic_s=done + .001)
    return t


def _publish_table(ring, poses):
    rows = [table_row('sensor-%d' % seq, seq, t, T, sigma_v=.005, sigma_a=.005) for seq, (t, T) in poses.items()]
    rows = rows[-C.TABLE_ROWS:]
    state = table_state(rows, np.asarray(rows[-1]['T_odo_camera'])[:3, 3])
    ring.publish_table(rows, state, published_monotonic_s=EPOCH + rows[-1]['measurement_time_s'] + .1)


def test_decision_banks_pin_round_trip_on_a_real_ring(tmp_path):
    path = tmp_path / 'ring.bin'
    writer = C.ReactiveRing.create_file(path, episode_id=EPISODE, stream_instance_id=INSTANCE, n_slots=48,
                                        bank_frames=32, created_monotonic_s=EPOCH)
    wall = [((-3., -2., 1.), (3., 2., 1.1))]
    poses = {}
    for seq in range(21):
        T = pose((0., 0., -.05 * (20 - seq)))
        poses[seq] = (_publish(writer, seq, T, render(T, wall)), T)
    _publish_table(writer, poses)
    setup = C.make_setup_identity(stream_instance_id=INSTANCE, model_identity=MODEL,
                                  grid_convention='stride8_offset0_v1')
    expectation = dict(setup_identity=setup, episode_id=EPISODE, epoch_monotonic_s=EPOCH, prepared_intrinsics=tuple(K))
    params = L.LayerParams.from_setup(embodiment=dict(body_radius_m=.15, contact_margin_m=.005),
                                      calibration=dict(gyroscope_noise_density=.0002))
    forwarded = {1: EPOCH + 1.}
    # the values crossing the host -> planner child pipe are picklable
    expectation, params = pickle.loads(pickle.dumps(expectation)), pickle.loads(pickle.dumps(params))
    pin = pickle.loads(pickle.dumps(C.make_decision_pin(writer, forwarded=forwarded)))
    banks = B.DecisionBanks(ring_path=path, expectation=expectation, params=params, memory=True)
    assert banks._ring is None                                                      # mapped lazily
    now = EPOCH + poses[20][0] + .15
    view = banks.pin(pin, consumption_monotonic_s=now)
    with pytest.raises(Exception):
        view.now_s = 0.                                                             # frozen
    receipt = view.receipt()
    assert receipt['head_revision'] == 21 and receipt['table_revision'] == 1 and receipt['frames'] == 21
    assert receipt['fresh'] == 21 and 0 < receipt['newest_age_s'] < .2 and receipt['body_metric']
    np.testing.assert_allclose(view.body_odo, 0., atol=1e-9)
    assert view.anchor('sensor-20').measurement_time_s == pytest.approx(poses[20][0])
    with pytest.raises(C.ReactiveContractError) as error:
        view.anchor('sensor-99')
    assert error.value.code == 'anchor_unavailable'
    assert len(banks.memory) > 0 and view.bank.params.setup_source == params.setup_source
    out = decide(view, route(1.5), anchor_id='sensor-20', T_anchor=poses[20][1])
    assert out['kind'] == 'translate' and 1. - .155 - .08 <= out['d_cert_m'] <= 1. - .155
    assert out['instance'] == INSTANCE and out['receipt']['setup_source']['body_radius_m'] == 'embodiment'
    again = pickle.loads(pickle.dumps(out))                                         # the result crosses a pipe
    np.testing.assert_array_equal(again['admitted_samples_odo'], out['admitted_samples_odo'])
    # the same pin again: the bank is reused; a new frame and table: the lineage reuses frames and pyramids
    assert banks.pin(pin, consumption_monotonic_s=now + .01).bank is view.bank
    T = pose()
    poses[21] = (_publish(writer, 21, T, render(T, wall)), T)
    _publish_table(writer, poses)
    newer = banks.pin(C.make_decision_pin(writer, forwarded=forwarded), consumption_monotonic_s=now + .1)
    assert newer.pinned.reused_frames == 21 and newer.pinned.head_revision == 22 and newer.pinned.table_revision == 2
    assert sum(1 for f in newer.bank.frames if any(f is g for g in view.bank.frames)) == 21
    assert newer.bank._slab is view.bank._slab
    # refusals raise (and are counted); a pin of another stream instance also resets the lineage and memory
    with pytest.raises(C.ReactiveContractError) as error:
        banks.pin(dict(pin, forwarded_commits=None), consumption_monotonic_s=now + .2)
    assert error.value.code == 'forwarding_evidence' and banks._pinned is newer.pinned
    with pytest.raises(C.ReactiveContractError) as error:
        banks.pin(dict(pin, instance=C.make_stream_instance_id(79, 6.)), consumption_monotonic_s=now + .2)
    assert error.value.code == 'instance' and banks._pinned is None and len(banks.memory) == 0
    with pytest.raises(C.ReactiveContractError) as error:
        banks.pin(None, consumption_monotonic_s=now + .2)
    assert error.value.code == 'layer_unavailable'
    assert pickle.loads(pickle.dumps(error.value)).code == 'layer_unavailable'
    assert banks.counts['refused:instance'] == 1 and banks.counts['pins'] == 3
    banks.close()
    writer.close()
    with pytest.raises(C.ReactiveContractError) as error:
        B.DecisionBanks(ring_path=tmp_path / 'missing.bin', expectation=expectation,
                        params=params).pin(pin, consumption_monotonic_s=now)
    assert error.value.code == 'ring'


def test_decision_banks_sweep_harvests_every_published_frame(tmp_path):
    """S6 (L1m flight 1): frames published between two admissions never reached the keyframe-depth archive (the
    goal child only saw the pinned banks); the sweep hands every revision since the last sweep to the archive."""
    from raum.reactive.keyframe_depths import KeyframeDepthArchive
    path = tmp_path / 'ring.bin'
    writer = C.ReactiveRing.create_file(path, episode_id=EPISODE, stream_instance_id=INSTANCE, n_slots=48,
                                        bank_frames=32, created_monotonic_s=EPOCH)
    wall = [((-3., -2., 1.), (3., 2., 1.1))]
    poses = {}
    for seq in range(21):
        T = pose((0., 0., -.05 * (20 - seq)))
        poses[seq] = (_publish(writer, seq, T, render(T, wall)), T)
    setup = C.make_setup_identity(stream_instance_id=INSTANCE, model_identity=MODEL,
                                  grid_convention='stride8_offset0_v1')
    expectation = dict(setup_identity=setup, episode_id=EPISODE, epoch_monotonic_s=EPOCH, prepared_intrinsics=tuple(K))
    params = L.LayerParams.from_setup(embodiment=dict(body_radius_m=.15, contact_margin_m=.005),
                                      calibration=dict(gyroscope_noise_density=.0002))
    banks = B.DecisionBanks(ring_path=path, expectation=expectation, params=params, memory=False)
    archive = KeyframeDepthArchive()
    now = EPOCH + poses[20][0] + .15
    assert banks.sweep(archive.harvest, consumption_monotonic_s=now) == 21 and len(archive) == 21
    assert banks.sweep(archive.harvest, consumption_monotonic_s=now) == 0           # nothing new
    for seq in range(21, 30):
        T = pose((0., 0., .05 * (seq - 20)))
        poses[seq] = (_publish(writer, seq, T, render(T, wall)), T)
    assert banks.sweep(archive.harvest, consumption_monotonic_s=EPOCH + poses[29][0] + .15) == 9
    assert len(archive) == 30 and archive.lookup(C.source_id_for(25), poses[25][0])[2]['match'] == 'exact'
