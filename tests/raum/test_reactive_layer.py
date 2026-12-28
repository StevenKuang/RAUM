"""reactive/layer.py (sections 5, 6 and 18 of the reactive layer's design).

Synthetic geometry only (contracts, not evidence): body-sphere queries (wall at 1 m, the lateral jamb a centre-pixel
test misses, newest-wins with n_free, occupancy_only never FREE, the near-regime lattice with the current-body
exemption, the image border, 1-px spikes dropped and 2-px structures kept, v_dyn inflation, DYNAMIC); the certified
prefix re-timed to rest under v t_r + v^2/(2a) <= d_cert - s with the 0.2 m floor; turn-first; the monitor verdict
(brake on a single frame inside the envelope, shorten only after confirmation, the approach rule, UNOBSERVED never
brakes, stale -> no_judgement); the takeoff overhead clearance and climb-stop rule; the JIT pin view.

Rerun 1 (predeclared changes): decision 8 spatial memory (the from-rest crescent certified from the
frames observed on the way in; an obstacle entering the remembered region blocked as soon as a new frame sees it; keys,
bound, pose revisions, instance reset; the measured sigma_v limitation), the geometric current-body exemption and its
2 sigma_t shrink, no certification without fresh frames, the vacuous empty turn-end translation (L4), the R_j
in-place-turn brake, setup-sourced body radius and gyro noise density, the single-frame pre-metric takeoff query with
accelerometer gravity, the pyramid slab lineage, and the cost with a full memory.
"""
import hashlib
import math
import time
import types

import numpy as np
import pytest

from raum.reactive import contract as C
from raum.reactive import layer as L
from raum.reactive import odometry as O

K = np.array(C.prepared_intrinsics((415.69219381653056, 415.69219381653056, 319.5, 239.5)))
W, H = C.PREPARED_SIZE
U, V = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
ROOM = [((0., 0., 6.), (0., 0., -1.)), ((0., 1.2, 0.), (0., -1., 0.)), ((0., -1.5, 0.), (0., 1., 0.)),
        ((3., 0., 0.), (-1., 0., 0.)), ((-3., 0., 0.), (1., 0., 0.)), ((0., 0., -6.), (0., 0., 1.))]
P0 = L.LayerParams()


def rays(Kp=K):
    return np.dstack(((U - Kp[2]) / Kp[0], (V - Kp[3]) / Kp[1], np.ones_like(U)))


def render(T, boxes=(), planes=ROOM, Kp=K):
    R, t = T[:3, :3], T[:3, 3]
    d = rays(Kp) @ R.T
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


def rot(yaw=0., pitch=0.):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])                 # +pitch looks up (y down)
    return Ry @ Rx


def pose(t=(0., 0., 0.), yaw=0., pitch=0.):
    return O.se3(rot(yaw, pitch), np.asarray(t, float))


def frame(T, revision, tau, boxes=(), *, depth=None, e=0., occupancy_only=False, sigma_v=0., sigma_a=0., dynamic=None,
          Kp=K, pose_kind=L.POSE_KIND_ODO, scale_method=None, up=None):
    depth = render(T, boxes, Kp=Kp) if depth is None else depth
    return L.BankFrame.from_depth(depth, revision=revision, measurement_time_s=tau, T_odo_camera=T, K_prepared=Kp,
                                  sigma_v_m_s=sigma_v, sigma_a_m_s2=sigma_a, shape_margin=e,
                                  occupancy_only=occupancy_only, dynamic=dynamic, pose_kind=pose_kind,
                                  scale_method=scale_method, up_camera=up)


def approach(n=21, step=.05, boxes_at=lambda i: (), **kw):
    """n frames flying forward along +z ending at the origin, 0.1 s apart (newest last)."""
    return [frame(pose((0., 0., -(n - 1 - i) * step)), i + 1, 10. + .1 * i, boxes_at(i), **kw) for i in range(n)]


def route(length=1.5, step=.05, start=(0., 0., 0.), direction=(0., 0., 1.)):
    n = int(round(length / step)) + 1
    return np.asarray(start, float) + np.outer(np.linspace(0., length, n), direction)


def ctx_for(frames, body=(0., 0., 0.), **kw):
    newest = frames[-1].tau
    return L.QueryContext(anchor_time_s=newest, now_s=newest + .05, body_center_odo=None if body is None else
                          np.asarray(body, float), **kw)


def certify(frames, pts, params=P0, body=(0., 0., 0.), **kw):
    bank = L.FrameBank(frames, params=params)
    ctx = ctx_for(frames, body=body)
    return bank.certify(pts, ctx.now_s + .5 + np.arange(len(pts)) * .1, ctx, **kw)


# -------------------------------------------------------------------------------------------------
# 5.2-5.5 queries
# -------------------------------------------------------------------------------------------------

def test_wall_at_one_metre_gives_d_cert_about_one_minus_radius():
    wall = [((-3., -2., 1.), (3., 2., 1.1))]
    frames = approach(boxes_at=lambda i: wall)
    cert = certify(frames, route(1.0))
    radius = P0.body_radius_m
    assert cert.states[0] == L.EXEMPT
    assert 1. - radius - .05 - .01 <= cert.d_cert_m <= 1. - radius, (cert.d_cert_m, cert.states)
    assert L.OCC in cert.states[int(round((1. - radius) / .05)) + 1:]
    assert all(s in L.CERTIFIED for s in cert.states[:int(cert.d_cert_m / .05) + 1])
    assert cert.receipt()['counts'][L.FREE] >= 15


def test_sphere_footprint_catches_a_lateral_jamb_a_centre_pixel_test_misses():
    jamb = [((.145, -1.2, .6), (.19, 1.2, .64))]                            # 0.145 m beside the centre line
    frames = approach(boxes_at=lambda i: jamb)
    pts = route(1.2)
    cert = certify(frames, pts)
    newest = frames[-1]
    # a centre-pixel test: the depth at each sample's own pixel is beyond the sample
    cam = newest.to_camera(pts[1:])
    u = np.round(K[0] * cam[:, 0] / cam[:, 2] + K[2]).astype(int)
    v = np.round(K[1] * cam[:, 1] / cam[:, 2] + K[3]).astype(int)
    depth = render(newest.T_odo_camera, jamb)
    assert (depth[v, u] > cam[:, 2] + P0.body_radius_m).all()               # the centre line sees free space
    jamb_index = int(round(.6 / .05))
    assert cert.d_cert_m < .6
    assert any(s == L.OCC for s in cert.states[jamb_index - 3:jamb_index + 2])


def _mover_frames(present):
    mover = [((-.2, -.6, .95), (.2, .6, 1.1))]
    return approach(boxes_at=lambda i: mover if present(i) else ())


@pytest.mark.parametrize('case,n_free,expected', [
    ('left_one_frame_ago', 2, L.UNCONFIRMED),     # newest sees through, the one before still OCC
    ('left_two_frames_ago', 2, L.FREE),           # vacated space re-opens after n_free frames
    ('left_one_frame_ago', 1, L.FREE),
    ('arrived_in_newest', 2, L.OCC),              # a hit in the newest frame blocks at once
])
def test_newest_wins_with_n_free_confirmation(case, n_free, expected):
    present = {'left_one_frame_ago': lambda i: i < 20, 'left_two_frames_ago': lambda i: i < 19,
               'arrived_in_newest': lambda i: i == 20}[case]
    frames = _mover_frames(present)
    params = L.LayerParams(n_free=n_free)
    pts = route(1.5)
    cert = certify(frames, pts, params=params)
    at = int(round(1.0 / .05))
    assert cert.states[at] == expected, cert.states
    if expected == L.FREE:
        assert cert.d_cert_m >= 1.3
    else:
        assert cert.d_cert_m < 1.0 - .15 + .05


def test_occupancy_only_frames_never_certify_free_but_still_block():
    frames = approach(occupancy_only=True)
    cert = certify(frames, route(1.5))
    assert L.FREE not in cert.states and cert.d_cert_m == 0.
    assert any(cert.occupancy_only_denied)
    blocked = approach(occupancy_only=True, boxes_at=lambda i: [((-.3, -.5, .8), (.3, .5, .9))])
    cert = certify(blocked, route(1.5))
    assert cert.first_blocking is not None and cert.states[cert.first_blocking] == L.OCC


def test_near_regime_lattice_uses_the_current_body_exemption():
    """A wide-angle camera at the body: the sphere 0.2 m ahead (near regime: z - R < 0.05) reaches the near plane
    only inside the current body sphere; the exemption makes it certifiable, without it the sample has no coverage.
    (1 cm lattice: with 3 cm cells the boundary layer of non-exempt cells leaves the near plane uncovered.)"""
    Kw = np.array([60., 60., K[2], K[3]])                                 # ~155 deg horizontal field of view
    frames = [frame(pose(), 1, 10., Kp=Kw), frame(pose(), 2, 10.1, Kp=Kw)]
    pts = np.array([[0., 0., 0.], [0., 0., .2]])
    params = L.LayerParams(body_radius_m=.155, quantization=False, lattice_m=.01)
    with_body = certify(frames, pts, params=params)
    without = certify(frames, pts, params=params, body=None)
    assert with_body.near_evaluations >= 1
    assert with_body.states[1] == L.FREE, with_body.states
    assert without.states[1] == L.UNOBSERVED, without.states


def test_surface_points_inside_the_current_body_never_make_occ():
    depth = render(pose())
    depth[195:205, 260:276] = .1                                            # something 0.1 m in front of the camera
    frames = [frame(pose(), 1, 10., depth=depth), frame(pose(), 2, 10.1, depth=depth)]
    pts = np.array([[0., 0., 0.], [0., 0., .15]])                           # its sphere contains the 0.1 m surface
    with_body = certify(frames, pts)
    without = certify(frames, pts, body=None)
    assert with_body.states[1] not in L.BLOCKING
    assert without.states[1] == L.OCC
    bank = L.FrameBank(frames)
    hit, nearest = bank.occ_near_body(np.zeros(3), P0.body_radius_m)        # a turn would be refused
    assert hit and nearest == pytest.approx(.1, abs=.01)


def test_image_border_is_never_free_but_hits_in_the_visible_part_block():
    half = math.atan((W / 2) / K[0])
    angle = half - math.radians(1.5)
    p = np.array([[0., 0., 0.], [1.6 * math.sin(angle), 0., 1.6 * math.cos(angle)]])
    open_frames = [frame(pose(), 1, 10.), frame(pose(), 2, 10.1)]
    cert = certify(open_frames, p)
    assert cert.states[1] == L.UNOBSERVED
    post = [((p[1, 0] - .3, -.3, p[1, 2] - .05), (p[1, 0] - .1, .3, p[1, 2] + .05))]   # inside the image, inside R
    hit_frames = [frame(pose(), 1, 10., post), frame(pose(), 2, 10.1, post)]
    assert certify(hit_frames, p).states[1] == L.OCC


def test_single_pixel_spike_dropped_two_pixel_structure_kept():
    T = pose()
    base = render(T)
    sample = np.array([[0., 0., 0.], [0., 0., 2.]])
    u, v = int(round(K[2])), int(round(K[3]))
    u -= u % 2
    v -= v % 2                                                              # top-left of a 2 x 2 block
    spike = base.copy()
    spike[v, u] = 2.
    pair = base.copy()
    pair[v:v + 2, u] = 2.                                                   # two pixels of one 2 x 2 block
    params = L.LayerParams(n_free=1)
    assert certify([frame(T, 1, 10., depth=spike)], sample, params=params).states[1] == L.FREE
    assert certify([frame(T, 1, 10., depth=pair)], sample, params=params).states[1] == L.OCC


def test_v_dyn_inflates_old_free_evidence_only():
    T = pose((0., 0., -1.))
    box = [((.2, -.5, .5), (.4, .5, .7))]                                   # 0.2 m beside the sample at z = 0.6
    pts = np.array([[0., 0., 0.], [0., 0., .6]])
    for v_dyn in (0., 1.):
        params = L.LayerParams(n_free=1, v_dyn_m_s=v_dyn)
        bank = L.FrameBank([frame(T, 1, 9.8, box)], params=params)        # 0.2 s old at the traversal time
        ctx = L.QueryContext(anchor_time_s=9.8, now_s=9.85, body_center_odo=np.zeros(3))
        cert = bank.certify(pts, np.array([10., 10.]), ctx)
        if v_dyn == 0.:
            assert cert.states[1] == L.FREE, cert.states
        else:                                                               # R_free = R + 0.2 m reaches the box
            assert cert.states[1] == L.MARGIN, cert.states


def test_dynamic_pixels_block_as_dynamic():
    mover = [((-.2, -.6, .95), (.2, .6, 1.1))]
    frames = approach(boxes_at=lambda i: mover)
    newest = frames[-1]
    depth = render(newest.T_odo_camera, mover)
    mask = depth < 1.2
    frames[-1] = frame(newest.T_odo_camera, newest.revision, newest.tau, mover, dynamic=mask)
    cert = certify(frames, route(1.5))
    assert cert.states[cert.first_blocking] == L.DYNAMIC


def test_states_are_distinct_and_unobserved_is_never_free():
    frames = [frame(pose(), 1, 10.)]
    behind = np.array([[0., 0., 0.], [0., 0., -1.], [0., 0., -1.5]])
    cert = certify(frames, behind, params=L.LayerParams(n_free=1))
    assert cert.states[1:] == (L.UNOBSERVED, L.UNOBSERVED) and cert.d_cert_m == 0.
    assert len(set(L.STATES)) == len(L.STATES) == 9


def test_certify_cost_per_row():
    """G7 material (reported in the stage result): one 1.5 m row (31 samples) against a 32-frame bank."""
    frames = approach(n=32, step=.03, boxes_at=lambda i: [((.5, -1., 1.2), (.8, 1., 1.5))])
    bank = L.FrameBank(frames)
    ctx = ctx_for(frames)
    pts = route(1.5)
    times = []
    for _ in range(15):
        t0 = time.perf_counter()
        bank.certify(pts, ctx.now_s + .5, ctx)
        times.append(time.perf_counter() - t0)
    assert np.percentile(times, 90) < .05


# -------------------------------------------------------------------------------------------------
# 6.2 certified prefix and speed
# -------------------------------------------------------------------------------------------------

def _straight_timed(length=1.5, vmax=.475, accel=.5, dt=.1):
    t, s, v, out = 0., 0., 0., [(0., 0.)]
    while s < length - 1e-9:
        brake = v * v / (2 * accel) >= length - s - 1e-9
        v = max(v - accel * dt, .02) if brake else min(v + accel * dt, vmax)
        s = min(length, s + v * dt)
        t += dt
        out.append((t, s))
    taus = np.array([a for a, _ in out])
    pos = np.column_stack((np.zeros(len(out)), np.zeros(len(out)), [b for _, b in out]))
    return taus, pos, np.repeat(np.eye(3)[None], len(out), axis=0)


@pytest.mark.parametrize('d_cert', [.25, .45, .7, 1.2, 2.0])
def test_retimed_prefix_ends_at_rest_and_obeys_the_speed_rule(d_cert):
    taus, pos, rots = _straight_timed()
    t_r, accel = .7, .5
    out = L.retime_certified_prefix(taus, pos, rots, d_cert_m=d_cert, t_r=t_r, accel=accel, v_cap=.475)
    assert out.feasible
    assert out.s_end_m <= min(d_cert, 1.5) + 1e-9
    assert out.speed[-1] <= .5 * .1 + 1e-9                                  # at rest within one braking leg
    slack = L.speed_rule_slack(out.s[1:], out.speed[1:], d_cert, t_r, accel)
    assert slack.min() >= -1e-9 and out.min_rule_slack_m >= -1e-9
    assert np.all(np.diff(out.tau_orig) <= .1 + 1e-9)                       # a time warp, never faster
    s_orig = L.arc_length(pos)
    orig_speed = np.interp(out.tau_orig[1:], taus[1:], np.diff(s_orig) / np.diff(taus))
    assert np.all(out.speed[1:] <= np.maximum(orig_speed, np.interp(out.tau_orig[:-1], taus[1:],
                                                                    np.diff(s_orig) / np.diff(taus))) + 1e-6)
    if d_cert >= 1.5:
        assert out.s_end_m == pytest.approx(1.5, abs=1e-6)
    else:
        assert out.s_end_m >= d_cert - .02                                  # reaches close to d_cert
    world = out.timed_world()
    assert world[0]['t'] == 0. and len(world) == len(out.t)


def test_rule_speed_examples_and_admission_floor():
    assert L.rule_speed(.7, .7, .5) == pytest.approx(.5 * (-.7 + math.sqrt(.49 + 2.8)))
    assert min(.475, L.rule_speed(.7, .7, .5)) == .475                      # DESIGN 6.2: 0.7 m -> the cap
    assert L.rule_speed(.3, .7, .5) == pytest.approx(.30)                   # DESIGN 6.2: 0.3 m -> 0.30 m/s
    taus, pos, rots = _straight_timed()
    below = L.retime_certified_prefix(taus, pos, rots, d_cert_m=.19, t_r=.7, accel=.5, v_cap=.475)
    assert not below.feasible and below.reason == 'below_admission_floor'
    assert L.retime_certified_prefix(taus, pos, rots, d_cert_m=.2, t_r=.7, accel=.5, v_cap=.475).feasible


def test_retimed_prefix_keeps_an_in_place_turn_and_brakes_at_a_horizon():
    taus = np.array([0., .5, 1., 1.5, 2., 2.5, 3., 3.5])
    pos = np.column_stack((np.zeros(8), np.zeros(8), [0., 0., 0., .2, .45, .7, .95, 1.2]))
    rots = np.stack([rot(yaw=min(t, 1.) * math.radians(60.)) for t in taus])
    out = L.retime_certified_prefix(taus, pos, rots, d_cert_m=2., t_r=.7, accel=.5, v_cap=.475, horizon_s=2.5)
    turn = out.tau_orig <= 1. + 1e-9
    assert np.allclose(out.s[turn], 0.) and np.allclose(np.diff(out.tau_orig[turn]), .1)   # the turn keeps its timing
    assert out.t[-1] <= 2.5 + 1e-9 and out.speed[-1] <= .5 * .1 + 1e-9


# -------------------------------------------------------------------------------------------------
# 6.3 turn first
# -------------------------------------------------------------------------------------------------

def _turn_row(yaw_end, climb=0.):
    timed = [dict(t=.1 * k, c2w=pose(yaw=yaw_end * min(1., k / 15.)).tolist()) for k in range(16)]
    direction = rot(yaw_end) @ np.array([0., -math.sin(climb), math.cos(climb)])
    for k in range(1, 16):
        timed.append(dict(t=1.5 + .1 * k, c2w=pose(direction * .05 * k, yaw=yaw_end).tolist()))
    return timed


def test_turn_first_emits_the_turn_alone_when_the_turn_end_view_covers_the_translation():
    frames = approach(n=4)                                                  # looking along +z
    yaw = math.radians(90.)
    timed = _turn_row(yaw)
    pts = np.array([np.asarray(s['c2w'])[:3, 3] for s in timed])
    cert = certify(frames, pts)
    assert cert.d_cert_m < .2                                               # the translation was never in view
    T_end = np.asarray(timed[15]['c2w'])
    translation = pts[15:]
    view = L.turn_end_view_covers(K, (W, H), T_end, translation, P0.body_radius_m + .02)
    assert view['covers'], view
    assert view['s_near_m'] == pytest.approx((P0.body_radius_m + .02) / .5 + .01, rel=.02)
    bank = L.FrameBank(frames)
    hit, _ = bank.occ_near_body(np.zeros(3), P0.body_radius_m)
    decision = L.turn_first_decision(cert, turn_end_s=1.5, view=view, mover_at_body=hit)
    assert decision['kind'] == 'turn_first'
    turn = L.cut_at_turn_end(timed, decision['turn_end_s'])
    positions = np.array([np.asarray(s['c2w'])[:3, 3] for s in turn])
    assert len(turn) == 16 and np.allclose(positions, 0.)                    # rotation only
    assert np.asarray(turn[-1]['c2w'])[:3, :3] == pytest.approx(rot(yaw))


def test_turn_first_refusals():
    frames = approach(n=4)
    steep = _turn_row(math.radians(90.), climb=math.radians(75.))           # above the pitch band
    pts = np.array([np.asarray(s['c2w'])[:3, 3] for s in steep])
    cert = certify(frames, pts)
    view = L.turn_end_view_covers(K, (W, H), np.asarray(steep[15]['c2w']), pts[15:], P0.body_radius_m)
    assert not view['covers']
    assert L.turn_first_decision(cert, turn_end_s=1.5, view=view)['reason'] == 'uncertified_unobservable'
    assert L.turn_first_decision(cert, turn_end_s=1.5, view=dict(covers=True),
                                 mover_at_body=True)['reason'] == 'mover_at_body'
    assert L.turn_first_decision(cert, turn_end_s=1.5, view=dict(covers=True),
                                 turn_samples_certified=False)['reason'] == 'turn_samples_uncertified'
    assert L.turn_first_decision(cert)['reason'] == 'no_turn_uncertified'
    clear = certify(approach(), route(1.))
    assert L.turn_first_decision(clear)['kind'] == 'translate'


# -------------------------------------------------------------------------------------------------
# 6.6 monitor verdict
# -------------------------------------------------------------------------------------------------

def _plan(length=1.5, speed=.4):
    pts = route(length)
    return pts, np.arange(len(pts)) * (.05 / speed)


def _monitor(frames, *, now_offset=.05, **kw):
    pts, taus = _plan()
    newest = frames[-1].tau
    bank = L.FrameBank(frames)
    kw.setdefault('t_r', .7)
    return L.monitor_verdict(bank, pts, taus, started_s=newest, now_s=newest + now_offset, accel=.5,
                             anchor_time_s=newest, body_center_odo=np.zeros(3), speed_m_s=.4, **kw)


def test_monitor_brakes_inside_the_envelope_on_a_single_frame():
    near = [((-.3, -.5, .45), (.3, .5, .55))]
    frames = approach(boxes_at=lambda i: near if i == 20 else ())
    out = _monitor(frames)
    assert out['verdict'] == 'brake' and out['reason'] == 'occ'
    assert out['envelope_m'] == pytest.approx(out['s_now_m'] + .4 * .7 + .16, abs=1e-9)
    assert out['s_obs_m'] <= out['envelope_m']
    record = C.make_verdict(episode_id='ep', stream_instance_id='i', plan_id='p', revision=frames[-1].revision,
                            computed_monotonic_s=1., **{k: out[k] for k in ('verdict', 'reason', 's_obs_m', 's_now_m',
                                                                            'envelope_m', 't_r_s', 'frames_used',
                                                                            'newest_age_s')})
    assert record['verdict'] == 'brake'


def test_monitor_shortens_beyond_the_envelope_only_after_confirmation():
    far = [((-.3, -.5, 1.2), (.3, .5, 1.3))]
    single = approach(boxes_at=lambda i: far if i == 20 else ())
    assert _monitor(single)['verdict'] == 'ok'
    confirmed = approach(boxes_at=lambda i: far if i >= 19 else ())
    out = _monitor(confirmed)
    assert out['verdict'] == 'shorten' and out['s_obs_m'] > out['envelope_m']


def test_monitor_leaving_a_wall_never_brakes():
    behind = [((-1., -1., -.3), (1., 1., -.1))]                              # the wall just behind the vehicle
    beside = [((.16, -1., -.5), (.4, 1., .05))]                              # and a wall it slides away from
    frames = [frame(pose((0., 0., -.0)), i + 1, 10. + .1 * i, behind + beside) for i in range(3)]
    pts = np.column_stack((-np.linspace(0., .6, 13), np.zeros(13), np.linspace(0., .6, 13)))
    bank = L.FrameBank(frames)
    out = L.monitor_verdict(bank, pts, np.arange(13) * .125, started_s=10.2, now_s=10.25, accel=.5, t_r=.7,
                            anchor_time_s=10.2, body_center_odo=np.zeros(3), speed_m_s=.4)
    assert out['verdict'] == 'ok', out


def test_monitor_unobserved_never_brakes_and_stale_is_no_judgement():
    frames = approach(n=3)
    pts = np.column_stack((np.zeros(21), np.zeros(21), -np.linspace(0., 1., 21)))   # backwards: never seen
    bank = L.FrameBank(frames)
    newest = frames[-1].tau
    out = L.monitor_verdict(bank, pts, np.arange(21) * .125, started_s=newest, now_s=newest + .05, accel=.5, t_r=.7,
                            anchor_time_s=newest, body_center_odo=np.zeros(3), speed_m_s=.4)
    assert out['verdict'] == 'ok' and out['certification']['counts'].get(L.UNOBSERVED, 0) >= 15
    stale = _monitor(approach(), now_offset=.3)
    assert stale['verdict'] == 'no_judgement' and stale['reason'] == 'stream_stale'
    assert _monitor(approach(), pose_ok=False)['reason'] == 'pose'


def test_monitor_in_place_turn_brakes_only_for_a_hit_at_the_body():
    pts = np.zeros((10, 3))
    taus = np.arange(10) * .1
    clear = L.FrameBank(approach(n=3))
    newest = clear.newest.tau
    kw = dict(started_s=newest, now_s=newest + .05, accel=.5, t_r=.7, anchor_time_s=newest,
              body_center_odo=np.zeros(3))
    assert L.monitor_verdict(clear, pts, taus, **kw)['verdict'] == 'ok'
    person = [((-.1, -.5, .12), (.1, .5, .3))]
    crowded = L.FrameBank(approach(n=3, boxes_at=lambda i: person))
    assert L.monitor_verdict(crowded, pts, taus, **kw)['verdict'] == 'brake'


def test_reaction_time_bootstrap_then_rolling_p90():
    tr = L.ReactionTime(decision_hz=2.)
    assert tr.t_r == pytest.approx(.7)
    for k in range(25):
        tr.add(.5 + .01 * k, .05, .1)
    assert tr.t_r == pytest.approx(float(np.percentile([.65 + .01 * k for k in range(5, 25)], 90)))
    with pytest.raises(ValueError):
        tr.add(-1., 0., 0.)


# -------------------------------------------------------------------------------------------------
# 18.1 takeoff: overhead clearance and the climb-stop rule
# -------------------------------------------------------------------------------------------------

UP = np.array([0., -1., 0.])                                               # odo y down: up = -y


def _ceiling_frames(height, *, pitch=math.radians(25.), e=0., body=(0., 0., 0.), extra=(), n=3):
    planes = [((0., -height + body[1], 0.), (0., 1., 0.)), ((0., 1.5, 0.), (0., -1., 0.)),
              ((0., 0., 8.), (0., 0., -1.)), ((0., 0., -8.), (0., 0., 1.)), ((8., 0., 0.), (-1., 0., 0.)),
              ((-8., 0., 0.), (1., 0., 0.))]
    out = []
    for i in range(n):
        T = pose(body, yaw=i * .3, pitch=pitch)
        out.append(frame(T, i + 1, 10. + .1 * i, extra, depth=render(T, extra, planes=planes), e=e))
    return out


def test_overhead_clearance_from_the_observed_ceiling_and_the_climb_stop_rule():
    frames = _ceiling_frames(.8)
    out = L.overhead_clearance(frames, np.zeros(3), UP, now_s=10.25, horizontal_radius_m=1.)
    assert out['source'] == 'surface' and out['clearance_m'] == pytest.approx(.8, abs=.03)
    assert out['column_unobserved_share'] > .9                              # the column above is never seen
    assert out['assumption'].startswith('local_continuity_v1')
    go = L.climb_decision(out, climb_speed_m_s=.3, t_r=.7, accel=.5, sigma_t_m=.01)
    assert go['climb'] and go['slack_m'] == pytest.approx(out['clearance_m'] - (.155 + .02 + .3 * .7 + .09))
    near = L.overhead_clearance(_ceiling_frames(.45), np.zeros(3), UP, now_s=10.25)
    stop = L.climb_decision(near, climb_speed_m_s=.3, t_r=.7, accel=.5, sigma_t_m=.01)
    assert not stop['climb'] and stop['reason'] == 'clearance'
    margin = L.overhead_clearance(_ceiling_frames(.8, e=.1), np.zeros(3), UP, now_s=10.25)
    assert margin['clearance_m'] < out['clearance_m']                         # the shape margin is conservative


def test_overhead_clearance_high_ceiling_uses_free_rays_and_walls_are_not_ceilings():
    wall = [((.5, -3., -3.), (.7, 3., 3.))]                                   # a wall 0.5 m beside the body
    frames = _ceiling_frames(4., extra=wall)
    out = L.overhead_clearance(frames, np.zeros(3), UP, now_s=10.25, horizontal_radius_m=1.)
    assert out['source'] == 'free_rays' and out['surface_clearance_m'] is None
    # free up to r_h tan(55 deg) = 1.43 m at most (VFOV 30 deg + pitch 25 deg), in every well-observed sector
    assert .5 < out['clearance_m'] < 1.45 and out['free_sectors_observed'] >= 2
    blind = [frame(pose(), 1, 10., depth=np.zeros((H, W), np.float32))]
    none = L.overhead_clearance(blind, np.zeros(3), UP, now_s=10.05)
    assert none['clearance_m'] is None
    assert L.climb_decision(none, climb_speed_m_s=.3, t_r=.7, accel=.5)['reason'] == 'ceiling_unobserved'


def test_overhead_clearance_sees_an_obstacle_in_the_body_column_from_a_distance():
    lamp = [((-.05, -.6, -.05), (.05, -.4, .05))]                             # hanging 0.4 m above the body
    T = pose((0., 0., -1.2), pitch=math.radians(20.))
    frames = [frame(T, 1, 10., lamp, depth=render(T, lamp))]
    out = L.overhead_clearance(frames, np.zeros(3), UP, now_s=10.05, horizontal_radius_m=1.)
    assert out['clearance_m'] == pytest.approx(.4, abs=.05)


# -------------------------------------------------------------------------------------------------
# 3.5 JIT pin view over a real contract ring
# -------------------------------------------------------------------------------------------------

EPISODE, INSTANCE, EPOCH = 'ep-layer', C.make_stream_instance_id(77, 5.), 5.
MODEL = dict(checkpoint_sha256='a' * 64, source_commit='b' * 40, source_manifest_sha256='c' * 64, num_tokens=1600,
             precision='bf16', mono_priors_sha256='d' * 64, reconstruct_sha256='e' * 64)


def _publish(ring, seq, T, depth):
    t = 10. + .1 * seq + .0008
    done = EPOCH + t + .09
    identity = dict(episode_id=EPISODE, stream_instance_id=INSTANCE, sequence=seq, source_id=C.source_id_for(seq),
                    measurement_time_s=t, controller_anchor_id='a%d' % seq, motion_generation=0,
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
    pose_record = dict(T_odo_camera=T.tolist(), sigma_v_m_s=.05, sigma_a_m_s2=.05, sigma_R_rad=0., pose_revision=1,
                       base_commit_revision=1, imu_end_s=round(end, 2), hold_s=t - round(end, 2))
    header = C.make_frame_header(identity=identity, clocks=clocks, model=MODEL, scale=scale, pose=pose_record,
                                 prepared_intrinsics=K)
    return ring.publish(header, C.depth_pyramid(depth), published_monotonic_s=done + .001)


def test_jit_pin_view_snapshot_commit_sequence_and_cell_ids():
    buffer = bytearray(C.ReactiveRing.required_size(48))
    ring = C.ReactiveRing.create(buffer, episode_id=EPISODE, stream_instance_id=INSTANCE, n_slots=48, bank_frames=32,
                                 created_monotonic_s=EPOCH)
    wall = [((-3., -2., 2.), (3., 2., 2.1))]
    for seq in range(6):
        T = pose((0., 0., -.05 * (5 - seq)))
        _publish(ring, seq, T, render(T, wall))
    exp = C.ReactiveExpectation(episode_id=EPISODE, stream_instance_id=INSTANCE, epoch_monotonic_s=EPOCH,
                                model_identity=MODEL, prepared_intrinsics=K)
    pin = C.make_decision_pin(ring)
    now = EPOCH + 20.
    pinned = C.pin_bank(ring, pin, expectation=exp, consumption_monotonic_s=now, commits={1: EPOCH + 1.})
    bank = L.FrameBank.from_pinned(pinned)
    assert bank.snapshot() == pinned.snapshot() and bank.commit_sequence == pin['head_revision'] == 6
    assert len(bank.frames) == 6 and bank.newest.revision == 6
    # the next decision reuses the BankFrames of unchanged (revision, pose_revision)
    T = pose()
    _publish(ring, 6, T, render(T, wall))
    pinned2 = C.pin_bank(ring, C.make_decision_pin(ring), expectation=exp, consumption_monotonic_s=now,
                         commits={1: EPOCH + 1.}, previous_bank=pinned)
    bank2 = L.FrameBank.from_pinned(pinned2, previous=bank)
    assert sum(1 for f in bank2.frames if any(f is g for g in bank.frames)) == 6
    # cell ids: the wall's 0.2 m cells in a planner grid (identity planner <- odo here)
    origin, size, dim = np.array([-4., -3., -2.]), .2, np.array([40, 30, 30])
    ids = bank2.cell_ids(origin, size, dim, np.eye(4))
    ijk = np.stack(np.unravel_index(ids, tuple(dim)), axis=1)
    z = origin[2] + (ijk[:, 2] + .5) * size
    assert len(ids) > 50 and np.all(np.abs(z - 2.) <= .25)
    assert ids is bank2.cell_ids(origin, size, dim, np.eye(4))               # fixed within a decision
    assert np.array_equal(ids, np.unique(ids)) and ids.dtype == np.dtype('<i8')


def test_inflated_old_frames_block_near_samples_unless_the_frame_sigma_cap_is_set():
    """Literal design (default): with sigma_v 0.1 m/s the old frames' spheres grow beyond 1 m, and as the newest
    covering frames of the near samples their OCC (the floor 1.2 m below) blocks. The explicit option
    ``max_frame_sigma_t_m`` drops such frames: the samples become UNOBSERVED instead (still not certified)."""
    frames = approach(n=32, sigma_v=.1, sigma_a=.05)
    newest = frames[-1].tau
    ctx = L.QueryContext(anchor_time_s=newest - .3, now_s=newest + .05, body_center_odo=np.zeros(3),
                         anchor_sigma_v_m_s=.1)
    literal = L.FrameBank(frames).certify(route(1.5), newest + .5, ctx)
    capped = L.FrameBank(frames, params=L.LayerParams(max_frame_sigma_t_m=.155)).certify(route(1.5), newest + .5, ctx)
    assert literal.states[1] == L.OCC and literal.radius_m['max'] > 1.
    assert capped.states[1] == L.UNOBSERVED and L.OCC not in capped.states
    assert literal.d_cert_m == capped.d_cert_m == 0.
    with pytest.raises(ValueError):
        L.LayerParams(max_frame_sigma_t_m=0.)


# -------------------------------------------------------------------------------------------------
# Rerun 1: decision 8 spatial memory (the from-rest crescent), the geometric current-body exemption,
# unavailability, L4, the R_j turn brake, setup-sourced parameters, the pre-metric takeoff query, cost
# -------------------------------------------------------------------------------------------------

SIGMA_V, SIGMA_A = .01, O.SIGMA_A_DECLARED            # the mechanism demo; see the sigma_v limitation test


def _approach_then_hover(*, approach_m=2., hover_frames=33, boxes_at=lambda i, z: (), sigma_v=SIGMA_V):
    """Frames flying +z at 0.5 m/s (0.05 m per 0.1 s frame) from -approach_m to the origin, then hovering there for
    ``hover_frames`` frames (newest last): with 33 hover frames every frame of the newest 3.2 s is at rest."""
    out, n_app = [], int(round(approach_m / .05)) + 1
    for i in range(n_app + hover_frames):
        z = -approach_m + .05 * i if i < n_app else 0.
        out.append(frame(pose((0., 0., z)), i + 1, 10. + .1 * i, boxes_at(i, z), sigma_v=sigma_v, sigma_a=SIGMA_A))
    return out


def _query(bank, frames, pts, body=(0., 0., 0.)):
    newest = frames[-1].tau
    ctx = L.QueryContext(anchor_time_s=newest, now_s=newest + .05, body_center_odo=np.asarray(body, float),
                         anchor_sigma_v_m_s=SIGMA_V)
    return bank.certify(pts, ctx.now_s + .5 + np.arange(len(pts)) * .1, ctx)


def test_from_rest_crescent_is_certified_from_frames_observed_on_the_way_in():
    """Decision 8: after a 3.3 s hover the 3.2 s bank holds only frames at rest, which cannot see the crescent the
    first ~0.35 m of travel sweeps (d_cert = 0, the first pass). The position-indexed memory keeps one frame per
    0.5 m cell from the approach; with their spheres grown by 2 sigma_t they certify the whole route."""
    frames = _approach_then_hover()
    pts = route(1.5)
    plain = L.FrameBank(frames)
    assert all(f.tau >= frames[-1].tau - 3.2 - 1e-9 for f in plain.frames)       # only the hover frames
    plain = L.FrameBank(frames, params=L.LayerParams(near_continuity_radius_m=0.))     # the per-frame rule alone
    literal = _query(plain, frames, pts)
    assert literal.d_cert_m == 0. and literal.states[1] == L.UNOBSERVED            # the crescent, first pass
    memory = L.SpatialMemory()
    memory.update(frames)
    retained = memory.frames
    cells = sorted({memory.key(f) for f in retained})
    assert [c[2] for c in cells] == [-4, -3, -2, -1, 0] and len(retained) == 5      # one per 0.5 m camera cell
    assert {f.revision for f in retained} == {10, 20, 30, 40, len(frames)}          # the newest frame of each cell
    bank = L.FrameBank(frames, memory=memory)
    window = {f.revision for f in bank.frames}
    assert [f.revision for f in bank.retained if f.revision not in window] == [10, 20, 30, 40]
    cert = _query(bank, frames, pts)
    assert cert.status == 'ok' and cert.d_cert_m == pytest.approx(1.5)
    assert cert.states[0] == L.EXEMPT and all(s == L.FREE for s in cert.states[1:])
    for k in range(1, 7):                                                           # s = 0.05 .. 0.30 m: the crescent
        revs = [r for r, _ in cert.covering[k]]
        assert len(revs) == 2 and all(r <= 40 for r in revs), (k, cert.covering[k])   # remembered frames certify it
    assert cert.memory_frames_used >= 2 and cert.retained_available == 4
    assert cert.radius_m['max'] > P0.body_radius_m + .1                              # their spheres are grown
    # n_free is unchanged: with n_free 3 every crescent sample needs three FREE remembered views (velocity_walk_v1
    # keeps the 1-2 m cells' spheres small enough to see it; under dead reckoning only two cells did)
    strict = _query(L.FrameBank(frames, params=L.LayerParams(n_free=3), memory=memory), frames, pts)
    for k in range(1, 7):
        if strict.states[k] == L.FREE:
            assert len(strict.covering[k]) == 3 and all(s == L.FREE for _, s in strict.covering[k])
    dead = _query(L.FrameBank(frames, params=L.LayerParams(n_free=3, sigma_t_model='dead_reckoning_v0',
                                                           near_continuity_radius_m=0.), memory=memory), frames, pts)
    assert dead.d_cert_m < .2


@pytest.mark.parametrize('model, cases', [
    ('dead_reckoning_v0', ((.01, 33, True), (.05, 33, False), (.01, 100, False))),
    ('velocity_walk_v1', ((.01, 33, True), (.05, 33, False), (.01, 100, True), (.01, 300, True)))])
def test_memory_helps_only_while_the_declared_sigma_t_keeps_retained_spheres_small(model, cases):
    """Measured on this geometry (reported, not tuned): under the first-pass dead-reckoning sigma_t = sigma_v dt +
    sigma_a dt^2 / 2 a retained frame's sphere grows with its age, so after a 3.3 s hover the crescent is certified
    for sigma_v 0.01 m/s but not for 0.05 m/s, and after a 10 s hover not even for 0.01 m/s (R > 0.5 m for every
    retained view). Rerun 1b's velocity_walk_v1 (correlation 3 s, measured on M10b) grows as sqrt(dt) beyond 3 s:
    the crescent stays certified after 10 s and 30 s hovers at 0.01 m/s; a large sigma_v still denies it."""
    pts = route(1.5)
    params = L.LayerParams(sigma_t_model=model, near_continuity_radius_m=0.)   # decision 8 alone (decision 9 off)
    for sigma_v, hover, certified in cases:
        frames = _approach_then_hover(hover_frames=hover, sigma_v=sigma_v)
        memory = L.SpatialMemory()
        memory.update(frames)
        newest = frames[-1].tau
        ctx = L.QueryContext(anchor_time_s=newest, now_s=newest + .05, body_center_odo=np.zeros(3),
                             anchor_sigma_v_m_s=sigma_v)
        cert = L.FrameBank(frames, params=params, memory=memory).certify(pts, ctx.now_s + .5, ctx)
        assert (cert.d_cert_m == pytest.approx(1.5)) is certified, (sigma_v, hover, cert.d_cert_m)
        if not certified:
            assert cert.d_cert_m < .2


def test_obstacle_entering_the_remembered_region_is_blocked_as_soon_as_a_new_frame_sees_it():
    n_app = 41
    person = [((-.25, -.8, .55), (.25, .8, .7))]
    # (a) at rest: a person steps in front; the newest frame alone sees it and blocks at once (newest wins)
    frames = _approach_then_hover(boxes_at=lambda i, z: person if i == n_app + 32 else ())
    memory = L.SpatialMemory()
    memory.update(frames)
    cert = _query(L.FrameBank(frames, memory=memory), frames, route(1.5))
    k = cert.first_blocking
    assert k is not None and cert.states[k] == L.OCC and cert.covering[k][0][0] == frames[-1].revision
    assert cert.d_cert_m <= .55 - P0.body_radius_m + 1e-9
    # (b) the vehicle backed up 0.8 m (still facing +z); a box now stands where it hovered, inside the region the
    # memory holds as free; the new frames see it and block it: the remembered FREE never overrides them
    box = [((-.2, -.6, .05), (.2, .6, .25))]
    back = [frame(pose((0., 0., -.05 * k)), len(frames) + k, frames[-1].tau + .1 * k, box if k >= 15 else (),
                  sigma_v=SIGMA_V, sigma_a=SIGMA_A) for k in range(1, 17)]
    all_frames = frames[:-1] + back
    memory = L.SpatialMemory()
    memory.update(all_frames)
    pts = route(1.8, start=(0., 0., -.8))
    blocked = _query(L.FrameBank(all_frames, memory=memory), all_frames, pts, body=(0., 0., -.8))
    k = blocked.first_blocking
    assert k is not None and blocked.states[k] == L.OCC and blocked.covering[k][0][0] == all_frames[-1].revision
    assert blocked.d_cert_m <= .85 - P0.body_radius_m + 1e-9
    clear_frames = frames[:-1] + [frame(f.T_odo_camera, f.revision, f.tau, (), sigma_v=SIGMA_V, sigma_a=SIGMA_A)
                                  for f in back]
    memory = L.SpatialMemory()
    memory.update(clear_frames)
    clear = _query(L.FrameBank(clear_frames, memory=memory), clear_frames, pts, body=(0., 0., -.8))
    assert clear.first_blocking is None and clear.states[k] == L.FREE                # the same place without the box


def test_spatial_memory_keys_bound_pose_revisions_and_instance_reset():
    memory = L.SpatialMemory(L.LayerParams(memory_frames=64))
    spin = [frame(pose(yaw=math.radians(45. * k + 10.)), k + 1, 10. + .1 * k) for k in range(8)]
    memory.update(spin)
    assert len(memory) == 8 and len({memory.key(f)[3] for f in memory.frames}) == 8      # 8 heading bins
    memory.update([frame(pose(yaw=math.radians(12.)), 9, 11.)])                          # same cell and bin: newest
    assert len(memory) == 8 and 1 not in {f.revision for f in memory.frames} and memory.counts['replaced'] == 1
    # a newer pose revision of a retained frame refreshes it (it keeps that revision); an older one is ignored
    newer = spin[3].with_pose(T_odo_camera=pose((.01, 0., 0.), yaw=math.radians(145.)), pose_revision=5)
    memory.update([newer])
    assert any(f is newer for f in memory.frames) and memory.counts['refreshed'] == 1
    memory.update([spin[3]])
    assert any(f is newer for f in memory.frames)
    # bounded: a long straight flight keeps the 64 newest cells (oldest measurement evicted), never time-expired
    long = [frame(pose((0., 0., .5 * k)), 100 + k, 20. + .1 * k) for k in range(100)]
    memory.update(long)
    assert len(memory) == 64 and min(f.revision for f in memory.frames) == 136
    assert memory.counts['evicted'] == 8 + 100 - 1 - 64          # the flight's first frame took a spin frame's key
    # camera-relative frames are never retained; another stream instance resets
    memory.update([frame(pose(), 500, 40., pose_kind=L.POSE_KIND_CAMERA_RELATIVE, up=(0., -1., 0.))])
    assert 500 not in {f.revision for f in memory.frames}
    memory.update([], instance='a')
    memory.update([frame(pose(), 501, 41.)], instance='b')
    assert [f.revision for f in memory.frames] == [501] and memory.counts['resets'] == 1
    # memory frames newer than the bank head are not used (the pin never takes a newer slot)
    assert L.FrameBank(spin[:2], memory=memory).retained == ()


def test_no_count_exemption_and_no_certification_without_fresh_frames():
    with pytest.raises(TypeError):
        L.QueryContext(anchor_time_s=0., now_s=0., exempt_prefix=6)
    pts = route(.5)
    ctx0 = L.QueryContext(anchor_time_s=0., now_s=0., body_center_odo=np.zeros(3))
    empty = L.FrameBank([]).certify(pts, 1., ctx0)
    assert empty.status == 'unavailable' and empty.d_cert_m == 0. and set(empty.states) == {L.UNOBSERVED}
    assert empty.first_uncertified == 0 and empty.receipt()['status'] == 'unavailable'
    # memory alone (the stream is stale: no frame within the bank window at now) never certifies
    frames = approach()
    memory = L.SpatialMemory()
    memory.update(frames)
    late = L.QueryContext(anchor_time_s=frames[-1].tau, now_s=frames[-1].tau + 10., body_center_odo=np.zeros(3))
    stale = L.FrameBank(frames, memory=memory).certify(pts, late.now_s + .5, late)
    assert stale.status == 'unavailable' and stale.d_cert_m == 0.
    # pre-metric (camera-relative) frames never enter certification
    pre = [frame(pose(), 1, 10., pose_kind=L.POSE_KIND_CAMERA_RELATIVE, up=(0., -1., 0.),
                 scale_method='raw_conservative_v1')]
    bank = L.FrameBank(pre)
    assert bank.frames == () and len(bank.camera_relative) == 1 and pre[0].occupancy_only
    assert bank.certify(pts, 11., L.QueryContext(anchor_time_s=10., now_s=10.05)).status == 'unavailable'
    for method in ('unscaled', 'raw_conservative_v1', 'occupancy_only'):
        assert frame(pose(), 1, 10., scale_method=method).occupancy_only
    assert not frame(pose(), 1, 10., scale_method='sim3_chain_v1').occupancy_only


def test_sample_exemption_is_geometric_and_moving_turn_samples_are_certified():
    frames = approach()
    turn = np.zeros((6, 3))
    arc = np.column_stack((np.linspace(0., .065, 6), np.zeros(6), np.zeros(6)))     # an arc turn moves ~6.5 cm
    pts = np.vstack((turn, arc[1:], route(1.)[1:] + arc[-1]))
    cert = certify(frames, pts)
    assert cert.states[:6] == (L.EXEMPT,) * 6 and cert.exempt_samples == 6          # the same sphere: in place
    assert L.EXEMPT not in cert.states[6:]                                           # moving samples are certified
    off = certify(frames, pts + np.array([0., 0., .07]))                             # start 7 cm from the body
    assert L.EXEMPT not in off.states and off.exempt_samples == 0


def test_current_body_exemption_shrinks_by_the_frames_two_sigma_t():
    depth = render(pose())
    depth[195:205, 260:276] = .1                                                     # 0.1 m in front of the camera
    pts = np.array([[0., 0., 0.], [0., 0., .15]])

    def cert(sigma_v, now_offset):
        fs = [frame(pose(), 1, 10., depth=depth, sigma_v=sigma_v), frame(pose(), 2, 10.1, depth=depth,
                                                                         sigma_v=sigma_v)]
        ctx = L.QueryContext(anchor_time_s=10.1, now_s=10.1 + now_offset, body_center_odo=np.zeros(3))
        return L.FrameBank(fs).certify(pts, ctx.now_s + .5, ctx)

    assert cert(0., .05).states[1] not in L.BLOCKING                                 # inside the body: exempt
    # sigma_v 0.15 m/s, 0.2 s after the newest frame: the exemption shrinks to 0.155 - 2 * 0.03 = 0.095 m < 0.1 m
    assert cert(.15, .2).states[1] == L.OCC


def test_turn_end_view_covers_an_empty_translation_vacuously():
    for empty in (np.zeros((0, 3)), np.zeros((1, 3)), np.zeros((4, 3))):
        view = L.turn_end_view_covers(K, (W, H), pose(), empty, P0.body_radius_m)
        assert view['covers'] and view['vacuous'] and view['failing'] == []
    assert L.turn_end_view_covers(K, (W, H), pose(), route(.7), P0.body_radius_m)['vacuous'] is False


def test_in_place_turn_brake_uses_r_j_not_the_body_radius():
    person = [((-.1, -.5, .18), (.1, .5, .3))]                                      # 0.18 m from the camera
    pts, taus = np.zeros((10, 3)), np.arange(10) * .1
    for sigma_v, expected in ((0., 'ok'), (.1, 'brake')):
        frames = approach(n=3, boxes_at=lambda i: person, sigma_v=sigma_v)
        bank = L.FrameBank(frames)
        newest = frames[-1].tau
        out = L.monitor_verdict(bank, pts, taus, started_s=newest, now_s=newest + .05, accel=.5, t_r=.7,
                                anchor_time_s=newest - .3, anchor_sigma_v_m_s=sigma_v, body_center_odo=np.zeros(3))
        assert out['verdict'] == expected, out                                       # R_j 0.155 / 0.215 m
        assert out['turn_radius_m'] >= P0.body_radius_m
    check = bank.turn_check(L.QueryContext(anchor_time_s=newest - .1, now_s=newest + .05, body_center_odo=np.zeros(3),
                                           anchor_sigma_v_m_s=.1), turn_s=1.)
    assert check['radius_m'] == pytest.approx(.155 + 2 * .1 * .1)                    # max(|tau - anchor|, now - tau)
    vdyn = L.FrameBank(frames, params=L.LayerParams(v_dyn_m_s=.5)).turn_check(
        L.QueryContext(anchor_time_s=newest, now_s=newest, body_center_odo=np.zeros(3)), turn_s=1.)
    assert vdyn['radius_m'] == pytest.approx(.155 + .5)


def test_layer_params_from_setup_and_labelled_fallbacks():
    params = L.LayerParams.from_setup(calibration=dict(config=dict(gyroscope_noise_density=.0003)),
                                      embodiment=dict(limits=dict(body_radius_m=.15, contact_margin_m=.005)))
    assert params.body_radius_m == pytest.approx(.155) and params.gyro_noise_density == .0003
    assert dict(params.setup_source) == dict(body_radius_m='embodiment', gyro_noise_density='calibration')
    assert dict(L.LayerParams().setup_source) == dict(body_radius_m=L.SYNTHETIC_FALLBACK,
                                                      gyro_noise_density=L.SYNTHETIC_FALLBACK)
    assert dict(L.LayerParams(body_radius_m=.2).setup_source)['body_radius_m'] == 'explicit'
    import dataclasses
    assert dict(dataclasses.replace(L.LayerParams(), body_radius_m=.3).setup_source)['body_radius_m'] == 'explicit'
    with pytest.raises(ValueError):
        L.LayerParams.from_setup(calibration=dict(gyroscope_noise_density=.0003))
    cert = certify(approach(n=3), route(.5), params=params)
    assert cert.receipt()['setup_source']['body_radius_m'] == 'embodiment'


def _premetric_frame(height, *, pitch=math.radians(25.), revision=1, tau=10.):
    """A pre-metric frame: raw MoGe x 0.85 (here: rendered depth x 0.85), camera-relative pose, gravity from the
    accelerometer at rest (odometry.gravity_up_camera on rows of that attitude)."""
    planes = [((0., -height, 0.), (0., 1., 0.)), ((0., 1.5, 0.), (0., -1., 0.)), ((0., 0., 8.), (0., 0., -1.)),
              ((0., 0., -8.), (0., 0., 1.)), ((8., 0., 0.), (-1., 0., 0.)), ((-8., 0., 0.), (1., 0., 0.))]
    T = pose(pitch=pitch)
    rows = np.zeros((60, 7))
    rows[:, 0] = np.arange(60) / 100.
    rows[:, 4:7] = T[:3, :3].T @ np.array([0., -9.81, 0.])                         # specific force at rest
    gravity = O.gravity_up_camera(rows, .5908)
    built = L.BankFrame.from_depth(render(T, planes=planes), scale_lower=.85, revision=revision,
                                   measurement_time_s=tau, T_odo_camera=np.eye(4), K_prepared=K,
                                   pose_kind=L.POSE_KIND_CAMERA_RELATIVE, scale_method='raw_conservative_v1',
                                   up_camera=gravity['up_camera'])
    return built, gravity


def test_takeoff_query_single_premetric_frame_with_accelerometer_gravity():
    premetric, gravity = _premetric_frame(1.2)
    np.testing.assert_allclose(gravity['up_camera'], rot(pitch=math.radians(25.)).T @ [0., -1., 0.], atol=1e-9)
    out = L.takeoff_query(premetric, climb_speed_m_s=.3, t_r=.7, accel=.5, body_radius_m=.155, now_s=10.05)
    assert out['pose_kind'] == L.POSE_KIND_CAMERA_RELATIVE and out['scale_method'] == 'raw_conservative_v1'
    clearance = out['clearance']
    assert clearance['source'] == 'surface' and clearance['clearance_m'] == pytest.approx(1.2 * .85, abs=.04)
    assert clearance['column_unobserved_share'] > .9 and clearance['assumption'].startswith('local_continuity_v1')
    assert out['climb'] and out['climbed_since_frame_m'] == pytest.approx(.3 * .05)
    assert out['slack_m'] == pytest.approx(clearance['clearance_m'] - (.155 + .3 * .7 + .09 + .015))
    low = L.takeoff_query(_premetric_frame(.45)[0], climb_speed_m_s=.3, t_r=.7, accel=.5, body_radius_m=.155)
    assert not low['climb'] and low['reason'] == 'clearance'
    old = L.takeoff_query(premetric, climb_speed_m_s=.3, t_r=.7, accel=.5, body_radius_m=.155, now_s=13.)
    assert not old['climb'] and old['climbed_since_frame_m'] == pytest.approx(.9)       # the frame is 3 s old
    blind = L.BankFrame.from_depth(np.zeros((H, W), np.float32), revision=2, measurement_time_s=10.,
                                   T_odo_camera=np.eye(4), K_prepared=K, pose_kind=L.POSE_KIND_CAMERA_RELATIVE)
    assert L.takeoff_query(blind, climb_speed_m_s=.3, t_r=.7, accel=.5,
                           body_radius_m=.155)['reason'] == 'gravity_unavailable'


def test_premetric_contract_frames_reach_the_takeoff_query_through_the_pin():
    """A real contract ring before metric init: camera_relative_v1 poses with the accelerometer gravity and
    raw_conservative_v1 depth (raw x 0.85). The pinned bank certifies nothing; the takeoff query reads the newest
    pre-metric frame with its own gravity."""
    buffer = bytearray(C.ReactiveRing.required_size(48))
    ring = C.ReactiveRing.create(buffer, episode_id=EPISODE, stream_instance_id=INSTANCE, n_slots=48, bank_frames=32,
                                 created_monotonic_s=EPOCH)
    T = pose(pitch=math.radians(25.))
    planes = [((0., -1.2, 0.), (0., 1., 0.)), ((0., 1.5, 0.), (0., -1., 0.)), ((0., 0., 8.), (0., 0., -1.)),
              ((0., 0., -8.), (0., 0., 1.)), ((8., 0., 0.), (-1., 0., 0.)), ((-8., 0., 0.), (1., 0., 0.))]
    gravity = T[:3, :3].T @ np.array([0., 1., 0.])                                   # world down in the camera
    for seq in range(3):
        t = 10. + .1 * seq + .0008
        done = EPOCH + t + .09
        identity = dict(episode_id=EPISODE, stream_instance_id=INSTANCE, sequence=seq, source_id=C.source_id_for(seq),
                        measurement_time_s=t, controller_anchor_id='a%d' % seq, motion_generation=0,
                        rgb_sha256=hashlib.sha256(b'%d' % seq).hexdigest())
        clocks = dict(availability_monotonic_s=EPOCH + t + .03, host_ack_monotonic_s=EPOCH + t + .04,
                      child_received_monotonic_s=EPOCH + t + .045, mailbox_wait_s=0., read_decode_s=.003,
                      inference_started_monotonic_s=done - .03, inference_completed_monotonic_s=done,
                      gpu_inference_s=.03, dropped_since_previous=0)
        scale = C.declared_factor_scale('raw_conservative_v1', raw_conservative_factor=C.RAW_CONSERVATIVE_FACTOR,
                                        lower_bound_sigmas=2., grid_convention='stride8_offset0_v1',
                                        guard_status='premetric')
        end = round(math.floor(t * 100 + 1e-9) / 100 - .01, 2)
        pose_record = C.camera_relative_pose(gravity_camera_unit=gravity, sigma_R_rad=.001, pose_revision=1,
                                             imu_end_s=end, hold_s=t - end)
        header = C.make_frame_header(identity=identity, clocks=clocks, model=MODEL, scale=scale, pose=pose_record,
                                     prepared_intrinsics=K)
        ring.publish(header, C.depth_pyramid(render(T, planes=planes), scale=C.RAW_CONSERVATIVE_FACTOR),
                     published_monotonic_s=done + .001)
    exp = C.ReactiveExpectation(episode_id=EPISODE, stream_instance_id=INSTANCE, epoch_monotonic_s=EPOCH,
                                model_identity=MODEL, prepared_intrinsics=K)
    pinned = C.pin_bank(ring, C.make_decision_pin(ring), expectation=exp, consumption_monotonic_s=EPOCH + 20.,
                        commits={})
    memory = L.SpatialMemory()
    bank = L.FrameBank.from_pinned(pinned, memory=memory)
    assert bank.frames == () and len(bank.camera_relative) == 3 and len(memory) == 0
    newest = bank.camera_relative[-1]
    assert newest.pose_kind == L.POSE_KIND_CAMERA_RELATIVE and newest.occupancy_only
    np.testing.assert_allclose(newest.up_camera, -gravity, atol=1e-9)
    ctx = L.QueryContext(anchor_time_s=newest.tau, now_s=newest.tau + .05, body_center_odo=np.zeros(3))
    assert bank.certify(route(.5), newest.tau + .5, ctx).status == 'unavailable'
    out = L.takeoff_query(newest, climb_speed_m_s=.3, t_r=.7, accel=.5, body_radius_m=.155, now_s=newest.tau + .05)
    assert out['clearance']['clearance_m'] == pytest.approx(1.2 * .85, abs=.04) and out['climb']
    # a pose that carries no usable gravity never raises; the takeoff query then refuses to climb
    assert L.reactive_pose_kind(type('F', (), dict(pose={'kind': 'odo_v1', 'gravity_camera_unit': [math.nan] * 3},
                                                   gravity_camera_unit=None))()) == ('odo_v1', None)


def test_overhead_clearance_vectorised_percentiles_match_numpy():
    rng = np.random.default_rng(3)
    group = rng.integers(0, 40, 2000)
    values = rng.normal(size=2000)
    ids, counts, per = L._group_percentile(group, values, 10.)
    for g, n, v in zip(ids, counts, per):
        assert n == (group == g).sum() and v == pytest.approx(np.percentile(values[group == g], 10.), abs=1e-12)


def test_slab_is_shared_along_a_bank_lineage_and_stale_banks_rebuild():
    frames = approach(n=34)
    first = L.FrameBank(frames[:32])
    pts = route(1.2)
    ctx = ctx_for(frames[:32])
    reference = first.certify(pts, ctx.now_s + .5, ctx)
    slab = first.stack.slab
    writes = int(slab.version.sum())
    second = L.FrameBank(frames[2:34], previous=first)
    assert second.stack.slab is slab and int(slab.version.sum()) == writes + 2           # only the two new frames
    ctx2 = ctx_for(frames[2:34])
    assert second.certify(pts, ctx2.now_s + .5, ctx2).states == L.FrameBank(frames[2:34]).certify(
        pts, ctx2.now_s + .5, ctx2).states
    # the first bank's slots were partly rewritten: it rebuilds privately and still gives the same answer
    assert first.stack.slab is slab                                                  # spare slots: nothing rewritten
    third = L.FrameBank(approach(n=34, step=.04)[2:], previous=second)               # 32 new depths: LRU slots reused
    assert third.stack.slab is slab and not first._stack.valid()
    again = first.certify(pts, ctx.now_s + .5, ctx)
    assert again.states == reference.states and first.stack.slab is not slab        # rebuilt privately


def test_certify_cost_with_a_full_memory():
    """G7 material (the real-data measurement is reported separately): one 1.5 m row against the newest 32 frames
    plus 64 retained frames from other cells and headings."""
    wall = [((-3., -2., 3.), (3., 2., 3.1))]
    retained = [frame(pose((-1.5 + .5 * (k % 8), 0., -4. + .5 * (k // 8)), yaw=math.radians(45. * (k % 3) - 45.)),
                      k + 1, 5. + .1 * k, wall, sigma_v=SIGMA_V, sigma_a=SIGMA_A) for k in range(64)]
    newest = [frame(pose((0., 0., -.03 * (31 - i))), 100 + i, 20. + .1 * i, wall, sigma_v=SIGMA_V, sigma_a=SIGMA_A)
              for i in range(32)]
    memory = L.SpatialMemory()
    memory.update(retained + newest)
    bank = L.FrameBank(newest, memory=memory)
    assert len(bank.all_frames) >= 90
    pts = route(1.5)
    ctx = L.QueryContext(anchor_time_s=newest[-1].tau, now_s=newest[-1].tau + .05, body_center_odo=np.zeros(3),
                         anchor_sigma_v_m_s=SIGMA_V)
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        cert = bank.certify(pts, ctx.now_s + .5, ctx)
        times.append(time.perf_counter() - t0)
    assert cert.status == 'ok' and np.percentile(times, 90) < .02


# Near samples by cells and declared local continuity
# -------------------------------------------------------------------------------------------------

def _look_around(yaws_deg, boxes=(), t0=10.):
    """Frames at the origin (at rest), 0.1 s apart, at the given yaws (an in-place turn), newest last."""
    return [frame(pose(yaw=math.radians(y)), i + 1, t0 + .1 * i, boxes, sigma_v=SIGMA_V, sigma_a=SIGMA_A)
            for i, y in enumerate(yaws_deg)]


LOOK = [-80, -60, -40, -20, 0, 20, 40, 60, 80, 0, 0]


def test_from_rest_the_first_step_needs_local_continuity_after_a_look_around():
    """From rest the camera lies inside the sphere of the first samples; the thin crescent the motion
    newly enters (beside / above / below the body) is outside every view, so the per-frame rule never certifies
    the first step (the vehicle hovered all flight). Cells of that crescent seen in the look-around must be seen
    through; unobservable ones are free by local continuity (observed surfaces in the surrounding directions, the
    observed ceiling and floor, all farther). The route certifies; the assumption is counted."""
    frames = _look_around(LOOK)
    pts = route(1.)
    strict = _query(L.FrameBank(frames, params=L.LayerParams(near_continuity_radius_m=0.)), frames, pts)
    assert strict.d_cert_m == 0. and strict.states[1] == L.UNOBSERVED
    cert = _query(L.FrameBank(frames), frames, pts)
    assert cert.continuity_samples > 0 and cert.continuity_cells > 0 and cert.d_cert_m == pytest.approx(1.)
    assert cert.covering[1] == (('near_continuity', L.FREE),)


def test_local_continuity_needs_observations_around_and_never_passes_a_seen_obstacle():
    """Forward frames only: the crescent beside the body (70-90 deg off the route) has no observed direction
    within 30 deg, which is no evidence: nothing is certified. With the look-around and a box 0.2 m to the right
    of the route, the samples beside it are not certified (observed evidence wins)."""
    forward = _look_around([0] * 8)
    pts = route(1.)
    only_forward = _query(L.FrameBank(forward), forward, pts)
    assert only_forward.continuity_samples == 0 and only_forward.d_cert_m == 0.
    box = [((.17, -.3, .05), (.4, .3, .45))]
    frames = _look_around(LOOK, boxes=box)
    cert = _query(L.FrameBank(frames), frames, pts)
    assert cert.d_cert_m < .05 + 1e-9


def test_continuity_stop_receipt_without_overhead_evidence_is_json_data(monkeypatch):
    """One flight ended at 257 s: with no overhead / underfoot clearance the caps stay -inf ('no evidence') and the
    continuity stop receipt carried float(-inf); the planner child's admission reply then failed METRICS.serial and
    the runtime stopped. The receipt stores None; the caps still refuse the top / bottom cells."""
    from raum.planning.metrics import serial
    monkeypatch.setattr(L, 'overhead_clearance', lambda *a, **k: dict(clearance_m=None))
    forward = _look_around([0] * 8)
    cert = _query(L.FrameBank(forward), forward, route(1.))
    stop = cert.continuity_stop
    assert stop['reason'] == 'continuity' and stop['h_up'] is None and stop['h_down'] is None
    assert serial(stop) == stop and cert.d_cert_m == 0.


# Start-up liveness readings (one flight admitted 0 of 1176 rows)
# -------------------------------------------------------------------------------------------------

def test_continuity_evidence_needs_a_fresh_depth_conflict():
    """Unscaled (occupancy-only) frames that see the crescent clear vetoed it under seen_not_free_v0 (they cannot
    give FREE, so 'seen but not FREE'). conflict_only_v1: only a fresh frame whose depth conflicts with a cell is
    evidence against it; the same frames seeing a box beside the route still block."""
    look = _look_around(LOOK)
    t = look[-1].tau

    def occ(boxes=()):
        return [frame(pose(), len(look) + i + 1, t + .1 * (i + 1), boxes, occupancy_only=True, sigma_v=SIGMA_V,
                      sigma_a=SIGMA_A) for i in range(3)]
    frames = look + occ()
    pts = route(1.)
    old = _query(L.FrameBank(frames, params=L.LayerParams(continuity_evidence='seen_not_free_v0')), frames, pts)
    assert old.d_cert_m == 0. and old.continuity_stop['reason'] == 'seen_not_free'
    new = _query(L.FrameBank(frames), frames, pts)
    assert new.continuity_samples > 0 and new.d_cert_m >= .2
    box = [((.17, -.3, .05), (.4, .3, .45))]                    # 0.2 m right of the route, seen only by them
    blocked_frames = look + occ(box)
    blocked = _query(L.FrameBank(blocked_frames), blocked_frames, pts)
    assert blocked.d_cert_m < .05 + 1e-9


def test_continuity_map_bins_take_the_most_certain_observations():
    """min_all_v0 let every frame lower its bins by its own k sigma (a bootstrap frame 30 s old gave negative bounds
    around the body). most_certain_v1: per bin only the frames within one continuity cell of the bin's most certain
    observer count; the much less certain frame of the same bins adds nothing (the map equals the good frames')."""
    good = [frame(pose(), 10 + i, 40. + .1 * i, sigma_v=.005, sigma_a=SIGMA_A) for i in range(3)]
    bad = frame(pose(), 9, 38.9, sigma_v=.5, sigma_a=SIGMA_A)      # same view, 1.3 s older, k sigma > 1 m
    ctx = L.QueryContext(anchor_time_s=good[-1].tau, now_s=good[-1].tau + .05, body_center_odo=np.zeros(3),
                         anchor_sigma_v_m_s=.005)

    def dmap(frames, **kw):
        bank = L.FrameBank(frames, params=L.LayerParams(**kw))
        return bank._observed_directions(bank.frames_at(ctx.now_s), np.zeros(3), ctx)[0]
    only_good = dmap(good)
    mixed_new = dmap([bad] + good)
    mixed_old = dmap([bad] + good, continuity_map='min_all_v0')
    seen = np.isfinite(only_good)
    assert seen.any() and np.array_equal(np.isfinite(mixed_new), seen)
    np.testing.assert_allclose(mixed_new[seen], only_good[seen])
    assert np.all(mixed_old[seen] < only_good[seen] - 1.)


def test_occupancy_only_frames_do_not_take_the_free_covering_slots():
    """Hovering, 10-55 % of one flight's frames were unscaled (occupancy-only). Newest first, their clear views took
    the n_free covering slots and made samples UNCONFIRMED although older FREE-capable frames saw them free
    (unconfirmed_v0). no_evidence_v1: their FREE is no evidence; their OCC still blocks."""
    frames = approach()
    t = frames[-1].tau

    def occ(boxes=()):
        return [frame(pose(), len(frames) + i + 1, t + .1 * (i + 1), boxes, occupancy_only=True) for i in range(3)]
    pts = route(1.5)
    old = certify(frames + occ(), pts, params=L.LayerParams(occupancy_only_free='unconfirmed_v0'))
    new = certify(frames + occ(), pts)
    assert L.UNCONFIRMED in old.states and old.d_cert_m < new.d_cert_m
    assert new.d_cert_m == pytest.approx(1.5) and not any(new.occupancy_only_denied)
    blocked = certify(frames + occ([((-.3, -.5, .8), (.3, .5, .9))]), pts)
    assert blocked.first_blocking is not None and blocked.states[blocked.first_blocking] == L.OCC


def test_turn_end_view_needs_only_centres_within_the_near_continuity_radius():
    """Just beyond r / sin(half) the r = 0.228 m sphere spans +-28 deg of the +-30 deg view, so a
    translation 2-3 deg below the optical axis was 'not covered' and the turn first refused. Within the near-continuity
    radius the next decision certifies cells, not whole spheres: centres in view suffice; beyond it the sphere test
    stands. A start turn under turn_first_min_deg (15) is refused: it would only repeat the decision."""
    K0 = np.array([348.14221232134435, 346.4101615137755, 267.58125, 199.58333333333334])
    size = (536, 400)
    a = math.radians(3.)                                            # at s = 0.5 m: 27.1 + 3 > 30 deg
    d = np.array([0., math.sin(a), math.cos(a)])                    # OpenCV: +y is down
    trans = np.outer(np.arange(0., .7001, .05), d)
    old = L.turn_end_view_covers(K0, size, pose(), trans, .2277)
    new = L.turn_end_view_covers(K0, size, pose(), trans, .2277, near_m=.6)
    assert not old['covers'] and old['s_near_m'] < .5 and new['covers'] and new['s_near_m'] == pytest.approx(.6)
    steep = np.outer(np.arange(0., .7001, .05), [0., math.sin(math.radians(15.)), math.cos(math.radians(15.))])
    assert not L.turn_end_view_covers(K0, size, pose(), steep, .2277, near_m=.6)['covers']   # spheres beyond 0.6 m
    cert = types.SimpleNamespace(d_cert_m=0.)
    small = L.turn_first_decision(cert, turn_end_s=.13, view=new, turn_angle_deg=2.4, min_turn_deg=15.)
    large = L.turn_first_decision(cert, turn_end_s=1.7, view=new, turn_angle_deg=65., min_turn_deg=15.)
    assert small['kind'] == 'refuse' and small['reason'] == 'turn_too_small' and large['kind'] == 'turn_first'


# -------------------------------------------------------------------------------------------------
# Motion time (ZUPT-style sigma_t; 2026-11-06): frames at rest keep their fresh radius however old
# -------------------------------------------------------------------------------------------------

def test_frames_at_rest_keep_the_fresh_radius_under_motion_time():
    """In flights, with the elapsed-time sigma_t every frame older than the 3.2 s bank inflated to R 0.4-0.8 m
    while the vehicle hovered (GT motion 0), so nothing retained could certify. With the odometry motion time (equal
    on frames taken at rest) the radius stays the body radius plus quantization; frames without the field (older
    archives) keep the elapsed-time reading, and motion between two times inflates as before."""
    box = [((-.3, -.3, 1.5), (.3, .3, 1.8))]
    T = pose()
    taus = [10. + .1 * i for i in range(20)]           # 2 s of frames at rest, looking at a box 1.5 m ahead
    pts = route(1.)

    def bank_for(mtimes):
        frames = [L.BankFrame.from_depth(render(T, box), revision=i + 1, measurement_time_s=tau, T_odo_camera=T,
                                         K_prepared=K, sigma_v_m_s=SIGMA_V, sigma_a_m_s2=SIGMA_A,
                                         motion_time_s=None if mtimes is None else mtimes[i])
                  for i, tau in enumerate(taus)]
        return L.FrameBank(frames, params=L.LayerParams(near_continuity_radius_m=0.)), frames

    bank, frames = bank_for(None)
    ctx = L.QueryContext(anchor_time_s=taus[0], now_s=taus[-1] + .05, body_center_odo=np.zeros(3),
                         anchor_sigma_v_m_s=SIGMA_V)
    elapsed = bank.certify(pts, ctx.now_s + .5 + np.arange(len(pts)) * .1, ctx)
    bank, frames = bank_for([0.] * len(taus))          # all at rest since the first seed
    still = bank.certify(pts, ctx.now_s + .5 + np.arange(len(pts)) * .1, ctx)
    assert not bank.stack.has_mtime is False
    assert still.radius_m['max'] < elapsed.radius_m['max'] - .02      # 2 sigma_v x 1.9 s = 0.038 m gone
    assert still.radius_m['max'] < .165                                  # body 0.155 + quantization only
    assert still.d_cert_m >= elapsed.d_cert_m
    bank, frames = bank_for([.1 * i for i in range(len(taus))])        # translating the whole time
    moving = bank.certify(pts, ctx.now_s + .5 + np.arange(len(pts)) * .1, ctx)
    assert moving.radius_m['max'] == pytest.approx(elapsed.radius_m['max'], abs=1e-9)
    assert bank.motion_offset_s(taus[0], taus[-1]) == pytest.approx(1.9) and \
        bank.motion_offset_s(taus[-1], taus[-1] + 1.) == pytest.approx(1.)   # beyond the newest: translating
