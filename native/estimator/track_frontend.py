import torch
import lietorch
import numpy as np
import json
import math
from pathlib import Path
import time
import geom.projective_ops as pops
from factor_graph import FactorGraph
from geom.ba import InitializeGravityDirectionDynamic, InitializeVeloBiasGdir, InitializeFullInertialBA, BA_prepare
from collections import defaultdict
from mono_priors import prior_scale
import native_post_metric as post_metric


def preserve_temporal_coverage(native_cull, entry, resulting_gap_s):
    """Keep native culling unless an active admission interval would be lost."""
    return bool(native_cull and not (entry is not None and entry.get('preserve_coverage', False) and entry['active']
        and resulting_gap_s > entry['effective_gap_threshold_s']))


# ---- seed_concentration_gate (Tracking.frontend.seed_concentration_gate) ----
# 'none' (the key absent): the cross-view keyframe seed below exactly as before (same tensors, receipt keys and calls).
# 'v1': the seed's scale, the median of the overlap ratios (projected previous-keyframe disparity / current MoGe prior),
# is accepted only when the ratios are concentrated about it, c = mean(|log(ratio / scale)| < log 1.5) >= 0.7 (two depth
# populations over the overlap, e.g. a person in front of the background, put the median in one of them), and, once 3
# scales have been accepted in the current gauge generation, |log(scale / ref)| <= log 6, ref = the median of all scales
# accepted in that generation. The gauge generation is video.dynamics_geometry_generation: the warmup normalisation,
# the metric rescale and every inertial initialisation attempt (accepted or rolled back) change it, and the history is
# reset with it. A new keyframe the seed does not align (rejected, insufficient overlap, absent IMU prediction or
# previous prior; the earlier keyframes of a per-batch publication run the same seed) starts from current_prior * ref
# where its prior is valid, instead of the previous keyframe's flat mean disparity (TrackFrontend.__update); without
# ref (fewer than 3 accepted scales) it keeps that flat fill as before. Inputs: the current MoGe prior, the previous
# keyframe's estimated disparity and the IMU-predicted pose only (already used); no masks, GT or static weights.
SEED_CONCENTRATION_GATES = ('none', 'v1')
SEED_CONCENTRATION_V1 = dict(concentration_band=math.log(1.5), min_concentration=.7, max_log_scale_jump=math.log(6.),
                             min_reference_scales=3)


def seed_concentration_gate_setting(config):
    """Tracking.frontend.seed_concentration_gate -> 'none' (absent) or 'v1'."""
    value = config.get('seed_concentration_gate', 'none')
    if type(value) is not str or value not in SEED_CONCENTRATION_GATES:
        raise ValueError('Tracking.frontend.seed_concentration_gate must be one of %s' % (SEED_CONCENTRATION_GATES,))
    return value


def seed_reference_scale(scales, settings=SEED_CONCENTRATION_V1):
    """The median of one gauge generation's accepted scales (the mean of the two middle values for an even count),
    or None before settings['min_reference_scales'] scales exist."""
    values = sorted(float(s) for s in scales)
    if len(values) < settings['min_reference_scales']:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else .5 * (values[middle - 1] + values[middle])


def seed_concentration_decision(ratio, scale, accepted_scales, settings=SEED_CONCENTRATION_V1):
    """v1 decision on one cross-view alignment (pure: tensors and floats in, host scalars out).

    ratio: the overlap pixels' projected previous disparity / current prior (a ratio that is not finite and positive,
    e.g. an overflow, counts as outside the band); scale: its median, the candidate alignment (finite, positive);
    accepted_scales: the scales accepted so far in the current gauge generation."""
    ratio = torch.as_tensor(ratio).detach().reshape(-1).to(torch.float64)
    scale = float(scale)
    if not ratio.numel() or not (math.isfinite(scale) and scale > 0):
        raise ValueError('seed concentration gate: empty overlap or invalid scale')
    inside = (ratio / scale).log().abs() < settings['concentration_band']   # NaN / inf compare False
    concentration = float(inside.to(torch.float64).mean())
    ref = seed_reference_scale(accepted_scales, settings)
    jump = None if ref is None else abs(math.log(scale / ref))
    reasons = []
    if not concentration >= settings['min_concentration']:
        reasons.append('low_concentration')
    if jump is not None and jump > settings['max_log_scale_jump']:
        reasons.append('scale_jump')
    return dict(concentration=concentration, ref=ref, ref_count=len(accepted_scales), candidate_scale=scale,
                log_scale_to_ref=jump, accepted=not reasons, decision='rejected' if reasons else 'accepted',
                reason='+'.join(reasons) if reasons else None)


def seed_gate_history(video):
    """The accepted-scale history of the current gauge generation (video.dynamics_geometry_generation); a new
    generation starts an empty history."""
    generation = video.dynamics_geometry_generation
    if type(generation) is not int or generation < 0:
        raise ValueError('seed concentration gate: invalid gauge generation')
    history = getattr(video, '_seed_concentration_history', None)
    if history is None or history['gauge_generation'] != generation:
        history = dict(gauge_generation=generation, scales=[], resets=0 if history is None else history['resets'] + 1)
        video._seed_concentration_history = history
    return history


def seed_gate_text(receipt):
    """[SEED] log line of a v1 keyframe seed that was rejected or fell back to prior x ref (other seeds stay silent)."""
    gate = receipt['concentration_gate']
    f = lambda value, fmt='%.3f': 'n/a' if value is None else fmt % value
    return ('[SEED] keyframe %d source %d %.2f s: %s%s (c %s, scale %s, ref %s of %d, generation %d) -> %s' % (
        receipt['current_slot'], receipt['current_source_index'], receipt['current_time_s'], gate['decision'].upper(),
        '' if gate['reason'] is None else ' ' + gate['reason'], f(gate['concentration'], '%.2f'),
        f(gate['candidate_scale']), f(gate['ref']), gate['ref_count'], gate['gauge_generation'], gate['fallback']))


def seed_current_metric_disparity(video, args, current):
    """Align the relative prior to causal metric rays in the predicted new view."""
    if not getattr(args, 'online_surface_only', False):
        return
    state = post_metric._state(video)
    if state is None or not state['entry'].active or video.disable_mono:
        return
    started = time.monotonic()
    require = post_metric._require
    entry = state['entry']
    require(state['frontend_path'] == 'regular_update' and state['motion_consumed']
        and not state['regular_updates'] and state.get('keyframe_seed') is None,
        'keyframe seed must precede regular graph/BA updates exactly once')
    previous = current - 1
    require(previous >= 0 and video.kf_source_indices[current] == entry.input_source_index
        and float(video.kf_stamps[current]) == entry.input_time_s
        and video.kf_source_indices[previous] < entry.input_source_index
        and float(video.kf_stamps[previous]) < entry.input_time_s, 'keyframe seed source differs from entry')
    disparity, prior = video.disps[previous], video.disps_prior[previous]
    current_prior, native = video.disps_prior[current], video.disps[current]
    require(disparity.ndim == 2 and disparity.shape == prior.shape == current_prior.shape == native.shape,
        'invalid image shapes for keyframe seed')
    for operand in (disparity, prior, current_prior, native):
        require(bool(torch.isfinite(operand).all() & (operand >= 0).all()),
            'invalid disparity/prior for keyframe seed')
    poses = video.poses[previous:current+1]
    intrinsics = video.intrinsics[previous:current+1]
    require(poses.shape == (2, 7) and bool(torch.isfinite(poses).all())
        and bool((poses[:, 3:].norm(dim=-1) - 1).abs().le(1e-3).all())
        and intrinsics.shape == (2, 4) and bool(torch.isfinite(intrinsics).all())
        and bool((intrinsics[:, :2] > 0).all()), 'invalid pose/calibration for keyframe seed')
    support = (disparity > .001) & (disparity < 10) & (prior > 0)
    retained = disparity[support]
    count = int(support.sum().item())
    current_valid = current_prior > 0
    current_count = int(current_valid.sum().item())
    proof = entry.previous_completed_proof
    height, width = disparity.shape
    receipt = dict(strategy='cross_view_metric_prior_alignment', current_source_index=entry.input_source_index, current_time_s=entry.input_time_s,
        current_slot=current, previous_slot=previous,
        previous_source_index=video.kf_source_indices[previous], previous_time_s=float(video.kf_stamps[previous]),
        support_count=count, current_prior_support_count=current_count,
        input_seed=float(native.mean().item()), previous_mean=float(retained.mean().item()) if count else None,
        previous_median=float(retained.median().item()) if count else None, new_seed=None,
        previous_completed_revision=proof.revision, previous_completed_manifest_sha256=proof.manifest_sha256,
        previous_completed_inertial_ba_steps=proof.inertial_ba_steps,
        previous_completed_source_index=proof.input_source_index,
        previous_completed_native_child_pid=proof.native_child_pid, applied=False, skip_reason=None,
        projected_support_count=0, unique_destination_count=0, overlap_support_count=0,
        required_support_count=max(16, math.ceil(.05 * height * width)),
        overlap_x_span=0, overlap_y_span=0, scale=None, prior_scale=None,
        seed_min=None, seed_max=None, seed_strict_bound_support_count=None, prediction_source_index=None, prediction_time_s=None,
        prediction_slot=None, predicted_pose_w2c=None, previous_pose_w2c=None)
    # seed_concentration_gate (module comment above); 'none' leaves every step and receipt key as before.
    gate = getattr(video, 'seed_concentration_gate', 'none')
    require(gate in ('none', 'v1'), 'invalid seed concentration gate for keyframe seed')
    if gate == 'v1':
        history = seed_gate_history(video)
        gate_row = dict(policy='seed_concentration_gate_v1', gauge_generation=history['gauge_generation'],
            ref=seed_reference_scale(history['scales']), ref_count=len(history['scales']), concentration=None,
            candidate_scale=None, log_scale_to_ref=None, decision='not_evaluated', reason=None, fallback=None,
            fallback_scale=None, fallback_support_count=0, fallback_seed_median=None,
            thresholds=dict(SEED_CONCENTRATION_V1))
        receipt['concentration_gate'] = gate_row
    prediction = getattr(video, '_activebench_last_imu_prediction', None)
    if prediction is not None:
        require(isinstance(prediction, dict) and prediction.get('entry') is entry
            and prediction.get('source_index') == entry.input_source_index
            and prediction.get('time_s') == entry.input_time_s and prediction.get('slot') == current
            and prediction.get('previous_source_index') == video.kf_source_indices[previous]
            and prediction.get('previous_time_s') == float(video.kf_stamps[previous])
            and prediction.get('previous_slot') == previous and prediction.get('pose_overridden') is False,
            'keyframe seed prediction source/slot differs from entry')
        require(isinstance(prediction.get('pose'), torch.Tensor)
            and isinstance(prediction.get('previous_pose'), torch.Tensor)
            and torch.equal(prediction['pose'], poses[1])
            and torch.equal(prediction['previous_pose'], poses[0]), 'keyframe seed prediction pose differs')
        receipt.update(prediction_source_index=prediction['source_index'],
            prediction_time_s=prediction['time_s'], prediction_slot=prediction['slot'],
            predicted_pose_w2c=prediction['pose'].detach().cpu().tolist(),
            previous_pose_w2c=prediction['previous_pose'].detach().cpu().tolist())
    if not current_count:
        receipt['skip_reason'] = 'current_monocular_prior_absent'
    elif not bool((prior > 0).any()):
        receipt['skip_reason'] = 'previous_monocular_prior_absent'
    elif prediction is None:
        receipt['skip_reason'] = 'causal_imu_prediction_absent'
    else:
        # The native helper uses homogeneous inverse depth and full T_cw poses.
        indices = torch.tensor([0], device=disparity.device, dtype=torch.long)
        projected, valid = pops.projective_transform(lietorch.SE3(poses[None]),
            video.disps[None, previous:current+1], intrinsics[None], indices, indices + 1, return_depth=True)
        projected, valid = projected[0, 0], valid[0, 0, ..., 0]
        x, y, disp = projected.unbind(-1)
        usable = support & (valid > 0) & torch.isfinite(projected).all(-1) & (disp > 0)
        usable &= (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        x, y, disp = x[usable].round().long(), y[usable].round().long(), disp[usable]
        receipt['projected_support_count'] = int(disp.numel())
        zbuffer = torch.zeros_like(disparity).flatten()
        zbuffer.scatter_reduce_(0, y * width + x, disp, reduce='amax', include_self=True)
        zbuffer = zbuffer.reshape_as(disparity)
        receipt['unique_destination_count'] = int((zbuffer > 0).sum().item())
        overlap = (zbuffer > 0) & current_valid
        overlap_count = int(overlap.sum().item())
        receipt['overlap_support_count'] = overlap_count
        if overlap_count:
            rows, cols = torch.where(overlap)
            receipt['overlap_x_span'] = int((cols.max() - cols.min()).item())
            receipt['overlap_y_span'] = int((rows.max() - rows.min()).item())
        # While rotating in place, consecutive keyframes overlap in a narrow vertical
        # strip (~17 of ~66 columns); a 25% width floor rejected that at random, and the
        # unaligned seed then carried a wrong disparity scale into flight.
        if (overlap_count < receipt['required_support_count']
            or receipt['overlap_x_span'] < .1 * width or receipt['overlap_y_span'] < .25 * height):
            receipt['skip_reason'] = 'insufficient_projected_overlap'
        else:
            ratio = zbuffer[overlap] / current_prior[overlap]
            scale = ratio.median()
            seeded = current_prior[current_valid] * scale
            require(bool(torch.isfinite(scale) & (scale > 0))
                and bool(torch.isfinite(seeded).all() & (seeded > 0).all()), 'invalid aligned keyframe seed')
            if gate == 'v1':
                decision = seed_concentration_decision(ratio, scale, history['scales'])
                gate_row.update({key: decision[key] for key in
                                 ('concentration', 'candidate_scale', 'log_scale_to_ref', 'decision', 'reason')})
            if gate != 'v1' or decision['accepted']:
                # Evaluate the actual downstream alignment before committing any pixels.
                candidate = torch.where(current_valid, current_prior * scale, native)
                recovered = prior_scale(candidate, current_prior)
                require(bool(torch.isfinite(recovered) & (recovered > 0))
                    and bool(torch.isclose(recovered, scale, rtol=1e-5, atol=0)),
                    'keyframe seed prior_scale differs from correspondence scale')
                native.copy_(candidate)
                receipt.update(applied=True, scale=float(scale.item()), prior_scale=float(recovered.item()),
                    new_seed=float(native.median().item()), seed_min=float(native.min().item()),
                    seed_max=float(native.max().item()),
                    seed_strict_bound_support_count=int(((native > .001) & (native < 10)).sum().item()))
                if gate == 'v1':
                    history['scales'].append(float(scale.item()))
            else:
                receipt['skip_reason'] = 'seed_concentration_rejected'
    if gate == 'v1' and not receipt['applied']:
        # v1 fallback for a keyframe the seed does not align: its metric prior at the generation's reference scale
        # where the prior is valid (the flat fill elsewhere); without ref or a valid prior the flat fill as before.
        if gate_row['decision'] == 'not_evaluated':
            gate_row['reason'] = receipt['skip_reason']
        ref = gate_row['ref']
        if ref is None or not current_count:
            gate_row['fallback'] = 'previous_mean_fill'
        else:
            fallback = current_prior[current_valid] * ref
            require(bool(torch.isfinite(fallback).all() & (fallback > 0).all()), 'invalid keyframe seed fallback')
            candidate = torch.where(current_valid, current_prior * ref, native)
            recovered = prior_scale(candidate, current_prior)
            require(bool(torch.isfinite(recovered) & (recovered > 0))
                and bool(torch.isclose(recovered, recovered.new_tensor(ref), rtol=1e-5, atol=0)),
                'keyframe seed fallback prior_scale differs from reference scale')
            native.copy_(candidate)
            gate_row.update(fallback='prior_times_reference', fallback_scale=ref, fallback_support_count=current_count,
                fallback_seed_median=float(native.median().item()))
    receipt['wall_time_s'] = time.monotonic() - started
    state['keyframe_seed'] = receipt
    if gate == 'v1' and (gate_row['decision'] == 'rejected' or gate_row['fallback'] == 'prior_times_reference'):
        print(seed_gate_text(receipt), flush=True)



# ---- init_gate_v1: initialization acceptance gate, rollback and re-arm ----
# Tracking.frontend.init_gate (absent or enabled: false -> the unchanged open-loop initializer). After the three
# initializer stages the attempt is checked with quantities the initializer already has (no GT): the joint/
# inertial-only scale ratio, the Sim(3) consistency of the window before and after the solve, the inertial
# chi2 of the joint stage, the gravity direction change, finiteness and speed. A rejected attempt is rolled
# back to the pre-attempt snapshot and the initializer is re-armed for the next keyframe at or after
# keyframe time + retry_min_s; after max_attempts rejections (or the deadline) the status is 'failed'.
INIT_GATE_DEFAULTS = dict(enabled=True, enforce=True, max_stage_log_ratio=math.log(1.10), max_window_residual=.03,
                          max_window_residual_pre=None, max_chi2_ratio=1., max_gravity_deg=5., max_speed_m_s=3.,
                          retry_min_s=4., max_attempts=3, deadline_s=None, window_select=None)
# window_select (P3, window_select_v1): after the inertial-only stage the per-edge inertial chi2 of the window is
# known; leading keyframes whose edges are outliers (> outlier_factor x the window median, within the first
# max_drop_kf edges, up to the last such edge) are dropped from the window and the gravity-only and
# inertial-only stages are re-solved on the trimmed window before the joint stage, keeping at least
# min_window_kf keyframes. The failed apartment_1 D0 initializations (bootstrap
# compression not healed at keyframes 14-16) have chi2 0.08/0.54/0.33 on the first three edges against a
# window median of 0.006; good windows have no outlier (all edges <= 0.005), so nothing is dropped there.
WINDOW_SELECT_DEFAULTS = dict(outlier_factor=3., max_drop_kf=8, min_window_kf=16)
INIT_STATUSES = ('pending', 'accepted', 'rejected', 'failed')
INIT_JOURNAL_NAME = 'initialization-attempts.jsonl'
# Journal-only arrays (per-edge chi2, window positions/identities); the manifest's last_attempt omits them.
INIT_ROW_BULK = ('chi2_edges_before', 'chi2_edges_after', 'window_source_indices', 'window_times_s',
                 'window_positions_before', 'window_positions_after')
INIT_PREINT_SCALE = 1e-5   # geom.ba.get_preint_factors chi2 coefficient (the initializer's own weighting)


def init_gate_settings(config):
    """Tracking.frontend.init_gate -> validated settings, or None (absent/disabled: today's initializer)."""
    value = config.get('init_gate')
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - set(INIT_GATE_DEFAULTS):
        raise ValueError('init_gate must be a mapping with keys among %s' % sorted(INIT_GATE_DEFAULTS))
    settings = dict(INIT_GATE_DEFAULTS, **value)
    for key in ('enabled', 'enforce'):
        if type(settings[key]) is not bool:
            raise ValueError('init_gate.%s must be Boolean' % key)
    if not settings['enabled']:
        return None
    for key in ('max_stage_log_ratio', 'max_window_residual', 'max_chi2_ratio', 'max_gravity_deg', 'max_speed_m_s', 'retry_min_s'):
        v = settings[key]
        if isinstance(v, bool) or type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError('init_gate.%s must be a positive number' % key)
    for key in ('max_window_residual_pre', 'deadline_s'):
        v = settings[key]
        if v is not None and (isinstance(v, bool) or type(v) not in (int, float) or not math.isfinite(v) or v <= 0):
            raise ValueError('init_gate.%s must be null or a positive number' % key)
    if type(settings['max_attempts']) is not int or settings['max_attempts'] < 1:
        raise ValueError('init_gate.max_attempts must be a positive integer')
    select = settings['window_select']
    if select is not None:
        if not isinstance(select, dict) or set(select) - set(WINDOW_SELECT_DEFAULTS):
            raise ValueError('init_gate.window_select must be null or a mapping with keys among %s' % sorted(WINDOW_SELECT_DEFAULTS))
        select = dict(WINDOW_SELECT_DEFAULTS, **select)
        f = select['outlier_factor']
        if isinstance(f, bool) or type(f) not in (int, float) or not math.isfinite(f) or f <= 1:
            raise ValueError('init_gate.window_select.outlier_factor must be a number > 1')
        for key in ('max_drop_kf', 'min_window_kf'):
            if type(select[key]) is not int or select[key] < 1:
                raise ValueError('init_gate.window_select.%s must be a positive integer' % key)
        settings['window_select'] = select
    return settings


def leading_outlier_drop(chi2_edges, select):
    """window_select_v1: number of leading window keyframes to drop. Edge k joins window keyframes k and k+1;
    dropping the first d keyframes removes edges 0..d-1. d = 1 + the index of the last edge among the first
    max_drop_kf whose chi2 exceeds outlier_factor x the median of all window edges (0 when none)."""
    chi2 = [float(c) for c in chi2_edges]
    if len(chi2) < 3 or not all(math.isfinite(c) for c in chi2):
        return 0, None
    median = float(np.median(chi2))
    limit = select['outlier_factor'] * max(median, 1e-4)   # floor: an all-but-zero window never flags everything
    drop = 0
    for k in range(min(select['max_drop_kf'], len(chi2))):
        if chi2[k] > limit:
            drop = k + 1
    return drop, median


def initial_initialization_state(gate):
    return dict(status='pending', attempts=0, last_attempt=None, next_attempt_after_s=None,
                gate=None if gate is None else {k: gate[k] for k in INIT_GATE_DEFAULTS})


def camera_centers(poses_w2c):
    """World positions of w2c pose rows [N, 7] (tx ty tz qx qy qz qw) as float64 [N, 3] on the CPU."""
    p = poses_w2c.detach().to('cpu', torch.float64)
    t, q = p[:, :3], p[:, 3:7]
    x, y, z, w = q.unbind(-1)
    R = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    return -(R.transpose(-1, -2) @ t[..., None])[..., 0]


def sim3_consistency(source, target):
    """Umeyama Sim(3) fit source -> target (float64 [N, 3]): (scale, RMS residual / target extent, extent)."""
    X, Y = source.to(torch.float64), target.to(torch.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = torch.linalg.svd(Yc.T @ Xc / len(X))
    D = torch.eye(3, dtype=X.dtype)
    if torch.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (Xc * Xc).sum() / len(X)
    s = (S * torch.diagonal(D)).sum() / var
    fitted = s * (R @ Xc.T).T + my
    residual = torch.sqrt(((fitted - Y) ** 2).sum(-1).mean())
    extent = torch.linalg.norm(Y.max(0).values - Y.min(0).values)
    relative = float(residual / extent) if float(extent) > 0 else math.inf
    return float(s), relative, float(extent)


def gravity_angle_deg(Rwg_a, Rwg_b, init_g):
    """Angle between the two world gravity directions Rwg_a @ g and Rwg_b @ g."""
    a = np.asarray(Rwg_a, dtype=np.float64) @ np.asarray(init_g, dtype=np.float64)
    b = np.asarray(Rwg_b, dtype=np.float64) @ np.asarray(init_g, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or na == 0 or nb == 0:
        return math.nan
    return float(math.degrees(math.acos(max(-1., min(1., float(a @ b) / (na * nb))))))


def preint_window_residuals(t0, t1, poses_bw, velos_w, biass_w, preints, Rwg, scale):
    """Preintegration residuals of the window edges (i, i+1), t0 <= i < t1-1, at the given state: the same
    error/information products as geom.ba.get_preint_factors (chi2 = 1e-5 * e^T info e per edge), without
    Jacobians, assembly or the linearization-policy call counter."""
    chi2s, positions = [], []
    Rwg = np.ascontiguousarray(np.asarray(Rwg, dtype=np.float64))
    for i in range(t0, t1 - 1):
        inter = preints[(i, i + 1)]
        T0 = np.ascontiguousarray(poses_bw[0, i].inv().matrix().detach().cpu().numpy(), dtype=np.float64)
        T1 = np.ascontiguousarray(poses_bw[0, i + 1].inv().matrix().detach().cpu().numpy(), dtype=np.float64)
        V0 = np.ascontiguousarray(velos_w[0, i].detach().cpu().numpy(), dtype=np.float64)
        V1 = np.ascontiguousarray(velos_w[0, i + 1].detach().cpu().numpy(), dtype=np.float64)
        inter.set_new_bias(biass_w[0, i].detach().cpu().numpy())
        if 'imu_integrator_cpp' in inter.__class__.__module__:
            err = inter.compute_error(T0, T1, V0, V1, Rwg, float(scale))
        else:
            err = inter.compute_error(T0, T1, V0, V1, Rwg, scale=scale)
        err = np.asarray(err, dtype=np.float64).reshape(-1)
        info = np.asarray(inter.info, dtype=np.float64)
        chi2s.append(float(INIT_PREINT_SCALE * err @ info @ err))
        positions.append(float(np.linalg.norm(err[6:9])))   # [eR, eV, eP]: imu.IMUIntegrator.compute_error
    rms = float(np.sqrt(np.mean(np.square(positions)))) if positions else None
    return dict(edges=len(chi2s), chi2=float(sum(chi2s)), chi2_edges=chi2s, position_rms_m=rms)


def snapshot_initializer_state(video, t1):
    """Everything the initializer stages, upsample, reintegrate_all and rescale write for keyframes < t1
    (init_gate_v1 rollback). Tensors are cloned; the preintegration objects are kept (the attempt builds
    new ones) and re-biased on restore."""
    snapshot = dict(t1=int(t1), IMU_initialized=bool(video.IMU_initialized),
                    Rwg=None if video.Rwg is None else np.array(video.Rwg, copy=True),
                    fixed_mean_bias=None if getattr(video, 'fixed_mean_bias', None) is None else video.fixed_mean_bias.clone(),
                    preints=dict(video.preints), arrays={})
    for name in ('poses', 'disps', 'disps_up', 'dscales', 'velos_w', 'biass_w'):
        snapshot['arrays'][name] = getattr(video, name)[:t1].clone()
    dynamics = getattr(video, 'dynamics', None)
    if dynamics is not None:
        snapshot['dynamics'] = dict(uncertainties=dynamics.uncertainties[:t1].clone(),
                                    observed=dynamics.observed[:t1].clone(), theta=dynamics.theta.clone())
    pgobuf = getattr(video, 'pgobuf', None)
    if pgobuf is not None:
        n = int(pgobuf.rel_N.value)
        snapshot['pgobuf'] = dict(rel_n=n, rel_poses=pgobuf.rel_poses[:n].clone(), rel_covs=pgobuf.rel_covs[:n].clone())
    return snapshot


def restore_initializer_state(video, snapshot):
    t1 = snapshot['t1']
    for name, value in snapshot['arrays'].items():
        getattr(video, name)[:t1].copy_(value)
    video.preints = snapshot['preints']
    for (i, j), inter in video.preints.items():
        if i < t1:
            inter.set_new_bias(video.biass_w[i].detach().cpu().numpy())
    video.Rwg = snapshot['Rwg']
    video.fixed_mean_bias = snapshot['fixed_mean_bias']
    video.IMU_initialized = snapshot['IMU_initialized']
    if 'dynamics' in snapshot:
        video.dynamics.uncertainties[:t1].copy_(snapshot['dynamics']['uncertainties'])
        video.dynamics.observed[:t1].copy_(snapshot['dynamics']['observed'])
        video.dynamics.theta.copy_(snapshot['dynamics']['theta'])
    if 'pgobuf' in snapshot:
        n = snapshot['pgobuf']['rel_n']
        video.pgobuf.rel_poses[:n].copy_(snapshot['pgobuf']['rel_poses'])
        video.pgobuf.rel_covs[:n].copy_(snapshot['pgobuf']['rel_covs'])


def init_gate_decision(gate, stats):
    """P1 checks on the attempt statistics (no GT): (accepted, reasons)."""
    def finite(v):
        return v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
    reasons = []
    r = stats.get('stage_log_ratio')
    if not finite(r):
        reasons.append('stage_ratio_nonfinite')
    elif abs(r) > gate['max_stage_log_ratio']:
        reasons.append('stage_ratio')
    w = stats.get('window_consistency')
    if not finite(w):
        reasons.append('window_consistency_nonfinite')
    elif w > gate['max_window_residual']:
        reasons.append('window_consistency')
    if gate.get('max_window_residual_pre') is not None:
        pre = stats.get('window_residual_pre')
        if not finite(pre):
            reasons.append('window_consistency_pre_nonfinite')
        elif pre > gate['max_window_residual_pre']:
            reasons.append('window_consistency_pre')
    before, after = stats.get('chi2_before'), stats.get('chi2_after')
    if not (finite(before) and finite(after)):
        reasons.append('chi2_nonfinite')
    elif not after < before * gate['max_chi2_ratio']:
        reasons.append('chi2_not_decreased')
    g = stats.get('gravity_deg_change')
    if not finite(g):
        reasons.append('gravity_nonfinite')
    elif g > gate['max_gravity_deg']:
        reasons.append('gravity')
    if stats.get('finite_state') is not True:
        reasons.append('state_nonfinite')
    v = stats.get('max_speed_m_s')
    if not finite(v):
        reasons.append('speed_nonfinite')
    elif v > gate['max_speed_m_s']:
        reasons.append('speed')
    return not reasons, reasons


def _finite_json(value):
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _finite_json(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


# ---- warmup_v1 (visual warmup levers; Tracking.frontend.warmup, absent = unchanged) ----
# prior_init: every warmup keyframe's disparity starts from the MoGe metric prior (dscales 1) instead of the
#   uniform 1.0 / inherited values; mono_from_iter: the JDSA term enters the warmup BA from this iteration of the
#   first 8 (today: never in the first 8, from iteration 3 of the next two blocks); normalize: 'mean_depth' (today,
#   mean depth := 1 m) or 'keep' (no rescale: the prior-initialised scale stays). check: GT-free warmup self-check
#   after normalize: per-keyframe vision/prior ratios r_i (prior_scale) must agree (max |log r_i - median| <=
#   max_log_spread) and the implied vision unit (median r_i in metres when normalize is mean_depth, 1 when keep)
#   must be <= max_unit_m; a failing warmup is not committed: it is redone after retry_keyframes more keyframes on
#   those keyframes only (the discarded prefix keeps its poses and never enters the IMU window), at most
#   max_retries times (then the last warmup is committed as today). Receipts: <output>/warmup-attempts.jsonl.
WARMUP_DEFAULTS = dict(prior_init=False, mono_from_iter=None, normalize='mean_depth', check=None)
WARMUP_CHECK_DEFAULTS = dict(max_log_spread=.35, max_unit_m=12., retry_keyframes=10, max_retries=2)
WARMUP_JOURNAL_NAME = 'warmup-attempts.jsonl'


def warmup_settings(config):
    value = config.get('warmup')
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - set(WARMUP_DEFAULTS):
        raise ValueError('warmup must be a mapping with keys among %s' % sorted(WARMUP_DEFAULTS))
    settings = dict(WARMUP_DEFAULTS, **value)
    if type(settings['prior_init']) is not bool:
        raise ValueError('warmup.prior_init must be Boolean')
    m = settings['mono_from_iter']
    if m is not None and (type(m) is not int or not 0 <= m <= 8):
        raise ValueError('warmup.mono_from_iter must be null or an integer in [0, 8]')
    if settings['normalize'] not in ('mean_depth', 'keep'):
        raise ValueError("warmup.normalize must be 'mean_depth' or 'keep'")
    check = settings['check']
    if check is not None:
        if not isinstance(check, dict) or set(check) - set(WARMUP_CHECK_DEFAULTS):
            raise ValueError('warmup.check must be null or a mapping with keys among %s' % sorted(WARMUP_CHECK_DEFAULTS))
        check = dict(WARMUP_CHECK_DEFAULTS, **check)
        for key in ('max_log_spread', 'max_unit_m'):
            v = check[key]
            if isinstance(v, bool) or type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError('warmup.check.%s must be a positive number' % key)
        for key in ('retry_keyframes', 'max_retries'):
            if type(check[key]) is not int or check[key] < 1:
                raise ValueError('warmup.check.%s must be a positive integer' % key)
        settings['check'] = check
    if all(settings[k] == WARMUP_DEFAULTS[k] for k in WARMUP_DEFAULTS):
        return None
    return settings


def warmup_statistics(disps, disps_prior, dscales_unit_m=None):
    """GT-free consistency of a committed warmup with the metric prior: per-keyframe ratio r_i =
    median(vision disparity) / median(prior disparity) over the valid prior support; log spread about the
    median; the implied vision unit in metres (median r_i: after a mean-depth normalisation the prior depth per
    vision depth unit)."""
    ratios = []
    for i in range(disps.shape[0]):
        prior, disp = disps_prior[i], disps[i]
        support = torch.isfinite(prior) & (prior > 0) & torch.isfinite(disp) & (disp > 0)
        r = float(prior_scale(disp, prior)) if bool(support.any()) else float('nan')
        ratios.append(r if math.isfinite(r) and r > 0 else float('nan'))
    finite = [r for r in ratios if math.isfinite(r)]
    if len(finite) < 3:
        return dict(ratios=ratios, log_spread=None, unit_m=None, valid=len(finite))
    logs = np.log(np.asarray(finite))
    median = float(np.median(logs))
    return dict(ratios=ratios, log_spread=float(np.max(np.abs(logs - median))), unit_m=float(math.exp(median)),
                valid=len(finite))


class InitializationJournal:
    """One JSON row per initialization attempt in <output>/initialization-attempts.jsonl (the [INIT] rows)."""

    def __init__(self, output_dir, name=INIT_JOURNAL_NAME):
        self.path = None if output_dir is None else Path(output_dir) / name
        self.rows = 0

    def write(self, **row):
        row = _finite_json(dict(schema='initialization_attempt_v1', index=self.rows, journal_monotonic_s=time.monotonic(), **row))
        if self.path is not None:
            with self.path.open('a') as stream:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        self.rows += 1
        return row


def init_row_text(row):
    f = lambda key, fmt='%.3f': (fmt % row[key]) if isinstance(row.get(key), (int, float)) else 'n/a'
    text = ('[INIT] attempt %d at keyframe time %.1f s (window kf %d..%d, %d keyframes): s2 %s s3 %s ratio %s, '
            'window residual %s (sim3 scale %s), chi2 %s -> %s, gravity %s deg, |v|max %s m/s, %s s: %s'
            % (row['attempt'], row['keyframe_time_s'], row['window_kf'][0], row['window_kf'][1], row['keyframes'],
               f('scale_stage2'), f('scale_stage3'), f('stage_ratio'), f('window_consistency'), f('window_sim3_scale'),
               f('chi2_before', '%.4g'), f('chi2_after', '%.4g'), f('gravity_deg_change', '%.2f'), f('max_speed_m_s', '%.2f'),
               f('wall_s', '%.2f'), row['decision'].upper()))
    if row.get('reasons'):
        text += ' (' + ', '.join(row['reasons']) + ')'
    if row.get('audit_decision') == 'rejected' and row['decision'] == 'accepted':
        text += ' [audit: would reject: ' + ', '.join(row.get('audit_reasons') or []) + ']'
    if row.get('status') in ('rejected', 'failed'):
        text += '; status %s, attempts %d' % (row['status'], row['attempts'])
        if row.get('next_attempt_after_s') is not None:
            text += ', next attempt after %.1f s' % row['next_attempt_after_s']
    return text


class TrackFrontend:
    def __init__(self, net, video, config, args, update_op=None):
        self.video = video

        if update_op is not None:
            self.update_op = update_op
        else:
            self.update_op = net.update
        
        self.graph = FactorGraph(video, self.update_op, max_factors=48)
        self.args = args
        # local optimization window
        self.t1 = 0

        self.delete_count = defaultdict(int)
        
        # frontent variables
        self.max_age = 25
        self.iters1 = 4
        self.iters2 = 2
        self.warmup = 10

        self.first_pure_tracking = config.get("first_pure_tracking", False)
        self.fast_after_imu = config.get('first_pure_tracking_after_imu', False)
        self.frontend_nms = config["frontend_nms"]
        self.keyframe_thresh = config["keyframe_thresh"]
        self.keep_kf_once_deleted = config.get("keep_kf_once_deleted", False)
        self.frontend_window = config["frontend_window"]
        self.frontend_thresh = config["frontend_thresh"]
        self.frontend_radius = config["frontend_radius"]
        self.video.mono_depth_alpha = config["mono_depth_alpha"]
        
        self.Tcb = args.Tcb
        self.init_bg = args.init_bg
        self.init_ba = args.init_ba
        self.init_g = args.init_g
        
        self.scale = 1
        self.imu_init_fix_scale = False  #should be False since IMU can provide metric scale
        self.imu_late_init_from = config["imu_late_init_from"]
        # Optional time trigger (ActiveBench): initialize the IMU at the first keyframe
        # at or after this sensor time, e.g. the end of a planned excitation takeoff,
        # instead of after a keyframe count that depends on scene depth and flow.
        self.imu_init_after_s = config.get("imu_init_after_s")
        if self.imu_init_after_s is not None:
            self.imu_init_after_s = float(self.imu_init_after_s)
            self.imu_late_init_from = 10**9
        # Optional (ActiveBench): first keyframe of the inertial initialization window. The
        # warmup bootstrap's first keyframes (mm-cm baselines) can come out with a compressed,
        # inconsistent vision-only scale; a single metric scale fitted over them is biased.
        # Keyframes before it keep their poses and receive the same metric rescale.
        self.imu_init_window_start = int(config.get("imu_init_window_start_kf") or 0)
        # Optional (ActiveBench, init_gate_v1): acceptance gate with rollback and re-arm; absent = today.
        self.init_gate = init_gate_settings(config)
        self.init_journal = InitializationJournal(getattr(args, 'output', None))
        self.video.initialization = initial_initialization_state(self.init_gate)
        # Optional (warmup_v1): visual warmup levers; absent = today's __initialize. warmup_keyframes is the
        # fixed warmup length (self.warmup moves when a warmup is redone), warmup_restart_kf the first
        # keyframe of the current warmup attempt.
        self.warmup_settings = warmup_settings(config)
        self.warmup_keyframes = self.warmup
        self.warmup_restart_kf = 0
        self.warmup_attempts = 0
        self.warmup_journal = InitializationJournal(getattr(args, 'output', None), WARMUP_JOURNAL_NAME)
        # Optional (seed_concentration_gate): 'none' (absent) = the unchanged cross-view
        # keyframe seed; 'v1' gates it on the concentration of its overlap ratios (module comment above).
        self.video.seed_concentration_gate = seed_concentration_gate_setting(config)
        if self.video.seed_concentration_gate != 'none' and getattr(self.video, 'disable_mono', False):
            raise ValueError('Tracking.frontend.seed_concentration_gate requires the monocular prior')

    def _initialization_state(self):
        state = getattr(self.video, 'initialization', None)
        if state is None:
            state = initial_initialization_state(getattr(self, 'init_gate', None))
            self.video.initialization = state
        return state

    def _initialization_deadline(self, kf_time, gate):
        """Before a (re-)armed attempt: past init_gate.deadline_s the status becomes 'failed' (vision-only)."""
        state = self._initialization_state()
        if gate['deadline_s'] is None or state['status'] not in ('pending', 'rejected') or kf_time < gate['deadline_s']:
            return False
        state.update(status='failed', next_attempt_after_s=None)
        self.imu_init_after_s = None
        self.imu_late_init_from = 10**9
        journal = getattr(self, 'init_journal', None)
        row = dict(attempt=state['attempts'], keyframe_time_s=float(kf_time), window_kf=[int(self.imu_init_window_start), int(self.t1 - 1)],
                   keyframes=int(self.t1 - self.imu_init_window_start), decision='deadline', reasons=['deadline'], status='failed',
                   attempts=state['attempts'], next_attempt_after_s=None, enforced=bool(gate['enforce']), thresholds=dict(gate))
        if journal is not None:
            row = journal.write(**row)
        print('[INIT] deadline %.1f s passed at keyframe time %.1f s without an accepted initialization: status failed after %d attempts'
              % (gate['deadline_s'], kf_time, state['attempts']), flush=True)
        state['last_attempt'] = row
        return True

    def _begin_initialization_attempt(self, t0, gate):
        state = self._initialization_state()
        state['attempts'] += 1
        kf_time = float(self.video.kf_stamps[self.t1 - 1])
        attempt = dict(attempt=state['attempts'], keyframe_time_s=kf_time, window_kf=[int(t0), int(self.t1 - 1)],
                       keyframes=int(self.t1 - t0), retained_keyframes=int(self.t1),
                       generation_before=int(self.video.dynamics_geometry_generation), started_monotonic_s=time.monotonic())
        if gate is not None:
            attempt['window_before'] = camera_centers(self.video.poses[t0:self.t1])
            attempt['scale_before'] = self.scale
            if gate['enforce']:
                attempt['snapshot'] = snapshot_initializer_state(self.video, self.t1)
        return attempt

    def _finish_initialization_attempt(self, attempt, gate, rejected_early=False):
        """Gate decision, rollback/re-arm or commit (IMU_initialized), journal row and [INIT] line."""
        video, t0, t1 = self.video, attempt['window_kf'][0], self.t1
        state = self._initialization_state()
        s2, s3 = attempt.get('scale_stage2'), attempt.get('scale_stage3')
        ratio = (s3 / s2) if (s2 is not None and s3 is not None and s2 > 0) else None
        stats = dict(scale_stage2=s2, scale_stage3=s3, stage_ratio=ratio,
                     stage_log_ratio=(math.log(ratio) if ratio is not None and ratio > 0 else None),
                     chi2_before=(attempt.get('stage2_exit') or {}).get('chi2'), chi2_after=(attempt.get('stage3_exit') or {}).get('chi2'),
                     chi2_edges_before=(attempt.get('stage2_exit') or {}).get('chi2_edges'),
                     chi2_edges_after=(attempt.get('stage3_exit') or {}).get('chi2_edges'),
                     position_residual_pre_m=(attempt.get('stage2_exit') or {}).get('position_rms_m'),
                     window_residual_pre=attempt.get('window_residual_pre'), window_select=attempt.get('window_select'),
                     window_consistency=None, window_sim3_scale=None, window_extent_m=None,
                     gravity_deg_change=None, gravity_stage3_updates_Rwg=False, finite_state=None, max_speed_m_s=None)
        if stats['chi2_before'] is not None and stats['chi2_after'] is not None and stats['chi2_before'] > 0:
            stats['chi2_ratio'] = stats['chi2_after'] / stats['chi2_before']
        edges = (attempt.get('stage3_exit') or {}).get('edges')
        stats['chi2_after_per_edge'] = (stats['chi2_after'] / edges) if (stats['chi2_after'] is not None and edges) else None
        # Scale trajectories of the two solved stages (diagnostic: convergence of the joint stage).
        trajectory3 = attempt.get('scale_trajectory_stage3') or []
        stats.update(scale_trajectory_stage2=attempt.get('scale_trajectory_stage2'), scale_trajectory_stage3=trajectory3 or None,
                     stage3_tail_log_ratio=(abs(math.log(trajectory3[-1] / trajectory3[-5])) if len(trajectory3) >= 5
                                            and trajectory3[-5] > 0 and trajectory3[-1] > 0 else None))
        audit_reasons = []
        # Window receipts (evaluation only; the scorer compares them with GT offline): the attempt's committed
        # window positions before any rollback, with the keyframes' source identities and times.
        after = camera_centers(video.poses[t0:t1])
        window = dict(window_source_indices=[int(video.kf_source_indices[i]) for i in range(t0, t1)],
                      window_times_s=[float(video.kf_stamps[i]) for i in range(t0, t1)],
                      window_positions_before=attempt['window_before'].tolist() if 'window_before' in attempt else None,
                      window_positions_after=after.tolist())
        if gate is None:
            accepted, reasons = True, []
        elif rejected_early:
            accepted, reasons = False, ['window_consistency_pre']
        else:
            scale_fit, residual, extent = sim3_consistency(attempt['window_before'], after)
            stats.update(window_consistency=residual, window_sim3_scale=scale_fit, window_extent_m=extent,
                         gravity_deg_change=gravity_angle_deg(attempt['Rwg_stage1'], video.Rwg, video.init_g),
                         finite_state=all(bool(torch.isfinite(getattr(video, name)[:t1]).all())
                                          for name in ('poses', 'disps', 'velos_w', 'biass_w')))
            speeds = torch.linalg.norm(video.velos_w[t0:t1].detach().to(torch.float64), dim=1)
            stats['max_speed_m_s'] = float(speeds.max()) if bool(torch.isfinite(speeds).all()) else math.nan
            accepted, reasons = init_gate_decision(gate, stats)
        enforced = gate is not None and bool(gate['enforce'])
        if gate is not None and not accepted and not enforced:
            audit_reasons, reasons = reasons, []
        rejected = gate is not None and not accepted and enforced
        if rejected:
            restore_initializer_state(video, attempt['snapshot'])
            self.scale = attempt['scale_before']
            if state['attempts'] >= gate['max_attempts']:
                state.update(status='failed', next_attempt_after_s=None)
                self.imu_init_after_s = None
            else:
                state.update(status='rejected', next_attempt_after_s=attempt['keyframe_time_s'] + gate['retry_min_s'])
                self.imu_init_after_s = state['next_attempt_after_s']
            self.imu_late_init_from = 10**9
        else:
            video.IMU_initialized = True
            state.update(status='accepted', next_attempt_after_s=None)
        gravity = (np.asarray(video.Rwg, dtype=np.float64) @ np.asarray(video.init_g, dtype=np.float64)).tolist() if video.Rwg is not None else None
        row = dict({k: attempt[k] for k in ('attempt', 'keyframe_time_s', 'window_kf', 'keyframes', 'retained_keyframes', 'generation_before')},
                   **stats, generation_after=int(video.dynamics_geometry_generation), gravity_world=gravity,
                   decision='rejected' if rejected else 'accepted', reasons=reasons, enforced=enforced, rejected_early=bool(rejected_early),
                   audit_decision=(None if gate is None else ('rejected' if (audit_reasons or rejected) else 'accepted')),
                   audit_reasons=audit_reasons or (reasons if rejected else []), status=state['status'], attempts=state['attempts'],
                   next_attempt_after_s=state['next_attempt_after_s'], thresholds=None if gate is None else dict(gate),
                   wall_s=time.monotonic() - attempt['started_monotonic_s'], **window)
        journal = getattr(self, 'init_journal', None)
        if journal is not None:
            row = journal.write(**row)
        else:
            row = _finite_json(row)
        print(init_row_text(row), flush=True)
        state['last_attempt'] = {k: v for k, v in row.items() if k not in INIT_ROW_BULK}
        return row

    
    def __graph_update(self, iters, t0=None, t1=None, use_inactive=False, use_mono=False, mode='inertial', disable_vision=False):
        if "initial_inertial" not in mode:
            for i in range(iters):
                self.graph.update(t0, t1, use_inactive=use_inactive, use_mono=use_mono, inertial=('inertial' in mode), tracking=('tracking' in mode), disable_vision=disable_vision)
        elif mode == "initial_inertial":
            import time
            begin_time = time.time()
            # print(self.t1)
            t0 = self.imu_init_window_start
            if not 0 <= t0 < self.t1 - 2:
                raise ValueError('imu_init_window_start_kf leaves no initialization window')
            gate = getattr(self, 'init_gate', None)
            attempt = self._begin_initialization_attempt(t0, gate)
            poses_cw = lietorch.SE3(self.video.poses[:self.t1][None])
            poses_bw = self.Tcb.inv() * poses_cw
            velos_w = self.video.velos_w[:self.t1].unsqueeze(0)
            biass_w = self.video.biass_w[:self.t1].unsqueeze(0)
            Rwg = self.video.Rwg
            fix_front = 0   # fix the velocity of the very first frame as zero vector
            mean_g = None

            Rwg_given = Rwg
            init_bias_scale = 1 # estimate bias during initialization, should be 1, unless debugging
            select = gate['window_select'] if gate is not None else None
            # Stages 1 and 2 on the window t0..t1; with window_select (P3) they run again on the trimmed
            # window when the inertial-only stage shows leading outlier edges (at most one trim).
            for selection_round in range(2 if select is not None else 1):
                Rwg = Rwg_given
                # step 1
                if Rwg is None:
                    Rwg = np.eye(3)
                    # print("="*100, "\nInitial gravity direction from frame '{}' to '{}'".format(t0, self.t1))
                    for itr in range(iters):
                        Rwg = InitializeGravityDirectionDynamic(t0, self.t1, poses_bw, velos_w, biass_w, self.video.preints, Rwg)
                    # print('- - gravity vector at Cam frame', Rwg @ self.init_g)
                    # print('- - R from g to camera', Rwg)
                attempt['Rwg_stage1'] = np.array(Rwg, copy=True)

                # step 2
                # print("="*100, "\nInitial velocity, bias, gdir and scale from frame '{}' to '{}'".format(t0, self.t1))
                scale = 1
                for _ in range(iters):
                    velos_w, biass_w, Rwg, scale = InitializeVeloBiasGdir(t0, self.t1, poses_bw, velos_w, biass_w, self.video.preints, Rwg, self.init_g, self.Tcb, mean_g, scale, self.imu_init_fix_scale, fix_front=fix_front, bias_scale=init_bias_scale)
                    attempt.setdefault('scale_trajectory_stage2', []).append(float(scale))
                self.video.velos_w[:self.t1] = velos_w[0]
                self.video.biass_w[:self.t1] = biass_w[0]
                self.video.reintegrate_all()
                attempt['scale_stage2'] = float(scale)
                if gate is None:
                    break
                # Inertial residuals at the joint stage's entry state (the same preintegrations it solves with).
                attempt['stage2_exit'] = preint_window_residuals(t0, self.t1, poses_bw, velos_w, biass_w, self.video.preints, Rwg, scale)
                if select is None or selection_round == 1:
                    break
                drop, median = leading_outlier_drop(attempt['stage2_exit']['chi2_edges'], select)
                room = (self.t1 - t0) - select['min_window_kf']
                applied = max(0, min(drop, room))
                attempt['window_select'] = dict(policy='window_select_v1', t0_before=int(t0), t0_after=int(t0 + applied),
                    outlier_drop=int(drop), applied_drop=int(applied), room=int(room), chi2_median=median,
                    chi2_edges_round0=list(attempt['stage2_exit']['chi2_edges']), scale_stage2_round0=float(scale),
                    **{k: select[k] for k in WINDOW_SELECT_DEFAULTS})
                if applied == 0:
                    break
                # Trim: the dropped keyframes join the fixed prefix (rescaled, not optimized, as keyframes
                # before the window always were); the window receipts and the gate's Sim(3) check follow.
                t0 += applied
                attempt['window_kf'] = [int(t0), int(self.t1 - 1)]
                attempt['keyframes'] = int(self.t1 - t0)
                attempt['window_before'] = attempt['window_before'][applied:]
                snapshot = attempt.get('snapshot')
                if snapshot is not None:
                    # Re-solve from the pre-attempt velocities/biases of the trimmed window, not from the
                    # rejected first round's solution.
                    velos_w = snapshot['arrays']['velos_w'].clone().unsqueeze(0)
                    biass_w = snapshot['arrays']['biass_w'].clone().unsqueeze(0)
                    self.video.velos_w[:self.t1] = velos_w[0]
                    self.video.biass_w[:self.t1] = biass_w[0]
                    self.video.reintegrate_all()
                print('[INIT] window_select_v1: %d leading keyframes with outlier inertial edges (chi2 median %.4g): window %d..%d -> %d..%d'
                      % (applied, median, t0 - applied, self.t1 - 1, t0, self.t1 - 1), flush=True)
            if gate is not None:
                if attempt['stage2_exit']['position_rms_m'] is not None:
                    before = attempt['window_before']
                    extent = float(torch.linalg.norm(before.max(0).values - before.min(0).values)) * float(scale)
                    attempt['window_residual_pre'] = attempt['stage2_exit']['position_rms_m'] / extent if extent > 0 else math.inf
                # Early rejection (enforced gate only): the window cannot be explained by one scale before
                # the joint solve; audit mode records the statistic and lets the joint stage run.
                if (gate['enforce'] and gate['max_window_residual_pre'] is not None
                        and not (attempt.get('window_residual_pre', math.inf) <= gate['max_window_residual_pre'])):
                    self._finish_initialization_attempt(attempt, gate, rejected_early=True)
                    return
            # print('- - mean bias', list(torch.mean(biass_w, dim=1).cpu().numpy()))
            # print('- - R from g to world', Rwg)
            # print('- - Bias at Imu frame', biass_w[0, 0, 3:])
            # print('- - scale', scale)
            # for i in range(0, self.t1):
            #     print('- - - velo', i, list(self.video.velos_w[i].cpu().numpy()))
            #     print('- - - bias', i, list(self.video.biass_w[i].cpu().numpy()))

            # step 3
            disps = self.video.disps[:self.t1][None]
            intrs = self.video.intrinsics[:self.t1][None]
            # print("="*100, "\nInitial full inertial BA from frame '{}' to '{}'".format(t0, self.t1))
            
            newgraph = FactorGraph(self.video, self.graph.update_op, corr_impl="alt", max_factors=1000)
            newgraph.add_proximity_factors(t0, t0, rad=2, nms=2, thresh=self.frontend_thresh, remove=False)
            
            for itr in range(iters):
                t0, target, weight, eta, ii, jj, opt_ii, upmask = newgraph.get_network_update_full_graph(t0=t0)
                
                for _ in range(2):
                    dynamic_weight = weight
                    if self.video.dynamics:
                        self.video.update_dynamics((self.Tcb * poses_bw).data[0].contiguous(), disps[0].contiguous(), intrs[0, 0].contiguous(), ii, jj, phase='inertial_initializer_before_solve')
                        dynamic_weight = self.video.dynamics.weight_edges(weight, ii)
                    H, E, C, v, w, chi2, chi2R = BA_prepare(target, dynamic_weight, eta, poses_bw, disps, intrs[:,:,:], ii, jj, self.video.Tcb, fixedp=0, D=15, t0=t0, t1=self.t1)
                    # print("- - Chi2 error re-proj raw/robust: {:.4f} {:.4f}".format((chi2).item(), (chi2R).item()))
                    # print(H.shape, E.shape, C.shape, v.shape, w.shape)
                    poses_bw, velos_w, biass_w, disps, _, _, scale = InitializeFullInertialBA(t0, self.t1, poses_bw, velos_w, biass_w, disps, None, None,
                                                                                                ii, self.video.preints, Rwg, scale, H, E, C, v, w, imu_init_fix_scale=self.imu_init_fix_scale, fix_front=15, bias_scale=init_bias_scale)
                    poses_cw = self.Tcb * poses_bw
                    attempt.setdefault('scale_trajectory_stage3', []).append(float(scale))
                # must update each iter
                self.video.poses[:self.t1] = poses_cw.data[0]
                self.video.disps[:self.t1] = disps[0]
            if gate is not None:
                attempt['stage3_exit'] = preint_window_residuals(t0, self.t1, poses_bw, velos_w, biass_w, self.video.preints, Rwg, scale)
            
            self.video.upsample(torch.unique(opt_ii), upmask) # upsample the disp, using upmask
            self.video.velos_w[:self.t1] = velos_w[0]
            self.video.biass_w[:self.t1] = biass_w[0]

            # Ablation: compute and fix mean bias after initialization
            if self.video.fix_bias_after_init:
                mean_bias = torch.mean(self.video.biass_w[:self.t1], dim=0)
                self.video.fixed_mean_bias = mean_bias.clone()
                self.video.biass_w[:self.t1] = mean_bias  # Set all keyframes to mean bias
                # print('- - ABLATION: Fixed all biases to mean:', mean_bias.cpu().numpy())

            self.video.reintegrate_all()
            self.video.Rwg = Rwg
            self.video.dynamics_geometry_generation += 1
            # print('- - scale', scale)
            if not self.imu_init_fix_scale: # 
                self.scale = scale
                self.video.rescale(scale, self.t1)

            self.video.dirty[:self.t1] = True

            # debug output
            # for i in range(0, self.t1):
            #     print('- - - velo', i, list(self.video.velos_w[i].cpu().numpy()))
            #     print('- - - bias', i, list(self.video.biass_w[i].cpu().numpy()))
            # print('- - mean bias', list(torch.mean(self.video.biass_w[:self.t1], dim=0).cpu().numpy()))
            # print("- - gravity direction", Rwg)
            # print("- - initialization finished!!!!")
            # end_time = time.time()
            # print(f"IMU Initialization time: {end_time - begin_time} seconds")
            attempt['scale_stage3'] = float(scale)
            # Gate (init_gate_v1): commit sets IMU_initialized exactly as before; a rejection restores the snapshot.
            self._finish_initialization_attempt(attempt, gate)
        else:
            raise ValueError(f"Invalid mode: {mode}")
   
    def __update(self, is_last, *, first_phase_commit=None):
        """ add edges, perform update """
        post_metric.note_frontend(self.video, 'regular_update')
        imu_was_initialized = self.video.IMU_initialized
        if first_phase_commit is not None:
            phase_entry = dict(metric_initialized_at_entry=imu_was_initialized,
                gauge_generation_at_entry=self.video.dynamics_geometry_generation,
                phase_entered_monotonic_s=time.monotonic())

        self.t1 += 1
        gate = getattr(self, 'init_gate', None)
        if gate is not None and not imu_was_initialized and self.imu_init_after_s is not None:
            self._initialization_deadline(float(self.video.kf_stamps[self.t1 - 1]), gate)
        if (self.imu_init_after_s is not None and not imu_was_initialized
                and self.t1 > max(self.warmup, self.imu_init_window_start + getattr(self, 'warmup_keyframes', self.warmup))
                and self.imu_late_init_from > self.t1
                and float(self.video.kf_stamps[self.t1 - 1]) >= self.imu_init_after_s):
            self.imu_late_init_from = self.t1
        seed_current_metric_disparity(self.video, self.args, self.t1 - 1)

        if self.graph.corr is not None:
            self.graph.rm_factors(self.graph.age > self.max_age, store=True)

        self.graph.add_proximity_factors(self.t1-5, max(self.t1-self.frontend_window, 0), 
            rad=self.frontend_radius, nms=self.frontend_nms, thresh=self.frontend_thresh, remove=True)

        self.video.dscales[self.t1-1] = prior_scale(self.video.disps[self.t1-1], self.video.disps_prior[self.t1-1])
        
        
        for itr in post_metric.phase_indices(self.video, 'first', self.iters1):
            post_metric_before = post_metric.regular_before(self.video)
            requested_use_mono = itr > 1
            use_mono = post_metric.regular_use_mono(self.video, requested_use_mono)
            # tracking here is for speed(reduce computational cost)
            if self.first_pure_tracking or (self.fast_after_imu and self.video.IMU_initialized):
                suffix='_tracking'
            else:
                suffix=''
            if self.t1 > self.imu_late_init_from:
                self.__graph_update(1, None, None, use_inactive=True, use_mono=use_mono, mode='inertial'+suffix, disable_vision=False)
            else:
                # vision_only_tracking just to save computational cost, also fine to use vision_only
                self.__graph_update(1, None, None, use_inactive=True, use_mono=use_mono, mode='vision_only_tracking')
                self.__graph_update(1, None, None, use_inactive=True, use_mono=use_mono, mode='vision_only'+suffix)
            post_metric.record_regular(self.video, 'first', itr,
                ['inertial'+suffix] if self.t1 > self.imu_late_init_from else ['vision_only_tracking', 'vision_only'+suffix],
                use_mono, post_metric_before, requested_use_mono=requested_use_mono)

        if first_phase_commit is not None and imu_was_initialized:
            first_phase_commit(dict(phase_entry,
                phase_completed_monotonic_s=time.monotonic()))

        d = self.video.distance([self.t1-3], [self.t1-2], bidirectional=True)
        
        already_skip = (self.keep_kf_once_deleted and self.delete_count[self.t1-2] > 0)
        dT = (self.video.kf_stamps[self.video.counter.value-1] - self.video.kf_stamps[self.video.counter.value-3])
        d_covis = self.video.distance_covis([self.t1-2])
        covis_thresh = 0.1
        criteria =  d.item() < self.keyframe_thresh and d_covis.item() < covis_thresh and (dT < 3) and not already_skip
        native_cull = criteria
        temporal = getattr(self.video, 'motion_admission_temporal', None)
        criteria = preserve_temporal_coverage(criteria, temporal, dT)
        if temporal is not None and temporal.get('preserve_coverage', False) and temporal['active']:
            slots = (self.t1-3, self.t1-2, self.t1-1)
            self.video.keyframe_coverage = dict(
                policy='post_metric_retained_interval_v1',
                source_indices=[self.video.kf_source_indices[slot] for slot in slots],
                source_times_s=[float(self.video.kf_stamps[slot]) for slot in slots],
                resulting_gap_s=float(dT), effective_gap_threshold_s=float(temporal['effective_gap_threshold_s']),
                native_cull=bool(native_cull), coverage_prevented_cull=bool(native_cull and not criteria),
                culled=bool(criteria), admission_input_source_index=temporal['input_source_index'])
        post_metric.note_culling(self.video, bool(criteria))
        # Usually frame distance and covisibility should be similar true or false
        
        
        if criteria:
            # if criteria is True then keyframe should be removed
            self.graph.rm_keyframe(self.t1 - 2)
            self.delete_count[self.t1-2] += 1
            with self.video.get_lock():
                self.video.counter.value -= 1
                self.t1 -= 1
            update_idx = []
        else:
            if self.t1 > self.imu_late_init_from:
                for itr in post_metric.phase_indices(self.video, 'second', self.iters2):
                    post_metric_before = post_metric.regular_before(self.video)
                    requested_use_mono = post_metric.terminal_use_mono(self.video, self.args, itr)
                    use_mono = post_metric.regular_use_mono(self.video, requested_use_mono)
                    self.__graph_update(1, None, None, use_inactive=True, use_mono=use_mono, mode="inertial", disable_vision=False)
                    post_metric.record_regular(self.video, 'second', itr, ['inertial'], use_mono, post_metric_before,
                                               requested_use_mono=requested_use_mono)
            else:
                for itr in post_metric.phase_indices(self.video, 'second', self.iters2):
                    post_metric_before = post_metric.regular_before(self.video)
                    self.__graph_update(1, None, None, use_inactive=True, mode="vision_only")
                    post_metric.record_regular(self.video, 'second', itr, ['vision_only'], False, post_metric_before, requested_use_mono=False)

            if self.t1 == self.imu_late_init_from:
                post_metric.note_initializer(self.video, 'inertial_initialization')
                self.__graph_update(5, None, None, use_inactive=True, mode="vision_only")
                print()
                print("[INFO] Begin IMU Initialization...")
                self.__graph_update(8, t0=1, t1=None, use_inactive=True, mode="initial_inertial")
                

            # Exclude the newest keyframe from mapping indices — its pose/depth are still being optimized
            # and may be unstable. Exception: if this is the last keyframe, include it anyway (and with
            # Mapping.seed_newest_keyframe, whose MoGe surface depth does not wait for the refinement).
            if is_last or getattr(self.video, 'seed_newest_keyframe', False):
                update_idx = torch.arange(self.graph.ii.min(), self.t1, device='cuda')
            else:
                update_idx = torch.arange(self.graph.ii.min(), self.t1-1, device='cuda')

        # set pose/disps/velos_w/biass_w for next iteration
        self.video.poses[self.t1] = self.video.poses[self.t1-1]
        # The next keyframe's flat input seed; seed_current_metric_disparity aligns it, and with seed_concentration_gate
        # v1 a keyframe the seed does not align starts from its prior x the reference scale instead (once one exists).
        self.video.disps[self.t1] = self.video.disps[self.t1-1].mean()
        self.video.velos_w[self.t1] = self.video.velos_w[self.t1-1]
        # Ablation: use fixed mean bias for new keyframes if enabled
        if self.video.fix_bias_after_init and self.video.fixed_mean_bias is not None:
            self.video.biass_w[self.t1] = self.video.fixed_mean_bias
        else:
            self.video.biass_w[self.t1] = self.video.biass_w[self.t1-1]
        
        # update visualization
        self.video.dirty[self.graph.ii.min():self.t1] = True
        
        # Only the initialization transition resets the map. Rejected later
        # candidates can leave t1 == imu_late_init_from for several updates.
        if not imu_was_initialized and self.video.IMU_initialized:
            update_idx = torch.arange(0, self.t1-1, device='cuda')
            self.video.dirty[0:self.t1] = True
            if hasattr(self.video, 'gs') and self.video.gs is not None:
                self.video.gs.remove_all_gaussians()
        return update_idx
    
    def __initialize(self):
        """ initialize the SLAM system """

        self.t1 = self.video.counter.value
        settings = getattr(self, 'warmup_settings', None)
        k0 = int(getattr(self, 'warmup_restart_kf', 0))   # 0 today; the restart keyframe of a redone warmup
        self.warmup_attempts = getattr(self, 'warmup_attempts', 0) + 1
        started = time.monotonic()
        if settings is not None and settings['prior_init']:
            # warmup_v1 prior_init: structure from the metric prior where it is valid (dscales 1), else as today.
            for i in range(k0, self.t1):
                prior = self.video.disps_prior[i]
                valid = torch.isfinite(prior) & (prior > 0)
                if valid.float().mean() > .5:
                    self.video.disps[i] = torch.where(valid, prior, prior[valid].median())
                    self.video.dscales[i] = 1.
        mono_from = settings['mono_from_iter'] if settings is not None else None

        # initial optimization
        self.graph.add_neighborhood_factors(k0, self.t1, r=3)
        for itr in range(8):
            self.__graph_update(1, k0 + 1, use_inactive=True, use_mono=(mono_from is not None and itr >= mono_from), mode="vision_only")

        # refine optimization
        self.graph.add_proximity_factors(k0, k0, rad=2, nms=2, thresh=self.frontend_thresh, remove=False)
        if not (settings is not None and settings['prior_init']):
            for i in range(k0, self.t1):
                self.video.dscales[i] = prior_scale(self.video.disps[i], self.video.disps_prior[i])
        for itr in range(8):
            self.__graph_update(1, k0 + 1, use_inactive=True, use_mono=itr>2, mode="vision_only")


        self.graph.add_proximity_factors(k0, k0, rad=2, nms=2, thresh=self.frontend_thresh, remove=False)
        for itr in range(8):
            self.__graph_update(1, k0 + 1, use_inactive=True, use_mono=itr>2, mode="vision_only")

        # useful for e.g. fastlivo
        if settings is not None and settings['normalize'] == 'keep':
            self.video.normalize(enforce_scale=1.)
        else:
            self.video.normalize()

        # warmup_v1 receipts and self-check (GT-free): vision/prior consistency of the committed warmup.
        stats = warmup_statistics(self.video.disps[k0:self.t1], self.video.disps_prior[k0:self.t1])
        check = settings['check'] if settings is not None else None
        decision, reasons = 'committed', []
        if check is not None:
            if stats['log_spread'] is None:
                reasons.append('prior_support')
            else:
                if stats['log_spread'] > check['max_log_spread']:
                    reasons.append('ratio_spread')
                unit = stats['unit_m'] if settings['normalize'] == 'mean_depth' else 1. / stats['unit_m']
                if unit > check['max_unit_m']:
                    reasons.append('unit')
            if reasons and self.warmup_attempts <= check['max_retries']:
                decision = 'redo'
            elif reasons:
                decision = 'committed_after_retries'
        row = dict(attempt=self.warmup_attempts, first_kf=k0, last_kf=self.t1 - 1, keyframes=self.t1 - k0,
                   keyframe_times_s=[float(self.video.kf_stamps[i]) for i in range(k0, self.t1)],
                   prior_init=bool(settings is not None and settings['prior_init']), mono_from_iter=mono_from,
                   normalize=(settings['normalize'] if settings is not None else 'mean_depth'),
                   ratio_log_spread=stats['log_spread'], unit_m=stats['unit_m'], ratios=stats['ratios'],
                   prior_valid_keyframes=stats['valid'], decision=decision, reasons=reasons, check=check,
                   wall_s=time.monotonic() - started)
        journal = getattr(self, 'warmup_journal', None)
        if journal is not None:
            journal.write(**row)
        print('[WARMUP] attempt %d keyframes %d..%d: ratio log-spread %s, unit %s m: %s%s' % (
            row['attempt'], k0, self.t1 - 1, 'n/a' if stats['log_spread'] is None else '%.3f' % stats['log_spread'],
            'n/a' if stats['unit_m'] is None else '%.2f' % stats['unit_m'], decision.upper(),
            (' (' + ', '.join(reasons) + ')') if reasons else ''), flush=True)
        if decision == 'redo':
            # Discard this warmup: its factors go, its keyframes keep their poses as a frozen prefix, the next
            # warmup starts at the current keyframe count and the IMU window can only start after it.
            self.graph.rm_factors(self.graph.ii >= 0, store=False)
            self.warmup_restart_kf = self.t1
            self.warmup = self.t1 + check['retry_keyframes']
            self.imu_init_window_start = max(self.imu_init_window_start, self.t1)
            self.video.dirty[k0:self.t1] = True
            return torch.arange(0, device='cuda')

        # initialization complete
        self.video.is_initialized = True
        self.video.poses[self.t1] = self.video.poses[self.t1-1].clone()
        self.video.disps[self.t1] = self.video.disps[self.t1-4:self.t1].mean()
        self.video.velos_w[self.t1] = self.video.velos_w[self.t1-1]
        self.video.biass_w[self.t1] = self.video.biass_w[self.t1-1]
        
        with self.video.get_lock():
            self.video.dirty[:self.t1] = True
        self.graph.rm_factors(self.graph.ii < self.t1-4, store=True)
        return torch.arange(self.t1-1, device='cuda')

    def __call__(self, is_last, *, first_phase_commit=None):
        """ main update """
        post_metric.note_frontend(self.video, 'no_frontend_update')
        self.to_update = []

        # do initialization
        if not self.video.is_initialized and self.video.counter.value == self.warmup:
            post_metric.note_frontend(self.video, 'visual_initialization')
            post_metric.note_initializer(self.video, 'visual_initialization')
            self.to_update = self.__initialize()
            
        # do update
        elif self.video.is_initialized and self.t1 < self.video.counter.value:
            if first_phase_commit is None:
                self.to_update = self.__update(is_last)
            else:
                self.to_update = self.__update(is_last, first_phase_commit=first_phase_commit)
        
        return self.to_update
