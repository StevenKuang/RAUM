# Initialization acceptance gate v1 (init_gate_v1)

Python-level, opt-in edits of guarded fork sources for the 2026-11-04 initialization robustness round
(an initialization study on apartment_1). Like
`bounded_gba_v1`, these are direct edits of the maintained fork files, declared as the Python source variant
`native_init_gate_v9` (inherits `native_bounded_gba_v8`) in
`src/raum/native/abi312_v1/source_mapping.json`; the ABI312 manifest pins the new identities (receipt
the receipt next to this file). No compiled extension, header, build, `native_variants/` content or guard function changed;
nothing was rebuilt. `geom/ba.py`, `depth_video.py` and the initializer linearization policy are untouched.

## Default behaviour unchanged

`Tracking.frontend.init_gate` is absent from every inherited fork config (`config/*.yaml`); then
`init_gate_settings()` returns `None`, the three initializer stages run as before, no snapshot, check,
journal row or re-arm happens and `IMU_initialized` is set at the same point of the same call
(`tests/raum/test_init_gate.py`). The only additive change with the key absent: `video.initialization`
(status `pending` -> `accepted`, `attempts` 1) and the `initialization` field in the joint-state manifests.
`configs/working_native.yaml` enables the gate with the PLAN defaults (`enforce: true`).

## Mechanism (track_frontend.py)

Before stage 1, `_begin_initialization_attempt` records the window keyframes' camera centres (vision-only)
and, with `enforce: true`, `snapshot_initializer_state`: `poses/disps/disps_up/dscales/velos_w/biass_w[:t1]`
(clones), the preintegration dict, `Rwg`, `fixed_mean_bias`, `IMU_initialized`, the dynamic-uncertainty
arrays and `pgobuf` relative poses/covariances. The three stages (gravity-only, inertial-only, joint
`InitializeFullInertialBA`) are unchanged. After stage 2 (and `reintegrate_all`) and after stage 3,
`preint_window_residuals` evaluates the inertial residuals of the window edges at that state with the
integrators' own `compute_error`/`info` (chi2 = 1e-5 e^T I e per edge, as `get_preint_factors`), without the
Jacobian assembly or the linearization-policy call counter. After the unchanged commit sequence
(upsample, `reintegrate_all`, `Rwg`, `rescale`), `_finish_initialization_attempt` computes:

- `stage_log_ratio = log(scale_stage3 / scale_stage2)`, rejected when `|.| > max_stage_log_ratio` (log 1.10);
- `window_consistency`: Umeyama Sim(3) fit of the pre-attempt window centres to the post-attempt (rescaled)
  centres, RMS residual relative to the post-attempt extent, rejected when `> max_window_residual` (0.03);
- `chi2_before/after`: inertial chi2 at the joint stage's entry and exit, rejected unless
  `after < before * max_chi2_ratio` (1.0) and finite;
- `gravity_deg_change`: angle between the gravity-only stage's and the committed `Rwg` gravity (stage 3 does
  not update `Rwg`; the PLAN's "stage 2 vs stage 3" change is 0 by construction), rejected `> max_gravity_deg`;
- finiteness of poses/disparities/velocities/biases and `max_speed_m_s` over the window (after the rescale);
- optional `max_window_residual_pre` (default null): RMS position residual of the inertial-only stage / scaled
  window extent; with `enforce: true` it rejects before the joint stage (audit mode only records it).

Rejection restores the snapshot (bit-exact; integrators re-biased), keeps `IMU_initialized` False, leaves the
monotone gauge counters as they are and re-arms the time trigger (`imu_init_after_s = keyframe time +
retry_min_s`, `imu_late_init_from = 10**9`); after `max_attempts` rejections or past `deadline_s` the status is
`failed` and the trigger is disarmed (vision-only tracking, never metric). `enforce: false` (audit) computes and
journals the checks (`audit_decision`, `audit_reasons`) and commits exactly as today.

Publication: `video.initialization` = `{status, attempts, last_attempt, next_attempt_after_s, gate}`;
`activebench_worker.initialization_metadata` puts the four contract keys into every completed-state manifest
(`accepted` iff `metric_initialized`), `activebench_joint_state.validate_initialization` checks the field when
present. Journal `<native output>/initialization-attempts.jsonl` (`initialization_attempt_v1`, one row per
attempt or deadline) and `[INIT]` stdout rows. The existing initialization-boundaries receipts, scale records
and metric proofs are unchanged (the gate adds no `get_preint_factors` call).

## Scope and limits

Experiment qualification only. The gate does not change the initializer's numerics on acceptance; a rejected
attempt costs its wall time plus the retry wait. The window start stays the fixed keyframe 14 (P3 window
selection and the P2 retry stroke are separate work). Original upstream source and license provenance
remain in the maintained fork.

## window_select_v1 (P3, same variant, receipt provenance-update-init04.json)

After the inertial-only stage, `leading_outlier_drop` reads the per-edge inertial chi2 of the window
(`preint_window_residuals`): leading keyframes whose edges exceed `outlier_factor` (3) x the window median,
within the first `max_drop_kf` (8) edges and up to the last such edge, are dropped from the window (they join
the fixed, rescaled-only prefix as keyframes before the window always did), keeping at least `min_window_kf`
(16) keyframes; the gravity-only and inertial-only stages are then re-solved once on the trimmed window from
the pre-attempt velocities/biases, and the joint stage, the gate checks and the receipts use the trimmed
window. `init_gate.window_select: null` (the default of the settings) = no selection; configs/working_native.yaml
enables it. Basis: the failed apartment_1 D0 attempts (flight initrobust-apartment_1-d0-300-01) have chi2
0.08/0.54/0.33/0.05/0.06/0.02/0.09 on the first seven edges against a window median of 0.006 (the bootstrap
compression not healed at keyframes 14-20), while every good window of the 90
replays has no edge above 3x its median, so nothing is dropped there. Attempt rows carry `window_select`
{t0_before, t0_after, outlier_drop, applied_drop, room, chi2_median, chi2_edges_round0, scale_stage2_round0}.

## warmup_v1 (visual warmup levers, same variant, receipts provenance-update-init05.json and init06.json)

`Tracking.frontend.warmup` (absent = today's `__initialize`): `prior_init` starts every warmup keyframe's disparity
from the MoGe-2 metric prior where >= 50 % of it is valid (dscales 1; otherwise as today), `mono_from_iter` lets
the JDSA term into the first 8-iteration block (today: never; the later blocks keep iteration > 2), `normalize`
'keep' calls `normalize(enforce_scale=1)` instead of the mean-depth-1 m rescale, and `check` (off by default) is a
GT-free self-check (per-keyframe vision/prior ratio log-spread and implied unit) whose failing warmup is redone
on the next `retry_keyframes` keyframes (the discarded keyframes keep their poses as a frozen prefix, the IMU
window starts after them). Every warmup writes a row to `<output>/warmup-attempts.jsonl` and a `[WARMUP]` line
in all arms (the statistics are computed regardless of the settings). Basis: warmup_analysis.py over 95 replays
(the apartment_1 D0 warmup converges 7-10x compressed deterministically from the uniform-1 start);
replay_warmup.sh (W1 prior-first fixes it, W2 check+redo harms first-keyframe-aligned error, W3 = W1).
configs/working_native.yaml enables prior_init / mono_from_iter 0 / normalize keep.
