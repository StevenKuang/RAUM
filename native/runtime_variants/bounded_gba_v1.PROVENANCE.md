# Bounded global-BA variants v1 (bounded_gba_v1)

Python-level, opt-in edits of four guarded fork sources for the 2026-11-03 GBA study
(a study of four variants, V1-V4). Unlike
`proximity_cpu_v1/v2`, which derive a variant by AST from the stock source, these are direct edits of
the maintained fork files; they are declared as the Python source variant `native_bounded_gba_v8`
(inherits `native_postmetric_imu_factor_v7`) in `src/raum/native/abi312_v1/source_mapping.json`,
and the ABI312 manifest pins the new identities (receipt
the receipt next to this file). No compiled extension, header, build, `native_variants/` content or guard
function changed; nothing was rebuilt.

## Default behaviour unchanged

Every new key is absent from `configs/working_native.yaml` and the inherited fork configs. With the keys
absent `bounded_gba_settings()` returns `None`, no pass object, trigger, detector or journal row is
created, `update_pgba(se3=False)` and `TrackBackend(radius=None, nms=None)` take the stock arguments, and
the synchronous PGBA cap is off (`tests/raum/test_bounded_gba.py`). Additive diagnostics with those
defaults: the existing `[GBA]` row now also records its wall in the journal, and the `[PGBA]` row carries
a wall measurement; neither changes numerics.

## Edited sources, functions and keys

- `estimator/track_backend.py`: `TrackBackend.__call__(..., radius=None, nms=None)` (per-pass thinning
  override, stock defaults) and `last_pass` (keyframes/edges of the last graph). New module-level
  `bounded_gba_settings`, `pass_config`, `PassTrigger` (timer | lc_queue pacing in keyframe time),
  `PassJournal` (`<output>/bounded_gba.jsonl`, one row per pass), `pose_change`, `windowed_bounds`,
  `WindowedBackend` (V2: `add_proximity_factors(t0=max(first+1, n-W), t1=first, backend=True)` then
  `update_lowmem(t0, steps, inertial=True)`, keyframes < t0 fixed), `stored_edges` and
  `StoredFlowResolver` (V4: `video.inertial_ba` over all `*_inac` + active frontend edges, deduplicated,
  no GRU update, keyframes <= first fixed).
- `estimator/factor_graph.py`: `FactorGraph.update_pgba(..., se3=False)` passes `se3` to
  `DepthVideo.cuda_pgba` (which already zeroes the Sim(3) scale rows under `se3=True`).
- `estimator/pgo_buffer.py`: `PGOBuffer.__init__` reads `Tracking.pgba.se3` (Boolean, default False);
  `_pgba` calls `update_pgba(t0, t1, se3=self.se3)`.
- `estimator/estimator.py`: constructor parses the settings and builds the passes, triggers, the optional
  standalone loop-candidate detector (a `PGOBuffer` that is never `video.pgobuf`, so
  `rm_factors(store=True)` keeps its stock behaviour, and never solves) and the journal;
  `_periodic_global_ba` gains the lc_queue gate, the nms/radius overrides and a journal row;
  `_bounded_gba_passes`/`_run_bounded_pass` run V2/V4 at the top of `track()` (owner thread, before
  the frontend, like the periodic GBA; non-finite results are restored and journaled as rejected);
  `track()` notes loop-candidate events after `spin_once` (synchronous PGBA) or from the standalone
  detector; the synchronous PGBA block gains `Tracking.pgba.min_interval_s` and a `[PGBA]` journal row.

Config keys (all under `Tracking`; defaults listed are the values used when the mapping is given):
`pgba.se3: false`; `pgba.min_interval_s: null`; `pgba.max_move_m: null` (2026-11-04: a synchronous
PGBA run moving any keyframe by more than this many metres is reverted through the existing
max_scale_ratio snapshot/restore path and journaled with `rejected_reason`); `backend.windowed_gba: {window_kf: 40, steps: 3,
trigger: lc_queue, min_interval_s: 20}`; `backend.periodic_global_ba_trigger: timer`,
`backend.periodic_global_ba_nms`/`_radius: null` (require `periodic_global_ba_s`);
`backend.stored_flow_resolve: {steps: 2, trigger: lc_queue, min_interval_s: 20}`. Unknown keys inside
the pass mappings, non-Boolean `se3`, `se3`/`min_interval_s` without a PGBA mode, and periodic options
without a period are rejected at construction.

## Scope and limits

Experiment qualification only; not promotion into the default recipe. The passes rewrite keyframe poses
without bumping the gauge generation (counted in `bounded_gba_pose_revisions`); the planner's handling of
such revisions is a declared limitation of the study. `add_proximity_factors` is stock, including its
neighbourhood-edge indexing when `t1 > 0`. Original upstream source and license provenance remain in
the maintained fork.
