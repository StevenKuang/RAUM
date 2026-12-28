# Native throughput v1 (throughput_v1)

Python-level edits of guarded fork sources for continuous motion (the native owner
thread's late-run throughput, ~1.3 tracked frames per second on mp3d, bounds both the stationary default and
continuous motion). Declared as the Python source variant `native_throughput_v10` (inherits `native_init_gate_v9`)
in `src/raum/native/abi312_v1/source_mapping.json`; the ABI312 manifest pins the new identities (receipt
the receipt next to this file). No compiled extension, header, build, `native_variants/` content or guard function changed;
nothing was rebuilt. Neither edited file is pinned by the inertial/terminal workers' NATIVE_SOURCES chain.

## activebench_latest_policy.py (held source): same results, less work

`LatestSelection.choose` evaluated `tracked | self.skipped` inside two per-frame comprehensions over the whole
bounded RGB inventory, i.e. one set union per frame per batch (3000 x 3000 late in a run; py-spy: ~3.1 s per
minute on the native owner thread in minute 4-5 of an mp3d flight). The union is now built once per batch
(`excluded`, and `excluded | selected indices` for the skip list). Selected and skipped frames, reasons and
ledgers are identical: tests/raum/test_native_throughput.py runs the source-before bytes and the edited module
on the same random histories and compares every output.

## estimator/depth_video.py (local source): Dynamics.update_policy

`cuda_ba` and `inertial_ba` ran the dynamic-uncertainty fit (`update_dynamics` -> `raum_dynamics.step` plus the
diagnostic journal) after every BA iteration (two per call; py-spy: 3.6-4.4 s per minute, the largest estimator
cost after the frontend). `dynamics_fit_iterations(itrs)` returns the iterations after which the fit runs:
`every_iteration` (default; the key absent in every inherited fork config: unchanged behaviour, same call
sequence) or `last_iteration` (opt-in: the fit runs once per BA call, after its last iteration, so the iterations
of one call share the weights of the previous fit). Unknown values raise. The fit itself, its inputs and the BA
solver are untouched; `update_dynamics=False` and `motion_only` keep their meaning.

## activebench_worker.py (held) and activebench_post_metric.py (local): Publication.per_batch

`_ingest_impl` published one joint state after every tracked frame of a batch; the host receives the whole
batch's publications in one reply and plans on the newest, so the earlier ones of a batch were superseded
entries that still paid the full publication path (~21 s per minute of the native owner thread late in an mp3d
run, two tracked frames per bounded-catch-up batch). Under `Publication.per_batch last_selected_v1` (opt-in; the
key absent = `every_tracked_frame`, unchanged) only the batch's last selected frame publishes; skipped frames are
still tracked, their frontend pose commits still flow, and the selection ledger lists them
(`publications_skipped`). The completed-state postmetric schedule requires every track to start from the state of
a committed publication (`prior committed/native entry state differs`; the first attempt, receipt tp02, failed at
the first skipped publication and was reverted in tp03). `CompletedProof` now carries `tracked_since_commit` and
the post-track `entry_inertial_ba_steps` / `entry_metric_initialized` the worker records after each skipped
track; the entry check uses them while `active` and the JDSA / IMU-factor decisions still follow the committed
publication's state. With no skipped track the proof form and every check are the inherited ones.

## Validation

CPU: tests/raum/test_native_throughput.py (selection equivalence against the source-before bytes; fit
iteration policy and validation). Flights: the native config
a native configuration of the development repository (update_policy last_iteration) on the stationary default and on D2e,
judged on tracked frames per minute, perception lag, coverage and pose against the A-metric controls.
