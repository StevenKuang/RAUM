# seed_support_v1 (python_source_variant native_seed_support_v11)

Parent: native_throughput_v10. Direct opt-in edits of two guarded fork sources; no native binary rebuilt.

- `estimator/estimator.py`: `Estimator._seed_support_maps` computes, for each seed candidate keyframe with active frontend edges, the
  BA disparity information C = sum of w * Jz^2 over its edges with the already qualified `raum_backends.proj_trans`
  (the call JDSA uses), and returns 1/sqrt(C)/disparity on the 1/8 grid keyed by source index; `call_gs` adds it to
  the shared-surface packet as `seed_support` only when `Mapping.seed_support_policy` is not `none`.
- `estimator/gs_backend.py`: `seed_support_mask` (nearest upsampling, NaN/inf unsupported); `GSBackEnd` validates the
  policy (`none` | `disparity_information_v1`) and `Mapping.seed_support_max_rel_sigma` (default 0.25), keeps maps of
  retained sources, zeroes unsupported pixels' depth before seeding and in the view's depth supervision, and reports
  `seed_support` counts in the surface metadata.

Default `none`: no map computed, no packet key, seeding and supervision unchanged.
Receipt: seed_support_v1.provenance.json next to this file.
