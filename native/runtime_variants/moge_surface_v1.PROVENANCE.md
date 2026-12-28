# moge_surface_v1 (Python source variant native_moge_surface_v12)

Opt-in (Mapping.surface_depth_source moge_jdsa_v1; default ba_v1 unchanged). Direct edits of guarded fork sources,
no AST-derived variant file, no native rebuild:

- estimator/depth_video.py: SURFACE_DEPTH_SOURCES, moge_surface_depth (MoGe inverse depth x the keyframe's JDSA scale grid,
  interpolated as geom.ba.get_prior_depth_aligned); the full-resolution MoGe inverse depth buffer mono_disps_full (CPU,
  fp16), filled with the prior that already feeds disps_prior, included in storage growth.
- estimator/factor_graph.py: rm_keyframe shifts mono_disps_full with the other keyframe buffers.
- estimator/estimator.py: call_gs hands the 3DGS backend moge_surface_depth for the surface rows instead of the BA disparity.

Poses, BA, JDSA and the published BA depths (frontend local observations, keyframe components) are unchanged.
Upstream license notices of the fork are untouched.
