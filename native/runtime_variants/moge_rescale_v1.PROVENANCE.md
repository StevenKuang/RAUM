# moge_rescale_v1 (Python source variant native_moge_rescale_v14, parent native_newest_seed_v13)

Opt-in (Mapping.surface_moge_rescale true, requires surface_moge_support; default false unchanged). Direct edits of
guarded fork sources, no native rebuild:

- estimator/depth_video.py: moge_rescale_factors; the option; surface_moge_seed_scale (first scale per source).
- estimator/estimator.py: _moge_surface_depths records each source's first scale; call_gs passes source_scales = PGBA scale x
  (latest measured / first MoGe scale), applied by the unchanged gs_backend._reconcile_surface.


