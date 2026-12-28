# newest_seed_v1 (Python source variant native_newest_seed_v13, parent native_moge_surface_v12)

Opt-in (Mapping.seed_newest_keyframe true; default false unchanged), MoGe surface depth sources only. Direct edits of
guarded fork sources, no native rebuild:

- estimator/depth_video.py: the option, validated (Boolean; refused with surface_depth_source ba_v1).
- estimator/track_frontend.py: __update includes the newest keyframe in the mapping indices (update_idx up to t1), as the
  upstream code already does for the last frame.

Evidence: seed-wait measurements on recorded flights.
