# seed_concentration_gate_v1 (Python source variant native_seed_concentration_gate_v17, parent native_surface_depth_v16)

Opt-in (Tracking.frontend.seed_concentration_gate v1; absent or none = the parent variant's seed, bitwise). Direct edit of one guarded fork source, no native rebuild:

- estimator/track_frontend.py: SEED_CONCENTRATION_V1 thresholds (log 1.5 band, concentration 0.7, scale jump log 6, 3 reference scales); seed_concentration_gate_setting (option validation), seed_reference_scale, seed_concentration_decision (pure decision), seed_gate_history (accepted scales of the current dynamics_geometry_generation), seed_gate_text ([SEED] line); seed_current_metric_disparity gates the cross-view alignment and seeds a keyframe it does not align from its MoGe prior x the reference scale; TrackFrontend.__init__ records the option on the video (requires the monocular prior).

Receipt: seed_concentration_gate_v1.provenance.json next to this file.
