# surface_depth_v1 (Python source variant native_surface_depth_v16, parent native_module_names_v15)

Opt-in (Mapping.publish_surface_depth true, requires a MoGe surface depth source; default false unchanged). Direct edits of guarded fork sources, no native rebuild:

- estimator/depth_video.py: the option; surface_depth_publication (centre sample (8 i + 3, 8 j + 3) of the native 1/8 grid, the pixel disps_prior is built from; seed-support suppression only when the policy is on); video.surface_published.
- estimator/estimator.py: _moge_surface_depths records every row it scales, as the map receives it (committed scale, agreement mask).
- native_joint_state.py: SURFACE_COMPONENTS surface_depth / surface_valid, surface_depth_state pending / exact, the surface_depth_publication manifest declaration with counts; ComponentPublisher(surface_depth=True).
- native_worker.py: Mapping.publish_surface_depth gating (joint shared-surface publication only); per keyframe the recorded arrays or a placeholder; the declaration in the metadata.
- native_inertial_worker.py, native_terminal_worker.py and the ABI312 entry: hash pins only.

Host side: src/raum/perception/joint_state.py (declared inventory) and src/raum/planning/evidence.py (ray_depth_source surface_v1).

Receipt: surface_depth_v1.provenance.json next to this file.
