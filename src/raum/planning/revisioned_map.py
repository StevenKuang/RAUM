"""Transactional R3CON-derived maps pinned to joint estimator revisions.

M1 reuses unchanged geometry only. Revised evidence is replayed canonically into
fresh native maps; the released sequential maps have no validated inverse.
"""
import copy
import hashlib
import json
import threading
import time

import numpy as np

from raum.planning.evidence import R3ConEvidence, gravity_alignment, validate_se3
from raum.planning.metrics import PhaseRecorder
from raum.perception.joint_state import JointSnapshot


class DerivedMapDeadline(TimeoutError):
    """Cancellation emitted by the owned derived-map deadline boundary."""
    def __init__(self, deadline_monotonic_s, phase):
        self.deadline_monotonic_s = deadline_monotonic_s
        self.phase = phase
        super().__init__('derived map deadline exhausted at ' + phase)


class RevisionedR3ConEvidenceMap:
    def __init__(self, repo_root, volume, voxel_size=.05, device="cuda", variant="filtered",
                 depth_range=(0., 5.), rgb_ray_policy="none", *, _evidence_factory=None,
                 occupancy_resolution_m=None, local_obstacle_safety=False, occupancy_source='depth_replay_v1',
                 renderability=True, ray_depth_source='native_v1', ray_depth_level=3):
        from raum.planning.evidence import validate_local_obstacle_safety
        validate_local_obstacle_safety(local_obstacle_safety, variant)
        self._kwargs = dict(repo_root=repo_root, volume=np.asarray(volume).copy(), voxel_size=voxel_size,
                            device=device, variant=variant, depth_range=tuple(depth_range),
                            rgb_ray_policy=rgb_ray_policy)
        # Omitted options preserve historical factory kwargs and signature bytes.
        if occupancy_resolution_m is not None:
            self._kwargs['occupancy_resolution_m'] = occupancy_resolution_m
        if local_obstacle_safety:
            self._kwargs['local_obstacle_safety'] = True
        if occupancy_source != 'depth_replay_v1':
            self._kwargs['occupancy_source'] = occupancy_source
        if renderability is not True:
            self._kwargs['renderability'] = renderability
        if ray_depth_source != 'native_v1':
            self._kwargs['ray_depth_source'] = ray_depth_source       # S6 (reactive/keyframe_depths.py)
        self.ray_depth_provider = None                                 # attached by the map owner (goal child)
        self.ray_depth_level = int(ray_depth_level)                    # the archive's level (goal child)
        if variant != 'return':
            # Only the return planner variant reads evidence.ledger; skip its per-build reconcile.
            self._kwargs['return_ledger'] = False
        # Validate production constructor options without importing native CUDA.
        validator = R3ConEvidence(**self._kwargs)
        self._options = dict(repo_root=str(validator.repo_root), volume=validator.volume.tolist(),
                             voxel_size=voxel_size, device=device, variant=variant,
                             depth_range=list(depth_range), rgb_ray_policy=rgb_ray_policy)
        if validator.occupancy_resolution_m is not None:
            self._kwargs['occupancy_resolution_m'] = validator.occupancy_resolution_m
            self._options['occupancy_resolution_m'] = validator.occupancy_resolution_m
        if local_obstacle_safety:
            self._options['local_obstacle_safety'] = True
        if occupancy_source != 'depth_replay_v1':
            self._options['occupancy_source'] = occupancy_source
        if ray_depth_source != 'native_v1':
            self._options['ray_depth_source'] = ray_depth_source
        if renderability is not True:
            self._options['renderability'] = renderability
        self._factory = R3ConEvidence if _evidence_factory is None else _evidence_factory
        self.evidence = None
        self.committed_derived_revision = None
        self.committed_geometry_signature = None
        self.diagnostics = {}
        self._owner_thread = None
        self._episode_id = None
        self._committed_manifest_sha256 = None
        self._replay_count = 0

    def set_safety_margin(self, margin_m, kernel_policy='ceil_v1'):
        """Navigation inflation from the episode's declared body radius; every later
        evidence construction (all map subclasses use these kwargs) applies it."""
        margin_m = float(margin_m)
        if not np.isfinite(margin_m) or margin_m <= 0:
            raise ValueError('declared safety margin must be finite and positive')
        self._kwargs['safety_margin_m'] = self._options['safety_margin_m'] = margin_m
        if kernel_policy != 'ceil_v1':
            self._kwargs['safety_kernel_policy'] = self._options['safety_kernel_policy'] = kernel_policy

    @staticmethod
    def _check_deadline(deadline, phase):
        if deadline is not None:
            if not np.isfinite(deadline):
                raise ValueError("derived map deadline must be finite")
            if time.monotonic() >= deadline:
                raise DerivedMapDeadline(deadline, phase)

    def update(self, snapshot: JointSnapshot, deadline_monotonic_s=None):
        """Commit a coherent map or raise while retaining the last committed pin."""
        if not isinstance(snapshot, JointSnapshot):
            raise TypeError("derived evidence requires a validated JointSnapshot")
        owner = threading.get_ident()
        if self._owner_thread is None:
            self._owner_thread = owner
        elif self._owner_thread != owner:
            raise RuntimeError("derived maps have one planner-thread owner")
        started = time.perf_counter()
        timing = PhaseRecorder()
        candidate = None
        signature = hashlib.sha256(json.dumps(dict(geometry=snapshot.geometry_signature,
            options=self._options), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        reuse = self.evidence is not None and signature == self.committed_geometry_signature
        diagnostics = dict(mode="reuse" if reuse else "full_replay", reason="unchanged_geometry" if reuse else
                           ("initial_geometry" if self.evidence is None else "changed_geometry"),
                           source_revision=snapshot.revision, geometry_signature=signature,
                           replay_count=self._replay_count, deadline_loss=False, committed=False)
        try:
            if self._episode_id is not None and snapshot.episode_id != self._episode_id:
                raise ValueError("derived evidence episode changed")
            if self.committed_derived_revision is not None:
                if snapshot.revision < self.committed_derived_revision:
                    raise ValueError("stale derived revision cannot replace committed evidence")
                if (snapshot.revision == self.committed_derived_revision
                        and snapshot.manifest_sha256 != self._committed_manifest_sha256):
                    raise ValueError("committed revision manifest changed")
            self._check_deadline(deadline_monotonic_s, "before_update")
            view = timing.call("legacy_snapshot", snapshot.to_legacy_snapshot)
            if (view["metric_initialized"] is not True or view["inertial_ba_steps"] <= 0
                    or view["current_pose_c2w_cv"] is None or not view["keyframes"]):
                raise ValueError("derived maps require initialized inertial geometry and a valid source pose")
            if reuse:
                # Keep a prior evidence reference stable while sharing immutable
                # native indexes. Planner calls/update remain serialized by owner.
                candidate = copy.copy(self.evidence)
                candidate.current_pose = gravity_alignment(view["estimated_gravity_direction"]) @ validate_se3(view["current_pose_c2w_cv"])
                candidate.current_pose_time_s = float(view["current_pose_time_s"])
                candidate.diagnostics = copy.deepcopy(self.evidence.diagnostics)
                candidate.diagnostics.update(snapshot_id=snapshot.revision, map_revision=snapshot.revision,
                                             current_pose_time_s=candidate.current_pose_time_s,
                                             input_watermark_s=view["input_watermark_s"],
                                             tracking_watermark_s=view["tracking_watermark_s"],
                                             imu_watermark_s=view["imu_watermark_s"])
            else:
                candidate = timing.call("candidate_construct", self._factory, **self._kwargs)
                # Never reopen mutable publisher paths during replay. Immutable
                # CPU pins are consumed by the unchanged legacy prepare interface.
                candidate._load = lambda path, rgb=False: snapshot.array_for_path(path)
                if self.evidence is not None:
                    candidate.ledger = copy.deepcopy(self.evidence.ledger)
                result = timing.call("native_rebuild", candidate.rebuild, view, deadline_monotonic_s=deadline_monotonic_s)
                diagnostics["native_rebuild"] = copy.deepcopy(result)
            self._check_deadline(deadline_monotonic_s, "before_pointer_commit")
            # No mutation of old evidence has occurred; pointer swap is last.
            with timing.phase("pointer_commit"):
                self.evidence = candidate
                self.committed_derived_revision = snapshot.revision
                self.committed_geometry_signature = signature
                self._episode_id = snapshot.episode_id
                self._committed_manifest_sha256 = snapshot.manifest_sha256
                if not reuse:
                    self._replay_count += 1
            diagnostics.update(committed=True, replay_count=self._replay_count)
        except Exception as error:
            diagnostics.update(error_type=type(error).__name__, error=str(error),
                               deadline_loss=isinstance(error, TimeoutError) or
                               bool(deadline_monotonic_s is not None and time.monotonic() >= deadline_monotonic_s),
                               retained_derived_revision=self.committed_derived_revision)
            raise
        finally:
            diagnostics["map_transaction_timing"] = dict(phases=timing.receipt()["phases"],
                native_kernel_spans=False, nested_wall_spans=True, added_cuda_synchronizations=0)
            if candidate is not None and not reuse and hasattr(candidate, "_map_timing"):
                diagnostics["map_phase_timing"] = dict(phases=candidate._map_timing.receipt()["phases"],
                    native_kernel_spans=False, nested_wall_spans=True, added_cuda_synchronizations=0)
            diagnostics["construction_wall_s"] = time.perf_counter() - started
            if candidate is not None and getattr(candidate, 'occupancy_grid', None) is not None:
                diagnostics['occupancy_grid'] = copy.deepcopy(candidate.occupancy_grid)
            self.diagnostics = diagnostics
        return copy.deepcopy(diagnostics)


RevisionedR3ConEvidence = RevisionedR3ConEvidenceMap
