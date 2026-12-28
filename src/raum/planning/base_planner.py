"""Named RGB+IMU acquisition variants using actual native estimator and native R3CON.

All native processing is inside act(), including lazy first-call setup. These
agents declare no native reconstruction until strict deadline exports are
validated. Geometry is full SE(3); only issued orientations are projected to the
benchmark's roll-free yaw/pitch controller. No scene geometry/GT enters here.
"""

import atexit
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Optional

import numpy as np

from raum.ports.api import AgentAction, MethodInfo, Observation
from raum.ports.camera import CameraPose
from raum.ports.convention import WORLD_YUP_TO_ZUP, c2w_cv_to_pose, pose_to_c2w_cv
from raum.ports.motion import AgentMotionModel, interpolate_pose
from raum.ports.runtime import external_repo


VARIANTS = ("neutral", "filtered", "return", "time-only")
ROUTE_CONTRACT = "own_score_argmax_over_feasible_native_routes_v2"
EXECUTABLE_ROUTE_CONTRACT = "own_score_argmax_over_executable_native_routes_v3"
WORKER_PRESETS = ("activebench_sync_v1", "activebench_frontend_only_v1")
RGB_SUPPORT_POLICIES = ("none", "exact_zero_recovery_v1")
RGB_RAY_POLICIES = ("none", "exact_zero_unknown_v1")
CANDIDATE_POLICIES = ("native_random", "frontier_roi_v1")
BOOTSTRAP_POLICIES = ("lr_fb_v1", "panorama_excitation_v1")
FACTORY_FIELDS = frozenset({"output_dir", "repo_root", "config_path", "python_exe", "worker_path",
                            "buffer", "seed", "device", "speed", "yaw_rate", "pitch_rate", "timeout_s", "bootstrap_cycles",
                            "bootstrap_budget_s", "profile_stages", "rgb_support_policy", "rgb_ray_policy", "route_policy", "motion_admission_policy", "candidate_policy", "bootstrap_policy"})
# The launcher injects these. Strip them before constructing the new estimator;
# explicit unknown method options still fail rather than acquiring privileges.
HARNESS_UNUSED = frozenset({"scene_bbox", "start_pose", "candidate_positions", "surface_samples_path",
                            "scene_mesh_path", "scene_path", "width", "height", "hfov",
                            "max_captures", "max_sim_time", "uav_min_translation_m"})


def safe_factory_options(options):
    mode = options.get("input_mode", "minimal")
    if mode != "minimal":
        raise ValueError("raum requires minimal sensor-only input_mode")
    unknown = set(options) - FACTORY_FIELDS - HARNESS_UNUSED - {"input_mode"}
    if unknown:
        raise ValueError("unknown raum options: %s" % sorted(unknown))
    return {key: value for key, value in options.items() if key in FACTORY_FIELDS}


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _diagnostic_array(value):
    """Preserve invalid numeric locations as null so partial JSON survives."""
    a = _array(value).astype(float)
    return np.where(np.isfinite(a), a.astype(object), None).tolist()


def _se3(value):
    from raum.planning.evidence import validate_se3
    return validate_se3(_array(value))


def _wrap(value):
    return float((value + np.pi) % (2 * np.pi) - np.pi)


def project_action_pose(aligned_pose):
    """Project only controller orientation, preserving full estimator position.

    The constant axis change names the planner gauge; it supplies no true world
    orientation. Relative yaw eliminates its arbitrary initial heading.
    """
    pose = _se3(aligned_pose)
    yup = WORLD_YUP_TO_ZUP.T @ pose
    projected = c2w_cv_to_pose(yup)
    error = pose_to_c2w_cv(projected)[:3, :3].T @ yup[:3, :3]
    residual = float(np.arccos(np.clip((np.trace(error) - 1) / 2, -1, 1)))
    return projected, residual


def _resample(points, count):
    """``count`` points evenly spaced by arc length along a polyline."""
    points = np.asarray(points, dtype=float)
    cumulative = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if cumulative[-1] <= 0:
        return np.repeat(points[:1], count, axis=0)
    targets = np.linspace(0., cumulative[-1], count)
    return np.stack([np.interp(targets, cumulative, points[:, axis]) for axis in range(points.shape[1])], axis=1)


# route_centring clearance_v1: points with less than ROUTE_CENTRING_M of clearance move up to ROUTE_CENTRING_REACH_M
# horizontally toward the greatest clearance around them (a 0.6 m door against a 0.155 m margin leaves 0.145 m).
ROUTE_CENTRING_M, ROUTE_CENTRING_REACH_M = .35, .15
ROUTE_CENTRING_RAMP_M = 1.   # the move ramps in over this arc length from the start (the route leaves the body straight)
# rest_clearance open_v1: the vehicle comes to rest (cut ends, goal positions) only with this much clearance
REST_CLEARANCE_M = .35


class CandidateNoMotion(ValueError):
    """Only a successful native/controller conversion with no usable motion."""
    def __init__(self, reason, message):
        if reason not in ("native_interpolation_empty", "projected_no_controller_motion"):
            raise ValueError("unknown no-motion rejection class")
        super().__init__(message)
        self.reason = reason


def relative_truncated_action(current_pose, route, motion, max_seconds=2., *, candidate_rejection=False):
    """Issue a prefix under declared overlapping translation/yaw/pitch rates.

    Position offsets use the *full current camera rotation*. The controller
    yaw/pitch deltas come from gravity-aligned projected orientations. Timing is
    exactly the benchmark's straight segment model; a simulator NavMesh detour
    can take longer and is not queried by this sensor-only agent.
    """
    current = _se3(current_pose)
    if candidate_rejection:
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("controller prefix duration must be finite and positive")
        # Validate the entire route before truncation. A malformed later pose
        # must not disappear merely because the issued prefix is two seconds.
        route = [_se3(matrix) for matrix in route]
        if not route:
            raise ValueError("controller projection received an empty unvalidated route")
    previous, current_roll = project_action_pose(current)
    current_projected = previous
    elapsed, residuals, targets = 0., [], []
    for matrix in route:
        projected, residual = project_action_pose(matrix)
        if (np.linalg.norm(projected.position - previous.position) <= 1e-6
                and abs(_wrap(projected.yaw - previous.yaw)) <= 1e-6
                and abs(projected.pitch - previous.pitch) <= 1e-6):
            continue  # Float32 roundtrip residue is not controller motion.
        duration = motion.travel_time(previous, projected)
        remaining = max_seconds - elapsed
        if remaining <= 1e-9:
            break
        if duration > remaining:
            projected = interpolate_pose(previous, projected, remaining / duration)
            duration = remaining
        # Transform the projected position back to the aligned world before
        # resolving its offset against the full estimated current camera.
        aligned_position = WORLD_YUP_TO_ZUP[:3, :3] @ projected.position
        local = current[:3, :3].T @ (aligned_position - current[:3, 3])
        targets.append(CameraPose.from_xyz_yaw_pitch(local,
                       yaw=_wrap(projected.yaw - current_projected.yaw),
                       pitch=projected.pitch - current_projected.pitch))
        residuals.append(residual)
        elapsed += duration
        previous = projected
    if not targets:
        if candidate_rejection:
            raise CandidateNoMotion("projected_no_controller_motion",
                                    "selected native route contains no nonzero controller motion")
        raise ValueError("selected native route contains no nonzero controller motion")
    return AgentAction.trajectory(targets, capture_mode="last", frame="camera"), {
        "issued_execution_estimate_s": elapsed,
        "max_execution_s": max_seconds,
        "current_roll_projection_residual_rad": current_roll,
        "waypoint_roll_projection_residual_rad": residuals,
        "timing_model": "declared simultaneous translation/yaw/pitch; NavMesh detours unobserved",
    }


def route_execution_time(current_pose, route, motion):
    previous, _ = project_action_pose(current_pose)
    elapsed = 0.
    for matrix in route:
        target, _ = project_action_pose(matrix)
        elapsed += motion.travel_time(previous, target)
        previous = target
    return elapsed


@dataclass
class RaumAgent:
    variant: str = "neutral"
    output_dir: Optional[str] = None
    repo_root: str = external_repo("R3CON")
    config_path: Optional[str] = None
    python_exe: Optional[str] = None
    worker_path: Optional[str] = None
    buffer: int = 1024
    seed: int = 0
    device: str = "cuda"
    speed: float = .5
    yaw_rate: float = np.deg2rad(60.)
    pitch_rate: float = np.deg2rad(60.)
    timeout_s: float = 120.
    bootstrap_cycles: int = 15  # Frozen common-arm revision: <=60 moves.
    bootstrap_budget_s: float = 90.
    preset: str = "activebench_sync_v1"
    profile_stages: bool = False
    rgb_support_policy: str = "none"
    rgb_ray_policy: str = "none"
    route_policy: str = ROUTE_CONTRACT
    motion_admission_policy: str = "none"
    candidate_policy: str = "native_random"
    bootstrap_policy: str = "lr_fb_v1"

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError("variant must be neutral, filtered, return or time-only")
        if self.preset not in WORKER_PRESETS:
            raise ValueError("unknown raum worker preset")
        if not isinstance(self.profile_stages, bool):
            raise ValueError("profile_stages must be an explicit boolean")
        if self.rgb_support_policy not in RGB_SUPPORT_POLICIES:
            raise ValueError("unknown RGB support policy")
        if self.rgb_ray_policy not in RGB_RAY_POLICIES:
            raise ValueError("unknown RGB ray policy")
        if self.rgb_ray_policy != "none" and self.rgb_support_policy != "exact_zero_recovery_v1":
            raise ValueError("exact_zero_unknown_v1 requires the named support-v2 recovery variant")
        if self.route_policy not in (ROUTE_CONTRACT, EXECUTABLE_ROUTE_CONTRACT):
            raise ValueError("unknown candidate route policy")
        if self.route_policy == EXECUTABLE_ROUTE_CONTRACT and self.rgb_ray_policy != "exact_zero_unknown_v1":
            raise ValueError("executable route policy requires the named support-v3 RGB policies")
        if (self.rgb_support_policy != "none"
                and not np.isclose(self.yaw_rate, np.pi / 6, atol=1e-12, rtol=0)):
            raise ValueError("exact_zero_recovery_v1 requires declared 30-degree/s yaw rate")
        if self.motion_admission_policy not in ("none","reference_exact_zero_unknown_v1"):
            raise ValueError("unknown motion admission policy")
        if self.motion_admission_policy!="none" and self.route_policy!=EXECUTABLE_ROUTE_CONTRACT:
            raise ValueError("motion admission correction requires the named support-v4 policies")
        if self.candidate_policy not in CANDIDATE_POLICIES:
            raise ValueError("unknown candidate policy")
        if self.candidate_policy == "frontier_roi_v1" and (
                self.variant != "time-only" or self.preset != "activebench_frontend_only_v1"
                or self.route_policy != EXECUTABLE_ROUTE_CONTRACT
                or self.motion_admission_policy != "none"):
            raise ValueError("frontier ROI requires the named time-only frontend-only support-v3 arm")
        if self.bootstrap_policy not in BOOTSTRAP_POLICIES:
            raise ValueError("unknown bootstrap policy")
        if self.bootstrap_policy == "panorama_excitation_v1" and self.candidate_policy != "frontier_roi_v1":
            raise ValueError("panorama bootstrap requires the named frontier ROI arm")
        self.motion = AgentMotionModel(self.speed, self.yaw_rate, self.pitch_rate)
        if self.buffer < 1 or not np.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("buffer and worker timeout must be positive")
        if not isinstance(self.bootstrap_cycles, (int, np.integer)) or self.bootstrap_cycles < 1:
            raise ValueError("bootstrap_cycles must be a positive bounded integer count")
        if not np.isfinite(self.bootstrap_budget_s) or self.bootstrap_budget_s <= 0:
            raise ValueError("bootstrap_budget_s must be finite and positive")
        self._client = self._evidence = self._planner = self._log = None
        self._reset_state()
        atexit.register(self.close)

    def _reset_state(self):
        self._sources = {}
        self._last_source_time = None
        self._last_observation_time = None
        self._bootstrap_steps = 0
        self._refresh_count = 0
        self._compute_ewma = .05
        self._diagnostics = {}
        self._pending_recovery = None
        self._startup_frames = []
        self._bootstrap_start_time = None
        self._metric_initialized = False
        self._support_usable_sources = {}
        self._support_epoch_start_s = None
        self._support_turns = 0
        self._support_anchor_identity = None
        self._support_anchor_turns = None
        self._support_anchor_snapshot_time = None
        self._support_bootstrap_failure = False
        self._act_deadline_monotonic_s = None
        self._act_deadline_context = None
        self._deadline_last_check_s = None
        self._active_route_diagnostic = None
        self._panorama_bootstrap = None
        self._first_bootstrap_ready_event = None

    def info(self):
        frontend_only = self.preset == "activebench_frontend_only_v1"
        support_suffix = ("-support-v4" if self.motion_admission_policy!="none" else
                          "-support-v3" if self.route_policy == EXECUTABLE_ROUTE_CONTRACT else
                          "-support-v2" if self.rgb_ray_policy != "none" else
                          "-support-v1" if self.rgb_support_policy != "none" else "")
        candidate_suffix = "-frontier-roi-v1" if self.candidate_policy == "frontier_roi_v1" else ""
        bootstrap_suffix = "-panorama-bootstrap-v1" if self.bootstrap_policy == "panorama_excitation_v1" else ""
        return MethodInfo("raum-" + self.variant + ("-frontend-only" if frontend_only else "") + support_suffix + candidate_suffix + bootstrap_suffix,
                          needs_rgb=True, needs_intrinsics=True,
                          needs_imu=True, needs_depth=False, pose_access="none", action_space="free",
                          conda_env="r3con", required_priors=["configured_operational_volume_20x20x8m"],
                          required_services=[], emits_decision_diagnostics=True,
                          protocol=("estimated_rgb_imu_native_r3con_v3" if self.route_policy == EXECUTABLE_ROUTE_CONTRACT
                                    else "estimated_rgb_imu_native_r3con_v2") + ("_frontend_only" if frontend_only else "")
                                   + support_suffix.replace("-", "_") + candidate_suffix.replace("-", "_")
                                   + bootstrap_suffix.replace("-", "_"),
                          native_reconstruction=None)

    def reset(self, seed, task=None):
        self.close()
        self.seed = int(seed)
        self._reset_state()
        np.random.seed(self.seed)
        # No model/worker setup occurs here without sensor calibration. First
        # act honestly includes both subprocess setup and native prewarming.

    def close(self):
        if self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None
        if self._log is not None:
            self._log.close()
            self._log = None
        self._evidence = self._planner = None

    def decision_diagnostics(self):
        return self._diagnostics

    def _establish_recovery_deadline(self, now, started_monotonic_s):
        if (self.rgb_ray_policy == "exact_zero_unknown_v1"
                and self._act_deadline_monotonic_s is None and self._metric_initialized
                and self._support_epoch_start_s is not None):
            self._act_deadline_monotonic_s = started_monotonic_s+30.-(now-self._support_epoch_start_s)
            self._diagnostics.update(support_recovery_epoch_start_s=self._support_epoch_start_s,
                support_deadline_monotonic_s=self._act_deadline_monotonic_s,
                support_deadline_scope="shared host-monotonic deadline through sensor preparation, native RPC, rebuild and planning; outer RPC transport unobservable",
                support_deadline_zero_overrun_guarantee=False)

    def _check_recovery_deadline(self, phase):
        deadline = self._act_deadline_monotonic_s
        if deadline is None:
            return
        now = time.monotonic()
        context = getattr(self, "_act_deadline_context", None)
        decision = isinstance(context, dict) and context.get("scope") == "planning_decision"
        prefix = "decision" if decision else "support"
        if self._deadline_last_check_s is not None:
            gap = now-self._deadline_last_check_s
            if gap > self._diagnostics.get(prefix + "_deadline_max_between_checks_s", 0.):
                self._diagnostics.update({prefix + "_deadline_max_between_checks_s": gap,
                    prefix + "_deadline_max_between_checks_ending_phase": phase})
        self._deadline_last_check_s = now
        self._diagnostics.update({prefix + "_deadline_last_check_phase": phase,
                                 prefix + "_deadline_remaining_s": deadline-now})
        if now >= deadline:
            self._diagnostics.update({prefix + "_deadline_exhausted_phase": phase,
                prefix + "_deadline_noninterruptible_overshoot_s": max(0., now-deadline)})
            if decision:
                receipt = dict(context, phase=phase, deadline_monotonic_s=deadline,
                    checked_monotonic_s=now, remaining_s=deadline-now)
                self._diagnostics["decision_deadline_exhaustion"] = receipt
                raise RuntimeError("planning decision deadline exhausted during %s "
                    "(source_age_limit_s=%.3f, action_ttl_s=%.3f, transport_reserve_s=%.3f, "
                    "deadline_monotonic_s=%.9f, checked_monotonic_s=%.9f, remaining_s=%.6f)" %
                    (phase, context["source_age_limit_s"], context["action_ttl_s"],
                     context["transport_reserve_s"], deadline, now, deadline-now))
            raise RuntimeError("exact-zero support recovery exhausted 30s charged time during "+phase)

    def _sync(self):
        import torch
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(torch.device(self.device))

    def _ensure_client(self):
        if self._client is not None:
            return
        if self.output_dir is None:
            raise ValueError("raum needs a fresh output_dir for preserved worker evidence")
        from raum.perception.worker_client import NativeWorkerClient
        output = Path(self.output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        if self._log is None:
            self._log = (output / "policy.jsonl").open("x")
        # Omitting calibration preserves client lazy init; ingest adds actual K.
        self._client = NativeWorkerClient(output / "native-worker", config_path=self.config_path,
                            python_exe=self.python_exe, worker_path=self.worker_path, buffer=self.buffer,
                            seed=self.seed, timeout_s=self.timeout_s,
                            preset=self.preset, profile_stages=self.profile_stages,
                            **({"rgb_support_policy": self.rgb_support_policy}
                               if self.rgb_support_policy != "none" else {}),
                            **({"motion_admission_policy":self.motion_admission_policy}
                               if self.motion_admission_policy!="none" else {}))

    def _detect_support_loss(self, frames, now):
        """Classify only immutable sensor RGB, before any native ingest work."""
        from PIL import Image
        excluded = []
        for frame in frames:
            self._check_recovery_deadline("sensor_RGB_decode_entry")
            identity = frame["source_id"]
            if identity in self._support_usable_sources:
                continue
            with Image.open(frame["rgb_path"]) as image:
                usable = bool(np.any(np.asarray(image.convert("RGB"), dtype=np.uint8)))
            self._check_recovery_deadline("sensor_RGB_decode_completed")
            self._support_usable_sources[identity] = usable
            if not usable:
                excluded.append(identity)
        self._diagnostics["support_zero_source_ids_detected_delta"] = excluded
        current_id = self._sources[round(float(now), 9)]["id"]
        self._diagnostics["support_current_usable_from_sensor_rgb"] = self._support_usable_sources[current_id]
        if excluded and self._support_epoch_start_s is None:
            self._support_epoch_start_s = float(now)
            self._support_turns = 0
            self._support_anchor_identity = None
            self._support_anchor_turns = None
            self._support_anchor_snapshot_time = None
            self._support_bootstrap_failure = not self._metric_initialized
            self._diagnostics["support_cancelled_ledger_intent_source_id"] = (
                self._pending_recovery["source_id"] if self._pending_recovery is not None else None)
            self._pending_recovery = None

    def _support_recovery_action(self, snapshot, now, started):
        support = snapshot.get("rgb_support")
        if (not isinstance(support, dict) or support.get("policy") != self.rgb_support_policy
                or type(support.get("current_usable")) is not bool):
            raise ValueError("worker RGB support declaration is missing or disagrees with named policy")
        self._diagnostics["rgb_support"] = support
        if support["current_usable"] != self._diagnostics["support_current_usable_from_sensor_rgb"]:
            raise ValueError("worker current RGB support disagrees with pre-ingest sensor classification")
        if not support["current_usable"] and (snapshot.get("current_pose_c2w_cv") is not None
                or snapshot.get("current_pose_time_s") is not None
                or snapshot.get("current_pose_kind") != "visual_support_unavailable"):
            raise ValueError("unsupported current RGB must have a truthful unavailable pose")
        epoch = self._support_epoch_start_s
        if epoch is None:
            if not support["current_usable"]:
                raise ValueError("worker reports support loss absent from pre-ingest sensor classification")
            return None
        elapsed = now + (time.perf_counter() - started) - epoch
        self._diagnostics.update(support_recovery_epoch_start_s=epoch,
                                 support_recovery_elapsed_charged_estimate_s=elapsed,
                                 support_recovery_turns_issued=self._support_turns,
                                 support_recovery_max_turns=12, support_recovery_max_charged_s=30.)
        if elapsed >= 30.:
            raise RuntimeError("exact-zero support recovery exhausted 30s charged time including current processing")
        if self._support_bootstrap_failure:
            raise RuntimeError("exact-zero bootstrap/support failure before metric initialization and actual inertial BA")
        check = support.get("recovery", {})
        if type(check.get("pass")) is not bool or check.get("epoch_start_s") != epoch:
            raise ValueError("worker support recovery check has missing validity or mismatched causal epoch")
        identity = (check.get("anchor_source_id"), check.get("anchor_time_s"))
        if identity[0] is not None:
            if self._support_anchor_identity is None:
                self._support_anchor_identity = identity
                self._support_anchor_turns = self._support_turns
                self._support_anchor_snapshot_time = float(now)
            elif identity != self._support_anchor_identity:
                raise ValueError("worker changed the frozen support recovery anchor")
        verification = (self._support_anchor_turns is not None
                        and self._support_turns > self._support_anchor_turns
                        and now > self._support_anchor_snapshot_time)
        stamp = snapshot.get("current_pose_time_s")
        fresh = (stamp is not None and np.isfinite(stamp) and stamp <= now
                 and abs(float(stamp) - now) <= 1e-8
                 and snapshot.get("current_pose_kind") in ("retained_current", "causal_filler_current"))
        ready = (support["current_usable"] and snapshot.get("metric_initialized") is True
                 and int(snapshot.get("inertial_ba_steps", 0)) > 0
                 and snapshot.get("finite_state_status") is True and fresh
                 and snapshot.get("current_pose_c2w_cv") is not None)
        self._diagnostics["support_verification_turn_completed_after_anchor"] = verification
        if self._support_turns > 0 and verification and check["pass"] and ready:
            _se3(snapshot["current_pose_c2w_cv"])
            self._diagnostics["support_recovery_result"] = "online_consistency_accepted_not_absolute_metric_proof"
            self._support_epoch_start_s = None
            self._refresh_count = 0
            return None
        if self._support_turns >= 12:
            raise RuntimeError("exact-zero support recovery exhausted 12 yaw turns without verified recovery")
        if elapsed + (np.pi / 6) / self.yaw_rate > 30.:
            raise RuntimeError("exact-zero support recovery has insufficient charged budget for another 30-degree turn")
        self._support_turns += 1
        self._diagnostics.update(state="support_recovery", support_recovery_turns_issued=self._support_turns,
                                 support_recovery_result="awaiting_supported_verified_state")
        return AgentAction.move_rel([0., 0., 0.], dyaw=np.pi / 6, dpitch=0.)

    def _frames(self, observation):
        if observation.pose is not None or observation.depth is not None or observation.depth_path is not None:
            raise ValueError("raum sensor-only policy received forbidden GT pose/depth")
        if observation.rgb is None or observation.rgb_path is None or observation.intrinsics is None:
            raise ValueError("raum requires persisted RGB and camera calibration")
        if observation.imu_samples is None or observation.imu_calibration is None:
            raise ValueError("raum requires causal IMU samples/calibration")
        if observation.imu_calibration.get("synthesis") not in ("causal_backward_v1", "causal_delayed_centered_v2"):
            raise ValueError("raum requires causal_backward_v1 or causal_delayed_centered_v2")
        if self._last_observation_time is not None and observation.time < self._last_observation_time:
            raise ValueError("observation time went backwards")
        rows = []
        for frame in observation.stream_frames:
            self._check_recovery_deadline("sensor_stream_inventory")
            if frame.pose is not None or frame.depth_path is not None:
                raise ValueError("raum passive stream exposes forbidden GT pose/depth")
            rows.append((float(frame.time), frame.rgb_path, "stream"))
        rows.append((float(observation.time), observation.rgb_path,
                     "stream" if observation.time == 0. else "decision"))
        frames = []
        for stamp, path, role in sorted(rows, key=lambda item: (item[0], item[2] != "stream")):
            self._check_recovery_deadline("sensor_source_preparation")
            if not np.isfinite(stamp) or stamp < 0 or stamp > observation.time or path is None:
                raise ValueError("RGB frame is missing or has noncausal source time")
            # A duplicate passive/decision snapshot receives one stable ID.
            key = round(stamp, 9)
            if key in self._sources:
                old = self._sources[key]
                if str(path) != old["path"] and hashlib.sha256(Path(path).read_bytes()).hexdigest() != old["hash"]:
                    raise ValueError("repeated RGB source timestamp has conflicting sensor pixels")
                if role == "stream" and old["role"] != "stream":
                    frames.append({"source_id": old["id"], "time": stamp, "rgb_path": str(path), "role": "stream"})
                    old["role"] = "stream"
                continue
            if self._last_source_time is not None and stamp <= self._last_source_time:
                raise ValueError("new RGB source is older than already ingested source")
            identity = str(len(self._sources))
            frames.append({"source_id": identity, "time": stamp, "rgb_path": str(path), "role": role})
            self._sources[key] = {"id": identity, "path": str(path),
                                  "hash": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "role": role}
            self._last_source_time = stamp
        self._last_observation_time = float(observation.time)
        return frames

    def _refresh(self, reason):
        self._refresh_count += 1
        self._diagnostics.update(state="refresh", refresh_reason=reason,
                                 consecutive_refreshes=self._refresh_count)
        if self._refresh_count > 3:
            raise RuntimeError("raum failed after three refresh hovers: " + reason)
        return AgentAction.hover(.2)

    def _bootstrap(self, now):
        if self._bootstrap_start_time is None:
            self._bootstrap_start_time = now
        if now - self._bootstrap_start_time >= self.bootstrap_budget_s:
            raise RuntimeError("raum bootstrap exhausted %.3gs charged time without metric initialization" % self.bootstrap_budget_s)
        if self._bootstrap_steps >= 4 * self.bootstrap_cycles:
            raise RuntimeError("raum bootstrap exhausted %d cycles without metric initialization and inertial BA" % self.bootstrap_cycles)
        offsets = [[-.35, 0, 0], [.35, 0, 0], [0, 0, .35], [0, 0, -.35]]
        action = AgentAction.move_rel(offsets[self._bootstrap_steps % 4])
        self._bootstrap_steps += 1
        self._diagnostics.update(state="bootstrap", bootstrap_step=self._bootstrap_steps,
                                 bootstrap_executed_motion_verified=False)
        return action

    def _ensure_planner(self):
        import torch
        from omegaconf import OmegaConf
        if self._planner is not None:
            return
        root = str(Path(self.repo_root).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        from planning.confidence_panorama import ConfidencePano
        cfg = OmegaConf.load(Path(root) / "config/planner/confidence_pano.yaml")
        if cfg.sample_num != 50 or cfg.max_roi_sample_num != 0 or cfg.use_confidence:
            raise ValueError("new method expects released panorama 50-random-candidate recipe")
        cfg.init_pose = self._evidence.current_pose.tolist()
        self._planner = ConfidencePano(cfg, torch.device(self.device))
        self._planner.flight_speed = self.speed
        self._planner.init = True

    def _native_route(self, current, rotation, indices, *, start_cell_centre=False):
        import torch
        from planning.utils import wp2path
        waypoints = self._evidence.voxel_map.index_2_xyz(indices).cpu()
        # The native path starts at the executed estimate, not a voxel-center
        # assumption or the previous command's unachieved endpoint.
        if len(waypoints) == 0:
            raise ValueError("reachable native candidate has an empty path")
        if self.route_policy == EXECUTABLE_ROUTE_CONTRACT:
            points = _array(waypoints)
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError("native graph waypoints must be finite Nx3")
        waypoints = waypoints.clone()
        if start_cell_centre:
            # route_start cell_centre_v1 (room_planner._cell_centre_start): the estimate first, then every path cell's
            # centre including the start cell's, so the first segment stays inside the convex start cell and the rest
            # follows the path's centre-to-centre edges (the direct chord from an off-centre rest pose to the second
            # cell's centre clips a face neighbour on a diagonal first step).
            waypoints = torch.cat((torch.as_tensor(current[:3, 3], dtype=waypoints.dtype)[None], waypoints))
        else:
            # route_rules check_v1 (planning/route_rules.py): the route starts where the command will start (the
            # predicted take-over pose) and may be handed on with fewer corner cuts; both None otherwise
            origin = getattr(self, '_route_start_position', None)
            waypoints[0] = torch.as_tensor(current[:3, 3] if origin is None else origin, dtype=torch.float32)
        path, _ = wp2path(torch.as_tensor(current[:3, :3], dtype=torch.float32),
                         torch.as_tensor(_array(rotation), dtype=torch.float32), waypoints)
        if len(waypoints) > 1 and len(path) > 1:
            # wp2path fits one high-degree Bezier through every A* cell, which cuts
            # corners into occupied space; keep its rotations, follow the cells instead.
            rounds = getattr(self, '_route_smooth_rounds', None)
            smoothed = (self._free_smoothed(_array(waypoints), len(path)) if rounds is None
                        else self._free_smoothed(_array(waypoints), len(path), rounds=rounds))
            if getattr(self, 'route_centring', 'none') == 'clearance_v1':
                smoothed = self._centred(smoothed)
            path[:, :3, 3] = torch.as_tensor(smoothed, dtype=path.dtype)
        if self._active_route_diagnostic is not None:
            self._active_route_diagnostic["native_output_count"] = len(path)
        matrices = []
        for matrix in path:
            self._check_recovery_deadline("native_route_pose_conversion")
            matrices.append(_se3(matrix))
        if not matrices:
            if self.route_policy == EXECUTABLE_ROUTE_CONTRACT:
                raise CandidateNoMotion("native_interpolation_empty", "native path interpolation returned no motion")
            raise ValueError("native path interpolation returned no motion")
        return matrices

    def _project_executable_route(self, current, rotation, indices, row):
        """Call native interpolation once; validate/cache its issued prefix."""
        self._active_route_diagnostic = row
        row["stage"] = "heading_validation"
        try:
            # wp2path consumes only the forward column. Validate the full
            # chosen heading with the existing SE(3) rules before classifying
            # empty output; malformed headings must remain fatal.
            chosen = _array(rotation)
            if chosen.shape != (3, 3):
                raise ValueError("native chosen heading must be a 3x3 rotation")
            heading = np.eye(4)
            heading[:3, :3] = chosen
            heading[:3, 3] = current[:3, 3]
            _se3(heading)
            row["stage"] = "path_validation"
            cells = _array(indices)
            if cells.ndim != 2 or cells.shape[1] != 3 or len(cells) == 0 or not np.isfinite(cells).all():
                raise ValueError("reachable native path cells must be finite nonempty Nx3")
            row["stage"] = "native_interpolation"
            route = self._native_route(current, rotation, indices)
            row["native_output_count"] = len(route)
            if not route:
                raise CandidateNoMotion("native_interpolation_empty", "native path interpolation returned no motion")
            row["stage"] = "controller_projection"
            action, projection = relative_truncated_action(current,route,self.motion,candidate_rejection=True)
            self._check_recovery_deadline("candidate_controller_projection_completed")
            row.update(controller_executable=True, stage="route_feasibility")
            return route, action, projection
        finally:
            self._active_route_diagnostic = None

    def _free_smoothed(self, points, count, rounds=2):
        """A* polyline with up to ``rounds`` Chaikin corner cuts that stay in the free graph."""
        points = np.asarray(points, dtype=float)
        for _ in range(rounds):
            if len(points) < 3:
                break
            cut = [points[0]]
            for a, b in zip(points[:-1], points[1:]):
                cut += [.75 * a + .25 * b, .25 * a + .75 * b]
            cut = np.array(cut + [points[-1]])
            if not self._positions_free(_resample(cut, max(count, 2))):
                break
            points = cut
        return _resample(points, count)

    def _route_start_ineligible(self, current, cells, timed):
        """route_start cell_centre_v1: None when a row may be rebuilt from its start cell's centre, else why not. The
        row must start from rest (untimed, or timed with v0 = 0), and its first native path cell must be the camera's
        current cell (the same float32 cell lookup as the free check) and a member of the dense free graph."""
        import torch
        if timed is not None and float(timed.get('v0') or 0.) > 1e-6:
            return 'moving_start'
        cells = np.asarray(cells)
        if len(cells) < 2:
            return 'single_cell_path'
        voxel_map = self._evidence.voxel_map
        position = np.asarray(current, dtype=float)[:3, 3][None]
        index = _array(voxel_map.xyz_2_index(torch.as_tensor(position, dtype=torch.float32, device=self.device)))
        first = tuple(int(v) for v in cells[0])
        if first != tuple(int(v) for v in np.asarray(index).astype(int).reshape(-1, 3)[0]):
            return 'start_cell_not_current'
        if first not in voxel_map.graph.dense_graph:
            return 'start_cell_off_graph'
        return None

    def _route_is_free(self, matrices):
        if len(matrices) == 0:
            return True
        return self._positions_free(np.stack([np.asarray(matrix)[:3, 3] for matrix in matrices]))

    def _positions_free(self, points):
        import torch
        voxel_map = self._evidence.voxel_map
        graph = voxel_map.graph.dense_graph
        self._check_recovery_deadline("native_route_free_check")
        # One device lookup per route; same float32 arithmetic as per-pose calls.
        current = _array(self._evidence.current_pose)[:3, 3]
        positions = np.vstack([current, points])
        indices = _array(voxel_map.xyz_2_index(torch.as_tensor(positions, dtype=torch.float32,
                                                              device=self.device))).astype(int).reshape(-1, 3)
        start, leaving = tuple(indices[0].tolist()), True
        # route_rules check_v1: a route that starts at the predicted take-over pose is in that pose's cell at first
        route_start = getattr(self, '_route_start_cell', None)
        self._route_free_failure = None
        # route_free_check clearance_v1 (planning strategy, 2026-11-07): a sampled route point whose cell is outside
        # the dilated free graph still passes when the cell is observed free and its centre's distance to the
        # nearest native occupied cell boundary is at least the declared planner margin (body radius + contact).
        # The cell dilation excludes every free cell adjacent to an occupied one (0.2 m cells against a 0.155 m
        # margin), so a 0.6 m door keeps one 0.2 m column and a resampled polyline clips its sides (L1g-01: 328
        # rows refused, 165 at the first step from a rest position in the band). The body check stays with the
        # reactive layer's certification; this is the planning prior.
        clearance = self._route_clearance() if getattr(self, 'route_free_check', 'graph_v0') == 'clearance_v1' else None
        for offset, index in enumerate(indices[1:]):
            key = tuple(index.tolist())
            # The camera may rest off-graph (a timed brake ends between waypoints);
            # points still inside its own cell are where it already is.
            leaving = leaving and (key == start or key == route_start)
            if not leaving and key not in graph and not (clearance is not None and clearance(key)):
                self._route_free_failure = offset
                return False
        return True

    def _clearance_grid_cache(self):
        """``(grid, free, dim)``: metres of clearance per cell to the nearest native occupied cell boundary and the
        observed-free mask, cached per occupancy (as goal_actions._clearance_paths)."""
        import hashlib
        from raum.planning.goal_actions import clearance_grid
        voxel = self._evidence.voxel_map
        dim = tuple(int(x) for x in _array(voxel.dim))
        occupied = _array(voxel.occ_mask).astype(bool).reshape(-1)
        digest = hashlib.sha1(np.packbits(occupied).tobytes()).hexdigest()
        cached = getattr(self, '_route_clearance_cache', None)
        if cached is None or cached[0] != digest:
            free = _array(voxel.free_mask).astype(bool).reshape(dim)
            cached = self._route_clearance_cache = (digest, clearance_grid(occupied, dim, _array(voxel.size)), free)
        return cached[1], cached[2], dim

    def _centred(self, points, c0=ROUTE_CENTRING_M, reach_m=ROUTE_CENTRING_REACH_M, step_m=.05):
        """route_centring clearance_v1 (planning strategy, 2026-11-07): every route point but the first and last
        with less than ``c0`` of clearance moves horizontally, by at most ``reach_m``, to the observed-free cell
        of greatest clearance around it (doorways and corridors are passed on their centre line; L1i-01: the
        certified route into the SE room grazed the 0.6 m door's jamb and the platform refused the command)."""
        import torch
        voxel = self._evidence.voxel_map
        grid, free, dim = self._clearance_grid_cache()
        points = np.array(points, dtype=float)
        if len(points) < 3:
            return points
        bbox0 = _array(voxel.bbox)[0]
        size = np.broadcast_to(_array(voxel.size).reshape(-1), (3,))
        steps = np.arange(-reach_m, reach_m + 1e-9, step_m)
        offsets = np.array([[dx, 0., dz] for dx in steps for dz in steps])
        offsets = offsets[np.argsort(np.linalg.norm(offsets, axis=1), kind='stable')]   # nearest first: ties stay close

        def cell(q):
            idx = np.floor((q - bbox0) / size).astype(int)
            if np.any(idx < 0) or np.any(idx >= dim):
                return None
            return tuple(idx.tolist())
        # The move ramps in with the arc length from the start (L1j-01 attempt 2: full moves next to the body put
        # a 0.09 m lateral jog into the first route points, and the turn-end view failed at 0.13 m: 415 rows).
        arc = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        for i in range(1, len(points) - 1):
            here = cell(points[i])
            if here is None or not free[here] or grid[here] >= c0:
                continue
            best, best_c = None, float(grid[here])
            for d in offsets:
                c = cell(points[i] + d)
                if c is None or not free[c] or float(grid[c]) <= best_c + 1e-9:
                    continue
                best, best_c = d, float(grid[c])
            if best is not None:
                points[i] = points[i] + best * min(1., float(arc[i]) / ROUTE_CENTRING_RAMP_M)
        return points

    def _point_clearance(self, point):
        """Metres of native clearance at a point (its cell's centre to the nearest occupied cell boundary), None
        outside the grid or in a cell not observed free."""
        voxel = self._evidence.voxel_map
        grid, free, dim = self._clearance_grid_cache()
        bbox0 = _array(voxel.bbox)[0]
        size = np.broadcast_to(_array(voxel.size).reshape(-1), (3,))
        idx = np.floor((np.asarray(point, float) - bbox0) / size).astype(int)
        if np.any(idx < 0) or np.any(idx >= dim):
            return None
        key = tuple(idx.tolist())
        return float(grid[key]) if free[key] else None

    def _route_clearance(self):
        """clearance_v1: ``key -> bool`` for cells outside the free graph (observed free, clearance >= margin)."""
        voxel = self._evidence.voxel_map
        grid, free, dim = self._clearance_grid_cache()
        margin = getattr(self._evidence, 'safety_margin_m', None)
        margin = float(np.max(_array(voxel.size))) if margin is None else float(margin)

        def ok(key):
            if any(k < 0 or k >= d for k, d in zip(key, dim)):
                return False
            return bool(free[key]) and float(grid[key]) >= margin - 1e-9
        return ok

    def _plan(self, now):
        import torch
        self._check_recovery_deadline("planning_entry")
        planner, evidence = self._planner, self._evidence
        executable_routes = self.route_policy == EXECUTABLE_ROUTE_CONTRACT
        sampling_start = time.perf_counter()
        current = _se3(evidence.current_pose)
        if np.any(current[:3, 3] < [-10, -10, -4]) or np.any(current[:3, 3] >= [10, 10, 4]):
            self._diagnostics["operational_boundary_encounter"] = True
            raise RuntimeError("estimated executed pose left configured operational volume")
        planner.pose = torch.as_tensor(current, dtype=torch.float32).cpu()
        evidence.voxel_map.update_graph(planner.get_robot_space(evidence.voxel_map))
        self._check_recovery_deadline("native_graph_update_completed")
        # Preserve the original random pool and RNG before any opt-in ROI draws.
        try:
            candidates = planner.generate_random_candidates(evidence.voxel_map, 50).cpu()
            self._check_recovery_deadline("native_candidate_generation_completed")
        except ValueError as exc:
            if "cannot be empty" in str(exc) or "must be greater than 0" in str(exc):
                return self._refresh("no free native random candidate positions")
            raise
        generation = dict(policy=self.candidate_policy, total_budget=50,
                          random_pool_count=len(candidates), random_candidate_count=len(candidates),
                          roi_candidate_count=0)
        self._diagnostics.update(candidate_policy=self.candidate_policy, candidate_generation=generation)
        pool_origins = [dict(kind="native_random", sample_index=int(i)) for i in range(len(candidates))]
        if self.candidate_policy == "frontier_roi_v1":
            from raum.planning.candidates import generate_frontier_roi_candidates
            if candidates.shape != (50, 4, 4) or not torch.isfinite(candidates).all():
                raise ValueError("frontier ROI requires the finite native 50-random pool")
            roi, roi_origins, roi_diagnostics = generate_frontier_roi_candidates(planner, evidence.voxel_map)
            self._check_recovery_deadline("frontier_roi_candidate_generation_completed")
            generation.update(roi_diagnostics)
            remainder = 50 - len(roi)
            candidates = torch.cat([roi, candidates[:remainder]])
            pool_origins = roi_origins + pool_origins[:remainder]
            generation["random_candidate_count"] = remainder
            positions = candidates[:, :3, 3].numpy()
            generation["candidate_duplicate_position_count"] = len(positions) - len(np.unique(positions, axis=0))
        generation["candidate_count_before_current_filter"] = len(candidates)
        mask = torch.linalg.norm(candidates[:, :3, 3] - planner.pose[:3, 3], dim=1) > 1e-6
        origins = ([pool_origins[int(i)] for i in np.flatnonzero(_array(mask))]
                   if executable_routes else [])
        candidates = candidates[mask]
        generation["candidate_count_after_current_filter"] = len(candidates)
        entries = evidence.ledger.eligible(now, limit=8) if self.variant == "return" else []
        if entries:
            extra = torch.as_tensor(np.stack([entry.pose_c2w_cv for entry in entries]), dtype=torch.float32)
            extra_mask = torch.linalg.norm(extra[:, :3, 3] - planner.pose[:3, 3], dim=1) > 1e-6
            extra_origins = ([dict(kind="ledger_return",source_id=entries[int(i)].source_id)
                              for i in np.flatnonzero(_array(extra_mask))] if executable_routes else [])
            extra = extra[extra_mask]
            if len(extra):
                self._check_recovery_deadline("native_return_path_search_entry")
                extra_paths, extra_lengths = planner.path_planner.search_goal(current[:3, 3], extra[:, :3, 3].numpy(), evidence.voxel_map)
                self._check_recovery_deadline("native_return_path_search_completed")
                if executable_routes and any(np.isfinite(length) and len(path) == 0
                                             for path,length in zip(extra_paths,extra_lengths)):
                    raise ValueError("reachable native candidate has an empty path")
                extra_reachable = np.isfinite(extra_lengths) & np.array([len(path) > 0 for path in extra_paths])
                candidates = torch.cat([candidates, extra[torch.as_tensor(extra_reachable)]])
                if executable_routes:
                    origins.extend(origin for origin,ok in zip(extra_origins,extra_reachable) if ok)
        if len(candidates) == 0:
            return self._refresh("no noncurrent native candidate positions")
        self._sync()
        self._diagnostics["candidate_sampling_wall_s"] = time.perf_counter() - sampling_start
        path_start = time.perf_counter()
        self._check_recovery_deadline("native_candidate_path_search_entry")
        paths, lengths = planner.path_planner.search_goal(current[:3, 3], candidates[:, :3, 3].numpy(), evidence.voxel_map)
        self._check_recovery_deadline("native_candidate_path_search_completed")
        self._diagnostics["path_search_wall_s"] = time.perf_counter() - path_start
        if executable_routes and any(np.isfinite(length) and len(path) == 0
                                     for path,length in zip(paths,lengths)):
            raise ValueError("reachable native candidate has an empty path")
        reachable = np.isfinite(lengths) & np.array([len(path) > 0 for path in paths])
        catalog = []
        if executable_routes:
            self._diagnostics.update(candidate_catalog=catalog,candidates=[],candidate_count=len(candidates),
                                     reachable_count=int(reachable.sum()))
            for index in range(len(candidates)):
                catalog.append(dict(candidate=index, origin=origins[index],
                    current_pose_c2w_cv=current.tolist(), candidate_pose_c2w_cv=_diagnostic_array(candidates[index]),
                    native_path_cells=_diagnostic_array(paths[index]), native_path_length=float(lengths[index]) if np.isfinite(lengths[index]) else None,
                    reachable=bool(reachable[index]), chosen_rotation=None, native_output_count=None,
                    controller_executable=None, route_feasible=False, stage="path_search_completed"))
        if not reachable.any():
            return self._refresh("no reachable native candidates")
        shim = SimpleNamespace(resolution=evidence.resolution, intrinsic=evidence.intrinsic,
                               depth_range=[0., 5.], has_missing_surface=False)
        utility_start = time.perf_counter()
        self._check_recovery_deadline("native_candidate_utility_entry")
        out = planner.cal_utility(None, evidence.voxel_map, candidates.clone(), shim,
                                  evidence.sampler, evidence.hash_map, evidence.metric_map)
        self._sync()
        self._check_recovery_deadline("native_candidate_utility_completed")
        self._diagnostics["candidate_utility_wall_s"] = time.perf_counter() - utility_start
        utilities = _array(out["utility"]).astype(float)
        if utilities.shape != (len(candidates),) or not np.isfinite(utilities).all():
            raise ValueError("native candidate utility is nonfinite or has invalid shape")
        if "metric_mean" in out:
            planner.path_length_factor = out["metric_mean"]
        maximum = max(float(np.max(utilities)), 0.)
        diagnostics, routes, opportunities, projected_actions = [], {}, {}, {}
        if executable_routes:
            self._diagnostics["candidates"] = diagnostics
        scores = np.full(len(candidates), -np.inf)
        feasible = np.zeros(len(candidates), dtype=bool)
        headings_start = time.perf_counter()
        time_normalized = self.variant in ("return", "time-only")
        if time_normalized:
            # Score every actual heading before choosing the best free route.
            # Time-only keeps this exact scorer, without consulting the ledger.
            for index in np.flatnonzero(reachable):
                self._check_recovery_deadline("native_time_heading_entry")
                check_start = time.perf_counter()
                if executable_routes:
                    row = catalog[int(index)]
                    row.update(stage="ledger_and_heading", utility=float(utilities[index]),
                               score=None, execution_s=None, own_score_rank=None)
                    diagnostics.append(row)
                entry = (evidence.ledger.opportunity(_array(candidates[index, :3, 3]), now, radius=.5)
                         if self.variant == "return" else None)
                deficit = entry.rejected_fraction if entry is not None else 0.
                metric, rays = out["metric"][index], out["ray"][index]
                if entry is not None:
                    metric = torch.cat([metric, metric.new_tensor([.25 * deficit * (maximum or 1.)])])
                    rays = torch.cat([rays, rays.new_tensor(entry.heading).reshape(1, 3)])
                if executable_routes:
                    row.update(ledger_source_id=entry.source_id if entry is not None else None,
                               ledger_deficit=deficit, stage="heading_selection")
                rotation, _, _ = planner.view_choose(metric, out["visible"][index], rays, out["ray_voxel"][index])
                if executable_routes:
                    row["chosen_rotation"] = _diagnostic_array(rotation)
                    try:
                        route, action, projection = self._project_executable_route(current,rotation,paths[index],row)
                    except CandidateNoMotion as exc:
                        row.update(stage="rejected", rejection_class=exc.reason, rejected=str(exc),
                                   controller_executable=False, route_feasible=False,
                                   heading_route_check_wall_s=time.perf_counter()-check_start)
                        continue
                    projected_actions[int(index)] = (action,projection)
                else:
                    route = self._native_route(current, rotation, paths[index])
                free = self._route_is_free(route)
                execution = route_execution_time(current, route, self.motion)
                normalized = float(utilities[index] / maximum) if maximum > 0 else 0.
                score = (normalized + .25 * deficit) / (max(execution, .05) + self._compute_ewma)
                if not np.isfinite(execution) or not np.isfinite(score):
                    raise ValueError("time-normalized native route score or execution time is nonfinite")
                scores[index] = score
                feasible[index] = free
                if free:
                    routes[index], opportunities[index] = route, entry
                values = {"candidate": int(index), "utility": float(utilities[index]),
                    "utility_normalized": normalized, "ledger_deficit": deficit,
                    "ledger_source_id": entry.source_id if entry is not None else None,
                    "execution_s": execution, "compute_estimate_s": self._compute_ewma, "score": score,
                    "ledger_direction_weight": .25 * deficit * (maximum or 1.),
                    "route_feasible": bool(free), "heading_route_check_wall_s": time.perf_counter() - check_start}
                if executable_routes:
                    row.update(values,stage="evaluated")
                else:
                    row = values
                if not free:
                    row["rejected"] = "native smoothed route leaves free graph"
                if not executable_routes:
                    diagnostics.append(row)
                self._check_recovery_deadline("native_time_heading_completed")
            score_order = np.argsort(-scores, kind="stable")
            score_order = score_order[np.isfinite(scores[score_order])]
            ranks = {int(index): rank + 1 for rank, index in enumerate(score_order)}
            for row in diagnostics:
                row["own_score_rank"] = ranks.get(row["candidate"]) if executable_routes else ranks[row["candidate"]]
        else:
            scores = _array(planner.cal_view_scores(out["utility"], lengths)).astype(float)
            if scores.shape != (len(candidates),):
                raise ValueError("native candidate score has invalid shape")
            if not np.isfinite(scores[reachable]).all():
                raise ValueError("native candidate score is nonfinite")
            scores[~reachable] = -np.inf
            score_order = np.argsort(-scores, kind="stable")
            score_order = score_order[np.isfinite(scores[score_order])]
            # Preserve native scores; lazily test headings/routes in stable
            # descending order until the highest-scored feasible route is found.
            for rank, index in enumerate(score_order, start=1):
                self._check_recovery_deadline("native_score_heading_entry")
                check_start = time.perf_counter()
                if executable_routes:
                    row = catalog[int(index)]
                    row.update(stage="heading_selection", own_score_rank=rank,
                               utility=float(utilities[index]), native_score=float(scores[index]))
                    diagnostics.append(row)
                rotation, _, _ = planner.view_choose(out["metric"][index], out["visible"][index],
                                                     out["ray"][index], out["ray_voxel"][index])
                if executable_routes:
                    row["chosen_rotation"] = _diagnostic_array(rotation)
                    try:
                        route, action, projection = self._project_executable_route(current,rotation,paths[index],row)
                    except CandidateNoMotion as exc:
                        row.update(stage="rejected", rejection_class=exc.reason, rejected=str(exc),
                                   controller_executable=False, route_feasible=False,
                                   heading_route_check_wall_s=time.perf_counter()-check_start)
                        continue
                    projected_actions[int(index)] = (action,projection)
                else:
                    route = self._native_route(current, rotation, paths[index])
                free = self._route_is_free(route)
                values = {"candidate": int(index), "own_score_rank": rank,
                       "utility": float(utilities[index]), "native_score": float(scores[index]),
                       "route_feasible": bool(free),
                       "heading_route_check_wall_s": time.perf_counter() - check_start}
                if executable_routes:
                    row.update(values,stage="evaluated")
                else:
                    row = values
                if free:
                    feasible[index] = True
                    routes[index] = route
                    row["execution_s"] = route_execution_time(current, route, self.motion)
                    if not executable_routes:
                        diagnostics.append(row)
                    break
                row["rejected"] = "native smoothed route leaves free graph"
                if not executable_routes:
                    diagnostics.append(row)
        self._sync()
        self._check_recovery_deadline("native_heading_scoring_completed")
        self._diagnostics.update(heading_scoring_wall_s=time.perf_counter() - headings_start,
            route_contract=self.route_policy, score_order=[int(index) for index in score_order],
            candidate_count=len(candidates), reachable_count=int(reachable.sum()), candidates=diagnostics,
            rejected_candidate_ranks=[{"candidate": row["candidate"], "own_score_rank": row["own_score_rank"]}
                                      for row in diagnostics if not row["route_feasible"]],
            route_checks_performed=len(diagnostics), utility_max=maximum,
            scorer="normalized_utility_plus_deficit_over_execution_and_compute" if time_normalized else "native_cal_view_scores")
        if not feasible.any():
            return self._refresh("no feasible native route with finite own score")
        selected = int(np.argmax(np.where(feasible, scores, -np.inf)))
        if executable_routes:
            self._diagnostics["selected_candidate_origin"] = origins[selected]
        self._diagnostics["selected_own_score_rank"] = next(row["own_score_rank"] for row in diagnostics
                                                           if row["candidate"] == selected)
        projection_start = time.perf_counter()
        if executable_routes:
            action, projection = projected_actions[selected]
        else:
            action, projection = relative_truncated_action(current, routes[selected], self.motion)
        self._check_recovery_deadline("route_projection_completed")
        self._diagnostics["route_projection_wall_s"] = time.perf_counter() - projection_start
        entry = opportunities.get(selected)
        # A command is not an achieved return. Reconcile this pending intent
        # using a later fresh estimated pose before spending the attempt budget.
        pending = None
        last = action.waypoints[-1]
        issued_position = current[:3, 3] + current[:3, :3] @ last.position
        if entry is not None and np.linalg.norm(issued_position - entry.position) <= .5:
            self._pending_recovery = {"source_id": entry.source_id, "issued_time_s": now,
                                      "position": entry.position.copy(), "heading": entry.heading.copy()}
            pending = entry.source_id
        self._refresh_count = 0
        self._diagnostics.update(state="planning", candidate_count=len(candidates),
                                 reachable_count=int(reachable.sum()), selected_candidate=selected,
                                 candidates=diagnostics, utility_max=maximum, projection=projection,
                                 pending_recovery_source_id=pending,
                                 attempt_semantics=("count only later fresh executed pose within 0.5m and 10deg of recovery view"
                                                    if self.variant == "return" else "disabled; arm does not consume return ledger"),
                                 executed_pose_c2w_cv=current.tolist())
        # Do not set planner.pose to an issued target; the next call overwrites
        # it with the next actual sensor estimate after rejected/truncated motion.
        return action

    def act(self, observation: Observation):
        started_monotonic = time.monotonic()
        started = time.perf_counter()
        self._act_deadline_monotonic_s = self._deadline_last_check_s = None
        self._act_deadline_context = None
        self._diagnostics = {"variant": self.variant, "snapshot_time_s": float(observation.time),
                             "worker_preset": self.preset,
                             "online_gaussian_mapping": self.preset == "activebench_sync_v1",
                             "profile_stages": self.profile_stages,
                             "rgb_support_policy": self.rgb_support_policy,
                             "rgb_ray_policy": self.rgb_ray_policy,
                             "route_contract": self.route_policy,
                             "motion_admission_policy":self.motion_admission_policy,
                             "candidate_policy": self.candidate_policy,
                             "bootstrap_policy": self.bootstrap_policy,
                             "first_bootstrap_ready_event": self._first_bootstrap_ready_event,
                             "ledger_enabled": self.variant == "return",
                             "evidence_variant": "neutral" if self.variant == "neutral" else "filtered",
                             "compute_estimate_s": self._compute_ewma,
                             "compute_estimate_scope": "complete local act including Estimator RPC; outer benchmark agent RPC is charged by runner and unobservable to local EWMA",
                             "setup_treatment": "lazy worker/prewarm in first act, fully charged",
                             "native_export": ("unavailable; frontend-only preset has no online Gaussian map"
                                               if self.preset == "activebench_frontend_only_v1"
                                               else "undeclared; strict deadline map export not validated"),
                             "operational_volume": [[-10., -10., -4.], [10., 10., 4.]],
                             "bootstrap_cycles": self.bootstrap_cycles,
                             "bootstrap_max_moves": 4 * self.bootstrap_cycles,
                             "bootstrap_budget_s": self.bootstrap_budget_s,
                             "declared_motion": {"speed": self.speed, "yaw_rate": self.yaw_rate, "pitch_rate": self.pitch_rate}}
        try:
            self._establish_recovery_deadline(observation.time, started_monotonic)
            self._check_recovery_deadline("act_sensor_entry")
            frames = self._frames(observation)
            if self.rgb_support_policy != "none":
                self._detect_support_loss(frames, observation.time)
                self._establish_recovery_deadline(observation.time, started_monotonic)
                self._check_recovery_deadline("support_detection_completed")
                if (self._support_epoch_start_s is not None
                        and observation.time - self._support_epoch_start_s >= 30.):
                    raise RuntimeError("exact-zero support recovery exhausted 30s charged time before ingest")
            synthesis = observation.imu_calibration["synthesis"]
            delayed = synthesis == "causal_delayed_centered_v2"
            frequency = observation.imu_calibration.get("frequency_hz",
                        observation.imu_calibration.get("config", {}).get("frequency", 100.))
            latency = 1. / frequency if delayed else 0.
            self._diagnostics.update(sensor_synthesis=synthesis, sample_latency_s=latency)
            if delayed and len(observation.imu_samples) == 0:
                self._startup_frames.extend(frames)
                if self._support_epoch_start_s is not None:
                    raise RuntimeError("exact-zero bootstrap/support failure before metric initialization and actual inertial BA")
                self._diagnostics.update(state="sensor_warmup", warmup_hover_s=2 * latency,
                                         pending_startup_rgb_count=len(self._startup_frames))
                return AgentAction.hover(2 * latency)
            if self._startup_frames:
                frames = self._startup_frames + frames
                self._startup_frames = []
            worker_start = time.perf_counter()
            if self._bootstrap_start_time is None:
                self._bootstrap_start_time = observation.time
            self._ensure_client()
            self._check_recovery_deadline("native_ingest_entry")
            intr = observation.intrinsics
            snapshot = self._client.ingest(frames, observation.imu_samples, observation.imu_calibration,
                                    observation.time, camera_intrinsics_px=[intr.fx, intr.fy, intr.cx, intr.cy],
                                    **({"recovery_epoch_start_s": self._support_epoch_start_s}
                                       if self.rgb_support_policy != "none" else {}),
                                    **({"remaining_budget_s": self._act_deadline_monotonic_s-time.monotonic()}
                                       if self._act_deadline_monotonic_s is not None else {}))
            self._check_recovery_deadline("native_ingest_completed")
            from raum.perception.worker_client import validate_motion_admission
            validate_motion_admission(dict(snapshot,snapshot_time_s=observation.time),self.motion_admission_policy)
            if "motion_admission" in snapshot:
                self._diagnostics["motion_admission"]=snapshot["motion_admission"]
            if snapshot.get("online_gaussian_mapping") is not (self.preset == "activebench_sync_v1"):
                raise ValueError("native estimator snapshot Gaussian mapping declaration disagrees with named method preset")
            self._diagnostics.update(worker_wall_s=time.perf_counter() - worker_start,
                arriving_rgb_count=len(frames), processed_rgb_count=snapshot.get("processed_rgb_count"),
                pending_rgb_count=snapshot.get("pending_rgb_count"), input_watermark_s=snapshot.get("input_watermark_s"),
                tracking_watermark_s=snapshot.get("tracking_watermark_s"),
                pending_sensor_rgb_count=snapshot.get("pending_sensor_rgb_count", 0),
                pending_gpu_count=snapshot.get("pending_gpu_count", 0),
                imu_watermark_s=snapshot.get("imu_watermark_s"), current_pose_time_s=snapshot.get("current_pose_time_s"),
                current_pose_kind=snapshot.get("current_pose_kind"), retained_keyframe_count=snapshot.get("retained_keyframe_count"),
                worker_timing=snapshot.get("timing"), inertial_ba_steps=snapshot.get("inertial_ba_steps"))
            sensor_pending = int(snapshot.get("pending_sensor_rgb_count", 0))
            rgb_pending = int(snapshot.get("pending_rgb_count", 0))
            gpu_pending = int(snapshot.get("pending_gpu_count", 0))
            sensor_times = snapshot.get("pending_sensor_rgb_times_s", [])
            bounded_sensor_pending = (delayed and rgb_pending == sensor_pending and len(sensor_times) == sensor_pending
                and all(np.isfinite(t) and 0 <= observation.time - t <= 2 * latency + 1e-8 for t in sensor_times))
            if (snapshot.get("finite_state_status") is not True or gpu_pending != 0
                    or (rgb_pending != 0 and not bounded_sensor_pending)):
                raise ValueError("native estimator snapshot is invalid or contains pending uncharged work")
            if self.rgb_support_policy != "none":
                recovery_action = self._support_recovery_action(snapshot, observation.time, started)
                if recovery_action is not None:
                    self._check_recovery_deadline("recovery_yaw_return")
                    return recovery_action
            bootstrap_completion_time = observation.time + (time.perf_counter() - started)
            if not self._metric_initialized and bootstrap_completion_time - self._bootstrap_start_time >= self.bootstrap_budget_s:
                raise RuntimeError("raum bootstrap exhausted %.3gs charged time including current native processing" % self.bootstrap_budget_s)
            if self.bootstrap_policy == "panorama_excitation_v1":
                if self._panorama_bootstrap is None:
                    from raum.policy.panorama import PanoramaBootstrapState
                    self._panorama_bootstrap = PanoramaBootstrapState(self.bootstrap_budget_s)
                self._diagnostics["panorama_bootstrap"] = self._panorama_bootstrap.diag
                if not self._metric_initialized:
                    bootstrap_action, bootstrap_diag = self._panorama_bootstrap.step(observation, snapshot, bootstrap_completion_time)
                    self._diagnostics["panorama_bootstrap"] = bootstrap_diag
                    charged_after_bootstrap = observation.time + (time.perf_counter() - started)
                    bootstrap_diag["charged_elapsed_s"] = float(charged_after_bootstrap - self._bootstrap_start_time)
                    if charged_after_bootstrap - self._bootstrap_start_time >= self.bootstrap_budget_s:
                        bootstrap_diag.update(readiness=False, failure_reason="charged budget exhausted including bootstrap helper work")
                        raise RuntimeError("panorama bootstrap exhausted charged budget including helper work")
                    self._check_recovery_deadline("panorama_bootstrap_completed")
                    if bootstrap_action is not None:
                        self._diagnostics["state"] = "panorama_bootstrap"
                        return bootstrap_action
            if not snapshot.get("metric_initialized") or int(snapshot.get("inertial_ba_steps", 0)) <= 0:
                if self.bootstrap_policy == "panorama_excitation_v1":
                    raise RuntimeError("panorama bootstrap lost initialized state after readiness")
                return self._bootstrap(bootstrap_completion_time)
            self._metric_initialized = True
            stamp = snapshot.get("current_pose_time_s")
            fresh = (stamp is not None and np.isfinite(stamp) and stamp <= observation.time
                     and abs(float(stamp) - observation.time) <= 1e-8
                     and snapshot.get("current_pose_kind") in ("retained_current", "causal_filler_current"))
            if not fresh or snapshot.get("current_pose_c2w_cv") is None:
                return self._refresh("initialized estimator current pose is stale or unavailable")
            _se3(snapshot["current_pose_c2w_cv"])
            if self._first_bootstrap_ready_event is None:
                ready_charged_time = observation.time + (time.perf_counter() - started)
                self._first_bootstrap_ready_event = dict(
                    bootstrap_policy=self.bootstrap_policy, snapshot_id=snapshot.get("snapshot_id"),
                    decision_source_time_s=float(observation.time), current_pose_source_id=snapshot.get("current_pose_source_id"),
                    current_pose_time_s=snapshot.get("current_pose_time_s"), current_pose_kind=snapshot.get("current_pose_kind"),
                    input_watermark_s=snapshot.get("input_watermark_s"), imu_watermark_s=snapshot.get("imu_watermark_s"),
                    local_charged_completion_time_s=float(ready_charged_time),
                    bootstrap_start_time_s=float(self._bootstrap_start_time),
                    bootstrap_elapsed_charged_s=float(ready_charged_time - self._bootstrap_start_time),
                    readiness_contract=("panorama_translated_online_consistency_not_absolute_scale_proof"
                        if self.bootstrap_policy == "panorama_excitation_v1" else "native_flag_inertial_ba_fresh_full_pose"))
                self._diagnostics["first_bootstrap_ready_event"] = self._first_bootstrap_ready_event
            map_start = time.perf_counter()
            if self._evidence is None:
                self._check_recovery_deadline("map_construction_entry")
                from raum.planning.evidence import R3ConEvidence
                self._evidence = R3ConEvidence(repo_root=self.repo_root, volume=[[-10, -10, -4], [10, 10, 4]],
                    voxel_size=.05, device=self.device, variant="neutral" if self.variant == "neutral" else "filtered",
                    depth_range=(0, 5), **({"rgb_ray_policy": self.rgb_ray_policy} if self.rgb_ray_policy != "none" else {}),
                    # Only the return variant reads evidence.ledger (reconcile is diagnostics otherwise).
                    **({} if self.variant == "return" else {"return_ledger": False}))
            self._check_recovery_deadline("map_rebuild_entry")
            map_diag = self._evidence.rebuild(snapshot, **({"deadline_monotonic_s": self._act_deadline_monotonic_s}
                    if self._act_deadline_monotonic_s is not None else {}))
            self._sync()
            self._check_recovery_deadline("map_rebuild_completed")
            raw = getattr(self._evidence, "raw_obstacles", None)
            if raw is not None:
                depth = np.asarray(raw["depth"])
                self._diagnostics["recent_raw_obstacle_observation"] = {
                    "source_id": raw["source_id"], "time_s": raw["time_s"],
                    "finite_positive_depth_fraction": float((np.isfinite(depth) & (depth > 0)).mean()),
                    "depth_encoding": raw.get("depth_encoding", "raw_estimated_depth_legacy"),
                    "rgb_ray_policy": self.rgb_ray_policy,
                    "execution_contract": "native confirmed-free graph plus configured robot space; suppression alone is not traversability",
                }
            pending = self._pending_recovery
            self._pending_recovery = None
            if self.variant == "return" and pending is not None and observation.time > pending["issued_time_s"]:
                current = _se3(self._evidence.current_pose)
                eligible = self._evidence.ledger.entries.get(pending["source_id"])
                if eligible is not None:
                    reached = np.linalg.norm(current[:3, 3] - eligible.position) <= .5
                    aligned = current[:3, 2] @ eligible.heading >= np.cos(np.deg2rad(10.))
                    if reached and aligned:
                        self._evidence.ledger.mark_attempt(eligible.source_id, observation.time)
                        self._diagnostics["confirmed_recovery_attempt_source_id"] = eligible.source_id
            self._diagnostics.update(map_rebuild_wall_s=time.perf_counter() - map_start, map=map_diag,
                action_source_time_s=float(stamp), action_source_age_s=observation.time - float(stamp))
            planning_start = time.perf_counter()
            self._ensure_planner()
            self._check_recovery_deadline("planner_construction_completed")
            import torch
            with torch.no_grad():
                action = self._plan(observation.time)
            self._sync()
            self._check_recovery_deadline("planning_completed")
            self._diagnostics["planning_wall_s"] = time.perf_counter() - planning_start
            if self._diagnostics.get("support_recovery_result") == "online_consistency_accepted_not_absolute_metric_proof":
                elapsed = observation.time + (time.perf_counter() - started) - self._diagnostics["support_recovery_epoch_start_s"]
                if elapsed >= 30.:
                    raise RuntimeError("exact-zero support recovery exhausted 30s charged time including resumed map/planning work")
            return action
        except Exception as exc:
            self._diagnostics.update(state="failure", failure_type=type(exc).__name__, failure=str(exc))
            if self._act_deadline_monotonic_s is not None:
                self._diagnostics["support_deadline_failure_remaining_s"] = self._act_deadline_monotonic_s-time.monotonic()
                evidence_diag = getattr(self._evidence, "diagnostics", {})
                if "deadline_exhaustion" in evidence_diag:
                    self._diagnostics["map_deadline_exhaustion"] = evidence_diag["deadline_exhaustion"]
            raise
        finally:
            wall = time.perf_counter() - started
            self._diagnostics["act_wall_s"] = wall
            if self._act_deadline_monotonic_s is not None:
                self._diagnostics["support_deadline_local_return_overshoot_s"] = max(0.,time.monotonic()-self._act_deadline_monotonic_s)
            if self._diagnostics.get("support_recovery_epoch_start_s") is not None:
                self._diagnostics["support_recovery_elapsed_charged_estimate_s"] = (
                    observation.time + wall - self._diagnostics["support_recovery_epoch_start_s"])
            if self._diagnostics.get("action_source_time_s") is not None:
                self._diagnostics["action_source_age_at_local_return_estimate_s"] = (
                    observation.time - self._diagnostics["action_source_time_s"] + wall)
            self._compute_ewma = max(.05, .75 * self._compute_ewma + .25 * wall)
            self._diagnostics["next_compute_estimate_s"] = self._compute_ewma
            if self._log is not None:
                self._log.write(json.dumps(self._diagnostics, allow_nan=False) + "\n")
                self._log.flush()
