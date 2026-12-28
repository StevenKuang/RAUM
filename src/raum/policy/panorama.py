"""Causal panorama survey and bounded excitation startup variant.

These screens establish online consistency only, never accurate metric scale,
executed ground-truth displacement or clearance from a learned depth prior.
"""

import copy
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from raum.ports.api import AgentAction
from raum.planning.evidence import validate_se3


def _wrap(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _angle(rotation):
    return float(np.degrees(Rotation.from_matrix(rotation).magnitude()))


def score_survey_rgb(rgb):
    """Central-crop RGB support/texture, independent of depth or geometry."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 4:
        raise ValueError("panorama survey requires uint8 RGB of at least 4x4")
    h, w = rgb.shape[:2]
    crop = rgb[h // 4:3 * h // 4, w // 4:3 * w // 4]
    usable = np.any(crop != 0, axis=2)
    luminance = crop.astype(float) @ np.array([.2126, .7152, .0722]) / 255.
    pairs = [usable[:, 1:] & usable[:, :-1], usable[1:] & usable[:-1]]
    differences = [np.abs(np.diff(luminance, axis=1)), np.abs(np.diff(luminance, axis=0))]
    count = sum(int(mask.sum()) for mask in pairs)
    fraction = sum(int(((difference > .03) & mask).sum())
                   for mask, difference in zip(pairs, differences)) / count if count else 0.
    support = float(usable.mean())
    return dict(usable_fraction=support, texture_fraction=float(fraction),
                score=float(support * fraction), eligible=support >= .5)


class PanoramaBootstrapState:
    """A bounded state machine receiving only causal sensors/native snapshots."""
    def __init__(self, budget_s=90.):
        self.budget_s = float(budget_s)
        self.phase = "initial_rest"
        self.started = None
        self.calibration = None
        self.rows = {}
        self.last_received_time = None
        self.rotations = {}
        self.rotation = np.eye(3)
        self.yaw = 0.
        self.integrated_time = None
        self.rest_force = self.rest_gyro = self.up = None
        self.pending_yaw = None
        self.survey_views = []
        self.selected = None
        self.legs = []
        self.current_leg = None
        self.cycle = 0
        self.cycle_ba_start = 0
        self.verify_anchor = None
        self.diag = dict(policy="panorama_excitation_v1", phase=self.phase, readiness=False,
            survey_steps_issued=0, survey_steps_completed=0, return_steps_issued=0,
            return_steps_completed=0, signed_sweep_deg=None, survey_views=self.survey_views,
            translation_legs=self.legs, cycle_count=0, cycle_checks=[],
            consistency_scope="causal online screen; accurate metric scale requires independent qualification",
            clearance_verified=False, commanded_path_length_m=0.)

    def _fail(self, reason):
        self.diag.update(failure_reason=reason, phase=self.phase, readiness=False)
        raise RuntimeError("panorama bootstrap: " + reason)

    def _sensors(self, observation):
        calibration = observation.imu_calibration
        if self.calibration is None:
            if (not isinstance(calibration, dict) or calibration.get("sensor_frame") != "camera_opencv"
                    or calibration.get("gyro_unit") != "rad/s" or calibration.get("accel_unit") != "m/s^2"
                    or calibration.get("time_unit") != "seconds"
                    or not np.array_equal(np.asarray(calibration.get("T_camera_body")), np.eye(4))):
                raise ValueError("panorama bootstrap requires calibrated co-located OpenCV SI IMU")
            self.calibration = copy.deepcopy(calibration)
        elif calibration != self.calibration:
            raise ValueError("panorama bootstrap sensor calibration changed")
        packet = np.asarray(observation.imu_samples, dtype=float)
        if (packet.ndim != 2 or packet.shape[1] != 7 or not np.isfinite(packet).all()
                or np.any(packet[:, 0] < 0) or np.any(packet[:, 0] > observation.time)
                or np.any(np.diff(packet[:, 0]) <= 0)):
            raise ValueError("panorama bootstrap requires finite causal ordered IMU rows")
        for row in packet:
            stamp = float(row[0])
            if stamp in self.rows:
                if not np.array_equal(row, self.rows[stamp]):
                    raise ValueError("panorama bootstrap conflicting repeated IMU timestamp")
                continue
            if self.last_received_time is not None and stamp <= self.last_received_time:
                raise ValueError("panorama bootstrap new IMU source regressed")
            if self.last_received_time is not None and stamp - self.last_received_time > .03 + 1e-9:
                raise ValueError("panorama bootstrap IMU gap exceeds 0.03s")
            self.rows[stamp] = row.copy()
            self.last_received_time = stamp
            if self.integrated_time is not None:
                dt = stamp - self.integrated_time
                increment = (row[1:4] - self.rest_gyro) * dt
                self.yaw += float((self.rotation @ increment) @ self.up)
                self.rotation = self.rotation @ Rotation.from_rotvec(increment).as_matrix()
                self.rotations[stamp] = self.rotation.copy()
                self.integrated_time = stamp
        self.diag.update(unique_imu_count=len(self.rows), gyro_source_start_s=min(self.rows) if self.rows else None,
                         gyro_source_cutoff_s=self.last_received_time,
                         rgb_source_cutoff_s=float(observation.time), accumulated_yaw_deg=float(np.degrees(self.yaw)),
                         gyro_rotation_c2initial=self.rotation.tolist())

    def _view(self, observation):
        return dict(time_s=float(observation.time), rgb_path=observation.rgb_path,
                    rgb_sha256=hashlib.sha256(np.asarray(observation.rgb).tobytes()).hexdigest(),
                    heading_rad=float(self.yaw), **score_survey_rgb(observation.rgb))

    def _endpoint(self, observation, snapshot):
        result = dict(time_s=float(observation.time), metric_initialized=snapshot.get("metric_initialized") is True,
                      inertial_ba_steps=int(snapshot.get("inertial_ba_steps", 0)),
                      pose_time_s=snapshot.get("current_pose_time_s"),
                      pose_kind=snapshot.get("current_pose_kind"), source_id=snapshot.get("current_pose_source_id"),
                      snapshot_id=snapshot.get("snapshot_id"), pose_c2w_cv=None, usable=False)
        if (result["metric_initialized"] and result["inertial_ba_steps"] > 0
                and result["pose_time_s"] == observation.time
                and result["pose_kind"] in ("retained_current", "causal_filler_current")
                and snapshot.get("current_pose_c2w_cv") is not None):
            result["pose_c2w_cv"] = validate_se3(snapshot["current_pose_c2w_cv"]).tolist()
            result["usable"] = True
        if result["source_id"] is None:
            for frame in snapshot.get("keyframes", []):
                if frame["time_s"] == observation.time:
                    result["source_id"] = frame["source_id"]
                    break
        return result

    def _issue_yaw(self, angle, observation, survey):
        key = "survey_steps_issued" if survey else "return_steps_issued"
        self.diag[key] += 1
        self.pending_yaw = dict(issue_time_s=float(observation.time), gyro_begin_s=self.integrated_time,
                                begin_yaw_rad=self.yaw, commanded_yaw_rad=float(angle), tail_hover_used=False)
        self.diag["pending_yaw"] = self.pending_yaw
        return AgentAction.move_rel([0., 0., 0.], dyaw=angle)

    def _finish_yaw(self, observation, survey):
        pending = self.pending_yaw
        delta = self.yaw - pending["begin_yaw_rad"]
        degrees = float(np.degrees(delta))
        expected = float(np.degrees(pending["commanded_yaw_rad"]))
        valid = 35 <= degrees <= 55 if survey else abs(degrees - expected) <= 10 and degrees * expected > 0
        if not valid:
            cutoff = self.integrated_time
            delayed_tail = (self.calibration.get("synthesis") == "causal_delayed_centered_v2"
                            and cutoff is not None and 0 < observation.time - cutoff <= .03 + 1e-9)
            short = degrees < 35 if survey else abs(degrees) < abs(expected)
            if delayed_tail and short and not pending["tail_hover_used"]:
                pending["tail_hover_used"] = True
                return AgentAction.hover(.2)
            self._fail("measured yaw step is absent, reversed or outside its rotation bounds")
        key = "survey_steps_completed" if survey else "return_steps_completed"
        self.diag[key] += 1
        self.diag.setdefault("completed_yaw", []).append(dict(pending, end_time_s=float(observation.time),
            gyro_end_s=self.integrated_time, measured_yaw_deg=degrees, purpose="survey" if survey else "return"))
        self.pending_yaw = None
        self.diag["pending_yaw"] = None
        return None

    def _issue_leg(self, observation, snapshot):
        index = (len(self.legs)) % 4
        axis = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]], dtype=float)[index]
        self.current_leg = dict(cycle=self.cycle, leg=index, issue_time_s=float(observation.time),
            commanded_axis_cv=axis.tolist(), commanded_distance_m=.2,
            start=self._endpoint(observation, snapshot), end=None, completed=False,
            gyro_command_axis_initial=(self.rotation @ axis).tolist())
        self.legs.append(self.current_leg)
        self.diag["commanded_path_length_m"] = .2 * len(self.legs)
        return AgentAction.move_rel(.2 * axis)

    def _finish_leg(self, observation, snapshot):
        leg = self.current_leg
        leg["end"] = self._endpoint(observation, snapshot)
        leg["end_time_s"] = float(observation.time)
        leg["completed"] = True
        leg["pose_pair_provenance"] = "saved_causal_current_endpoints"
        if leg["start"]["usable"] and leg["end"]["usable"]:
            frames = {frame["source_id"]: frame for frame in snapshot.get("keyframes", [])}
            start, end = frames.get(leg["start"]["source_id"]), frames.get(leg["end"]["source_id"])
            if (start and end and start.get("depth_metric") is True and end.get("depth_metric") is True
                    and start["time_s"] == leg["start"]["time_s"] and end["time_s"] == leg["end"]["time_s"]):
                leg["retained_start_pose_c2w_cv"] = validate_se3(start["pose_c2w_cv"]).tolist()
                leg["retained_end_pose_c2w_cv"] = validate_se3(end["pose_c2w_cv"]).tolist()
                leg["pose_pair_provenance"] = "same_revision_retained_endpoints"

    def _excitation(self, leg, end):
        samples = []
        for stamp, row in self.rows.items():
            if leg["issue_time_s"] <= stamp <= end and stamp in self.rotations:
                residual = self.rotations[stamp] @ row[4:7] - self.rest_force
                norm = float(np.linalg.norm(residual))
                if norm >= .15:
                    samples.append(dict(time_s=stamp, residual_initial_m_s2=residual.tolist(), norm_m_s2=norm))
        best = None
        for i, first in enumerate(samples):
            for second in samples[i + 1:]:
                dot = float(np.dot(first["residual_initial_m_s2"], second["residual_initial_m_s2"])
                            / (first["norm_m_s2"] * second["norm_m_s2"]))
                strength = min(first["norm_m_s2"], second["norm_m_s2"])
                if dot <= -.5 and (best is None or strength > best[0]):
                    best = (strength, first, second, dot)
        return dict(window_start_s=leg["issue_time_s"], translation_end_s=leg["end_time_s"],
            window_end_s=float(end), threshold_samples=samples, passed=best is not None,
            start_stop_pair=(dict(start=best[1], stop=best[2], normalized_dot=best[3]) if best else None))

    def _cycle_check(self, snapshot, observation):
        poses, accelerations = [], []
        for leg in self.legs[-4:]:
            if leg["start"]["usable"] and leg["end"]["usable"]:
                start = np.asarray(leg.get("retained_start_pose_c2w_cv", leg["start"]["pose_c2w_cv"]))
                end = np.asarray(leg.get("retained_end_pose_c2w_cv", leg["end"]["pose_c2w_cv"]))
                delta = end[:3, 3] - start[:3, 3]
                length = float(np.linalg.norm(delta))
                axis = start[:3, :3] @ leg["commanded_axis_cv"]
                projection = float(delta @ axis)
                cosine = float(projection / length) if length > 0 else -1.
                passed = .05 <= length <= .40 and projection > 0 and cosine >= np.cos(np.pi / 4)
                leg["estimated_motion"] = dict(length_m=length, axis_projection_m=projection,
                    axis_error_deg=float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
                    displacement=delta.tolist(), passed=bool(passed))
                if passed:
                    poses.append((leg["leg"] // 2, delta / length))
            else:
                leg["estimated_motion"] = dict(passed=False, reason="missing_initialized_fresh_endpoint_pair")
            excitation = leg["excitation"]
            if excitation["passed"]:
                first = excitation["start_stop_pair"]["start"]
                accelerations.append((leg["leg"] // 2,
                    np.asarray(first["residual_initial_m_s2"]) / first["norm_m_s2"]))
        def spans_axes(vectors):
            return any(a != b and abs(float(x @ y)) <= np.cos(np.deg2rad(20))
                       for i, (a, x) in enumerate(vectors) for b, y in vectors[i + 1:])
        endpoint = self._endpoint(observation, snapshot)
        result = dict(cycle=self.cycle, checked_at_s=float(observation.time),
            initialized_fresh_current=endpoint["usable"], ba_start=self.cycle_ba_start,
            ba_end=endpoint["inertial_ba_steps"], ba_progress=endpoint["inertial_ba_steps"] > self.cycle_ba_start,
            noncollinear_pose_motion=bool(spans_axes(poses)), noncollinear_accelerometer_excitation=bool(spans_axes(accelerations)))
        result["passed"] = bool(endpoint["usable"] and result["ba_progress"]
                                and result["noncollinear_pose_motion"] and result["noncollinear_accelerometer_excitation"])
        self.diag["cycle_checks"].append(result)
        return result["passed"]

    def _geometry(self, observation, snapshot):
        endpoint = self._endpoint(observation, snapshot)
        if not endpoint["usable"]:
            self._fail("verification current state is not initialized and fresh")
        frames = {}
        for frame in snapshot.get("keyframes", []):
            if (frame["time_s"] > observation.time or frame.get("depth_metric") is not True):
                self._fail("verification retained geometry lacks causal metric declaration")
            pose = validate_se3(frame["pose_c2w_cv"])
            depth = np.load(frame["depth_path"], allow_pickle=False)
            if depth.ndim != 2 or not np.isfinite(depth).all() or depth.size == 0 or not np.all(depth > 0):
                self._fail("verification estimated depth is invalid or lacks positive disparity")
            frames[frame["source_id"]] = dict(pose=pose, depth=depth, time_s=frame["time_s"],
                                               depth_path=frame["depth_path"], payload_revision=frame.get("payload_revision"))
        return dict(endpoint=endpoint, frames=frames)

    def _verify(self, observation, snapshot):
        current = self._geometry(observation, snapshot)
        first = self.verify_anchor
        common = sorted(first["frames"].keys() & current["frames"].keys(), key=str)
        report = dict(first_time_s=first["endpoint"]["time_s"], second_time_s=float(observation.time),
                      common_source_count=len(common), sources=[], passed=False)
        self.diag["verification"] = report
        if len(common) < 2:
            self._fail("verification lacks two common retained sources")
        for sid in common:
            a, b = first["frames"][sid], current["frames"][sid]
            if a["time_s"] != b["time_s"] or a["depth"].shape != b["depth"].shape:
                self._fail("verification common source identity/grid changed")
            mask = (a["depth"] > 0) & (b["depth"] > 0)
            if not mask.any():
                self._fail("verification common source lacks positive depths")
            ratio = float(np.median(b["depth"][mask] / a["depth"][mask]))
            revision = float(np.linalg.norm(b["pose"][:3, 3] - a["pose"][:3, 3]))
            report["sources"].append(dict(source_id=sid, time_s=a["time_s"], median_depth_ratio=ratio,
                position_revision_m=revision, first_depth_path=a["depth_path"], second_depth_path=b["depth_path"],
                first_payload_revision=a["payload_revision"], second_payload_revision=b["payload_revision"]))
            if not .8 <= ratio <= 1.25 or revision > .10:
                self._fail("verification depth/pose revisions exceed stability bounds")
        delta = np.asarray(current["endpoint"]["pose_c2w_cv"])[:3, 3] - np.asarray(first["endpoint"]["pose_c2w_cv"])[:3, 3]
        report["hover_position_difference_m"] = float(np.linalg.norm(delta))
        if report["hover_position_difference_m"] > .10:
            self._fail("verification hover current position is unstable")
        report["passed"] = True

    def step(self, observation, snapshot, charged_now):
        """Return (action or None when ready, live JSON-safe diagnostics)."""
        if self.started is None:
            self.started = float(observation.time)
        self.diag.update(phase=self.phase, charged_elapsed_s=float(charged_now - self.started),
                         native_metric_initialized_provisional=snapshot.get("metric_initialized") is True,
                         native_inertial_ba_steps=int(snapshot.get("inertial_ba_steps", 0)))
        if charged_now - self.started >= self.budget_s:
            self._fail("%.3gs startup charged budget exhausted" % self.budget_s)
        if snapshot.get("finite_state_status") is not True:
            self._fail("native state is nonfinite")
        self._sensors(observation)
        action = self._step(observation, snapshot)
        self.diag.update(phase=self.phase, readiness=self.phase == "ready")
        return action, self.diag

    def _step(self, observation, snapshot):
        if self.phase == "initial_rest":
            self.survey_views.append(self._view(observation))
            self.phase = "rest_observation"
            self.rest_begin = float(observation.time)
            return AgentAction.hover(.2)
        if self.phase == "rest_observation":
            rows = np.array([row for stamp, row in self.rows.items() if self.rest_begin <= stamp <= observation.time])
            if len(rows) < 10:
                self._fail("initial rest lacks ten unique IMU rows")
            self.rest_force, self.rest_gyro = rows[:, 4:7].mean(0), rows[:, 1:4].mean(0)
            norm, std = float(np.linalg.norm(self.rest_force)), float(np.linalg.norm(rows[:, 4:7].std(0)))
            gyro_max = float(np.linalg.norm(rows[:, 1:4], axis=1).max())
            self.diag["rest"] = dict(begin_s=self.rest_begin, end_s=float(observation.time),
                first_imu_s=float(rows[0, 0]), last_imu_s=float(rows[-1, 0]), sample_count=len(rows),
                force_mean_m_s2=self.rest_force.tolist(), gyro_bias_rad_s=self.rest_gyro.tolist(),
                force_norm_m_s2=norm, force_std_m_s2=std, gyro_max_rad_s=gyro_max)
            if not 9.3 <= norm <= 10.3 or std >= .15 or gyro_max >= .05:
                self._fail("initial calibrated rest is inconsistent")
            self.up = self.rest_force / norm
            self.integrated_time = max(self.rows)
            self.rotations[self.integrated_time] = self.rotation.copy()
            self.phase = "survey"
            return self._issue_yaw(np.pi / 4, observation, True)
        if self.phase == "survey":
            waiting = self._finish_yaw(observation, True)
            if waiting is not None:
                return waiting
            count = self.diag["survey_steps_completed"]
            if count < 8:
                self.survey_views.append(self._view(observation))
                return self._issue_yaw(np.pi / 4, observation, True)
            sweep = float(np.degrees(self.yaw))
            closure = _angle(self.rotation)
            self.diag.update(signed_sweep_deg=sweep, sweep_closure_error_deg=closure,
                             survey_completed_time_s=float(observation.time))
            if not 340 <= sweep <= 380 or closure > 15:
                self._fail("measured panorama sweep or SO3 closure failed")
            eligible = [view for view in self.survey_views if view["eligible"]]
            if not eligible:
                self._fail("all panorama views lack RGB support")
            self.selected = max(eligible, key=lambda view: view["score"])
            self.diag["selected_view"] = self.selected
            self.phase = "return_heading"
        if self.phase == "return_heading":
            if self.pending_yaw is not None:
                waiting = self._finish_yaw(observation, False)
                if waiting is not None:
                    return waiting
            remaining = _wrap(self.selected["heading_rad"] - self.yaw)
            self.diag["selected_heading_error_deg"] = float(np.degrees(abs(remaining)))
            if abs(remaining) > np.deg2rad(10):
                if self.diag["return_steps_issued"] >= 4:
                    self._fail("selected heading not reached in four bounded turns")
                return self._issue_yaw(float(np.clip(remaining, -np.pi / 4, np.pi / 4)), observation, False)
            self.cycle = 1
            self.diag["cycle_count"] = self.cycle
            self.cycle_ba_start = int(snapshot.get("inertial_ba_steps", 0))
            self.phase = "translation"
            return self._issue_leg(observation, snapshot)
        if self.phase == "translation":
            self._finish_leg(observation, snapshot)
            self.phase = "translation_hover"
            return AgentAction.hover(.2)
        if self.phase == "translation_hover":
            self.current_leg["hover_end_time_s"] = float(observation.time)
            self.current_leg["excitation"] = self._excitation(self.current_leg, observation.time)
            if len(self.legs) % 4:
                self.phase = "translation"
                return self._issue_leg(observation, snapshot)
            if self._cycle_check(snapshot, observation):
                self.phase = "verification_first"
                return AgentAction.hover(.2)
            if self.cycle >= 2:
                self._fail("two excitation cycles failed online consistency")
            self.cycle = 2
            self.diag["cycle_count"] = self.cycle
            self.cycle_ba_start = int(snapshot.get("inertial_ba_steps", 0))
            self.phase = "translation"
            return self._issue_leg(observation, snapshot)
        if self.phase == "verification_first":
            self.verify_anchor = self._geometry(observation, snapshot)
            self.phase = "verification_second"
            return AgentAction.hover(.2)
        if self.phase == "verification_second":
            self._verify(observation, snapshot)
            self.phase = "ready"
            self.diag["ready_time_s"] = float(observation.time)
            return None
        if self.phase == "ready":
            return None
        self._fail("unknown startup phase")
