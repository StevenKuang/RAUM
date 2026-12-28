"""Method-owned observation/action metadata; source extraction is in provenance.json."""

from dataclasses import dataclass, field, replace

import copy

from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from .camera import CameraIntrinsics, CameraPose

def pose_to_list(pose: CameraPose) -> List[float]:
    return pose.as_list()

def pose_from_list(values: Sequence[float]) -> CameraPose:
    return CameraPose.from_xyz_yaw_pitch(values[:3], yaw=float(values[3]), pitch=float(values[4]))

@dataclass
class StreamFrame:
    """One passively-recorded trajectory frame delivered with an Observation.

    Protocol v3: the runner samples the executed trajectory at the
    reconstruction interval (1 Hz) and hands those frames to the agent in the
    next Observation, so every method sees the same stream its Tier-2
    evaluation will be trained on. Frames are persisted as files; agents load
    pixels lazily, and RPC sends file paths.
    """

    pose: Optional[CameraPose]
    time: float
    rgb_path: Optional[str]
    depth_path: Optional[str] = None

    def load_rgb(self) -> np.ndarray:
        from PIL import Image

        if self.rgb_path is None:
            raise ValueError("RGB is withheld by the method input contract")
        return np.asarray(Image.open(self.rgb_path))

    def load_depth(self) -> Optional[np.ndarray]:
        return np.load(self.depth_path) if self.depth_path else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pose": pose_to_list(self.pose) if self.pose is not None else None,
            "time": float(self.time),
            "rgb_path": self.rgb_path,
            "depth_path": self.depth_path,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "StreamFrame":
        pose = payload["pose"]
        return cls(
            pose=pose_from_list(pose) if pose is not None else None,
            time=float(payload["time"]),
            rgb_path=payload["rgb_path"],
            depth_path=payload.get("depth_path"),
        )

@dataclass
class Observation:
    """What an agent sees at one capture instant.

    ``pose`` (and the poses inside ``stream_frames``) is ground truth and is
    set to ``None`` for methods declaring ``pose_access="none"``; see
    :func:`mask_observation_pose`.
    """

    rgb: Optional[np.ndarray]
    pose: Optional[CameraPose]
    time: float
    intrinsics: Optional[CameraIntrinsics]
    depth: Optional[np.ndarray] = None
    task: Optional[str] = None
    step: int = 0
    # Absolute paths of the persisted arrays, set by the runner so RPC proxies
    # can send file references.
    rgb_path: Optional[str] = None
    depth_path: Optional[str] = None
    # Protocol v3: trajectory frames recorded since the previous decision
    # (empty under the v2 decision-frames-only protocol).
    stream_frames: List[StreamFrame] = field(default_factory=list)
    # Benchmark-owned safe action chunks for the candidate-matched UAV macro
    # probe. Every item is JSON data ``{"name": str, "chunk": [[...]]}`` in
    # the camera frame, so it never exposes a world pose or evaluator truth.
    action_candidates: List[Dict[str, Any]] = field(default_factory=list)
    # Opt-in causal sensor packet, seconds/SI in camera OpenCV axes. Packets
    # overlap the preceding decision boundary; consumers deduplicate by time.
    imu_samples: Optional[np.ndarray] = None  # Nx7: t,gx,gy,gz,ax,ay,az
    imu_calibration: Optional[Dict[str, Any]] = None
    # Opt-in controller receipt, containing timing/identity but no world pose.
    action_feedback: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.action_feedback is not None:
            if not isinstance(self.action_feedback, dict):
                raise ValueError("action_feedback must be a controller receipt dictionary")
            self.action_feedback = copy.deepcopy(self.action_feedback)
        if self.imu_samples is not None:
            samples = np.array(self.imu_samples, dtype=np.float64, copy=True)
            delayed = (self.imu_calibration is not None and
                       self.imu_calibration.get("synthesis") == "causal_delayed_centered_v2")
            if delayed and samples.size == 0 and len(samples) == 0:
                samples = samples.reshape(0, 7)
            if (samples.ndim != 2 or samples.shape[1] != 7 or (len(samples) == 0 and not delayed)
                    or not np.isfinite(samples).all()
                    or not np.isfinite(self.time) or np.any(samples[:, 0] < 0)
                    or np.any(np.diff(samples[:, 0]) <= 0)
                    or np.any(samples[:, 0] > self.time)):
                raise ValueError("IMU packet needs finite ordered Nx7 rows at or before observation.time")
            if delayed:
                frequency = self.imu_calibration.get("frequency_hz",
                            self.imu_calibration.get("config", {}).get("frequency"))
                if frequency is None or not np.isfinite(frequency) or frequency <= 0:
                    raise ValueError("delayed IMU needs positive calibrated frequency")
                availability = (np.rint(samples[:, 0] * frequency) + 1) / frequency
                if not np.allclose(samples[:, 0], np.rint(samples[:, 0] * frequency) / frequency, atol=1e-12, rtol=0):
                    raise ValueError("delayed IMU measurement timestamps must be uniform grid ticks")
                if np.any(availability > self.time):
                    raise ValueError("delayed IMU packet includes samples unavailable at observation.time")
            samples.setflags(write=False)
            self.imu_samples = samples

    def to_dict(self) -> Dict[str, Any]:
        """Serialize pixels by path and the small IMU packet as numeric rows."""

        payload = {
            "pose": pose_to_list(self.pose) if self.pose is not None else None,
            "time": float(self.time),
            "step": int(self.step),
            "task": self.task,
            "rgb_path": self.rgb_path if self.rgb is not None else None,
            "depth_path": self.depth_path if self.depth is not None else None,
            "stream_frames": [frame.to_dict() for frame in self.stream_frames],
            "action_candidates": self.action_candidates,
            "imu_samples": self.imu_samples.tolist() if self.imu_samples is not None else None,
            "imu_calibration": self.imu_calibration,
            "intrinsics": {
                "width": self.intrinsics.width,
                "height": self.intrinsics.height,
                "fx": self.intrinsics.fx,
                "fy": self.intrinsics.fy,
                "cx": self.intrinsics.cx,
                "cy": self.intrinsics.cy,
            } if self.intrinsics is not None else None,
        }
        if self.action_feedback is not None:
            payload["action_feedback"] = self.action_feedback
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Observation":
        """Rebuild an observation on the far side of an RPC boundary.

        Pixel data is loaded from the referenced files (PNG for RGB, npy for
        depth); a missing depth path yields ``depth=None``.
        """

        from PIL import Image

        rgb = np.asarray(Image.open(payload["rgb_path"])) if payload.get("rgb_path") else None
        depth_path = payload.get("depth_path")
        depth = np.load(depth_path) if depth_path else None
        intr = payload["intrinsics"]
        pose = payload["pose"]
        return cls(
            rgb=rgb,
            depth=depth,
            pose=pose_from_list(pose) if pose is not None else None,
            time=float(payload["time"]),
            intrinsics=CameraIntrinsics(
                width=int(intr["width"]),
                height=int(intr["height"]),
                fx=float(intr["fx"]),
                fy=float(intr["fy"]),
                cx=float(intr["cx"]),
                cy=float(intr["cy"]),
            ) if intr is not None else None,
            task=payload.get("task"),
            step=int(payload.get("step", 0)),
            rgb_path=payload["rgb_path"],
            depth_path=depth_path,
            stream_frames=[
                StreamFrame.from_dict(frame)
                for frame in payload.get("stream_frames", [])
            ],
            action_candidates=list(payload.get("action_candidates", [])),
            imu_samples=payload.get("imu_samples"),
            imu_calibration=payload.get("imu_calibration"),
            action_feedback=payload.get("action_feedback"),
        )

class ActionKind:
    MOVE_TO = "move_to"
    TRAJECTORY = "trajectory"
    CAPTURE = "capture"
    HOVER = "hover"
    DONE = "done"
    CONTINUE = "continue"
    TIMED_TAKEOFF = "timed_takeoff"

@dataclass
class AgentAction:
    """One agent decision.

    - ``move_to``: travel to ``target`` and capture on arrival.
    - ``trajectory``: traverse ``waypoints`` in order. ``capture_mode``
      controls where frames are taken: ``"all"`` captures at every waypoint
      (continuous-control methods emitting trajectory chunks), ``"last"``
      treats intermediate waypoints as travel-only path and captures at the
      final pose only (classic NBV planners returning a collision-free path).
      Optional ``times`` gives each waypoint's arrival time in seconds after
      the command starts; legs are interpolated linearly over those durations
      instead of at constant speed; a leg faster than the episode's
      speed/yaw/pitch limits is slowed to them. Untimed waypoints keep constant speed.
    - ``capture``: capture again at the current pose (time advances by
      ``capture_cost`` from the episode spec).
    - ``hover``: remain stationary for positive ``duration_s``, then capture.
      Dynamic scene time continues and the episode deadline can truncate it.
    - ``done``: end the episode early.
    - ``continue``: keep executing the current command unchanged (streaming
      runtime only); its original validity is not extended.
    - ``timed_takeoff``: execute the explicit named smooth takeoff/360-degree
      scan under the supported synthetic sync_wall controller contract.

    ``frame`` selects the coordinate frame of ``target``/``waypoints``:
    ``"world"`` (default) or ``"camera"``. Camera-frame poses are relative
    to the camera at the decision instant (OpenCV axes: +x right, +y down, +z forward;
    yaw/pitch are deltas on the current values). Camera-frame actions are the
    action space of pose-free methods; the runner resolves them against the
    true pose via :func:`resolve_action_frame`, so agents never need world
    coordinates.
    """

    kind: str
    target: Optional[CameraPose] = None
    waypoints: List[CameraPose] = field(default_factory=list)
    capture_mode: str = "all"
    frame: str = "world"
    duration_s: Optional[float] = None
    profile_id: Optional[str] = None
    times: Optional[List[float]] = None

    def __post_init__(self) -> None:
        if self.kind not in (
            ActionKind.MOVE_TO,
            ActionKind.TRAJECTORY,
            ActionKind.CAPTURE,
            ActionKind.HOVER,
            ActionKind.DONE,
            ActionKind.CONTINUE,
            ActionKind.TIMED_TAKEOFF,
        ):
            raise ValueError("unknown action kind: %r" % self.kind)
        if self.kind == ActionKind.TIMED_TAKEOFF:
            from .realtime_takeoff import PROFILE_IDS
            if (self.profile_id not in PROFILE_IDS or self.frame != "camera"
                    or self.target is not None or self.waypoints or self.capture_mode != "all"):
                raise ValueError("timed_takeoff requires a named profile, camera frame and no target/waypoints")
        elif self.profile_id is not None:
            raise ValueError("profile_id is only defined for timed_takeoff")
        if self.kind == ActionKind.MOVE_TO and self.target is None:
            raise ValueError("move_to action requires a target pose")
        if self.kind == ActionKind.TRAJECTORY and not self.waypoints:
            raise ValueError("trajectory action requires waypoints")
        if self.capture_mode not in ("all", "last"):
            raise ValueError("capture_mode must be 'all' or 'last'")
        if self.frame not in ("world", "camera"):
            raise ValueError("frame must be 'world' or 'camera'")
        if self.kind == ActionKind.HOVER:
            if self.duration_s is None or not np.isfinite(self.duration_s) or self.duration_s <= 0.0:
                raise ValueError("hover requires finite positive duration_s")
        elif self.duration_s is not None:
            raise ValueError("duration_s is only defined for hover actions")
        for pose in ([self.target] if self.target is not None else []) + list(self.waypoints):
            if not np.isfinite(pose.as_list()).all():
                raise ValueError("action poses must be finite")
        if self.times is not None:
            times = np.asarray(self.times, dtype=float)
            if (self.kind != ActionKind.TRAJECTORY or times.shape != (len(self.waypoints),)
                    or not np.isfinite(times).all() or times[0] <= 0 or np.any(np.diff(times) <= 0)):
                raise ValueError("times must be increasing positive arrival times, one per trajectory waypoint")
            self.times = [float(t) for t in times]

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "kind": self.kind,
            "target": pose_to_list(self.target) if self.target is not None else None,
            "waypoints": [pose_to_list(p) for p in self.waypoints],
            "capture_mode": self.capture_mode,
            "frame": self.frame,
        }
        # Preserve historical action JSON/candidate equality for untimed actions.
        if self.duration_s is not None:
            payload["duration_s"] = float(self.duration_s)
        if self.profile_id is not None:
            payload["profile_id"] = self.profile_id
        if self.times is not None:
            payload["times"] = list(self.times)
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AgentAction":
        if payload.get("kind") == ActionKind.TIMED_TAKEOFF and set(payload) - {
                "kind", "target", "waypoints", "capture_mode", "frame", "duration_s", "profile_id"}:
            raise ValueError("unexpected timed_takeoff action fields")
        target = payload.get("target")
        return cls(
            kind=str(payload["kind"]),
            target=pose_from_list(target) if target is not None else None,
            waypoints=[pose_from_list(p) for p in payload.get("waypoints", [])],
            capture_mode=str(payload.get("capture_mode", "all")),
            frame=str(payload.get("frame", "world")),
            duration_s=float(payload["duration_s"]) if payload.get("duration_s") is not None else None,
            profile_id=payload.get("profile_id"),
            times=payload.get("times"),
        )

    @classmethod
    def move_to(cls, target: CameraPose) -> "AgentAction":
        return cls(kind=ActionKind.MOVE_TO, target=target)

    @classmethod
    def move_rel(cls, offset: Sequence[float], dyaw: float = 0.0, dpitch: float = 0.0) -> "AgentAction":
        """Camera-frame move: ``offset`` = (right, down, forward) in meters."""

        target = CameraPose.from_xyz_yaw_pitch(offset, yaw=float(dyaw), pitch=float(dpitch))
        return cls(kind=ActionKind.MOVE_TO, target=target, frame="camera")

    @classmethod
    def trajectory(
        cls, waypoints: Sequence[CameraPose], capture_mode: str = "all", frame: str = "world",
        times: Optional[Sequence[float]] = None,
    ) -> "AgentAction":
        return cls(
            kind=ActionKind.TRAJECTORY, waypoints=list(waypoints),
            capture_mode=capture_mode, frame=frame, times=None if times is None else list(times),
        )

    @classmethod
    def capture(cls) -> "AgentAction":
        return cls(kind=ActionKind.CAPTURE)

    @classmethod
    def hover(cls, duration_s: float) -> "AgentAction":
        return cls(kind=ActionKind.HOVER, duration_s=float(duration_s))

    @classmethod
    def done(cls) -> "AgentAction":
        return cls(kind=ActionKind.DONE)

    @classmethod
    def keep(cls) -> "AgentAction":
        return cls(kind=ActionKind.CONTINUE)

    @classmethod
    def timed_takeoff(cls, profile_id: str = "takeoff_020m_4s_v1") -> "AgentAction":
        return cls(kind=ActionKind.TIMED_TAKEOFF, frame="camera", profile_id=profile_id)

@dataclass
class MethodInfo:
    """Manifest a method declares so the runner can provision it fairly."""

    name: str
    needs_depth: bool = False
    needs_task_text: bool = False
    action_space: str = "free"  # "free" | "pool" | "uav_macro"
    conda_env: Optional[str] = None
    # Ego-pose privilege: "gt" methods receive ground-truth poses; "none"
    # methods get pose-masked observations and act in the camera frame.
    # A noisy "odometry" pose tier is planned for future implementation.
    pose_access: str = "gt"
    # The optional decision_diagnostics() callback is invoked only when this
    # is true. Diagnostics are written after action selection and never become
    # policy input or evaluator data.
    emits_decision_diagnostics: bool = False
    # Complete deployed adapter requirements, including navigation wrappers.
    needs_rgb: bool = True
    needs_intrinsics: bool = True
    required_priors: List[str] = field(default_factory=list)
    # Privileged upstream simulator hooks, separate from the four observations.
    required_services: List[str] = field(default_factory=list)
    implementation: str = "agent"  # agent | view_selector | baseline
    protocol: Optional[str] = None
    native_reconstruction: Optional[str] = None  # gaussians | points | None
    needs_imu: bool = False

    def __post_init__(self) -> None:
        if self.pose_access not in ("gt", "none"):
            raise ValueError("pose_access must be 'gt' or 'none'")
        if self.native_reconstruction not in (None, "gaussians", "points"):
            raise ValueError("native_reconstruction must be gaussians, points or None")
