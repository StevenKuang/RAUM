"""Declared constant-rate execution model; no simulator dependency."""
from dataclasses import dataclass
from typing import Optional
import numpy as np
from .camera import CameraPose

def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

@dataclass
class AgentMotionModel:
    """Constant-rate motion model that converts pose changes into sim time."""

    speed: float = 0.5  # m/s
    yaw_rate: float = np.deg2rad(60.0)  # rad/s
    pitch_rate: float = np.deg2rad(60.0)  # rad/s
    # Declared vehicle body radius (m); None when the episode declares no body.
    body_radius: Optional[float] = None
    # Declared camera pitch range (min, max) in rad, positive looking up; None
    # when undeclared. Methods receive it as an embodiment limit.
    pitch_range: Optional[tuple] = None
    # warn_only (historical episodes): a commanded pitch outside the range is executed and reported.
    # saturate_v1: every commanded absolute pitch target is clipped to the range before execution, for every
    # method (realtime_runner, absolute_target_pitch_saturation_v1); translation, yaw and timing are unchanged.
    pitch_enforcement: str = "warn_only"

    def __post_init__(self) -> None:
        for name in ("speed", "yaw_rate", "pitch_rate"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.body_radius is not None and (not np.isfinite(self.body_radius) or self.body_radius <= 0.0):
            raise ValueError("body_radius must be finite and positive")
        if self.pitch_range is not None:
            low, high = (float(x) for x in self.pitch_range)
            if not (np.isfinite([low, high]).all() and -np.pi / 2 <= low < high <= np.pi / 2):
                raise ValueError("pitch_range must satisfy -90 deg <= min < max <= 90 deg")
            self.pitch_range = (low, high)
        if self.pitch_enforcement not in ("warn_only", "saturate_v1"):
            raise ValueError("pitch_enforcement must be warn_only or saturate_v1")
        if self.pitch_enforcement == "saturate_v1" and self.pitch_range is None:
            raise ValueError("saturate_v1 requires a declared pitch range")

    def travel_time(self, start: CameraPose, end: CameraPose) -> float:
        """Time to move between poses; translation and rotation overlap."""

        distance = float(np.linalg.norm(end.position - start.position))
        return self.travel_time_along(distance, start, end)

    def travel_time_along(self, path_length: float, start: CameraPose, end: CameraPose) -> float:
        """Time to traverse a routed path of ``path_length`` between poses."""

        if not np.isfinite(path_length) or path_length < 0.0:
            raise ValueError("path_length must be finite and non-negative")
        if not np.isfinite(start.as_list() + end.as_list()).all():
            raise ValueError("motion endpoints must be finite")
        dyaw = abs(_wrap_angle(end.yaw - start.yaw))
        dpitch = abs(end.pitch - start.pitch)
        return max(path_length / self.speed, dyaw / self.yaw_rate, dpitch / self.pitch_rate)

def interpolate_pose(start: CameraPose, end: CameraPose, alpha: float) -> CameraPose:
    """Linear position interpolation with shortest-arc yaw."""

    alpha = float(np.clip(alpha, 0.0, 1.0))
    position = (1.0 - alpha) * start.position + alpha * end.position
    yaw = start.yaw + alpha * _wrap_angle(end.yaw - start.yaw)
    pitch = start.pitch + alpha * (end.pitch - start.pitch)
    return CameraPose.from_xyz_yaw_pitch(position, yaw=_wrap_angle(yaw), pitch=pitch)
