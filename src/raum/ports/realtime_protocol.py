"""Immutable method-facing records; wire schemas retain historical names."""
from dataclasses import asdict, dataclass
from collections.abc import Mapping
from types import MappingProxyType
import json
import math

PROTOCOL = "realtime_wall_v1"

SCHEMA = "activebench_runtime_v2"

ANCHOR_CONTRACT = "anchor_stationary_reject_v1"

def finite_time(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("%s must be finite" % name)
    return float(value)

EMBODIMENT_SCHEMA = "activebench_embodiment_limits_v1"

EMBODIMENT_FIELDS = {"schema", "max_speed_m_s", "max_yaw_rate_rad_s", "max_pitch_rate_rad_s"}

EMBODIMENT_OPTIONAL_FIELDS = {"body_radius_m", "contact_margin_m", "min_pitch_rad", "max_pitch_rad"}
# Camera pitch range (rad, positive looks up); declared only as a pair.
PITCH_RANGE_FIELDS = {"min_pitch_rad", "max_pitch_rad"}
# Declared embodiment dynamics (motion.dynamics; SI units), sent only when the scene declares them, all or none.
MOTION_DYNAMICS_MODELS = ("jerk_limited_bspline_v2", "jerk_limited_bspline_v3", "jerk_limited_bspline_v4")
CORNER_POLICIES = ("bspline_c2_v1",)
DYNAMICS_FIELDS = {"motion_dynamics_model", "max_acceleration_m_s2", "max_jerk_m_s3", "control_delay_s",
                   "max_yaw_acceleration_rad_s2", "max_pitch_acceleration_rad_s2", "corner_policy",
                   "corner_max_deviation_m", "corner_max_cut_distance_m", "corner_max_deflection_rad",
                   "corner_geometric_budget_fraction"}
DYNAMICS_STRING_FIELDS = {"motion_dynamics_model", "corner_policy"}
NONNEGATIVE_FIELDS = {"contact_margin_m", "control_delay_s", "corner_max_deflection_rad"}

def embodiment_limits(motion, *, collision_config=None, dynamics=None):
    """Executable SI limits; collision geometry itself never crosses this boundary.

    Passing the collision configuration is opt-in for historical callers. It
    resolves the actual executable sphere even when old motion YAML omitted it.
    Declared dynamics (an object with protocol_fields() or a mapping of the
    DYNAMICS_FIELDS) add their all-or-none group; without them the limits are
    unchanged.
    """
    limits = {"schema": EMBODIMENT_SCHEMA, "max_speed_m_s": finite_time(motion.speed, 'max_speed_m_s'),
              "max_yaw_rate_rad_s": finite_time(motion.yaw_rate, 'max_yaw_rate_rad_s'),
              "max_pitch_rate_rad_s": finite_time(motion.pitch_rate, 'max_pitch_rate_rad_s')}
    if getattr(motion, "body_radius", None) is not None:
        limits["body_radius_m"] = finite_time(motion.body_radius, 'body_radius_m')
    if getattr(motion, "pitch_range", None) is not None:
        limits["min_pitch_rad"], limits["max_pitch_rad"] = (finite_time(value, name) for value, name in
            zip(motion.pitch_range, ('min_pitch_rad', 'max_pitch_rad')))
    if collision_config is not None:
        if not isinstance(collision_config, Mapping):
            raise ValueError('collision config must be a mapping')
        radius = finite_time(collision_config.get('body_radius_m'), 'body_radius_m')
        margin = finite_time(collision_config.get('contact_margin_m'), 'contact_margin_m')
        if 'body_radius_m' in limits and limits['body_radius_m'] != radius:
            raise ValueError('motion body radius differs from collision body radius')
        limits.update(body_radius_m=radius, contact_margin_m=margin)
    if dynamics is not None:
        limits.update(dynamics.protocol_fields() if hasattr(dynamics, 'protocol_fields') else dict(dynamics))
    validate_embodiment(limits)
    return limits

def validate_embodiment(value):
    if (not isinstance(value, Mapping) or not EMBODIMENT_FIELDS <= set(value)
            or set(value) - EMBODIMENT_FIELDS - EMBODIMENT_OPTIONAL_FIELDS - DYNAMICS_FIELDS
            or value["schema"] != EMBODIMENT_SCHEMA):
        raise ValueError("embodiment must contain exactly the declared motion limits")
    if 'contact_margin_m' in value and 'body_radius_m' not in value:
        raise ValueError('contact margin requires a declared body radius')
    if PITCH_RANGE_FIELDS & set(value):
        if not PITCH_RANGE_FIELDS <= set(value):
            raise ValueError('pitch range requires both min_pitch_rad and max_pitch_rad')
        low, high = (finite_time(value[name], name) for name in ('min_pitch_rad', 'max_pitch_rad'))
        if not -math.pi / 2 <= low < high <= math.pi / 2:
            raise ValueError('pitch range must satisfy -pi/2 <= min < max <= pi/2')
    if DYNAMICS_FIELDS & set(value):
        if not DYNAMICS_FIELDS <= set(value):
            raise ValueError('motion dynamics limits must be declared together')
        if (value['motion_dynamics_model'] not in MOTION_DYNAMICS_MODELS
                or value['corner_policy'] not in CORNER_POLICIES):
            raise ValueError('unknown motion dynamics model or corner policy')
        if not 0 < finite_time(value['corner_geometric_budget_fraction'], 'corner_geometric_budget_fraction') < 1:
            raise ValueError('corner_geometric_budget_fraction must be in (0, 1)')
        if not finite_time(value['corner_max_deflection_rad'], 'corner_max_deflection_rad') <= 2 * math.pi / 3:
            raise ValueError('corner_max_deflection_rad must be in [0, 2 pi / 3]')
    for name in set(value) - {"schema"} - PITCH_RANGE_FIELDS - DYNAMICS_STRING_FIELDS:
        actual = finite_time(value[name], name)
        invalid = actual < 0 if name in NONNEGATIVE_FIELDS else actual <= 0
        if invalid:
            raise ValueError("embodiment limits must be positive")
    return value

POSE_SOURCE_AGE_POLICIES = ('bounded_v1', 'no_upper_bound_v1')

ANCHOR_MOTION_POLICIES = ('stationary', 'anchored')

def immutable_json(value):
    """Detach JSON metadata and recursively prevent callback mutation."""
    detached = json.loads(json.dumps(value, allow_nan=False))

    def freeze(node):
        if isinstance(node, dict):
            return MappingProxyType({k: freeze(v) for k, v in node.items()})
        if isinstance(node, list):
            return tuple(freeze(v) for v in node)
        return node
    return freeze(detached)

@dataclass(frozen=True)
class StateRef:
    revision: int
    source_watermark_s: float
    completed_monotonic_s: float
    published_monotonic_s: float
    payload_ref: str

    def __post_init__(self):
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 0:
            raise ValueError("state revision must be a nonnegative integer")
        for name in ("source_watermark_s", "completed_monotonic_s", "published_monotonic_s"):
            finite_time(getattr(self, name), name)
        if self.source_watermark_s < 0 or self.completed_monotonic_s > self.published_monotonic_s:
            raise ValueError("invalid state chronology")
        if not isinstance(self.payload_ref, str) or not self.payload_ref:
            raise ValueError("state payload_ref must be nonempty")

    def to_dict(self):
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload)
        if payload.pop("schema", None) != SCHEMA:
            raise ValueError("unsupported state schema")
        return cls(**payload)

@dataclass(frozen=True)
class SensorPacket:
    sequence: int
    measurement_time_s: float
    availability_monotonic_s: float
    calibration_id: str
    rgb_ref: str
    imu_ref: str
    controller_anchor_id: str
    motion_generation: int

    def __post_init__(self):
        for name in ("sequence", "motion_generation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("%s must be a nonnegative integer" % name)
        for name in ("measurement_time_s", "availability_monotonic_s"):
            finite_time(getattr(self, name), name)
        if self.measurement_time_s < 0:
            raise ValueError("negative sensor measurement time")
        for name in ("calibration_id", "rgb_ref", "imu_ref", "controller_anchor_id"):
            if not isinstance(getattr(self, name), str):
                raise ValueError("sensor references must be strings")
        if not self.controller_anchor_id:
            raise ValueError("anchor reference must be nonempty")

    def to_dict(self):
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload)
        if payload.pop("schema", None) != SCHEMA:
            raise ValueError("unsupported sensor schema")
        return cls(**payload)

@dataclass(frozen=True)
class ActionEnvelope:
    request_id: str
    command_id: str
    controller_anchor_id: str
    reference_time_s: float
    created_monotonic_s: float
    valid_until_monotonic_s: float
    action_json: str
    state_ref: object = None

    def __post_init__(self):
        from .api import AgentAction
        for name in ("request_id", "command_id", "controller_anchor_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError("action identity must be nonempty")
        for name in ("reference_time_s", "created_monotonic_s", "valid_until_monotonic_s"):
            finite_time(getattr(self, name), name)
        if self.reference_time_s < 0 or self.valid_until_monotonic_s <= self.created_monotonic_s:
            raise ValueError("invalid action lifetime")
        payload = json.loads(self.action_json)
        json.dumps(payload, allow_nan=False)
        AgentAction.from_dict(payload)
        object.__setattr__(self, "action_json", json.dumps(payload, allow_nan=False, sort_keys=True))
        if self.state_ref is not None and not isinstance(self.state_ref, StateRef):
            raise ValueError("state_ref must be immutable StateRef or null")

    @property
    def action(self):
        from .api import AgentAction
        return AgentAction.from_dict(json.loads(self.action_json))

    def to_dict(self):
        return {"schema": SCHEMA, "request_id": self.request_id, "command_id": self.command_id,
                "controller_anchor_id": self.controller_anchor_id, "reference_time_s": self.reference_time_s,
                "created_monotonic_s": self.created_monotonic_s, "valid_until_monotonic_s": self.valid_until_monotonic_s,
                "state_ref": self.state_ref.to_dict() if self.state_ref else None, "action": json.loads(self.action_json)}

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload)
        if payload.pop("schema", None) != SCHEMA:
            raise ValueError("unsupported action schema")
        payload["action_json"] = json.dumps(payload.pop("action"), allow_nan=False, sort_keys=True)
        if payload.get("state_ref") is not None:
            payload["state_ref"] = StateRef.from_dict(payload["state_ref"])
        return cls(**payload)

@dataclass(frozen=True)
class PlanningAnchor:
    controller_anchor_id: str
    measurement_time_s: float
    motion_generation: int

    def __post_init__(self):
        if not isinstance(self.controller_anchor_id, str) or not self.controller_anchor_id:
            raise ValueError("planning anchor identity must be nonempty")
        if finite_time(self.measurement_time_s, "measurement_time_s") < 0:
            raise ValueError("negative planning measurement time")
        if isinstance(self.motion_generation, bool) or not isinstance(self.motion_generation, int) or self.motion_generation < 0:
            raise ValueError("invalid planning motion generation")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or set(payload) != {"controller_anchor_id", "measurement_time_s", "motion_generation"}:
            raise ValueError("invalid planning anchor fields")
        return cls(**payload)

@dataclass(frozen=True)
class StatePublication:
    state_ref: StateRef
    planning_anchor: PlanningAnchor
    consumed_sensor_sequence: int
    payload_format: str
    payload_sha256: str
    ready_for_planning: bool

    def __post_init__(self):
        if not isinstance(self.state_ref, StateRef) or not isinstance(self.planning_anchor, PlanningAnchor):
            raise ValueError("state publication requires immutable reference and anchor")
        value = self.consumed_sensor_sequence
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("consumed sensor sequence must be nonnegative integer")
        if not isinstance(self.payload_format, str) or not self.payload_format:
            raise ValueError("explicit state payload format required")
        if (not isinstance(self.payload_sha256, str) or len(self.payload_sha256) != 64 or
                any(c not in "0123456789abcdef" for c in self.payload_sha256)):
            raise ValueError("state manifest requires lowercase SHA256")
        if not isinstance(self.ready_for_planning, bool):
            raise ValueError("ready_for_planning must be boolean")

    def to_dict(self):
        return dict(state_ref=self.state_ref.to_dict(), planning_anchor=self.planning_anchor.to_dict(),
                    consumed_sensor_sequence=self.consumed_sensor_sequence, payload_format=self.payload_format,
                    payload_sha256=self.payload_sha256, ready_for_planning=self.ready_for_planning)

    @classmethod
    def from_dict(cls, payload):
        required = {"state_ref", "planning_anchor", "consumed_sensor_sequence", "payload_format", "payload_sha256", "ready_for_planning"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("invalid state publication fields")
        values = dict(payload)
        values["state_ref"] = StateRef.from_dict(values["state_ref"])
        values["planning_anchor"] = PlanningAnchor.from_dict(values["planning_anchor"])
        return cls(**values)

def validate_feedback(feedback):
    required = {"feedback_id", "event", "request_id", "command_id", "source_ref", "episode_time_s", "reason"}
    events = {"command_accepted", "command_started", "waypoint_reached", "command_completed",
              "command_expired", "command_rejected", "episode_ended"}
    if not isinstance(feedback, dict) or set(feedback) != required or feedback["event"] not in events:
        raise ValueError("invalid feedback contract")
    ident = feedback["feedback_id"]
    if isinstance(ident, bool) or not isinstance(ident, int) or ident < 0:
        raise ValueError("feedback_id must be nonnegative integer")
    if finite_time(feedback["episode_time_s"], "episode_time_s") < 0:
        raise ValueError("negative feedback episode time")
    for name in ("request_id", "command_id", "reason"):
        if feedback[name] is not None and (not isinstance(feedback[name], str) or not feedback[name]):
            raise ValueError("feedback identities/reason must be strings or null")
    source = feedback["source_ref"]
    if feedback["event"] == "episode_ended":
        if source is not None:
            raise ValueError("episode_ended source_ref must be null")
    else:
        if not isinstance(source, dict) or set(source) != {"anchor_id", "reference_time_s", "state_ref"}:
            raise ValueError("invalid feedback source reference")
        if not isinstance(source["anchor_id"], str) or not source["anchor_id"]:
            raise ValueError("feedback anchor must be nonempty")
        if finite_time(source["reference_time_s"], "reference_time_s") < 0:
            raise ValueError("negative feedback reference time")
        if source["state_ref"] is not None:
            StateRef.from_dict(source["state_ref"])
    return immutable_json(feedback)
