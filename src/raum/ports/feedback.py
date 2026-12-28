"""Ordered seven-field execution feedback validation, without platform imports."""
import math

FEEDBACK_FIELDS = {"feedback_id", "event", "request_id", "command_id", "source_ref",
                   "episode_time_s", "reason"}

FEEDBACK_EVENTS = {"command_accepted", "command_started", "waypoint_reached",
    "command_completed", "command_expired", "command_rejected", "episode_ended"}

def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("%s must be finite" % name)
    return float(value)

def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("%s must be an integer >= %s" % (name, minimum))
    return value

def validate_feedback(feedback, last_id):
    if not isinstance(feedback, dict) or set(feedback) != FEEDBACK_FIELDS:
        raise ValueError("feedback must contain exactly seven allowlisted execution fields")
    if _integer(feedback["feedback_id"], "feedback ID") != last_id + 1:
        raise ValueError("feedback ID must be continuous, unique and increasing")
    if feedback["event"] not in FEEDBACK_EVENTS:
        raise ValueError("unknown command feedback event")
    for name in ("request_id", "command_id", "reason"):
        if feedback[name] is not None and not isinstance(feedback[name], str):
            raise ValueError("feedback identities and reasons must be strings or null")
    if feedback["event"] != "episode_ended" and not feedback["request_id"]:
        raise ValueError("command feedback requires a nonempty request ID")
    if feedback["event"] not in ("command_rejected", "episode_ended") and not feedback["command_id"]:
        raise ValueError("executed command feedback requires a nonempty command ID")
    if _finite(feedback["episode_time_s"], "feedback episode time") < 0:
        raise ValueError("negative feedback episode time")
    source = feedback["source_ref"]
    if source is None:
        if feedback["event"] != "episode_ended":
            raise ValueError("only episode_ended feedback may omit a source reference")
    else:
        if not isinstance(source, dict) or set(source) != {"anchor_id", "reference_time_s", "state_ref"}:
            raise ValueError("feedback source reference must not include execution GT")
        if not isinstance(source["anchor_id"], str) or not source["anchor_id"] or _finite(source["reference_time_s"], "feedback source time") < 0:
            raise ValueError("invalid feedback source anchor")
        if source["state_ref"] is not None:
            from .realtime_protocol import StateRef
            StateRef.from_dict(source["state_ref"])
