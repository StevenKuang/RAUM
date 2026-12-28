"""Rotation-rate lag policy of the method (no platform import: the method core loads without the platform).

Used by the goal-action agent (option validation) and the planner process (per-decision rate scale);
re-exported by rotation_cap for its callers and tests."""
import math

# rotation_rate_lag pose_age_v1. The estimator
# slows down as its map grows (one ingest 0.3 s early, 0.9 s late), so a turn at the fixed cap puts 20-30 deg between
# tracked frames late in a flight. Of 1,324 turns in 46 flights, a pose slip followed 0.3 % of those made with the
# newest pose under 1.0 s old, 1.9 % at 1.0-1.5 s and 7.5 % at 1.5 s or more. pose_age_v1 times a decision's route
# with yaw / pitch rates scaled by LAG_REFERENCE_S / age (never below LAG_FLOOR of the cap), where age is how old the
# estimated state the decision plans from is when the planner process takes it up: the method's own clock and its own
# estimate's time stamp. A fresh estimate keeps the cap.
LAG_POLICIES = ('none', 'pose_age_v1')
LAG_REFERENCE_S, LAG_FLOOR = 1.2, .5


def lag_scale(age_s, *, reference_s=LAG_REFERENCE_S, floor=LAG_FLOOR):
    """Factor on the yaw / pitch rates of a decision whose estimated state is ``age_s`` old (1.0 = the cap)."""
    if age_s is None or not math.isfinite(age_s) or age_s <= reference_s:
        return 1.
    return max(float(floor), float(reference_s) / float(age_s))
