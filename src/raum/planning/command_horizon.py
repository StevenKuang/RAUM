"""Refusal-adaptive command horizon (option ``command_horizon: refusal_aimd_v1``).

The method commits only to as much future as the platform has recently accepted. A platform refusal of one of the
method's own commands halves the horizon (multiplicative decrease, floor ``h_min``); every admitted motion command
that starts adds ``h_add`` back (additive increase) until the horizon reaches ``h_start`` and is lifted (None). The
body-sweep admission applies the horizon as its command cap: a longer route is cut so the re-timed command ends at
rest before it.

Inputs are the platform's refusal and start feedback for the method's own commands only: no ground truth, no actor
state and no refusal cause. A stability benchmark motivated it: 67-75 % of refusals followed a refusal,
about 0.83 s later, and most static refusals made contact 2.5 s or more into the command.
"""

# refusal_aimd_v2 (a 300 s flight on apartment_1 at D3): with v1 the horizon fell to 1 s at 65.8 s and never recovered:
# a 1 s command cut short of the cap moves less than the 0.2 m admission floor, so the method refused every row itself
# (41 command_cap rows, 71 idle turns, 9.6 m path, coverage 50.7 % vs 74.0 % for the reference recipe) and no admitted
# start ever raised the horizon. v2: floor 2 s, and the horizon also recovers with time since the last refusal
# (RECOVER_RATE s per s) besides the +h_add per admitted motion start.
COMMAND_HORIZONS = ('none', 'refusal_aimd_v1', 'refusal_aimd_v2')
H_START_S, H_MIN_S, H_ADD_S = 6., 1., 2.
V2_MIN_S, RECOVER_RATE = 2., .25


class RefusalHorizon:
    """The horizon state. ``value`` is None (no limit) or the current horizon in seconds."""

    def __init__(self, h_start=H_START_S, h_min=H_MIN_S, h_add=H_ADD_S, recover_rate=0.):
        if not (0. < h_min <= h_start) or h_add <= 0. or recover_rate < 0.:
            raise ValueError('command horizon needs 0 < h_min <= h_start, h_add > 0 and recover_rate >= 0')
        self.h_start, self.h_min, self.h_add = float(h_start), float(h_min), float(h_add)
        self.recover_rate = float(recover_rate)
        self.value = None
        self.since_s = None
        self.refusals = self.starts = 0

    @classmethod
    def for_policy(cls, policy):
        if policy == 'refusal_aimd_v1':
            return cls()
        if policy == 'refusal_aimd_v2':
            return cls(h_min=V2_MIN_S, recover_rate=RECOVER_RATE)
        return None

    def value_at(self, time_s):
        """The horizon at ``time_s`` with the time-based recovery applied (state updated; None = no limit)."""
        if self.value is not None and self.recover_rate > 0. and self.since_s is not None and time_s > self.since_s:
            grown = self.value + self.recover_rate * (float(time_s) - self.since_s)
            self.value, self.since_s = (None, None) if grown >= self.h_start else (grown, float(time_s))
        return self.value

    def refused(self, request_id, time_s):
        """A platform refusal of one of the method's own commands: halve the horizon (from h_start when unlimited)."""
        old = self.value_at(time_s)
        self.value = max(self.h_min, (self.h_start if old is None else old) / 2.)
        self.since_s = float(time_s)
        self.refusals += 1
        return dict(event='command_horizon', cause='platform_refusal', request_id=request_id, time_s=float(time_s),
                    old_s=old, new_s=self.value)

    def started(self, request_id, time_s):
        """An admitted motion command started: add h_add; lift the limit once it reaches h_start."""
        old = self.value_at(time_s)
        if old is None:
            return None
        grown = old + self.h_add
        self.value = None if grown >= self.h_start else grown
        self.since_s = None if self.value is None else float(time_s)
        self.starts += 1
        return dict(event='command_horizon', cause='admitted_start', request_id=request_id, time_s=float(time_s),
                    old_s=old, new_s=self.value)


def combined_cap(configured_s, horizon_s):
    """The command cap one decision applies: the smaller of a configured command_cap_s and the horizon."""
    caps = [float(v) for v in (configured_s, horizon_s) if v is not None]
    return min(caps) if caps else None
