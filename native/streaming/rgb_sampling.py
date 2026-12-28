"""Causal RGB selection using exact, sensor-time-anchored buckets.

The first raw RGB timestamp anchors the buckets. One first-arriving frame per
occupied bucket is retained, including before IMU coverage is considered. This
is an average rate cap, not a minimum interval between adjacent selections.
"""
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from fractions import Fraction
import math


def validate_max_rgb_fps(value, stride=1):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('max-rgb-fps must be finite and >= 0')
    if value and stride > 1:
        raise ValueError('max-rgb-fps cannot be combined with stride > 1; use --max-rgb-fps 0 with --stride')
    return value


def timestamp_ns(stem, rgb_ns=True):
    """Parse phone integer ns directly; round decimal seconds to nearest ns.

    Generic seconds filenames use Decimal and round-half-even at nanosecond
    precision, avoiding a binary-float round trip. Finer-than-ns distinctions
    are unsupported and must not collapse two successive source timestamps.
    """
    try:
        if rgb_ns:
            return int(stem)
        value = Decimal(stem)
        if not value.is_finite():
            raise ValueError('non-finite timestamp')
        return int((value * 1_000_000_000).to_integral_value(rounding=ROUND_HALF_EVEN))
    except (ValueError, InvalidOperation, OverflowError) as exc:
        raise ValueError(f'Invalid RGB timestamp: {stem!r}') from exc


class RGBSampler:
    def __init__(self, max_rgb_fps=0.0):
        self.max_rgb_fps = validate_max_rgb_fps(max_rgb_fps)
        rate = Fraction(str(self.max_rgb_fps))
        self.numerator = rate.numerator
        self.denominator = 1_000_000_000 * rate.denominator
        self.origin_ns = self.last_ns = self.last_bucket = None
        self.raw_images = self.selected_images = self.rate_skipped_images = 0

    def select(self, stamp_ns):
        if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, int):
            raise ValueError('RGB timestamps must be integer nanoseconds')
        if self.last_ns is not None and stamp_ns <= self.last_ns:
            raise ValueError('RGB timestamps must strictly increase')
        self.last_ns = stamp_ns
        if self.origin_ns is None:
            self.origin_ns = stamp_ns
        self.raw_images += 1
        bucket = (stamp_ns - self.origin_ns) * self.numerator // self.denominator
        if self.max_rgb_fps and bucket == self.last_bucket:
            self.rate_skipped_images += 1
            return False
        self.last_bucket = bucket
        self.selected_images += 1
        return True

    def summary(self):
        return dict(policy='first_raw_frame_per_anchored_timestamp_bucket',
                    max_rgb_fps=self.max_rgb_fps, origin_timestamp_ns=self.origin_ns,
                    raw_images=self.raw_images, selected_images=self.selected_images,
                    rate_skipped_images=self.rate_skipped_images,
                    strict_minimum_interval=False)


def processed_frame(index, path, stamp_ns, raw_source_index, is_last):
    """Manifest IDs match the compressed indices supplied to SLAM."""
    return dict(index=index, source_timestamp_ns=stamp_ns, source_path=str(path),
                raw_source_index=raw_source_index, is_last=bool(is_last))
