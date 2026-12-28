"""Equality of the platform's sensor calibration with the method's declared calibration.

The method prewarms its native estimator with the calibration declared in its recipe
(``camera_intrinsics``, ``initial_calibration``) and refuses an episode whose calibration differs.
The platform computes focal lengths with numpy, ``fx = 0.5 * width / np.tan(0.5 * hfov)``
(``activebench.common.camera.CameraIntrinsics.from_hfov``), and numpy's float64 ``tan`` takes a
CPU-dependent code path: the same episode gives fx = 415.69219381653056 on the workstation (no
AVX-512) and 415.6921938165306 on the cluster's AMD EPYC 9555 nodes (AVX-512), one ulp apart. Exact
float equality would therefore reject the identical calibration on another machine.

``same_calibration`` accepts everything exact equality accepts and, in addition, finite floats whose
relative difference is at most ``FLOAT_REL_TOL``. That bound is about ten thousand ulps, far below any
physical calibration change (a 0.001 degree field-of-view change moves fx by about 2e-5 relative).
Keys, sequence types and lengths, integers, booleans, strings and ``None`` stay exact.
"""

import math

FLOAT_REL_TOL = 1e-12
POLICY = 'float_rel_1e-12_else_exact_v1'


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def same_calibration(a, b, rel_tol=FLOAT_REL_TOL):
    """True when ``a`` and ``b`` describe the same calibration (see the module docstring)."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if _number(a) and _number(b):
        if a == b:
            return True
        if isinstance(a, int) and isinstance(b, int):
            return False
        return (math.isfinite(a) and math.isfinite(b)
                and math.isclose(a, b, rel_tol=rel_tol, abs_tol=0.0))
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
                and all(same_calibration(a[key], b[key], rel_tol) for key in a))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (type(a) is type(b) and len(a) == len(b)
                and all(same_calibration(x, y, rel_tol) for x, y in zip(a, b)))
    return a == b


def max_relative_difference(a, b):
    """Largest relative float difference between two calibrations that ``same_calibration`` accepts."""
    if _number(a) and _number(b) and not (type(a) is bool or type(b) is bool):
        if a == b:
            return 0.0
        return abs(a - b) / max(abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return max((max_relative_difference(a[key], b[key]) for key in a if key in b), default=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return max((max_relative_difference(x, y) for x, y in zip(a, b)), default=0.0)
    return 0.0
