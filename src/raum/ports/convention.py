"""Camera convention conversions at method-adapter boundaries.

The benchmark's `CameraPose` renders with the camera looking along -Z of the
pose frame with +Y image-up (OpenGL style), and `pose.as_matrix()` is the
camera-to-world transform in that convention. Most reconstruction codebases
(R3CON, GAVIS/3DGS, COLMAP pipelines) use OpenCV/COLMAP convention instead:
+Z forward, +Y image-down. The two differ by a sign flip of the Y and Z
camera axes.
"""

import numpy as np

from .camera import CameraPose

from .transforms import rotation_to_yaw_pitch

_GL_CV_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])

WORLD_YUP_TO_ZUP = np.array([[1., 0, 0, 0], [0, 0, -1, 0],
                            [0, 1, 0, 0], [0, 0, 0, 1]])

def world_bounds_to_zup(bounds) -> np.ndarray:
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("workspace bounds must be finite with shape (2, 3)")
    lo, hi = bounds
    return np.array([[lo[0], -hi[2], lo[1]], [hi[0], -lo[2], hi[1]]])

def pose_to_c2w_cv(pose: CameraPose) -> np.ndarray:
    """Benchmark pose → OpenCV/COLMAP-convention camera-to-world matrix."""

    return pose.as_matrix() @ _GL_CV_FLIP

def c2w_cv_to_pose(c2w_cv: np.ndarray) -> CameraPose:
    """OpenCV/COLMAP camera-to-world matrix → roll-free benchmark pose."""

    c2w_gl = np.asarray(c2w_cv, dtype=np.float64) @ _GL_CV_FLIP
    yaw, pitch = rotation_to_yaw_pitch(c2w_gl[:3, :3])
    return CameraPose.from_xyz_yaw_pitch(c2w_gl[:3, 3], yaw=yaw, pitch=pitch)
