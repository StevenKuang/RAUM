"""Exponential maps of SO(3) / SE(3) and the left retraction of a keyframe view's pose.

The post-scan refinement optimizes a small pose increment per keyframe view (its ``rotation_delta`` and
``translation_delta``, which the rasterizer differentiates) and, after each optimizer step, folds the increment into
the view's world-to-camera pose and resets it to zero: ``P <- exp(xi^) P`` with ``xi = (rho, phi)``.

Written for RAUM. Each formula is evaluated in a fixed order (stated per function) so that results, and the order in
which autograd sums gradient contributions, are reproducible bit for bit.
"""
import torch

# Below this rotation angle (radians) the closed forms are replaced by their second-order series.
SMALL_ANGLE = 1e-5


def hat(phi):
    """The 3x3 skew-symmetric matrix of ``phi`` (so that ``hat(a) @ b == cross(a, b)``)."""
    x, y, z = 0, 1, 2
    m = torch.zeros(3, 3, device=phi.device, dtype=phi.dtype)
    # entries written row by row, the negated component first in each row
    m[0, 1] = -phi[z]
    m[0, 2] = phi[y]
    m[1, 0] = phi[z]
    m[1, 2] = -phi[x]
    m[2, 0] = -phi[y]
    m[2, 1] = phi[x]
    return m


def _angle_terms(phi):
    """(hat(phi), hat(phi)^2, |phi|) in this order of evaluation."""
    k = hat(phi)
    k2 = k @ k
    return k, k2, torch.norm(phi)


def exp_so3(phi):
    """Rotation matrix ``exp(hat(phi))`` (Rodrigues' formula)."""
    k, k2, angle = _angle_terms(phi)
    identity = torch.eye(3, device=phi.device, dtype=phi.dtype)
    if angle < SMALL_ANGLE:
        return identity + k + 0.5 * k2
    # I + (sin a / a) K + ((1 - cos a) / a^2) K^2, evaluated left to right
    return identity + (torch.sin(angle) / angle) * k + ((1 - torch.cos(angle)) / (angle ** 2)) * k2


def left_jacobian(phi):
    """Left Jacobian of SO(3) at ``phi``: maps the translation part of an se(3) vector to the SE(3) translation."""
    identity = torch.eye(3, device=phi.device, dtype=phi.dtype)
    k, k2, angle = _angle_terms(phi)
    if angle < SMALL_ANGLE:
        return identity + 0.5 * k + (1.0 / 6.0) * k2
    # I + K (1 - cos a) / a^2 + K^2 (a - sin a) / a^3, evaluated left to right
    return identity + k * ((1.0 - torch.cos(angle)) / (angle ** 2)) + k2 * ((angle - torch.sin(angle)) / (angle ** 3))


def exp_se3(xi):
    """4x4 rigid transform ``exp(xi^)`` for ``xi = (rho, phi)``: translation part first, rotation part second."""
    rho, phi = xi[:3], xi[3:]
    rotation = exp_so3(phi)
    translation = left_jacobian(phi) @ rho
    transform = torch.eye(4, device=xi.device, dtype=xi.dtype)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def retract_view_pose(view):
    """Fold the view's pose increment into its world-to-camera pose (left update), then zero the increment.

    The new ``R`` and ``T`` are views of the updated 4x4 matrix; ``source_translation`` is left as it is.
    """
    xi = torch.cat([view.translation_delta, view.rotation_delta], axis=0)
    pose = torch.eye(4, device=xi.device)
    pose[0:3, 0:3] = view.R
    pose[0:3, 3] = view.T
    updated = exp_se3(xi) @ pose
    view.R = updated[0:3, 0:3].to(device=view.device)
    view.T = updated[0:3, 3].to(device=view.device)
    for increment in (view.rotation_delta, view.translation_delta):
        increment.data.fill_(0)
