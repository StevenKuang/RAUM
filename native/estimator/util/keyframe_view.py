"""The Gaussian mapper's record of one keyframe.

A ``KeyframeView`` carries everything the mapping back end needs to render and supervise one keyframe:

* the estimated world-to-camera pose, held as views into the 4x4 matrix the view was built from;
* pinhole intrinsics, fields of view and the rasterizer's projection matrix;
* RGB, depth and normal targets on the host, with device copies made on demand (``util.camera_cache`` bounds how
  many views hold them) and the estimator's per-pixel reliability weight;
* four trainable per-view parameters: a pose increment (rotation, translation) that the rasterizer differentiates,
  and an exposure gain and offset that the post-scan refinement fits.

Written for RAUM. The operations (and the order of the device allocations) are those of the mapping camera the
estimator used before, so that maps and timings stay as they were on a real clock.
"""
import torch
from torch import nn

from gaussian.utils.graphics_utils import focal2fov, getWorld2View2

DEFAULT_DEVICE = 'cuda:0'


def _own_copy(payload):
    # A row taken from a batch keeps the whole batch alive; tensors are copied, other payloads are kept as given.
    return payload.clone() if torch.is_tensor(payload) else payload


def _trainable(initial):
    return nn.Parameter(initial)


class KeyframeView:
    """See the module docstring. Attributes read by the renderer: ``world_view_transform``, ``projection_matrix``,
    ``FoVx``, ``FoVy``, ``image_width``, ``image_height``, ``rotation_delta``, ``translation_delta``."""

    # host payload -> device copy, in the order the copies are made
    _DEVICE_COPIES = (('original_image', 'original_image_gpu'), ('depth', 'depth_gpu'), ('normal', 'normal_gpu'))

    @classmethod
    def from_estimate(cls, color, depth, normal, w2c, index, projection, K, time_s=None, cache_gpu=True):
        """A view of keyframe ``index`` at the estimated pose ``w2c``; ``K`` is ``[fx, fy, cx, cy, W, H]``."""
        fov_x, fov_y = focal2fov(K[0], K[-2]), focal2fov(K[1], K[-1])
        return cls(index, w2c, projection, focal=(K[0], K[1]), center=(K[2], K[3]), fov=(fov_x, fov_y),
                   size=(K[-2], K[-1]), color=color, depth=depth, normal=normal, time_s=time_s,
                   cache_gpu=cache_gpu)

    def __init__(self, index, w2c, projection, *, focal, center, fov, size, color=None, depth=None, normal=None,
                 time_s=None, cache_gpu=True, device=DEFAULT_DEVICE):
        self.uid = index
        self.device = device
        # The earlier constructor first gave every view an identity pose on the device; that allocation is kept so
        # that a mapping transaction issues the same device work as before.
        torch.eye(4, device=device)
        # Pose: views of the caller's matrix, no copy. ``source_translation`` is a second view of the same column;
        # GSBackEnd.rescale scales it together with T (both in place, so the shared storage is scaled twice).
        self.R = w2c[:3, :3]
        self.T = w2c[:3, 3]
        self.source_translation = w2c[:3, 3]
        self.tstamp = time_s

        self.original_image = color
        self.depth = _own_copy(depth)
        self.normal = _own_copy(normal)
        self._weight_host = None
        self._weight_device = None
        self.original_image_gpu = None
        self.depth_gpu = None
        self.normal_gpu = None
        if cache_gpu:
            self.ensure_image_tensors()

        self.fx, self.fy = focal
        self.cx, self.cy = center
        self.FoVx, self.FoVy = fov
        self.image_width, self.image_height = size

        # pose increment (the rasterizer's theta and rho) and exposure (refinement renders exp(gain) * image + offset)
        self.rotation_delta = _trainable(torch.zeros(3, requires_grad=True, device=device))
        self.translation_delta = _trainable(torch.zeros(3, requires_grad=True, device=device))
        self.exposure_log_gain = _trainable(torch.tensor([0.0], requires_grad=True, device=device))
        self.exposure_offset = _trainable(torch.tensor([0.0], requires_grad=True, device=device))

        self.projection_matrix = projection.to(device=device)

    @property
    def world_view_transform(self):
        """Row-vector world-to-view matrix of the current pose (recomputed on every access)."""
        return getWorld2View2(self.R, self.T).T

    @property
    def static_weight(self):
        """Reliability weight in [0, 1] per pixel: the device copy when one exists, else the host copy, else None."""
        return self._weight_device if self._weight_device is not None else self._weight_host

    @static_weight.setter
    def static_weight(self, weight):
        self._weight_host = None if weight is None else weight.detach().to(device='cpu', copy=True)
        self._weight_device = None

    def ensure_image_tensors(self):
        """Make the missing device copies of the targets and of the weight (float32; depth as (1, H, W))."""
        for host_name, device_name in self._DEVICE_COPIES:
            payload = getattr(self, host_name)
            if payload is None or getattr(self, device_name) is not None:
                continue
            on_device = torch.as_tensor(payload, dtype=torch.float32, device=self.device)
            setattr(self, device_name, on_device.unsqueeze(0) if host_name == 'depth' else on_device)
        if self._weight_host is not None and self._weight_device is None:
            self._weight_device = self._weight_host.to(self.device)

    def release_image_tensors(self):
        """Drop the device copies; the pose, the parameters and the host payloads stay."""
        self.original_image_gpu = None
        self.depth_gpu = None
        self.normal_gpu = None
        self._weight_device = None
