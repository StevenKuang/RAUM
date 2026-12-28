"""Immutable activated Gaussian rows and native first-front query rendering.

Padding exists only at the rasterizer call boundary (prepared once per immutable
surface stack and reused across views). Row identities always refer to the real
surface revision; this module owns no Gaussian optimizer or lineage.
"""
from collections.abc import Mapping

import numpy as np


FIELDS = dict(centers=3, scales=3, rotations=4, opacities=1, colors=3)
# The one finite zero-opacity render-only sentinel row, per rasterizer input.
RENDER_PADDING = dict(points=[0., 0., 0.], opacity=[0.], scale=[1., 1., 1.],
                      rot=[1., 0., 0., 0.], colors=[0., 0., 0.])


def _owned(array):
    return np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)


def validate_surface_arrays(surface):
    """Validate activated values, without trusting metadata or changing row order."""
    if not isinstance(surface, Mapping):
        raise ValueError('Gaussian surface must be an activated array mapping')
    if not set(FIELDS).union({'birth_source_indices'}) <= set(surface):
        raise ValueError('Gaussian surface is missing activated arrays')
    values, count = {}, None
    for name, width in FIELDS.items():
        value = np.asarray(surface[name])
        if value.dtype.kind != 'f' or value.ndim != 2 or value.shape[1] != width:
            raise ValueError('invalid Gaussian array: ' + name)
        count = len(value) if count is None else count
        if len(value) != count or not np.isfinite(value).all():
            raise ValueError('nonfinite or mismatched Gaussian array: ' + name)
        with np.errstate(over='ignore', under='ignore'):
            value = value.astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError('Gaussian values exceed float32 range: ' + name)
        values[name] = value
    if np.any(values['scales'] <= 0):
        raise ValueError('Gaussian activated scales must be positive')
    if np.any((values['opacities'] < 0) | (values['opacities'] > 1)):
        raise ValueError('Gaussian activated opacity must be in [0,1]')
    norm = np.linalg.norm(values['rotations'].astype(np.float64), axis=1)
    if not np.allclose(norm, 1., atol=1e-4, rtol=0):
        raise ValueError('Gaussian rotations must be normalized wxyz')
    birth = np.asarray(surface['birth_source_indices'])
    if birth.dtype.kind not in 'iu' or birth.shape != (count,) or np.any(birth < 0) or np.any(birth > np.iinfo(np.int64).max):
        raise ValueError('invalid Gaussian birth source indices')
    values['birth_source_indices'] = birth.astype(np.int64)
    return {name: _owned(value) for name, value in values.items()}


def _rotation_quaternion(rotation):
    # Symmetric eigensystem is stable at 180 degrees as well as near identity.
    r = rotation
    matrix = np.array([
        [r[0,0]-r[1,1]-r[2,2], r[0,1]+r[1,0], r[0,2]+r[2,0], r[2,1]-r[1,2]],
        [r[0,1]+r[1,0], r[1,1]-r[0,0]-r[2,2], r[1,2]+r[2,1], r[0,2]-r[2,0]],
        [r[0,2]+r[2,0], r[1,2]+r[2,1], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
        [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)]]) / 3.
    _, vectors = np.linalg.eigh(matrix)
    q = vectors[:, -1][[3, 0, 1, 2]]
    return q if q[0] >= 0 else -q


def aligned_surface(surface, transform):
    """Apply the same world-to-gravity rigid transform as the observation poses."""
    from raum.planning.evidence import validate_se3
    values = validate_surface_arrays(surface)
    matrix = validate_se3(transform)
    q = _rotation_quaternion(matrix[:3, :3])
    old = values['rotations'].astype(np.float64)
    rotations = np.empty_like(old)
    rotations[:, 0] = q[0] * old[:, 0] - old[:, 1:] @ q[1:]
    rotations[:, 1:] = q[0] * old[:, 1:] + old[:, :1] * q[1:] + np.cross(q[1:], old[:, 1:])
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    values = dict(values, centers=(values['centers'] @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32),
                  rotations=rotations.astype(np.float32))
    return validate_surface_arrays(values)


def padded_render_arrays(surface):
    """CPU reference for the one finite zero-opacity render-only sentinel row."""
    values = validate_surface_arrays(surface)
    padding = dict(centers=[0., 0., 0.], scales=[1., 1., 1.], rotations=[1., 0., 0., 0.],
                   opacities=[0.], colors=[0., 0., 0.])
    return {key: np.concatenate((np.asarray(padding[key], dtype=np.float32)[None], values[key])) for key in FIELDS}


def screen_contributors(raw_contrib, width, height, point_count):
    """CPU reference: one first screen pixel per real front-contributing row."""
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or type(point_count) is not int or point_count < 0):
        raise ValueError('invalid Gaussian screen dimensions or point count')
    raw = np.asarray(raw_contrib)
    if raw.shape != (height * width,) or raw.dtype.kind not in 'iu':
        raise ValueError('raw Gaussian contributors must follow screen raster order')
    if np.any(raw < 0) or np.any(raw > point_count):
        raise ValueError('raw Gaussian contributor escaped padded rows')
    positions = np.flatnonzero(raw > 0)
    ids, first = np.unique(raw[positions] - 1, return_index=True)
    positions = positions[first]
    return ids.astype(np.int64), np.column_stack((positions % width, positions // width)).astype(np.int64)


class GaussianSurfaceAdapter:
    """Read-only hash-map-shaped view of the sole learned Gaussian surface.

    ``points_cpu`` is the read-only CPU float32 centre array the ``points`` device
    tensor was created from (bitwise equal to ``points.cpu().numpy()``).
    """
    def __init__(self, surface, gravity_transform, device='cuda'):
        import torch
        arrays = aligned_surface(surface, gravity_transform)
        self.device = device
        self.points_cpu = arrays['centers']
        self.points = torch.tensor(arrays['centers'], device=device)
        for name in ('scales', 'rotations', 'opacities', 'colors', 'birth_source_indices'):
            setattr(self, name, torch.tensor(arrays[name], device=device))

    def __len__(self):
        return len(self.points)


def padded_render_inputs(xyz, opacity, scale, rot, override_color=None):
    """Rasterizer inputs with the sentinel row first, plus the zero screen-space buffer.

    New tensors on the inputs' device/dtype; ``colors`` is None without an override.
    """
    import torch
    def pad(value, row):
        return torch.cat((value.new_tensor(RENDER_PADDING[row])[None], value))
    points = pad(xyz, 'points')
    colors = None if override_color is None else pad(override_color, 'colors')
    return points, pad(opacity, 'opacity'), pad(scale, 'scale'), pad(rot, 'rot'), colors, torch.zeros_like(points)


def _stack_identity(tensors):
    return tuple(None if value is None else (value.data_ptr(), tuple(value.shape), value.dtype, value.device, value._version)
                 for value in tensors)


class GaussianCamera:
    """Use native rasterization while retaining true screen contributors.

    The native auxiliary pixel buffer stores projected Gaussian centers. Those
    may lie offscreen although a finite footprint contributes to a real pixel.
    Here the raw output's flat raster index supplies the actual source pixel.

    The padded input stack is prepared once per surface stack and reused while the
    same five tensors (held by identity, same storage pointer, shape and in-place
    version) are rendered again; a new native stack yields new tensors.
    """
    def __init__(self, camera):
        self.camera = camera
        self.visible_thresh = float('inf')
        self._padded = None

    def __getattr__(self, name):
        return getattr(self.camera, name)

    def padded_inputs(self, xyz, opacity, scale, rot, override_color=None):
        sources = (xyz, opacity, scale, rot, override_color)
        identity = _stack_identity(sources)
        cached = self.__dict__.get('_padded')
        if cached is not None and cached[1] == identity and all(a is b for a, b in zip(cached[0], sources)):
            return cached[2]
        stack = padded_render_inputs(*sources)
        self._padded = (sources, identity, stack)
        return stack

    def render_simple(self, xyz, opacity, scale, rot, c2w, override_color=None, render_only=False):
        import torch
        from diff_gauss import GaussianRasterizationSettings, GaussianRasterizer
        count = len(xyz)
        points, opacity, scale, rot, colors, screen = self.padded_inputs(xyz, opacity, scale, rot, override_color)
        w2c = torch.linalg.inv(c2w).T
        settings = GaussianRasterizationSettings(image_height=self.height, image_width=self.width,
            tanfovx=self.tanfovx, tanfovy=self.tanfovy, bg=self.bg, scale_modifier=1.,
            viewmatrix=w2c, projmatrix=self.full_proj_transform(w2c), sh_degree=0,
            campos=c2w[:3, 3], prefiltered=False, spherical=self.spherical, debug=False,
            visible_thresh=self.visible_thresh)
        rasterizer = GaussianRasterizer(raster_settings=settings)
        rendered, depth, normal, alpha, radii, extra, raw, center_pixels = rasterizer(
            means3D=points, means2D=screen, shs=None, colors_precomp=colors,
            opacities=opacity, scales=scale, rotations=rot, cov3Ds_precomp=None)
        raw = raw.reshape(-1).long()
        if raw.numel() != self.height*self.width or bool(((raw < 0) | (raw > count)).any()):
            raise ValueError('native Gaussian contributor escaped padded screen rows')
        positions = torch.nonzero(raw > 0, as_tuple=False).flatten()
        ids, inverse = torch.unique(raw[positions] - 1, sorted=True, return_inverse=True)
        first = torch.full((len(ids),), raw.numel(), dtype=torch.long, device=raw.device)
        first.scatter_reduce_(0, inverse, positions, reduce='amin', include_self=True)
        pixels = torch.stack((first % self.width, first // self.width), dim=1)
        return dict(render=rendered, depth=depth, alpha=alpha, radii=radii[1:],
            visibility_filter=radii[1:] > 0, viewspace_points=screen[1:],
            contrib=ids, pixel_contrib=pixels, raw_contrib=raw - 1)
