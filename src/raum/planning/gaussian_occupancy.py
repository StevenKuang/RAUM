"""Planning occupancy derived from the Gaussian map (occupancy_source gaussian_v1).

The Gaussian surface is the single maintained map. A cell is occupied when it holds at least
``min_gaussians`` Gaussian centres with activated opacity >= ``opacity_threshold``. Free space
is where retained keyframes saw through: each reliable pixel ray (camera-z depth code > 0, or
-1 for beyond the depth range, as in depth_ray_codes) is marched in half-cell steps from the
camera up to its measured depth minus half a cell, and stops at the first occupied cell. A
measured surface cell is explored even without Gaussians (not yet seeded): unknown, not free.
There is no log-odds history, so cells of a removed (carved or pruned) Gaussian are freed by
any later ray that crosses them. Pure torch on any device; linear cell ids follow R3CON
VoxelMap (ix * dim_y * dim_z + iy * dim_z + iz).

All views are marched as one batch in bounded chunks without host synchronisation inside the
loop: per-view loops with a host sync each took seconds on a GPU shared with SLAM.
"""
import torch

OCCUPIED_LO, FREE_LO = 4.5, -4.5  # R3CON VoxelMap log-odds clip: states 0.989 / 0.011


def _cells(points, origin, size, dim):
    index = torch.floor((points - origin) / size).long()
    inside = torch.all((index >= 0) & (index < dim), dim=-1)
    linear = index[..., 0] * (dim[1] * dim[2]) + index[..., 1] * dim[2] + index[..., 2]
    return torch.where(inside, linear, torch.zeros_like(linear)), inside


def occupied_cells(centers, opacities, origin, size, dim, *, min_gaussians=5, opacity_threshold=.5):
    """Boolean cell mask of opaque Gaussian centres (counts >= min_gaussians)."""
    count = int(torch.prod(dim))
    keep = opacities.reshape(-1) >= opacity_threshold
    linear, inside = _cells(centers[keep], origin, size, dim)
    hits = torch.zeros(count, dtype=torch.int32, device=centers.device)
    hits.index_add_(0, linear[inside], torch.ones_like(linear[inside], dtype=torch.int32))
    return hits >= min_gaussians


def march_free(origins, directions, depth, occupied, origin, size, dim, *, depth_range, max_samples=None,
               chunk_samples=1 << 22):
    """Free/explored cell masks from rays (one view or several concatenated).

    origins/directions: (R, 3) world rays with camera-z directions (R3CON get_world_rays),
    depth: (R,) codes: > 0 reliable camera-z depth, -1 beyond the range, other values no ray.
    Rays are marched chunk_samples ray-samples at a time; one host sync sizes the march.
    """
    count = int(torch.prod(dim))
    # One spare cell absorbs unmarked samples so marking needs no boolean indexing (no sync).
    free = torch.zeros(count + 1, dtype=torch.bool, device=origins.device)
    surface = torch.zeros_like(free)
    beyond = depth == -1.
    measured = depth > 0
    z = torch.where(beyond, torch.full_like(depth, float(depth_range[1])), depth)
    norm = torch.linalg.norm(directions, dim=-1)
    cell = float(torch.min(size))
    # Stop half a cell before the surface; rays without a code get no samples.
    length = torch.where(measured | beyond, z * norm - .5 * cell, torch.full_like(z, -1.))
    step = .5 * cell
    samples = int(torch.ceil(torch.max(length) / step).item()) + 1 if len(length) else 0
    if max_samples is not None:
        samples = min(samples, max_samples)
    unit = directions / norm.clamp_min(1e-12)[:, None]
    if samples > 0:
        s = torch.arange(samples, device=origins.device, dtype=origins.dtype) * step          # (S,)
        rows = max(1, chunk_samples // samples)
        for first in range(0, len(length), rows):
            o, u, reach = origins[first:first + rows], unit[first:first + rows], length[first:first + rows]
            points = o[:, None, :] + u[:, None, :] * s[None, :, None]  # (R, S, 3)
            linear, inside = _cells(points, origin, size, dim)
            valid = inside & (s[None, :] <= reach[:, None])
            blocked = torch.cummax((occupied[linear] & valid).int(), dim=1).values.bool()
            free[torch.where(valid & ~blocked, linear, count)] = True
    points = origins + directions * z[:, None]
    linear, inside = _cells(points, origin, size, dim)
    surface[torch.where(measured & inside, linear, count)] = True
    return free[:count], surface[:count]


def gaussian_occupancy(centers, opacities, views, origin, size, dim, *, depth_range,
                       min_gaussians=5, opacity_threshold=.5):
    """(voxel_lo, unexplored_mask, counts) for an R3CON VoxelMap from Gaussians and views.

    views: iterable of (origins, directions, depth) per retained keyframe (march_free inputs).
    """
    occupied = occupied_cells(centers, opacities, origin, size, dim,
                              min_gaussians=min_gaussians, opacity_threshold=opacity_threshold)
    views = list(views)
    if views:
        origins, directions, depth = (torch.cat(parts) for parts in zip(*views))
        free, surface = march_free(origins, directions, depth, occupied, origin, size, dim, depth_range=depth_range)
    else:
        free, surface = torch.zeros_like(occupied), torch.zeros_like(occupied)
    free &= ~occupied
    voxel_lo = torch.zeros(occupied.shape, dtype=torch.float32, device=occupied.device)
    voxel_lo[occupied] = OCCUPIED_LO
    voxel_lo[free] = FREE_LO
    unexplored = ~(occupied | free | surface)
    counts = dict(occupied=int(occupied.sum()), free=int(free.sum()),
                  surface_only=int((surface & ~occupied & ~free).sum()), unexplored=int(unexplored.sum()))
    return voxel_lo, unexplored, counts


def observed_range(origins, directions, depth, origin, size, dim, *, depth_range):
    """Per cell, the shortest euclidean distance from which any ray endpoint (a measured depth, inside the
    declared range) landed in it; +inf where no endpoint did (metric_observed_v1: the coverage metric counts a
    surface point only when a frame observed it within its range, so a surface cell only ever hit from far away
    still holds exploration value). Same ray/depth-code contract as march_free."""
    count = int(torch.prod(dim))
    out = torch.full((count + 1,), float('inf'), dtype=torch.float32, device=origins.device)
    measured = (depth > 0) & (depth <= float(depth_range[1]))
    if not bool(measured.any()):
        return out[:count]
    points = origins + directions * depth[:, None]
    linear, inside = _cells(points, origin, size, dim)
    dist = torch.linalg.norm(directions * depth[:, None], dim=-1).to(torch.float32)
    index = torch.where(measured & inside, linear, torch.full_like(linear, count))
    out.scatter_reduce_(0, index, dist, reduce='amin', include_self=True)
    return out[:count]


# surface_gap faces_v1 (2026-11-05): a surface cell is observed per face. Face f (outward normal FACE_NORMALS[f], the
# grid's +x, -x, +y, -y, +z, -z) counts as observed when a measured ray endpoint landed in the cell within
# max_range_m while travelling against that normal with incidence cosine >= min_cos (the coverage metric's range
# and incidence rules). A gap face is a face of an occupied cell whose neighbour across it is known free space and
# that no such ray has observed: e.g. the far side of a shelf board seen from one aisle. Faces against other
# occupied or unknown cells are not gaps (contact faces, interiors; unknown space is the frontier's).
FACE_NORMALS = ((1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.), (0., 0., 1.), (0., 0., -1.))


def observed_faces(origins, directions, depth, origin, size, dim, *, depth_range, max_range_m=6., min_cos=.1):
    """Per cell, a 6-bit mask of the faces observed within max_range_m at incidence cosine >= min_cos."""
    count = int(torch.prod(dim))
    out = torch.zeros(count + 1, dtype=torch.uint8, device=origins.device)
    measured = (depth > 0) & (depth <= float(depth_range[1]))
    if not bool(measured.any()):
        return out[:count]
    ray = directions * depth[:, None]
    points = origins + ray
    linear, inside = _cells(points, origin, size, dim)
    dist = torch.linalg.norm(ray, dim=-1)
    ok = measured & inside & (dist <= float(max_range_m))
    index = torch.where(ok, linear, torch.full_like(linear, count))
    unit = ray / dist.clamp_min(1e-9)[:, None]
    normals = torch.tensor(FACE_NORMALS, dtype=unit.dtype, device=unit.device)
    facing = -(unit @ normals.T) >= float(min_cos)  # (R, 6): the ray arrives against the outward normal
    for f in range(6):
        flag = torch.zeros(count + 1, dtype=torch.uint8, device=origins.device)
        flag.scatter_reduce_(0, index, facing[:, f].to(torch.uint8), reduce='amax', include_self=True)
        out |= flag << f
    return out[:count]


def gap_faces(occupied, free, observed, dim):
    """Per cell, a 6-bit mask of gap faces: occupied cell, known-free neighbour across the face, face not observed."""
    shape = tuple(int(v) for v in dim)
    occ, fre = occupied.reshape(shape), free.reshape(shape)
    seen = observed.reshape(shape)
    out = torch.zeros(shape, dtype=torch.uint8, device=occupied.device)
    for f, (axis, step) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))):
        neighbour = torch.zeros_like(fre)
        src = [slice(None)] * 3
        dst = [slice(None)] * 3
        if step > 0:
            src[axis], dst[axis] = slice(1, None), slice(None, -1)
        else:
            src[axis], dst[axis] = slice(None, -1), slice(1, None)
        neighbour[tuple(dst)] = fre[tuple(src)]
        gap = occ & neighbour & ((seen >> f) & 1).eq(0)
        out |= gap.to(torch.uint8) << f
    return out.reshape(-1)
