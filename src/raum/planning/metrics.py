"""Native room metric operands and causal reliability reducers.

Only query_components lazily imports torch. The original PointMetrics.query
still determines its output; the decomposition is checked on the same device.
No history-free/unknown geometric deficit receives static completion credit.
"""
from collections.abc import Mapping
import contextlib
import time
import numpy as np


class PhaseRecorder:
    """Actual wall intervals; no inferred native kernel or aggregate budget."""
    def __init__(self, check=None):
        self.check = check
        self.intervals = []
        self.annotations = {}

    @contextlib.contextmanager
    def phase(self, name):
        if self.check is not None:
            self.check("room_" + name + "_entry")
        began = time.monotonic()
        completed = False
        try:
            yield
            if self.check is not None:
                self.check("room_" + name + "_completed")
            completed = True
        finally:
            self.intervals.append(dict(phase=name, began_monotonic_s=began,
                ended_monotonic_s=time.monotonic(), completed=completed))

    def call(self, name, function, *args, **kwargs):
        with self.phase(name):
            return function(*args, **kwargs)

    def receipt(self):
        totals = {}
        for row in self.intervals:
            item = totals.setdefault(row['phase'], dict(call_count=0, wall_s=0.))
            item['call_count'] += 1
            item['wall_s'] += row['ended_monotonic_s'] - row['began_monotonic_s']
        return dict(intervals=list(self.intervals), phases=totals, annotations=dict(self.annotations), native_kernel_spans=False)


def as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)

def serial(value):
    if isinstance(value, Mapping):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('nonfinite JSON scientific/action value')
    return value


def integer_indices(values, size, name):
    values = np.asarray(values)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values != np.floor(values)):
        raise ValueError(name + ' must be one-dimensional integer indices')
    values = values.astype(np.int64)
    if np.any(values < 0) or np.any(values >= size):
        raise ValueError(name + ' out of range')
    return values


def reliability(point_count, point_index, source_id, time_s, observed, weight):
    """Last <=3 distinct accepted observations, independent of their weights."""
    idx = integer_indices(point_index, point_count, 'accepted_point_index')
    source = np.asarray(source_id).astype(str)
    times = np.asarray(time_s, dtype=float)
    observed = np.asarray(observed)
    weights = np.asarray(weight, dtype=float)
    if any(a.shape != idx.shape for a in (source, times, observed, weights)):
        raise ValueError('accepted observation shape mismatch')
    if observed.dtype != np.bool_ or not np.isfinite(times).all() or np.any(source == ''):
        raise ValueError('invalid source time/id or observed flags')
    if np.any(observed & (~np.isfinite(weights) | (weights < 0) | (weights > 1))):
        raise ValueError('observed static weights must be finite in [0,1]')
    records = {}
    for i, p in enumerate(idx):
        key = (int(p), source[i])
        if key in records:
            old = records[key]
            if times[i] != times[old] or observed[i] != observed[old] or (observed[i] and weights[i] != weights[old]):
                raise ValueError('conflicting duplicate accepted source observation')
        else:
            records[key] = i
    per_point = {}
    for (p, _), i in records.items():
        per_point.setdefault(p, []).append(i)
    q = np.full(point_count, np.nan)
    known = np.zeros(point_count, bool)
    selected = np.zeros(point_count, np.int64)
    observed_count = np.zeros(point_count, np.int64)
    for p, entries in per_point.items():
        entries.sort(key=lambda i: (times[i], source[i], i))
        chosen = entries[-3:]
        selected[p] = len(chosen)
        observed_count[p] = sum(bool(observed[i]) for i in chosen)
        if observed_count[p] >= 2:
            known[p] = True
            q[p] = sum(weights[i] for i in chosen if observed[i]) / len(chosen)
    return q, known, selected, observed_count


def angular_fields(bin_count, point_index, point_bin, geometric_deficit, geometry_known,
                   unexplored_bin, q, q_known, query_valid=None):
    indices = integer_indices(point_index, len(q), 'visible point index')
    bins = integer_indices(point_bin, bin_count, 'point bin')
    deficits = np.asarray(geometric_deficit, dtype=float)
    known = np.asarray(geometry_known)
    if bins.shape != indices.shape or deficits.shape != indices.shape or known.shape != indices.shape or known.dtype != np.bool_:
        raise ValueError('visible geometry shape/flag mismatch')
    if np.any(known & (~np.isfinite(deficits) | (deficits < 0) | (deficits > 1))):
        raise ValueError('known geometric deficits must be finite in [0,1]')
    if len(np.unique(indices)) != len(indices):
        raise ValueError('panoramic visible point indices must be unique')
    eligible = known.copy()
    if query_valid is not None:
        valid = np.asarray(query_valid)
        if valid.dtype != np.bool_ or valid.shape != known.shape:
            raise ValueError('query_valid shape/flag mismatch')
        eligible &= valid
    counts = np.bincount(bins[eligible], minlength=bin_count)
    known_counts = np.bincount(bins[eligible & q_known[indices]], minlength=bin_count)
    g = np.bincount(bins[eligible], weights=deficits[eligible], minlength=bin_count).astype(float)
    gated = eligible & q_known[indices]
    qg = np.bincount(bins[gated], weights=q[indices[gated]] * deficits[gated], minlength=bin_count).astype(float)
    np.divide(g, counts, out=g, where=counts > 0)
    np.divide(qg, counts, out=qg, where=counts > 0)
    unexplored = integer_indices(unexplored_bin, bin_count, 'unexplored bin')
    e = np.zeros(bin_count, bool)
    e[unexplored] = True
    e &= counts == 0
    return {'E': e, 'G': g, 'QG': qg, 'surface_count': counts,
            'q_known_count': known_counts, 'geometry_unknown_bin': counts == 0}


def fov_means(fields, fov_mask):
    mask = np.asarray(fov_mask)
    if mask.ndim != 2 or mask.dtype != np.bool_ or np.any(mask.sum(axis=1) == 0):
        raise ValueError('FOV masks must be nonempty boolean rows')
    values = np.asarray(fields, dtype=float)
    if values.shape[-1] != mask.shape[1] or not np.isfinite(values).all():
        raise ValueError('FOV field shape or finite-value failure')
    return values @ mask.T / mask.sum(axis=1)


class AcceptedCapture:
    """Associate native accepted contributors at the actual update call boundary."""
    def __init__(self, source_records, *, timing=None):
        self.sources = {str(row['source_id']): row for row in source_records}
        self.timing = PhaseRecorder() if timing is None else timing
        self.context = None
        self.pending = None
        self.records = []

    @contextlib.contextmanager
    def frame_context(self, frame):
        if self.context is not None:
            raise RuntimeError('nested evidence source context')
        row = self.sources[frame.source_id]
        # Copy here: no later frame mutation may change an earlier association.
        with self.timing.phase('accepted_capture_context'):
            self.context = dict(source_id=frame.source_id, source_index=int(row['source_index']),
                time_s=float(frame.time_s), observed=bool(frame.uncertainty_observed),
                static_weight=frame.static_weight.copy(), pose=frame.pose_c2w_cv.copy())
        self.pending = None
        try:
            yield
            if self.pending is not None:
                raise ValueError('accepted operands were never consumed by update_all')
        finally:
            self.context = self.pending = None

    def visible_wrapper(self, original):
        def call(*args, **kwargs):
            result = original(*args, **kwargs)
            if self.context is not None:
                self.timing.call('accepted_capture_operands', self._capture_visible, result, args, kwargs)
            return result
        return call

    def _capture_visible(self, result, args, kwargs):
        out = args[0] if args else kwargs['out']
        pixels = as_array(out['pixel_contrib'])
        indices = as_array(result['hidden_points'])
        if pixels.shape != (len(indices), 2) or not np.equal(pixels, np.floor(pixels)).all():
            raise ValueError('accepted native contributor pixels are not integer Nx2')
        pixels = pixels.astype(np.int64)
        weights = self.context['static_weight']
        if ((pixels < 0).any() or (pixels[:, 0] >= weights.shape[1]).any()
                or (pixels[:, 1] >= weights.shape[0]).any()):
            raise ValueError('accepted pixels exceed immutable native weight grid')
        if self.pending is not None:
            raise ValueError('unconsumed contributor context')
        self.pending = (result, dict(point_index=indices, pixel_xy=pixels,
            static_weight=weights[pixels[:, 1], pixels[:, 0]].copy(),
            ray_direction=as_array(result['normaliz_ray_points']),
            distance=as_array(result['dist_points']), **{k: self.context[k] for k in
                ['source_id', 'source_index', 'time_s', 'observed']},
            camera_xyz=self.context['pose'][:3, 3].copy()))

    def update_wrapper(self, original):
        def call(metric, data):
            if self.context is not None:
                if self.pending is None or self.pending[0] is not data:
                    raise ValueError('actual native update lacks its exact accepted contributor context')
                self.records.append(self.pending[1])
                self.pending = None
            return original(metric, data)
        return call

    def export(self):
        specs = dict(point_index=(np.int64, ()), source_index=(np.int64, ()),
            source_id=(str, ()), time_s=(np.float64, ()), pixel_xy=(np.int64, (2,)),
            observed=(bool, ()), static_weight=(np.float32, ()),
            ray_direction=(np.float32, (3,)), distance=(np.float32, ()), camera_xyz=(np.float64, (3,)))
        arrays = {}
        for key, (dtype, tail) in specs.items():
            chunks = []
            for row in self.records:
                n = len(row['point_index'])
                value = np.asarray(row[key], dtype=dtype)
                chunks.append(value if value.shape == (n,) + tail else np.broadcast_to(value, (n,) + tail).copy())
            arrays['accepted_' + key] = np.concatenate(chunks) if chunks else np.empty((0,) + tail, dtype=dtype)
        arrays.update({'observation_' + key: arrays['accepted_' + value] for key, value in OBSERVATION_ALIASES.items()})
        return arrays


OBSERVATION_ALIASES = dict(point_index='point_index', source_id='source_id', source_index='source_index',
    time_s='time_s', pixel_xy='pixel_xy', observed='observed', weight='static_weight',
    camera_xyz='camera_xyz', ray_direction='ray_direction', distance='distance')


def merge_accepted(previous, current, frames):
    """Carry earlier views' accepted support onto an append-only Gaussian surface.

    Point indices stay valid because the surface only appends. Rows of sources
    that are no longer retained, or whose time changed, are dropped; the rest
    take each source's current uncertainty flag and static weight, and rows on
    pixels that are no longer valid depth or RGB-supported are dropped, as a
    fresh pass over that source would.
    """
    if previous is None:
        return current
    count = len(previous['accepted_point_index'])
    keep = np.zeros(count, dtype=bool)
    weight = np.array(previous['accepted_static_weight'], copy=True)
    observed = np.array(previous['accepted_observed'], copy=True)
    index, ids, times = (np.asarray(previous['accepted_' + key]) for key in ('source_index', 'source_id', 'time_s'))
    pixels = np.asarray(previous['accepted_pixel_xy'])
    unique, first, inverse = np.unique(index, return_index=True, return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    offsets = np.concatenate(([0], np.cumsum(np.bincount(inverse, minlength=len(unique)))))
    for group, row in enumerate(first):
        frame = frames.get(str(ids[row]))
        rows = order[offsets[group]:offsets[group + 1]]
        if frame is None or np.any(np.abs(times[rows] - frame.time_s) > 1e-8):
            continue
        x, y = pixels[rows, 0], pixels[rows, 1]
        depth = frame.depth[y, x]
        ok = np.isfinite(depth) & (depth > 0) & frame.rgb_supported[y, x]
        if frame.depth_valid is not None:
            ok &= frame.depth_valid[y, x]
        keep[rows[ok]] = True
        weight[rows] = frame.static_weight[y, x]
        observed[rows] = bool(frame.uncertainty_observed)
    refreshed = dict(accepted_static_weight=weight, accepted_observed=observed)
    arrays = {}
    for key, value in current.items():
        if key.startswith('accepted_'):
            old, value = refreshed.get(key, np.asarray(previous[key]))[keep], np.asarray(value)
            # An empty export has a 1-character string dtype; never truncate kept source ids.
            dtype = np.result_type(old, value) if value.dtype.kind == 'U' else value.dtype
            arrays[key] = np.concatenate([old.astype(dtype), value.astype(dtype)])
    arrays.update({'observation_' + key: arrays['accepted_' + value] for key, value in OBSERVATION_ALIASES.items()})
    return arrays


def query_components(metric, data):
    """Independent decomposition of the released PointMetrics.query formulas.

    Raw/native decomposition keeps source operations and reduction order.
    Only the independent geometric angle qualifies small unit-ray roundoff.
    No state writes.
    History-free geometric deficit remains NaN with geometry_known=false.
    """
    import torch
    indices, rays, distance = data['hidden_points'], data['normaliz_ray_points'], data['dist_points']
    counts = metric.counts[indices]
    denom = (counts - 1).clamp_min(1).view(-1, 1, 1)
    covariance = metric.color_M2[indices] / denom
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0.)
    color_raw = 1 - 1.154 * torch.sqrt(trace)
    min_distance = metric.min_dists[indices]
    distance_score = (1 - distance / (min_distance + 1e-8)).clamp_min(0.)
    distance_score[min_distance < metric.physical_scale] = 0.
    keys = metric.keys_exist[indices]
    valid = keys >= 0
    history = metric.fibonacci_sphere.points[keys]
    cosine = torch.bmm(history, rays.unsqueeze(-1)).squeeze(-1)
    cosine = torch.where(valid, cosine, torch.full_like(cosine, -1.))
    max_cosine, best = cosine.max(dim=1)
    angle_raw = max_cosine.clamp_min(0.)
    best_keys = keys[torch.arange(len(indices), device=keys.device), best]
    u, v = metric.fibonacci_sphere.u[best_keys], metric.fibonacci_sphere.v[best_keys]
    uc = torch.bmm(history, u.unsqueeze(-1)).squeeze(-1)
    vc = torch.bmm(history, v.unsqueeze(-1)).squeeze(-1)
    umin = torch.where(valid, uc, torch.full_like(uc, float('inf'))).min(dim=1).values
    umax = torch.where(valid, uc, torch.full_like(uc, float('-inf'))).max(dim=1).values
    vmin = torch.where(valid, vc, torch.full_like(vc, float('inf'))).min(dim=1).values
    vmax = torch.where(valid, vc, torch.full_like(vc, float('-inf'))).max(dim=1).values
    inside = (umin <= 0) & (0 <= umax) & (vmin <= 0) & (0 <= vmax)
    angle = torch.where(inside, angle_raw, angle_raw.square())
    color = torch.where(inside, color_raw, color_raw.square()).clamp(0., 1.)
    recomposed = color ** (1 - angle) * angle * (1 - distance_score) ** (1 - angle * color)
    recomposed = torch.where(counts >= 1, recomposed, torch.zeros_like(recomposed))
    delta = 8 * torch.finfo(torch.float32).eps
    ray_norm = rays.norm(dim=1)
    history_norm = metric.fibonacci_sphere.points[best_keys].norm(dim=1)
    roundoff = ((angle_raw > 1) & (angle_raw <= 1 + delta)
                & torch.isfinite(ray_norm) & ((ray_norm - 1).abs() <= delta)
                & torch.isfinite(history_norm) & ((history_norm - 1).abs() <= delta))
    geometric_cosine = torch.where(roundoff, torch.ones_like(angle_raw), angle_raw)
    geometric_angle = torch.where(inside, geometric_cosine, geometric_cosine.square())
    geometric = 1 - geometric_angle * (1 - distance_score) ** (1 - geometric_angle)
    legal = (torch.isfinite(geometric_angle) & (geometric_angle >= 0) & (geometric_angle <= 1)
             & torch.isfinite(distance) & (distance >= 0)
             & torch.isfinite(min_distance) & (min_distance >= 0)
             & torch.isfinite(distance_score) & (distance_score >= 0) & (distance_score <= 1))
    known = counts >= 1
    geometric = torch.where(known & legal, geometric, torch.full_like(geometric, float('nan')))
    return dict(color_consistency=color, color_consistency_raw=color_raw,
        color_deficit=1-color, angle_support=angle, angle_cosine_raw=angle_raw,
        distance_score=distance_score, inside_history=inside, geometric_deficit=geometric,
        geometry_known=known, recomposed_query=recomposed)

