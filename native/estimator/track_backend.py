import json
from pathlib import Path
import time

import torch
from factor_graph import FactorGraph


class TrackBackend:
    def __init__(self, net, video, config):
        self.video = video
        self.update_op = net.update

        self.backend_thresh = config["backend_thresh"]
        self.backend_radius = config["backend_radius"]
        self.backend_nms = config["backend_nms"]
        self.last_pass = None

    @torch.no_grad()
    def __call__(self, steps=12, inertial=False, first=None, radius=None, nms=None):
        """ main update

        first (ActiveBench, optional): build the graph from keyframe `first` on and keep
        keyframes up to `first` fixed (default: all keyframes, first 10 fixed).
        radius/nms (ActiveBench, optional): proximity-graph thinning for this pass only
        (default: the configured backend_radius/backend_nms).
        """
        torch.cuda.empty_cache()

        t = self.video.counter.value
        graph = FactorGraph(self.video, self.update_op, corr_impl="alt", max_factors=min(1e4, 20*t))
        start = 0 if first is None else first
        graph.add_proximity_factors(start, start, rad=self.backend_radius if radius is None else radius,
                                    nms=self.backend_nms if nms is None else nms,
                                    thresh=self.backend_thresh, backend=True)
        self.last_pass = dict(keyframes=int(t), t0=start, edges=int(len(graph.ii)))

        graph.update_lowmem(t0=None if first is None else first + 1, steps=steps, inertial=inertial)
        graph.clear_edges()
        self.video.dirty[:t] = True


# ---------------------------------------------------------------------------------------------
# ActiveBench (opt-in, 2026-11-03 GBA study, bounded_gba_v1): bounded global-BA variants.
# Every key below is absent in the default configuration, and then nothing here runs.
#   Tracking.pgba.se3                      V1  SE(3) pose-graph BA (scale rows zeroed) instead of Sim(3)
#   Tracking.pgba.min_interval_s           V1  at most one synchronous PGBA solve per interval (keyframe time)
#   Tracking.backend.windowed_gba          V2  {window_kf, steps, trigger, min_interval_s}
#   Tracking.backend.periodic_global_ba_trigger/_nms/_radius   V3  gating/thinning of the periodic GBA
#   Tracking.backend.stored_flow_resolve   V4  {steps, trigger, min_interval_s}
# ---------------------------------------------------------------------------------------------
TRIGGERS = ('timer', 'lc_queue')
WINDOWED_DEFAULTS = dict(window_kf=40, steps=3, trigger='lc_queue', min_interval_s=20.)
STORED_FLOW_DEFAULTS = dict(steps=2, trigger='lc_queue', min_interval_s=20.)
JOURNAL_NAME = 'bounded_gba.jsonl'


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError('%s must be an integer >= %d' % (name, minimum))
    return value


def _positive(value, name):
    if type(value) not in (int, float) or not value > 0:
        raise ValueError('%s must be positive' % name)
    return float(value)


def pass_config(value, name, defaults):
    """One pass mapping with explicit defaults; None when the key is absent; unknown keys rejected."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(name + ' must be a mapping')
    unknown = sorted(set(value) - set(defaults))
    if unknown:
        raise ValueError('%s: unknown keys %s' % (name, unknown))
    merged = dict(defaults, **value)
    merged['steps'] = _integer(merged['steps'], name + '.steps', 1)
    if 'window_kf' in merged:
        merged['window_kf'] = _integer(merged['window_kf'], name + '.window_kf', 4)
    if merged['trigger'] not in TRIGGERS:
        raise ValueError(name + '.trigger must be timer or lc_queue')
    merged['min_interval_s'] = _positive(merged['min_interval_s'], name + '.min_interval_s')
    return merged


def bounded_gba_settings(tracking):
    """Parse the opt-in bounded-GBA keys of a Tracking mapping.

    Returns None when none of them is present (today's behaviour), else a dict with the parsed
    passes, the periodic-GBA gating/thinning, and whether a loop-candidate detector is needed.
    """
    backend = tracking.get('backend') or {}
    pgba = tracking.get('pgba') or {}
    se3 = pgba.get('se3', False)
    if type(se3) is not bool:
        raise ValueError('Tracking.pgba.se3 must be Boolean')
    pgba_interval = pgba.get('min_interval_s')
    if pgba_interval is not None:
        pgba_interval = _positive(pgba_interval, 'Tracking.pgba.min_interval_s')
    if (se3 or pgba_interval is not None) and not (pgba.get('synchronous', False) or pgba.get('active', False)):
        raise ValueError('Tracking.pgba.se3/min_interval_s require pgba.synchronous or pgba.active')
    windowed = pass_config(backend.get('windowed_gba'), 'Tracking.backend.windowed_gba', WINDOWED_DEFAULTS)
    stored = pass_config(backend.get('stored_flow_resolve'), 'Tracking.backend.stored_flow_resolve', STORED_FLOW_DEFAULTS)
    trigger = backend.get('periodic_global_ba_trigger', 'timer')
    if trigger not in TRIGGERS:
        raise ValueError('Tracking.backend.periodic_global_ba_trigger must be timer or lc_queue')
    nms = backend.get('periodic_global_ba_nms')
    radius = backend.get('periodic_global_ba_radius')
    if nms is not None:
        _integer(nms, 'Tracking.backend.periodic_global_ba_nms', 0)
    if radius is not None:
        _integer(radius, 'Tracking.backend.periodic_global_ba_radius', 0)
    periodic_options = trigger != 'timer' or nms is not None or radius is not None
    if periodic_options and backend.get('periodic_global_ba_s') is None:
        raise ValueError('periodic_global_ba_trigger/nms/radius require Tracking.backend.periodic_global_ba_s')
    if not se3 and pgba_interval is None and windowed is None and stored is None and not periodic_options:
        return None
    needs_detector = trigger == 'lc_queue' or any(p is not None and p['trigger'] == 'lc_queue' for p in (windowed, stored))
    return dict(pgba_se3=se3, pgba_min_interval_s=pgba_interval, windowed_gba=windowed, stored_flow_resolve=stored,
                periodic_trigger=trigger, periodic_nms=nms, periodic_radius=radius,
                lc_detector=needs_detector, lc_thresh=float(pgba.get('pgba_thresh', 22.)))


class PassTrigger:
    """Keyframe-time pacing of one pass.

    timer: due every min_interval_s. lc_queue: due when loop-closure candidates were queued since
    the last pass, at most every min_interval_s. Like _periodic_global_ba, the first call after
    metric initialization only arms the interval.
    """

    def __init__(self, mode, min_interval_s):
        if mode not in TRIGGERS:
            raise ValueError('trigger must be timer or lc_queue')
        self.mode = mode
        self.min_interval_s = _positive(min_interval_s, 'min_interval_s')
        self.last_s = None
        self.pending = 0
        self.events = 0

    def note_lc_event(self, count=1):
        self.pending += int(count)
        self.events += int(count)

    def due(self, kf_time_s):
        if self.last_s is None:
            self.last_s = float(kf_time_s)
            return False
        if float(kf_time_s) - self.last_s < self.min_interval_s:
            return False
        return True if self.mode == 'timer' else self.pending > 0

    def fired(self, kf_time_s):
        self.last_s = float(kf_time_s)
        self.pending = 0


class PassJournal:
    """One JSON row per pass in <output>/bounded_gba.jsonl (also the [GBA]/[PGBA] rows)."""

    def __init__(self, output_dir):
        self.path = Path(output_dir) / JOURNAL_NAME
        self.rows = 0

    def write(self, **row):
        row = dict(schema='bounded_gba_pass_v1', index=self.rows, journal_monotonic_s=time.monotonic(), **row)
        for key, value in list(row.items()):
            if isinstance(value, float) and value != value:  # NaN never enters the journal
                row[key] = None
        with self.path.open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        self.rows += 1
        return row


def pose_change(before, after):
    """w2c translation change per keyframe (median / max / count over 5 cm), NaN-safe."""
    moved = torch.linalg.norm(after.float() - before.float(), dim=1)
    finite = bool(torch.isfinite(moved).all())
    return dict(moved_median_m=float(moved.median()) if finite else None,
                moved_max_m=float(moved.max()) if finite else None,
                moved_over_5cm=int((moved > .05).sum()) if finite else None)


def windowed_bounds(n, first, window_kf):
    """First optimised keyframe of a windowed pass: the newest window_kf keyframes, never the
    inertial initialization window start itself (keyframes <= first stay fixed)."""
    return max(int(first) + 1, int(n) - int(window_kf))


class WindowedBackend:
    """V2: proximity edges from the newest window_kf keyframes (rows) to every keyframe from
    `first` on (columns, both directions), then update_lowmem with keyframes < t0 fixed."""

    def __init__(self, net, video, config, settings):
        self.video = video
        self.update_op = net.update
        self.backend_thresh = config["backend_thresh"]
        self.backend_radius = config["backend_radius"]
        self.backend_nms = config["backend_nms"]
        self.window_kf = int(settings['window_kf'])
        self.steps = int(settings['steps'])

    @torch.no_grad()
    def __call__(self, first):
        torch.cuda.empty_cache()
        t = self.video.counter.value
        t0 = windowed_bounds(t, first, self.window_kf)
        graph = FactorGraph(self.video, self.update_op, corr_impl="alt", max_factors=min(1e4, 20*t))
        graph.add_proximity_factors(t0, first, rad=self.backend_radius, nms=self.backend_nms,
                                    thresh=self.backend_thresh, backend=True)
        edges = int(len(graph.ii))
        long_range = int((torch.minimum(graph.ii, graph.jj) < t0).sum()) if edges else 0
        graph.update_lowmem(t0=t0, steps=self.steps, inertial=True)
        graph.clear_edges()
        self.video.dirty[:t] = True
        return dict(keyframes=int(t), t0=int(t0), edges=edges, edges_to_fixed=long_range, steps=self.steps)


def stored_edges(graph, n):
    """Every retired edge the frontend graph kept (rm_factors(store=True): *_inac) plus its active
    edges, below keyframe n, without duplicates: the newest copy of an (i, j) pair wins (active over
    retired, later retired over earlier). Returns ii, jj, target, weight, counts."""
    ii = torch.cat([graph.ii_inac, graph.ii], 0)
    jj = torch.cat([graph.jj_inac, graph.jj], 0)
    target = torch.cat([graph.target_inac, graph.target], 1)
    weight = torch.cat([graph.weight_inac, graph.weight], 1)
    valid = (ii >= 0) & (jj >= 0) & (ii < n) & (jj < n) & (ii != jj)
    last = {}
    for position, (i, j, ok) in enumerate(zip(ii.tolist(), jj.tolist(), valid.tolist())):
        if ok:
            last[(i, j)] = position
    keep = torch.as_tensor(sorted(last.values()), dtype=torch.long, device=ii.device)
    counts = dict(stored_edges=int(len(graph.ii_inac)), active_edges=int(len(graph.ii)),
                  invalid_edges=int((~valid).sum()), duplicate_edges=int(valid.sum()) - int(len(keep)))
    return ii[keep], jj[keep], target[:, keep], weight[:, keep], counts


class StoredFlowResolver:
    """V4: re-solve the inertial dense BA over all stored measurements (no GRU update): a
    Gauss-Newton re-linearisation of every retired and active frontend edge with keyframes up to
    `first` fixed. Old depths move too; the surface reconciles rigid pose only."""

    def __init__(self, video, graph_of, settings):
        self.video = video
        self.graph_of = graph_of  # callable: the frontend FactorGraph (owner of the stores)
        self.steps = int(settings['steps'])

    @torch.no_grad()
    def __call__(self, first):
        n = self.video.counter.value
        graph = self.graph_of()
        ii, jj, target, weight, counts = stored_edges(graph, n)
        if not len(ii):
            return None
        t0 = int(first) + 1
        damping = .2 * graph.damping[torch.unique(ii)].contiguous() + 1e-7
        self.video.inertial_ba(target, weight, damping, ii, jj, t0, n, itrs=self.steps, lm=1e-5, ep=1e-2,
                               use_mono=False, update_dynamics=False)
        self.video.dirty[:n] = True
        return dict(keyframes=int(n), t0=t0, edges=int(len(ii)), steps=self.steps, **counts)
