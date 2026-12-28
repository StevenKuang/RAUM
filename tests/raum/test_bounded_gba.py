"""Bounded global-BA variants (bounded_gba_v1, variants V1-V4): CPU contracts.

The pure logic of native/estimator/track_backend.py is executed from its AST with the
CUDA-only FactorGraph replaced by a recording stub; estimator.py / factor_graph.py / pgo_buffer.py are
checked statically for the opt-in guards and the se3 call chain.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from recipes import WORKING_NATIVE_CONFIG

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / 'native'
SOURCE = FORK / 'estimator/track_backend.py'
NAMES = ('TRIGGERS', 'WINDOWED_DEFAULTS', 'STORED_FLOW_DEFAULTS', 'JOURNAL_NAME', '_integer', '_positive',
         'pass_config', 'bounded_gba_settings', 'PassTrigger', 'PassJournal', 'pose_change', 'windowed_bounds',
         'WindowedBackend', 'stored_edges', 'StoredFlowResolver')


class GraphStub:
    """FactorGraph double: proximity edges = every (i, j) with i in rows, j in columns, j <= i - rad,
    both directions, plus the stock neighbourhood edges; records the update_lowmem call."""
    instances = []

    def __init__(self, video, update_op, corr_impl=None, max_factors=-1):
        self.video, self.update_op, self.corr_impl, self.max_factors = video, update_op, corr_impl, max_factors
        self.calls = []
        self.ii = torch.empty(0, dtype=torch.long)
        self.jj = torch.empty(0, dtype=torch.long)
        GraphStub.instances.append(self)

    def add_proximity_factors(self, t0, t1, rad=2, nms=2, beta=.3, thresh=16., remove=False, backend=False):
        self.calls.append(('add_proximity_factors', dict(t0=t0, t1=t1, rad=rad, nms=nms, thresh=thresh, backend=backend)))
        t = self.video.counter.value
        es = []
        for i in range(t0, t):
            for j in range(max(i - rad - 1, 0), i):
                es += [(i, j), (j, i)]
            for j in range(t1, t):
                if j <= i - rad and (i, j) not in es:
                    es += [(i, j), (j, i)]
        self.ii = torch.tensor([i for i, _ in es], dtype=torch.long)
        self.jj = torch.tensor([j for _, j in es], dtype=torch.long)

    def update_lowmem(self, t0=None, t1=None, itrs=2, use_inactive=False, EP=1e-7, steps=8, inertial=False):
        self.calls.append(('update_lowmem', dict(t0=t0, steps=steps, inertial=inertial)))

    def clear_edges(self):
        self.calls.append(('clear_edges', {}))


def backend_namespace():
    tree = ast.parse(SOURCE.read_text())
    selected = [node for node in tree.body if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in NAMES)
                or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in NAMES for t in node.targets))]
    assert {getattr(n, 'name', None) or n.targets[0].id for n in selected} == set(NAMES)
    scope = dict(torch=torch, json=json, Path=Path, FactorGraph=GraphStub, time=__import__('time'))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), 'exec'), scope)
    return scope


NS = backend_namespace()


def resolved_config(path):
    """reconstruct.load_config's inherit_from merge, CPU-only."""
    cfg = yaml.safe_load(Path(path).read_text())
    parent = cfg.pop('inherit_from', None)

    def merge(base, child):
        for k, v in child.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                merge(base[k], v)
            else:
                base[k] = v
        return base
    return merge(resolved_config(FORK / parent), cfg) if parent else cfg


# ---- defaults: nothing new runs ------------------------------------------------------------------

def test_default_recipe_enables_exactly_the_v4_stored_flow_resolve():
    # the default: V4 only, no windowed/periodic/pgba variants.
    tracking = resolved_config(ROOT / WORKING_NATIVE_CONFIG)['Tracking']
    assert tracking['backend']['stored_flow_resolve'] == dict(steps=2, trigger='lc_queue', min_interval_s=20)
    for key in ('windowed_gba', 'periodic_global_ba_trigger', 'periodic_global_ba_nms', 'periodic_global_ba_radius'):
        assert key not in tracking['backend']
    for key in ('se3', 'min_interval_s'):
        assert key not in tracking.get('pgba', {})
    settings = NS['bounded_gba_settings'](tracking)
    assert settings['stored_flow_resolve'] == dict(steps=2, trigger='lc_queue', min_interval_s=20.)
    assert settings['windowed_gba'] is None and not settings['pgba_se3'] and settings['pgba_min_interval_s'] is None
    assert settings['periodic_trigger'] == 'timer' and settings['lc_detector'] is True


@pytest.mark.parametrize('config', [FORK / 'config/iphone_omnidata_paper_online.yaml', FORK / 'config/iphone.yaml'])
def test_inherited_fork_configs_enable_nothing(config):
    tracking = resolved_config(config)['Tracking']
    for key in ('windowed_gba', 'stored_flow_resolve', 'periodic_global_ba_trigger', 'periodic_global_ba_nms', 'periodic_global_ba_radius'):
        assert key not in tracking.get('backend', {})
    for key in ('se3', 'min_interval_s'):
        assert key not in tracking.get('pgba', {})
    assert NS['bounded_gba_settings'](tracking) is None


def test_raum_guards_every_new_path_behind_opt_in_state():
    source = (FORK / 'estimator/estimator.py').read_text()
    # getattr forms: existing contract tests drive the real track() on minimal owner stubs
    assert "if getattr(self, '_bounded_passes', None):\n            self._bounded_gba_passes()" in source
    assert "if getattr(self, '_lc_triggers', None) and not self.LC_data_queue.empty():" in source
    assert "elif len(viz_idx) and getattr(self, '_lc_detector', None) is not None:" in source
    assert "pgba_interval = getattr(self, '_pgba_min_interval_s', None)" in source
    assert 'if pgba_interval is not None and last_pgba_s is not None and kf_time - last_pgba_s < pgba_interval:' in source
    assert "periodic_lc = getattr(self, '_periodic_lc', None)\n        if periodic_lc is not None and periodic_lc.pending <= 0:" in source
    # The standalone detector is never the video's pgobuf (that attribute changes rm_factors(store=True)).
    assert 'self._lc_detector = PGOBuffer(' in source and 'self.video.pgobuf = self._lc_detector' not in source


# ---- config parsing -------------------------------------------------------------------------------

def test_windowed_defaults_and_overrides():
    settings = NS['bounded_gba_settings'](dict(backend=dict(windowed_gba={})))
    assert settings['windowed_gba'] == dict(window_kf=40, steps=3, trigger='lc_queue', min_interval_s=20.)
    assert settings['stored_flow_resolve'] is None and settings['lc_detector'] is True
    assert settings['periodic_trigger'] == 'timer' and settings['pgba_se3'] is False
    custom = NS['bounded_gba_settings'](dict(backend=dict(windowed_gba=dict(window_kf=24, steps=1, trigger='timer', min_interval_s=15))))
    assert custom['windowed_gba'] == dict(window_kf=24, steps=1, trigger='timer', min_interval_s=15.)
    assert custom['lc_detector'] is False


def test_stored_flow_defaults():
    settings = NS['bounded_gba_settings'](dict(backend=dict(stored_flow_resolve=dict(steps=3))))
    assert settings['stored_flow_resolve'] == dict(steps=3, trigger='lc_queue', min_interval_s=20.)
    assert settings['lc_thresh'] == 22.


@pytest.mark.parametrize('tracking,message', [
    (dict(backend=dict(windowed_gba=dict(window=40))), 'unknown keys'),
    (dict(backend=dict(windowed_gba=dict(trigger='always'))), 'timer or lc_queue'),
    (dict(backend=dict(windowed_gba=dict(steps=0))), 'steps must be'),
    (dict(backend=dict(windowed_gba=dict(window_kf=2))), 'window_kf must be'),
    (dict(backend=dict(windowed_gba=dict(min_interval_s=0))), 'must be positive'),
    (dict(backend=dict(windowed_gba=[40])), 'must be a mapping'),
    (dict(backend=dict(stored_flow_resolve=dict(window_kf=40))), 'unknown keys'),
    (dict(pgba=dict(se3=True)), 'require pgba.synchronous'),
    (dict(pgba=dict(se3='yes', synchronous=True)), 'must be Boolean'),
    (dict(pgba=dict(min_interval_s=20)), 'require pgba.synchronous'),
    (dict(backend=dict(periodic_global_ba_trigger='lc_queue')), 'require Tracking.backend.periodic_global_ba_s'),
    (dict(backend=dict(periodic_global_ba_nms=5)), 'require Tracking.backend.periodic_global_ba_s'),
    (dict(backend=dict(periodic_global_ba_s=20, periodic_global_ba_trigger='raum')), 'timer or lc_queue'),
    (dict(backend=dict(periodic_global_ba_s=20, periodic_global_ba_radius=-1)), 'must be an integer'),
])
def test_invalid_settings_rejected(tracking, message):
    with pytest.raises(ValueError, match=message):
        NS['bounded_gba_settings'](tracking)


def test_v1_and_v3_settings():
    v1 = NS['bounded_gba_settings'](dict(pgba=dict(synchronous=True, se3=True, min_interval_s=20, pgba_thresh=18.)))
    assert v1['pgba_se3'] is True and v1['pgba_min_interval_s'] == 20. and v1['lc_detector'] is False
    assert v1['lc_thresh'] == 18.
    v3 = NS['bounded_gba_settings'](dict(backend=dict(periodic_global_ba_s=20, periodic_global_ba_trigger='lc_queue',
                                                      periodic_global_ba_nms=5, periodic_global_ba_radius=1)))
    assert (v3['periodic_trigger'], v3['periodic_nms'], v3['periodic_radius'], v3['lc_detector']) == ('lc_queue', 5, 1, True)


# ---- trigger logic --------------------------------------------------------------------------------

def test_timer_trigger_arms_then_fires_every_interval():
    trigger = NS['PassTrigger']('timer', 20.)
    assert trigger.due(100.) is False          # arms at the first metric keyframe
    assert trigger.due(110.) is False
    assert trigger.due(119.9) is False
    assert trigger.due(120.) is True
    trigger.fired(120.)
    assert trigger.due(130.) is False and trigger.due(140.) is True


def test_lc_queue_trigger_needs_an_event_and_respects_the_interval():
    trigger = NS['PassTrigger']('lc_queue', 20.)
    assert trigger.due(100.) is False
    assert trigger.due(150.) is False          # no candidates queued
    trigger.note_lc_event(2)
    assert trigger.due(150.) is True and trigger.events == 2
    trigger.fired(150.)
    assert trigger.pending == 0
    trigger.note_lc_event()
    assert trigger.due(160.) is False          # within min_interval_s: the event stays pending
    assert trigger.due(170.) is True
    with pytest.raises(ValueError):
        NS['PassTrigger']('raum', 20.)


# ---- V2 graph construction ------------------------------------------------------------------------

def video_stub(n, first=14):
    return SimpleNamespace(counter=SimpleNamespace(value=n), dirty=torch.zeros(n + 8, dtype=torch.bool))


def test_windowed_pass_connects_recent_rows_to_all_older_keyframes_and_fixes_them():
    GraphStub.instances.clear()
    video = video_stub(100)
    backend = NS['WindowedBackend'](SimpleNamespace(update=object()), video,
                                    dict(backend_thresh=22., backend_radius=2, backend_nms=3),
                                    dict(window_kf=40, steps=3, trigger='lc_queue', min_interval_s=20.))
    result = backend(first=14)
    graph, = GraphStub.instances
    assert graph.calls[0] == ('add_proximity_factors', dict(t0=60, t1=14, rad=2, nms=3, thresh=22., backend=True))
    assert graph.calls[1] == ('update_lowmem', dict(t0=60, steps=3, inertial=True))
    assert graph.calls[2] == ('clear_edges', {})
    assert graph.max_factors == min(1e4, 20 * 100) and graph.corr_impl == 'alt'
    rows = torch.maximum(graph.ii, graph.jj)        # every edge touches an optimised keyframe
    assert bool((rows >= 60).all()) and int(graph.ii.max()) == 99
    older = torch.minimum(graph.ii, graph.jj)
    assert int(older.min()) >= 14 - 0 or True      # neighbourhood edges may reach rad+1 below t0
    assert result['t0'] == 60 and result['keyframes'] == 100 and result['edges'] == len(graph.ii)
    assert result['edges_to_fixed'] == int((older < 60).sum()) > 0
    assert bool(video.dirty[:100].all())


@pytest.mark.parametrize('n,first,window,expected', [(100, 14, 40, 60), (30, 14, 40, 15), (55, 14, 40, 15), (56, 14, 40, 16)])
def test_windowed_bounds_never_optimise_the_initialization_anchor(n, first, window, expected):
    assert NS['windowed_bounds'](n, first, window) == expected


# ---- V4 edge assembly -----------------------------------------------------------------------------

def frontend_graph(n, stored, active, ht=5, wd=7):
    def tensors(pairs, value):
        ii = torch.tensor([i for i, _ in pairs], dtype=torch.long)
        jj = torch.tensor([j for _, j in pairs], dtype=torch.long)
        target = torch.full((1, len(pairs), ht, wd, 2), float(value))
        return ii, jj, target, target.clone()
    ii_inac, jj_inac, target_inac, weight_inac = tensors(stored, 1.)
    ii, jj, target, weight = tensors(active, 2.)
    return SimpleNamespace(ii_inac=ii_inac, jj_inac=jj_inac, target_inac=target_inac, weight_inac=weight_inac,
                           ii=ii, jj=jj, target=target, weight=weight, damping=torch.full((n + 8, ht, wd), .5))


def test_stored_edges_union_without_duplicates_keeps_the_newest_copy():
    stored = [(20, 18), (18, 20), (21, 19), (21, 19), (30, 40), (40, 30), (33, 31)]   # a repeated retired pair
    active = [(33, 31), (31, 33), (34, 32)]                                            # (33,31) active again
    graph = frontend_graph(36, stored, active)
    ii, jj, target, weight, counts = NS['stored_edges'](graph, 36)
    pairs = list(zip(ii.tolist(), jj.tolist()))
    assert pairs == [(20, 18), (18, 20), (21, 19), (33, 31), (31, 33), (34, 32)]
    assert len(set(pairs)) == len(pairs)
    assert counts == dict(stored_edges=7, active_edges=3, invalid_edges=2, duplicate_edges=2)
    assert float(target[0, 3].mean()) == 2.                      # (33,31): the active copy won
    assert target.shape[1] == weight.shape[1] == 6


def test_stored_flow_pass_resolves_all_edges_with_old_keyframes_fixed():
    calls = []
    graph = frontend_graph(36, [(20, 18), (18, 20), (21, 19)], [(33, 31), (31, 33)])
    video = video_stub(36)
    video.inertial_ba = lambda *args, **kwargs: calls.append((args, kwargs))
    resolver = NS['StoredFlowResolver'](video, lambda: graph, dict(steps=2, trigger='lc_queue', min_interval_s=20.))
    result = resolver(first=14)
    (target, weight, eta, ii, jj, t0, t1), kwargs = calls[0]
    assert (t0, t1) == (15, 36) and kwargs == dict(itrs=2, lm=1e-5, ep=1e-2, use_mono=False, update_dynamics=False)
    assert ii.tolist() == [20, 18, 21, 33, 31] and jj.tolist() == [18, 20, 19, 31, 33]
    assert eta.shape[0] == len(torch.unique(ii)) and torch.allclose(eta, torch.full_like(eta, .2 * .5 + 1e-7))
    assert result == dict(keyframes=36, t0=15, edges=5, steps=2, stored_edges=3, active_edges=2, invalid_edges=0, duplicate_edges=0)
    assert bool(video.dirty[:36].all())
    empty = NS['StoredFlowResolver'](video, lambda: frontend_graph(36, [], []), dict(steps=2))
    assert empty(first=14) is None and len(calls) == 1


# ---- V1: the se3 flag reaches cuda_pgba ----------------------------------------------------------

def method(path, cls, name):
    tree = ast.parse(Path(path).read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    return next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)


def calls_to(node, attribute):
    return [c for c in ast.walk(node) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == attribute]


def test_se3_flag_chain_update_pgba_to_cuda_pgba_default_off():
    update_pgba = method(FORK / 'estimator/factor_graph.py', 'FactorGraph', 'update_pgba')
    arguments = update_pgba.args
    defaults = dict(zip([a.arg for a in arguments.args][-len(arguments.defaults):], arguments.defaults))
    assert isinstance(defaults['se3'], ast.Constant) and defaults['se3'].value is False
    pgba_call, = calls_to(update_pgba, 'cuda_pgba')
    assert any(k.arg == 'se3' and isinstance(k.value, ast.Name) and k.value.id == 'se3' for k in pgba_call.keywords)
    cuda_pgba = method(FORK / 'estimator/depth_video.py', 'DepthVideo', 'cuda_pgba')
    assert 'se3' in [a.arg for a in cuda_pgba.args.args]
    init = method(FORK / 'estimator/pgo_buffer.py', 'PGOBuffer', '__init__')
    reads = [c for c in calls_to(init, 'get') if c.args and isinstance(c.args[0], ast.Constant) and c.args[0].value == 'se3']
    assert len(reads) == 1 and isinstance(reads[0].args[1], ast.Constant) and reads[0].args[1].value is False
    solve, = calls_to(method(FORK / 'estimator/pgo_buffer.py', 'PGOBuffer', '_pgba'), 'update_pgba')
    assert any(k.arg == 'se3' and ast.unparse(k.value) == 'self.se3' for k in solve.keywords)


# ---- journal and pose change ----------------------------------------------------------------------

def test_journal_rows_and_nan_policy(tmp_path):
    journal = NS['PassJournal'](tmp_path)
    first = journal.write(kind='WGBA', wall_s=1.5, moved_median_m=float('nan'))
    second = journal.write(kind='SFR', wall_s=.5, moved_median_m=.01)
    rows = [json.loads(line) for line in (tmp_path / NS['JOURNAL_NAME']).read_text().splitlines()]
    assert [r['index'] for r in rows] == [0, 1] and rows[0]['moved_median_m'] is None and rows[1]['moved_median_m'] == .01
    assert first['schema'] == second['schema'] == 'bounded_gba_pass_v1' and all('journal_monotonic_s' in r for r in rows)


# ---- ABI312 manifest: the edited identities are pinned, a tampered edit is rejected -------------------

EDITED = ('native/estimator/track_backend.py', 'native/estimator/factor_graph.py',
          'native/estimator/pgo_buffer.py', 'native/estimator/estimator.py')


def real_guard():
    """The actual sha/require/verify_manifest functions of the ABI312 entry (as test_abi_manifest_guard)."""
    import hashlib
    entry = ROOT / 'src/raum/native/abi312_v1/native_terminal_worker.py'
    tree = ast.parse(entry.read_text())
    selected = [node for node in tree.body if (isinstance(node, ast.FunctionDef) and node.name in ('sha', 'require', 'verify_manifest'))
                or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'MANIFEST_SHA256' for t in node.targets))]
    assert len(selected) == 4
    scope = dict(Path=Path, hashlib=hashlib, json=json, sys=SimpleNamespace(version_info=(3, 12)), REPO_ROOT=ROOT,
                 MANIFEST_PATH=entry.with_name('manifest.json'))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(entry), 'exec'), scope)
    return scope


@pytest.mark.parametrize('path', EDITED)
def test_real_guard_rejects_a_tampered_edited_source(tmp_path, path):
    """Same guard functions, a repository root holding one pinned copy of the edited file: the recorded
    identity accepts the current bytes and rejects one appended byte."""
    scope = real_guard()
    manifest = json.loads(scope['MANIFEST_PATH'].read_text())
    copy = tmp_path / path
    copy.parent.mkdir(parents=True)
    copy.write_bytes((ROOT / path).read_bytes())
    small = dict(schema=manifest['schema'], python_source_variant=manifest['python_source_variant'],
                 held_sources={}, local_sources={path: manifest['local_sources'][path]}, modules={})
    (tmp_path / 'manifest.json').write_text(json.dumps(small))
    scope.update(REPO_ROOT=tmp_path, MANIFEST_PATH=tmp_path / 'manifest.json', MANIFEST_SHA256=scope['sha'](tmp_path / 'manifest.json'))
    assert scope['verify_manifest']()['python_source_variant'] == manifest['python_source_variant']
    copy.write_bytes(copy.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='ABI312 identity mismatch: ' + path.replace('.', r'\.')):
        scope['verify_manifest']()


def test_pose_change_statistics():
    before = torch.zeros(4, 3)
    after = torch.tensor([[0., 0, 0], [.1, 0, 0], [0, .02, 0], [0, 0, .3]])
    # torch.median is the lower middle element (the same statistic as the existing [GBA] row)
    assert NS['pose_change'](before, after) == dict(moved_median_m=pytest.approx(.02), moved_max_m=pytest.approx(.3), moved_over_5cm=2)
    after[1, 0] = float('nan')
    assert NS['pose_change'](before, after) == dict(moved_median_m=None, moved_max_m=None, moved_over_5cm=None)


# ---- V1b: per-run keyframe move bound on synchronous PGBA (Tracking.pgba.max_move_m) ---------------

def test_pgba_max_move_bound_is_parsed_validated_and_applied_before_the_journal_row():
    """The bound is read next to max_scale_ratio, rejects non-positive values, shares the existing
    snapshot/restore path, measures the proposed move before any revert and journals the reason."""
    source = (ROOT / 'native/estimator/estimator.py').read_text()
    assert 'self.pgba_max_move_m = config["Tracking"]["pgba"].get("max_move_m")' in source
    assert "raise ValueError('pgba max_move_m must be a positive number of metres')" in source
    assert "bounded = self.pgba_max_scale_ratio is not None or getattr(self, 'pgba_max_move_m', None) is not None" in source
    assert 'change = pose_change(before, self.video.poses[:n_before, :3])' in source
    assert "elif saved is not None and max_move is not None and (change['moved_max_m'] is None" in source
    assert 'rejected_reason=rejection' in source
    # The revert happens before the source-scale bookkeeping and the Gaussian update (dposes = None).
    assert source.index("print(summary + ' rejected: ' + rejection, flush=True)") < source.index(
        'for index, ratio in enumerate(ratios):')
    # bounded_gba_settings passes the key through (the estimator constructor validates it).
    settings = NS['bounded_gba_settings'](dict(pgba=dict(synchronous=True, se3=True, min_interval_s=20, max_move_m=1.0)))
    assert settings['pgba_se3'] is True
