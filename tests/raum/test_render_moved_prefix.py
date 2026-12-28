"""Moved-prefix-aware incremental renderability (RAUM_MAP_RENDER_INCREMENTAL=2, pose-safe-speed 2A)."""
import ast
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from raum.planning import evidence as ev
from raum.planning.evidence import EvidenceFrame, R3ConEvidence
from raum.planning.gaussian_map import drop_point_rows
from raum.planning.metrics import merge_accepted

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_incremental_renderability import (Surface, accepted_rows, evidence, frame, pose,  # noqa: E402
                                            prior_state, surface)

MOVED = [1, 4]


def native_fresh_rows(n, capacity=4):
    """PointMetrics.add_new_points (released source, CPU) on an empty state: a new Gaussian's rows."""
    path = Path(__file__).resolve().parents[2] / 'third_party/r3con/mapping/renderability.py'
    owner = next(node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.ClassDef) and node.name == 'PointMetrics')
    method = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == 'add_new_points']
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=method, type_ignores=[]), str(path), 'exec'), namespace)
    metric = SimpleNamespace(N=0, C=3, device='cpu', capacity=capacity, counts=torch.zeros(0),
        color_mean=torch.zeros(0, 3), color_M2=torch.zeros(0, 3, 3), keys_exist=torch.full((0, capacity), -1, dtype=torch.long),
        write_ptr=torch.zeros(0, dtype=torch.long), min_dists=torch.full((0,), float('inf')))
    MethodType(namespace['add_new_points'], metric)(n)
    return metric


def moved_prior(ev_, views, count=6, shift=.1):
    prior = prior_state(ev_, views, count)
    # Distinct accumulated state per row, so kept and reset rows are distinguishable.
    for name in R3ConEvidence.RENDER_STATE:
        value = prior['metric'][name]
        prior['metric'][name] = (value.clone().fill_(3) if value.dtype.is_floating_point
                                 else torch.full_like(value, 2))
    prior['points'] = prior['points'].clone()
    prior['points'][MOVED] += torch.tensor([shift, 0., 0.])
    return prior


def reuse_evidence():
    points, birth = surface()
    value = evidence(points, birth)
    fresh = native_fresh_rows(len(points))
    value.metric_map = SimpleNamespace(**{name: getattr(fresh, name) for name in R3ConEvidence.RENDER_STATE})
    return value


def test_mode_one_keeps_the_global_veto_and_its_receipt_fields():
    value = reuse_evidence()
    frames = [frame('a', 0., pose()), frame('b', 1., pose(1.))]
    plan = value._render_prefix_plan(frames, moved_prior(value, {'a': pose()}), None, None)
    assert not plan['reuse'] and plan['reason'] == 'surface_prefix_moved'
    assert not {'mode', 'moved_count', 'reset_move_m', 'backfill_cap', 'rendered_view_count'} & set(plan)


def test_moved_prefix_reset_restores_kept_rows_and_resets_moved_rows_to_fresh():
    value = reuse_evidence()
    frames = [frame('a', 0., pose()), frame('b', 1., pose(1.))]
    prior = moved_prior(value, {'a': pose()})
    plan = value._render_prefix_plan(frames, prior, None, None, moved_reset=True)
    assert plan['reuse'] and plan['reason'] == 'moved_prefix_reset' and plan['moved_count'] == 2
    assert plan['prefix_move_max_m'] == pytest.approx(.1) and plan['floor'] == 6 and plan['appended'] == 3
    fresh = native_fresh_rows(9)
    kept = [i for i in range(6) if i not in MOVED]
    for name in R3ConEvidence.RENDER_STATE:
        state = getattr(value.metric_map, name)
        # Reset and appended rows are exactly a new Gaussian's native state; the others are the prior's.
        assert torch.equal(state[MOVED + [6, 7, 8]], getattr(fresh, name)[MOVED + [6, 7, 8]]), name
        assert torch.equal(state[kept], prior['metric'][name][kept]), name
        assert state.dtype == prior['metric'][name].dtype
    # The prior's committed state is never mutated.
    assert bool((prior['metric']['counts'] == 3).all())
    expected = np.zeros(9, bool)
    expected[MOVED + [6, 7, 8]] = True
    assert np.array_equal(plan['_update_mask'], expected) and plan['_reset_indices'].tolist() == MOVED
    # New view b renders in full; backfill views update the reset and appended Gaussians.
    assert plan['metric_ids'] == {'b'}
    assert plan['rendered_view_count'] == plan['new_view_count'] + plan['backfill_count']
    assert (plan['mode'], plan['reset_move_m'], plan['backfill_cap']) == (
        2, R3ConEvidence.RENDER_RESET_MOVE_M, R3ConEvidence.RENDER_RESET_BACKFILL_VIEWS)


def test_mode_two_without_moved_gaussians_is_the_plain_reuse():
    value, plain = reuse_evidence(), reuse_evidence()
    frames = [frame('a', 0., pose()), frame('a2', .5, pose(.05)), frame('b', 1., pose(1.))]
    views = {'a': pose()}
    plan = value._render_prefix_plan(frames, moved_prior(value, views, shift=.01), None, '0.15,15', moved_reset=True)
    reference = plain._render_prefix_plan(frames, moved_prior(plain, views, shift=.01), None, '0.15,15')
    assert plan['reuse'] and plan['reason'] is None and plan['moved_count'] == 0
    assert '_update_mask' not in plan and '_reset_indices' not in plan
    assert plan['metric_ids'] == reference['metric_ids']
    assert [f.source_id for f in plan['backfill']] == [f.source_id for f in reference['backfill']]
    for name in R3ConEvidence.RENDER_STATE:
        assert torch.equal(getattr(value.metric_map, name), getattr(plain.metric_map, name))


@pytest.mark.parametrize('change,reason', [
    ('gauge', 'gauge_changed'), ('birth', 'surface_not_append_only'), ('view', 'processed_view_pose_changed')])
def test_mode_two_other_gates_still_force_a_full_rebuild(change, reason):
    value = reuse_evidence()
    frames = [frame('a', 0., pose()), frame('b', 1., pose(1.))]
    prior = moved_prior(value, {'a': pose()})
    if change == 'gauge':
        prior['gauge'] = ('episode', 'native', 4)
    elif change == 'birth':
        prior['birth'] = prior['birth'] + 1
    else:
        prior['views'] = {'a': pose(.05)}
    plan = value._render_prefix_plan(frames, prior, None, None, moved_reset=True)
    assert not plan['reuse'] and plan['reason'] == reason and plan['moved_count'] is None
    assert plan['rendered_view_count'] == plan['processed_view_count'] == 2 and '_update_mask' not in plan


def test_backfill_scores_the_moved_prefix_and_respects_the_cap():
    value = reuse_evidence()
    # Only the moved prefix Gaussians lie in front of these (reversed) views; nothing was appended.
    value.hash_map.points[MOVED] = torch.tensor([[0., 0., -2.]] * 2)
    behind = [frame('back%d' % i, float(i), pose(.01 * i, 180.)) for i in range(3)]
    assert value._backfill_views(behind, set(), 9) == []
    moved = torch.tensor(MOVED)
    chosen = value._backfill_views(behind, {'back0'}, 9, moved=moved)
    assert [f.source_id for f in chosen] == ['back2', 'back1']  # equal coverage: newest first; rendered skipped
    assert [f.source_id for f in value._backfill_views(behind, set(), 9, moved=moved, limit=1)] == ['back2']


def gate_evidence(monkeypatch, contributors, count):
    value = ev.R3ConEvidence('.', [[-5, -5, -5], [5, 5, 5]], variant='neutral', device='cpu')
    value._gaussian_surface = {}
    value.hash_map = Surface(points=torch.zeros(count, 3), points_cpu=np.zeros((count, 3), np.float32),
                             opacities=None, scales=None, rotations=None, colors=None)
    updates = []
    value.metric_map = SimpleNamespace(update_all=lambda data: updates.append(data['hidden_points'].clone()))
    value.voxel_map = SimpleNamespace(update=lambda data: None)
    contrib = torch.as_tensor(contributors)
    value.observer = SimpleNamespace(render_simple=lambda *a: dict(contrib=contrib,
        pixel_contrib=torch.zeros((len(contrib), 2), dtype=torch.long)))
    value.dataframe = lambda frame, coded_depth: dict(extrinsic=torch.eye(4), rgb=torch.full((3, 1, 1), .5),
                                                      depth=torch.tensor(coded_depth))
    monkeypatch.setattr(ev, 'contributor_mask', lambda points, indices, *args: np.ones(len(indices), bool))
    monkeypatch.setitem(sys.modules, 'utils.operations', SimpleNamespace(
        compute_valid_point_cloud=lambda data: torch.zeros((0, 3)),
        get_visible_points=lambda out, *args: dict(hidden_points=out['contrib'])))
    source = EvidenceFrame('s', 1., np.eye(4), np.full((1, 1, 3), 128, np.uint8), np.ones((1, 1), np.float32),
                           np.ones((1, 1), np.float32), True, 1)
    return value, source, updates


def test_mask_generalisation_equals_the_floor_path(monkeypatch):
    rng = np.random.default_rng(3)
    contributors = rng.permutation(40)[:25]
    value, source, updates = gate_evidence(monkeypatch, contributors, 40)
    for floor in (0, 13, 39, 40):
        updates.clear()
        by_floor = value._update_frame(source, metric=True, voxel=False, metric_floor=floor)
        by_mask = value._update_frame(source, metric=True, voxel=False, metric_mask=np.arange(40) >= floor)
        assert by_floor == by_mask and by_floor['metric_accepted'] == int((contributors >= floor).sum())
        assert all(torch.equal(a, b) for a, b in zip(updates[::2], updates[1::2]))
    # A general mask: only the masked Gaussians receive this view's observation.
    updates.clear()
    mask = np.zeros(40, bool)
    mask[[contributors[0], contributors[3], 39]] = True
    result = value._update_frame(source, metric=True, voxel=False, metric_mask=mask)
    assert result['metric_accepted'] == int(mask[contributors].sum())
    assert set(updates[0].tolist()) == set(contributors[mask[contributors]].tolist())


def test_reset_gaussians_lose_their_earlier_accepted_support_before_the_merge():
    a, b = frame('a', 0., pose()), frame('b', 2., pose(1.))
    previous = accepted_rows(['a', 'a', 'a'], [0, 0, 0], [0., 0., 0.], [[1, 1], [2, 2], [3, 3]], [.9] * 3, [0, 1, 4])
    current = accepted_rows(['b'], [2], [2.], [[3, 3]], [.8], [1])
    kept = drop_point_rows(previous, np.array(MOVED))
    assert kept['accepted_point_index'].tolist() == [0]
    assert all(len(value) == 1 for value in kept.values()) and not any(k.startswith('observation_') for k in kept)
    merged = merge_accepted(kept, current, {'a': a, 'b': b})
    assert merged['accepted_point_index'].tolist() == [0, 1] and merged['accepted_source_id'].tolist() == ['a', 'b']
    assert merged['observation_weight'] is merged['accepted_static_weight']
