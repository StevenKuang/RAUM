"""Mapping.surface_depth_source moge_jdsa_v1: the 3DGS surface seeds and supervises
from the full-resolution MoGe-2 inverse depth aligned by each keyframe's JDSA scale field; the BA is unchanged. CPU
contracts on the fork sources (functions extracted by AST; no CUDA extension is imported)."""
import ast
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / 'native/estimator'


def module_function(file, name, globals):
    tree = ast.parse((ROOT / file).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(globals)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / file), 'exec'), namespace)
    return namespace[name]


moge_surface_depth = module_function('depth_video.py', 'moge_surface_depth', dict(torch=torch))


def test_constant_scale_field_scales_the_inverse_depth():
    mono = torch.full((2, 40, 56), .5)
    depth = moge_surface_depth(mono, torch.tensor([[[2., 2.], [2., 2.]], [[.5, .5], [.5, .5]]]))
    assert torch.allclose(depth[0], torch.full((40, 56), 1.)) and torch.allclose(depth[1], torch.full((40, 56), 4.))


def test_scale_grid_corners_land_on_corner_pixels_and_vary_bilinearly():
    """JDSA interpolates its 2 x 2 grid with linspace(0, hs - 1, H): the corners are the corner pixels."""
    mono = torch.ones(1, 41, 61)
    grid = torch.tensor([[[1., 2.], [3., 4.]]])
    depth = moge_surface_depth(mono, grid)
    scale = 1. / depth[0]
    assert torch.allclose(scale[0, 0], torch.tensor(1.)) and torch.allclose(scale[0, -1], torch.tensor(2.))
    assert torch.allclose(scale[-1, 0], torch.tensor(3.)) and torch.allclose(scale[-1, -1], torch.tensor(4.))
    assert torch.allclose(scale[20, 30], torch.tensor(2.5))  # the centre is the mean of the four corners


def test_missing_moge_depth_stays_unknown():
    mono = torch.tensor([[[0., .5], [float('nan'), .25]]], dtype=torch.half)
    depth = moge_surface_depth(mono, torch.ones(1, 2, 2))
    assert depth[0, 0, 0] == 0 and depth[0, 1, 0] == 0 and torch.isclose(depth[0, 1, 1], torch.tensor(4.))


def test_buffer_follows_keyframe_removal_and_growth_and_default_path_is_unchanged():
    video = (ROOT / 'depth_video.py').read_text()
    graph = (ROOT / 'factor_graph.py').read_text()
    estimator = (ROOT / 'estimator.py').read_text()
    assert "SURFACE_DEPTH_SOURCES = ('ba_v1', 'moge_jdsa_v1', 'moge_median_v1')" in video
    assert "('mono_disps_full',) if getattr(self, 'mono_disps_full', None) is not None" in video  # storage growth
    assert 'self.mono_disps_full[index] = prior.to(device="cpu", dtype=torch.half)' in video     # filled with the prior
    assert 'self.video.mono_disps_full[ix] = self.video.mono_disps_full[ix+1]' in graph            # keyframe removal
    # ba_v1 (default): the surface depth is still the BA disparity's camera-z depth.
    assert "supervision_depths = torch.from_numpy(disparity_depth(" in estimator
    assert estimator.count("'surface_depth_source', 'ba_v1') != 'ba_v1'") == 2


def test_unknown_source_is_rejected_by_the_constructor_text():
    video = (ROOT / 'depth_video.py').read_text()
    assert "raise ValueError('Mapping.surface_depth_source must be one of '" in video
    assert "requires the monocular prior" in video


moge_median_scales = module_function('depth_video.py', 'moge_median_scales',
                                     dict(torch=torch, MOGE_SCALE_WINDOW=10, MOGE_SCALE_MIN_PIXELS=10))


def test_median_scales_use_the_current_ba_ratio_over_a_causal_window():
    disps = torch.ones(5, 8, 8)
    priors = torch.ones(5, 8, 8)
    priors[1] = .5            # ratio 2
    priors[3] = .25           # ratio 4
    priors[4, :, :] = 0.      # no MoGe: falls back to the window
    scales = moge_median_scales(disps, priors, [0, 1, 3, 4], window=3)
    # windows: {1}, {1, 2}, {2, 1, 4}, {1, 4} (row 4 has no ratio); torch.median takes the lower middle value
    assert torch.allclose(scales, torch.tensor([1., 1., 2., 1.]))


def test_median_scales_ignore_unpaired_pixels_and_sparse_frames():
    disps = torch.ones(2, 8, 8)
    priors = torch.full((2, 8, 8), .5)
    disps[0, :4] = 0.          # half the pixels without BA disparity: the ratio is over the paired half
    priors[1] = 0.
    priors[1, 0, :5] = 1.      # 5 pixels < MOGE_SCALE_MIN_PIXELS: no ratio for keyframe 1
    scales = moge_median_scales(disps, priors, [0, 1], window=1)
    assert torch.allclose(scales, torch.tensor([2., 1.]))


moge_agreement_mask = module_function('depth_video.py', 'moge_agreement_mask', dict(torch=torch))


def test_agreement_mask_drops_moge_outliers_where_ba_has_depth_only():
    moge = torch.tensor([[[2., 2.5, 3., 0.]]])
    ba = torch.tensor([[[2.1, 2., 0., 2.]]])
    mask = moge_agreement_mask(moge, ba, .1)
    # 2 vs 2.1 agrees; 2.5 vs 2 disagrees (25 %); no BA depth: MoGe stays; no MoGe depth: nothing to drop
    assert mask.tolist() == [[[False, True, False, False]]]


moge_supported_scales = module_function('depth_video.py', 'moge_supported_scales',
                                        dict(torch=torch, MOGE_SCALE_WINDOW=10, MOGE_SUPPORT_MIN_PIXELS=100))


def test_supported_scales_measure_borrow_and_refuse():
    disps = torch.ones(3, 20, 20)
    priors = torch.full((3, 20, 20), .5)       # ratio 2 everywhere
    supported = torch.ones(20, 20)               # rel sigma 1: constrained
    rotating = torch.full((20, 20), 500.)        # no parallax: unconstrained
    cache = {}
    # The first keyframe rotates in place before any scale was measured: unscaled (not seeded).
    scales, kinds = moge_supported_scales([7], disps[:1], priors[:1], {7: rotating}, cache, 20.)
    assert scales == [None] and kinds == ['unscaled'] and cache == {}
    scales, kinds = moge_supported_scales([10, 11, 12], disps, priors, {10: supported, 11: rotating}, cache, 20.)
    # 10 measured (2); 11 rotating: borrowed from 10; 12 without a map (no active edges): borrowed too
    assert scales == [2., 2., 2.] and kinds == ['measured', 'borrowed', 'borrowed'] and cache == {10: 2.}
    # A later, refined measure of 10 replaces the cached one.
    scales, kinds = moge_supported_scales([10], disps[:1] * 3, priors[:1], {10: supported}, cache, 20.)
    assert scales == [6.] and cache[10] == 6.



def test_newest_keyframe_seeding_is_opt_in_and_moge_only():
    video = (ROOT / 'depth_video.py').read_text()
    frontend = (ROOT / 'track_frontend.py').read_text()
    assert "self.seed_newest_keyframe = config.get('Mapping', {}).get('seed_newest_keyframe', False)" in video
    assert "requires a MoGe surface depth source" in video
    assert "if is_last or getattr(self.video, 'seed_newest_keyframe', False):" in frontend
    # The default keeps the newest keyframe out of the mapping indices.
    assert "update_idx = torch.arange(self.graph.ii.min(), self.t1-1, device='cuda')" in frontend



moge_rescale_factors = module_function('depth_video.py', 'moge_rescale_factors', {})


def test_rescale_factors_follow_the_refined_scale_of_each_source():
    seeded = {1: 2., 2: 1.5, 3: 4.}
    measured = {1: 2.2, 3: 4.}
    # 1 refined from 2 to 2.2: its depth shrinks by 1.1; 2 never measured (borrowed): unchanged; 4 unseeded: 1.
    assert moge_rescale_factors([1, 2, 3, 4], seeded, measured) == pytest.approx([1.1, 1., 1., 1.])


def test_rescale_is_opt_in_and_needs_the_supported_scale():
    video = (ROOT / 'depth_video.py').read_text()
    estimator = (ROOT / 'estimator.py').read_text()
    assert "self.surface_moge_rescale = config.get('Mapping', {}).get('surface_moge_rescale', False)" in video
    assert "requires Mapping.surface_moge_support" in video
    assert "if self.shared_surface and getattr(self.video, 'surface_moge_rescale', False):" in estimator
