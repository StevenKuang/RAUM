"""Mapping.seed_support_policy disparity_information_v1 (2026-11-05): CPU contracts of the seed-support mask and of
the per-candidate relative disparity standard deviation maps, executed from the maintained fork's source without
importing CUDA modules (the native proj_trans is substituted by a recorded fake)."""
import ast
import contextlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / 'native/estimator'


def module_function(file, name, globals):
    tree = ast.parse((ROOT / file).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(globals)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / file), 'exec'), namespace)
    return namespace[name]


def class_method(file, cls, name, globals):
    tree = ast.parse((ROOT / file).read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(globals)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / file), 'exec'), namespace)
    return namespace[name]


seed_support_mask = module_function('gs_backend.py', 'seed_support_mask', dict(np=np))


def test_mask_marks_low_information_pixels_and_upsamples_by_the_grid_factor():
    rel = np.array([[.1, .3, np.nan], [np.inf, .25, 0.]], np.float32)
    mask = seed_support_mask(rel, (16, 24), .25)
    assert mask.shape == (16, 24)
    expected = np.array([[False, True, True], [True, False, False]])
    assert np.array_equal(mask[::8, ::8], expected)
    assert np.array_equal(mask, np.repeat(np.repeat(expected, 8, 0), 8, 1))  # every pixel of a cell shares its value


def test_mask_rejects_maps_that_do_not_tile_the_depth_image():
    with pytest.raises(ValueError, match='tile'):
        seed_support_mask(np.zeros((2, 3)), (17, 24), .25)
    with pytest.raises(ValueError, match='two-dimensional'):
        seed_support_mask(np.zeros((2, 3, 1)), (16, 24), .25)


def test_disparity_information_maps_follow_the_candidates_edges_and_sources(monkeypatch):
    ht, wd = 2, 3
    calls = []

    def proj_trans(poses, disps, intrinsics, target, weight, ii, jj):
        calls.append(dict(poses=poses.shape, disps=disps.shape, target=target.shape, weight=weight.shape,
                          ii=ii.tolist(), jj=jj.tolist()))
        frames = torch.unique(ii)
        information = torch.stack([torch.full((ht * wd,), 4. * float(k)) for k in frames])  # C per frame
        return information, torch.zeros_like(information)

    fake = ModuleType('raum_backends')
    fake.proj_trans = proj_trans
    monkeypatch.setitem(sys.modules, 'raum_backends', fake)
    graph = SimpleNamespace(ii=torch.tensor([3, 3, 4, 5]), jj=torch.tensor([4, 5, 3, 4]),
                            target=torch.zeros(1, 4, ht, wd, 2), weight=torch.ones(1, 4, ht, wd, 2))
    disps = torch.full((8, ht, wd), .5)
    video = SimpleNamespace(disps=disps, poses=torch.zeros(8, 7), intrinsics=torch.ones(8, 4),
                            tstamp=torch.arange(8) * 10 + 100, get_lock=contextlib.nullcontext)
    maps = class_method('estimator.py', 'Estimator', '_seed_support_maps', dict(torch=torch))
    owner = SimpleNamespace(frontend=SimpleNamespace(graph=graph), video=video)
    out = maps(owner, torch.tensor([3, 4]))
    assert sorted(out) == [130, 140]  # source indices of frames 3 and 4; frame 5 is not a candidate
    assert calls[0]['ii'] == [3, 3, 4] and calls[0]['jj'] == [4, 5, 3]  # only the candidates' edges
    assert calls[0]['target'] == (3, 2, ht, wd) and calls[0]['poses'] == (6, 7) and calls[0]['disps'] == (6, ht, wd)
    assert np.allclose(out[130], 1. / np.sqrt(12.) / .5) and np.allclose(out[140], 1. / np.sqrt(16.) / .5)
    assert maps(owner, torch.tensor([7])) == {}  # no active edge: no map, the backend leaves it unmasked
