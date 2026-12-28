"""seen_through_v1: a view lowers the opacity of Gaussians it measured a reliable surface behind."""
import ast
import time
from types import SimpleNamespace

import torch

from test_gaussian_mapping import ROOT, maintained_cpu_publication_helpers, methods  # noqa: F401

carve = methods('gs_backend.py', 'GSBackEnd', {'_carve_seen_through'}, dict(torch=torch, time=time))
owner = next(n for n in ast.parse((ROOT/'gs_backend.py').read_text()).body
             if isinstance(n, ast.ClassDef) and n.name == 'GSBackEnd')
CONSTANTS = {}
exec(compile(ast.Module(body=[n for n in owner.body if isinstance(n, ast.Assign)
                              and all(t.id.startswith('CARVE_') for t in getattr(n.targets[0], 'elts', n.targets))],
                        type_ignores=[]), 'constants', 'exec'), CONSTANTS)


class Model:
    def __init__(self, xyz, opacity):
        self._xyz = torch.tensor(xyz)
        self._opacity = torch.logit(torch.tensor(opacity)[:, None])
        self.unique_kfIDs = torch.arange(len(xyz))

    get_xyz = property(lambda s: s._xyz)
    get_opacity = property(lambda s: torch.sigmoid(s._opacity))
    inverse_opacity_activation = staticmethod(torch.logit)

    def prune_points(self, mask):
        for key in ('_xyz', '_opacity', 'unique_kfIDs'):
            setattr(self, key, getattr(self, key)[~mask.cpu()])


def backend(model):
    state = SimpleNamespace(gaussians=model, K=[10., 10., 20., 20., 40, 40],
                            _carve_stats=dict(checked=0, seen_through=0, pruned=0, elapsed_s=0.),
                            **{k: v for k, v in CONSTANTS.items() if k.startswith('CARVE_')})
    state.carve = lambda *a: carve._carve_seen_through(state, *a)
    return state


def test_gaussians_in_front_of_reliable_static_depth_fade_and_prune():
    # Camera at the origin looking down +z; a wall at 4 m everywhere.
    model = Model([[0., 0., 2.],     # ghost in free space in front of the wall
                   [0., 0., 3.95],   # on the wall (within the margin)
                   [0., 0., 6.],     # behind the wall: occluded, no evidence
                   [0., 0., -1.]],   # behind the camera
                  [.7, .7, .7, .7])
    state = backend(model)
    depth, weight = torch.full((40, 40), 4.), torch.ones(40, 40)
    state.carve(torch.eye(4), depth, weight)
    opacity = model.get_opacity.squeeze(1)
    assert torch.allclose(opacity, torch.tensor([.28, .7, .7, .7]), atol=1e-5)
    assert state._carve_stats['seen_through'] == 1 and state._carve_stats['checked'] == 3
    for _ in range(3):  # .28 -> .112 -> .045 -> .018 < CARVE_PRUNE_OPACITY: removed
        state.carve(torch.eye(4), depth, weight)
    assert model.unique_kfIDs.tolist() == [1, 2, 3] and state._carve_stats['pruned'] == 1


def test_low_weight_or_nearby_foreground_pixels_protect_a_gaussian():
    model = Model([[0., 0., 2.], [1., 0., 2.]], [.7, .7])  # projects to pixels (20, 20) and (25, 20)
    state = backend(model)
    depth, weight = torch.full((40, 40), 4.), torch.ones(40, 40)
    weight[20, 20] = .2                       # the view itself may be dynamic there
    depth[18, 30] = 2.05                      # a thin foreground object within the window
    state.carve(torch.eye(4), depth, weight)
    assert torch.allclose(model.get_opacity.squeeze(1), torch.tensor([.7, .7]))
    assert state._carve_stats['seen_through'] == 0


def test_depth_beyond_the_declared_range_is_no_evidence():
    # A collapsed estimate (or a distant void) must not clear the map in front of it.
    model = Model([[0., 0., 2.]], [.7])
    state = backend(model)
    state.carve(torch.eye(4), torch.full((40, 40), 120.), torch.ones(40, 40))
    assert torch.allclose(model.get_opacity.squeeze(1), torch.tensor([.7]))
    assert state._carve_stats['seen_through'] == 0
