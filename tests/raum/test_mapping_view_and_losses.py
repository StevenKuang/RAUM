"""CPU contracts of the Gaussian mapper's keyframe view, pose retraction and RGB-D mapping loss
(native/estimator/util/{keyframe_view,se3_retraction,mapping_loss}.py), and of the parts of the estimator that are
not in this tree (desktop viewer, rendering evaluation, Omnidata / MiDaS)."""
import ast
import math
from pathlib import Path
import sys

import pytest
import torch

ESTIMATOR = Path(__file__).resolve().parents[2] / 'native/estimator'


@pytest.fixture(scope='module')
def modules():
    sys.path.insert(0, str(ESTIMATOR))
    try:
        from util import keyframe_view, mapping_loss, se3_retraction
        from gaussian.utils import graphics_utils
        yield keyframe_view, se3_retraction, mapping_loss, graphics_utils
    finally:
        sys.path.remove(str(ESTIMATOR))


def view_on_cpu(keyframe_view, w2c, *, color=None, depth=None, normal=None, cache_gpu=False):
    class CpuView(keyframe_view.KeyframeView):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, device='cpu', **kwargs)
    K = [torch.tensor(300.), torch.tensor(280.), torch.tensor(160.), torch.tensor(120.), 320, 240]
    return CpuView.from_estimate(color, depth, normal, w2c, 7, torch.eye(4), K, time_s=1.5, cache_gpu=cache_gpu)


def test_view_holds_pose_views_copies_payloads_and_zero_parameters(modules):
    keyframe_view, _, _, graphics = modules
    w2c = torch.eye(4); w2c[:3, 3] = torch.tensor([.1, -.2, .3])
    depth, normal, color = torch.rand(240, 320), torch.rand(3, 240, 320), torch.rand(3, 240, 320)
    view = view_on_cpu(keyframe_view, w2c, color=color, depth=depth, normal=normal)
    assert view.R.data_ptr() == w2c.data_ptr() and view.T.data_ptr() == w2c[:3, 3].data_ptr()
    assert view.source_translation.data_ptr() == view.T.data_ptr()
    assert view.original_image is color
    assert torch.equal(view.depth, depth) and view.depth.data_ptr() != depth.data_ptr()
    assert torch.equal(view.normal, normal) and view.normal.data_ptr() != normal.data_ptr()
    assert (view.uid, view.tstamp, view.image_width, view.image_height) == (7, 1.5, 320, 240)
    assert view.FoVx == graphics.focal2fov(torch.tensor(300.), 320) == 2 * math.atan(float(torch.tensor(320/600.)))
    for name, size in (('rotation_delta', 3), ('translation_delta', 3), ('exposure_log_gain', 1), ('exposure_offset', 1)):
        parameter = getattr(view, name)
        assert isinstance(parameter, torch.nn.Parameter) and parameter.is_leaf and parameter.requires_grad
        assert torch.equal(parameter.detach(), torch.zeros(size))
    assert torch.equal(view.world_view_transform, graphics.getWorld2View2(view.R, view.T).transpose(0, 1))
    assert view.original_image_gpu is None and view.depth_gpu is None and view.normal_gpu is None


def test_view_device_copies_and_weight(modules):
    keyframe_view = modules[0]
    depth = torch.rand(4, 5)
    view = view_on_cpu(keyframe_view, torch.eye(4), color=torch.rand(3, 4, 5), depth=depth, normal=None)
    weight = torch.rand(4, 5, requires_grad=True)
    view.static_weight = weight
    assert torch.equal(view.static_weight, weight.detach()) and not view.static_weight.requires_grad
    assert view.static_weight.data_ptr() != weight.data_ptr()
    view.ensure_image_tensors()
    assert view.depth_gpu.shape == (1, 4, 5) and view.depth_gpu.dtype == torch.float32
    assert view.normal_gpu is None and view.original_image_gpu.shape == (3, 4, 5)
    copies = (view.original_image_gpu, view.depth_gpu, view.static_weight)
    view.ensure_image_tensors()   # idempotent
    assert all(a is b for a, b in zip(copies, (view.original_image_gpu, view.depth_gpu, view.static_weight)))
    view.release_image_tensors()
    assert view.original_image_gpu is None and view.depth_gpu is None
    assert torch.equal(view.static_weight, weight.detach()) and torch.equal(view.depth, depth)
    view.static_weight = None
    assert view.static_weight is None


def twist(xi):
    rho, phi = xi[:3], xi[3:]
    m = torch.zeros(4, 4, dtype=xi.dtype)
    m[:3, :3] = torch.tensor([[0., -phi[2], phi[1]], [phi[2], 0., -phi[0]], [-phi[1], phi[0], 0.]], dtype=xi.dtype)
    m[:3, 3] = rho
    return m


@pytest.mark.parametrize('scale', [0., 1e-7, 1e-3, .5, 2.])
def test_exponential_maps_agree_with_the_matrix_exponential(modules, scale):
    _, se3, _, _ = modules
    torch.manual_seed(3)
    xi = (torch.randn(6, dtype=torch.float64) * scale)
    transform = se3.exp_se3(xi)
    expected = torch.linalg.matrix_exp(twist(xi))
    torch.testing.assert_close(transform, expected, rtol=0, atol=1e-12)
    rotation = se3.exp_so3(xi[3:])
    torch.testing.assert_close(rotation @ rotation.T, torch.eye(3, dtype=torch.float64), rtol=0, atol=1e-12)
    a, b = torch.randn(3, dtype=torch.float64), torch.randn(3, dtype=torch.float64)
    torch.testing.assert_close(se3.hat(a) @ b, torch.linalg.cross(a, b), rtol=0, atol=1e-12)


def test_small_angle_branch_is_the_second_order_series(modules):
    _, se3, _, _ = modules
    phi = torch.tensor([1e-6, -2e-6, 3e-6])
    k = se3.hat(phi)
    assert torch.equal(se3.exp_so3(phi), torch.eye(3) + k + 0.5 * (k @ k))
    assert torch.equal(se3.left_jacobian(phi), torch.eye(3) + 0.5 * k + (1.0 / 6.0) * (k @ k))


def test_retraction_left_updates_the_pose_and_clears_the_increment(modules):
    keyframe_view, se3, _, _ = modules
    w2c = torch.eye(4); w2c[:3, 3] = torch.tensor([1., 2., 3.])
    view = view_on_cpu(keyframe_view, w2c)
    alias = view.source_translation
    with torch.no_grad():
        view.rotation_delta.copy_(torch.tensor([.01, -.02, .03]))
        view.translation_delta.copy_(torch.tensor([.1, .0, -.1]))
        expected = se3.exp_se3(torch.cat([view.translation_delta, view.rotation_delta])) @ w2c
        se3.retract_view_pose(view)
    assert torch.equal(view.R, expected[:3, :3]) and torch.equal(view.T, expected[:3, 3])
    assert torch.equal(view.rotation_delta.detach(), torch.zeros(3))
    assert torch.equal(view.translation_delta.detach(), torch.zeros(3))
    assert view.source_translation is alias and torch.equal(alias, torch.tensor([1., 2., 3.]))


def reference_loss(alpha, threshold, image, depth, colour, target, weight):
    """The mapping objective written out independently (masks as floats, weight optional)."""
    rgb_mask = (colour.sum(0) > threshold).float()
    depth_mask = ((target > .01) & (depth > .01)).float()
    w = torch.ones_like(rgb_mask) if weight is None else torch.where(weight >= .2, weight ** 2, torch.zeros_like(weight))
    colour_term = ((image - colour).abs() * rgb_mask * w).mean()
    inverse = (1 / depth.clamp(min=.01) - 1 / target.clamp(min=.01)).abs()
    return alpha * colour_term + (1 - alpha) * (inverse * depth_mask * w).mean() * 5


@pytest.mark.parametrize('with_weight', [False, True])
@pytest.mark.parametrize('config', [{'rgb_boundary_threshold': .3}, {'rgb_boundary_threshold': .3, 'alpha': .7}])
def test_rgbd_mapping_loss_value_and_gradients(modules, with_weight, config):
    keyframe_view, _, losses, _ = modules
    torch.manual_seed(5)
    h, w = 6, 7
    colour, target = torch.rand(3, h, w), torch.rand(1, h, w) * 3
    target[0, 0, :3] = 0                       # unknown target depth
    view = view_on_cpu(keyframe_view, torch.eye(4), color=colour, depth=target[0])
    view.ensure_image_tensors()
    weight = torch.rand(h, w) if with_weight else None
    view.static_weight = weight
    image = torch.rand(3, h, w, dtype=torch.float64).float().requires_grad_()
    depth = (torch.rand(1, h, w) * 3).requires_grad_()
    with torch.no_grad():
        depth[0, 1, 1] = .005                  # below the supervised range
    loss = losses.rgbd_mapping_loss({'Training': config}, image, depth, view)
    loss.backward()
    image_ref, depth_ref = image.detach().clone().requires_grad_(), depth.detach().clone().requires_grad_()
    expected = reference_loss(config.get('alpha', .95), config['rgb_boundary_threshold'], image_ref, depth_ref,
                              colour, target, weight)
    expected.backward()
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(image.grad, image_ref.grad, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(depth.grad, depth_ref.grad, rtol=1e-5, atol=1e-8)
    assert depth.grad[0, 0, :3].abs().sum() == 0 and depth.grad[0, 1, 1] == 0


def test_viewer_evaluation_omnidata_and_midas_are_not_in_this_tree():
    for gone in ('gaussian/gui', 'gaussian/utils/eval_utils.py', 'gaussian/utils/camera_utils.py',
                 'gaussian/utils/slam_utils.py', 'midas'):
        assert not (ESTIMATOR / gone).exists(), gone
    assert not (ESTIMATOR.parent / 'view_map.py').exists()
    names = set()
    for path in ESTIMATOR.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split('.')[0])
            elif isinstance(node, ast.Import):
                names.update(alias.name.split('.')[0] for alias in node.names)
    assert 'midas' not in names
    source = (ESTIMATOR / 'motion_filter.py').read_text()
    assert 'config.get("mono_model", "moge2")' in source
    assert "raise ValueError(\"mono_model 'omnidata' is not part of this release" in source
