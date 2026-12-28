"""Photometric and geometric objectives of RAUM's Gaussian mapping, and the reliability weight they share.

``rgbd_mapping_loss`` is the per-view term of every online mapping step: an L1 colour error and an L1 error of
inverse depth against the keyframe's targets, each restricted to pixels with usable targets and scaled by the
estimator's per-pixel reliability (people and objects that move get little or no weight).
``get_loss_color_refinement`` is the colour term of the post-scan refinement.

Written for RAUM. ``rgbd_mapping_loss`` evaluates its terms in a fixed order so that values and gradients are
reproducible bit for bit.
"""
import torch

# Depths at or below this value (metres) are not supervised, and inverse depth is formed from at least this value.
MIN_DEPTH = 0.01
# Weight of the colour term when the configuration does not set Training.alpha.
DEFAULT_COLOUR_SHARE = 0.95
# Fixed factor of the inverse-depth term.
DEPTH_TERM_SCALE = 5


def dynamic_mapping_weight(viewpoint, erode=1):
    weight = getattr(viewpoint, 'static_weight', None)
    if weight is None:
        return None
    weight = torch.where(weight >= 0.2, weight.square(), 0.0).detach()
    if erode > 1:
        weight = -torch.nn.functional.max_pool2d(-weight[None, None], erode, stride=1, padding=erode//2)[0, 0]
    return weight


def get_loss_color_refinement(image, target, viewpoint, lambda_ssim):
    from gaussian.utils.loss_utils import ssim
    weight = dynamic_mapping_weight(viewpoint)
    if weight is None:
        return (1-lambda_ssim) * (image-target).abs().mean() + lambda_ssim*(1-ssim(image,target))
    structure = 1 - ssim(image, target, return_map=True)
    structure_weight = dynamic_mapping_weight(viewpoint, erode=11)
    return (1-lambda_ssim)*((image-target).abs()*weight).mean() + lambda_ssim*(structure*structure_weight).mean()


def _view_targets(view, device):
    """The view's colour (3, H, W) and depth (1, H, W) targets, from its device copies when it has them."""
    colour = view.original_image_gpu
    if colour is None:
        colour = view.original_image.cuda()
    depth = view.depth_gpu
    if depth is None:
        depth = view.depth.to(dtype=torch.float32, device=device)[None]
    return colour, depth


def rgbd_mapping_loss(config, image, depth, view):
    """Mapping objective of one rendered view: ``image`` (3, H, W) and ``depth`` (1, H, W) against ``view``'s targets.

    alpha * mean(|image - colour| [colour usable] w)
      + ((1 - alpha) * mean(|1/max(depth, d0) - 1/max(target, d0)| [both depths > d0] w)) * 5
    with d0 = MIN_DEPTH, w = dynamic_mapping_weight(view) (omitted when the view has none) and alpha = Training.alpha.
    A colour target is usable where its channel sum exceeds Training.rgb_boundary_threshold.
    """
    training = config["Training"]
    alpha = training["alpha"] if "alpha" in training else DEFAULT_COLOUR_SHARE
    threshold = training["rgb_boundary_threshold"]
    colour, target_depth = _view_targets(view, image.device)

    usable_colour = (colour.sum(dim=0) > threshold).view(*depth.shape)
    usable_depth = torch.logical_and(target_depth > MIN_DEPTH, depth > MIN_DEPTH).view(*depth.shape)
    colour_error = torch.abs(image - colour) * usable_colour
    inverse_depth_error = (depth.clamp_min(MIN_DEPTH).reciprocal()
                           - target_depth.clamp_min(MIN_DEPTH).reciprocal()).abs() * usable_depth
    reliability = dynamic_mapping_weight(view)
    if reliability is not None:
        colour_error = colour_error * reliability
        inverse_depth_error = inverse_depth_error * reliability
    return alpha * colour_error.mean() + (1 - alpha) * inverse_depth_error.mean() * DEPTH_TERM_SCALE
