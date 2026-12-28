"""Post-deadline refinement of the method's own Gaussian map (the estimator's 'refined' mode).

The online map of a flight receives only a few optimiser steps per keyframe (measured:
about 840 steps for 1.4 M Gaussians in 300 s). This module refines the terminal online export after the acquisition
has ended, as a second, separately labelled model; the terminal export itself, which is the method's online result,
is never touched.

    python -m raum.refinement EPISODE_DIR --out DIR [--steps 4000] [--no-static-weights]

Inputs, all from the method's own archive of the flight (no evaluator pose, depth, mask or catalog is read):

- `method/native_client/native/online_gaussians/{gaussians.npz, export.json}`: the terminal Gaussians, the estimated
  keyframe poses (`source_poses_w2c`) and the keyframe source inventory;
- `method/native_client/native/calibration.json`: the camera intrinsics the method was given;
- `method/native_client/native/joint_state/manifests/<publication revision>.json` and its `static_weight`
  components: the method's own per-keyframe static weights (dynamic suppression);
- `stream/frame_<source index>.png`: the RGB frames the method received, by keyframe source index.

Optimisation: every keyframe, one view per step, (1 - 0.2) L1 + 0.2 (1 - SSIM) with the fork's dynamic weight
(native util/mapping_loss.dynamic_mapping_weight: w^2 where w >= 0.2, else 0; the structure term eroded by 11
pixels), the fork's refinement learning rates (position 1.6e-4 x 6 decayed log-linearly towards 1.6e-6 x 6, colour
0.0025, opacity 0.05, scale 0.001 x 6, rotation 0.001, Adam eps 1e-15), no densification, poses fixed. The default
budget is 4,000 steps: the held-out score saturates at 2,000-4,000 steps and longer RGB-only schedules overfit the
keyframes. Rasterizer: gsplat (DC colour), so the module runs where gsplat is installed
(the `bencheval` environment; the method's flight environment does not ship it).

Outputs in DIR: `gaussians.npz` (the fields of the terminal export plus the raw `sh0` band) and `refinement.json`,
a receipt that binds the input export by sha256 and declares `post_deadline: true`, `additional_training: true`,
`online_credit: false`. A platform scorer may score it only as a labelled post-deadline measurement
(activebench.eval.native_final.evaluate_refined).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

SCHEMA = 'raum_post_deadline_refinement_v1'
DEFAULT_STEPS = 4000
SPATIAL_LR_SCALE = 6.0                       # the fork's cameras_extent
LEARNING_RATES = dict(position_init=1.6e-4 * SPATIAL_LR_SCALE, position_final=1.6e-6 * SPATIAL_LR_SCALE,
                      colour=0.0025, opacity=0.05, scale=0.001 * SPATIAL_LR_SCALE, rotation=0.001)
LAMBDA_DSSIM = 0.2
WEIGHT_FLOOR = 0.2                           # dynamic_mapping_weight: below this a pixel does not supervise
STRUCTURE_ERODE = 11
SH_C0 = 0.28209479177387814
FRAME_PATTERN = 'stream/frame_{index:05d}.png'
MODEL_FIELDS = ('centers', 'scales', 'quats_wxyz', 'opacities', 'colors')


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def position_lr(step, steps):
    """The fork's schedule (gaussian_model.update_learning_rate): log-linear over steps + 1000."""
    t = min(max(step / (steps + 1000.), 0.), 1.)
    return math.exp(math.log(LEARNING_RATES['position_init']) * (1 - t) + math.log(LEARNING_RATES['position_final']) * t)


def load_inputs(episode, *, static_weights=True, frame_pattern=FRAME_PATTERN):
    """Read the method's own archive of one finished flight. Raises on anything missing or inconsistent."""
    episode = Path(episode).resolve(strict=True)
    native = episode / 'method/native_client/native'
    export_dir = native / 'online_gaussians'
    export_path, model_path = export_dir / 'export.json', export_dir / 'gaussians.npz'
    export = _json(export_path)
    if export.get('final_optimization') is not False or export.get('finite_gaussians') is not True:
        raise ValueError('refinement starts from the unchanged terminal online export only')
    refs = export['source']['descriptor']['metadata']
    ids, indices = list(refs['source_ids']), [int(i) for i in refs['source_indices']]
    if not ids or len(ids) != len(indices) or len(set(ids)) != len(ids) or len(set(indices)) != len(indices):
        raise ValueError('invalid keyframe source inventory in the terminal export')
    with np.load(model_path, allow_pickle=False) as stored:
        model = {key: stored[key].copy() for key in MODEL_FIELDS}
        extras = {key: stored[key].copy() for key in ('birth_source_indices', 'source_poses_w2c') if key in stored.files}
    poses = extras.get('source_poses_w2c')
    count = len(model['centers'])
    if (poses is None or poses.shape != (len(ids), 7) or not count or count != export.get('gaussian_count')
            or model['scales'].shape != (count, 3) or model['quats_wxyz'].shape != (count, 4)
            or model['colors'].shape != (count, 3) or model['opacities'].reshape(-1).shape != (count,)
            or not all(np.isfinite(value).all() for value in list(model.values()) + [poses])
            or not (model['scales'] > 0).all()):
        raise ValueError('terminal Gaussian export is empty, nonfinite or inconsistent with its receipt')
    intrinsics = np.asarray(_json(native / 'calibration.json')['intrinsics_px'], dtype=float)
    if intrinsics.shape != (4,) or not np.isfinite(intrinsics).all() or (intrinsics[:2] <= 0).any():
        raise ValueError('invalid camera intrinsics in the method calibration')
    frames = [episode / frame_pattern.format(index=index) for index in indices]
    missing = [str(path) for path in frames if not path.is_file()]
    if missing:
        raise FileNotFoundError('keyframe RGB frames missing: %s' % missing[:3])
    weights, weight_paths = [None] * len(ids), {}
    if static_weights:
        revision = int(export['source']['publication']['revision'])
        manifest = _json(native / 'joint_state/manifests' / ('%08d.json' % revision))
        by_id = {entry['source_id']: entry for entry in manifest['keyframes']}
        for k, source_id in enumerate(ids):
            entry = by_id.get(source_id)
            component = (entry or {}).get('components', {}).get('static_weight')
            if entry is None or entry.get('source_index') != indices[k] or component is None:
                continue   # no weight published for this keyframe: unknown is not dynamic evidence
            path = (native / 'joint_state' / component['path']).resolve()
            if not path.is_relative_to(native.resolve()):
                raise ValueError('static weight component outside the method archive')
            weight = np.load(path, allow_pickle=False).astype(np.float32)
            if weight.ndim != 2 or not np.isfinite(weight).all():
                raise ValueError('invalid static weight map: %s' % path)
            weights[k], weight_paths[source_id] = weight, str(path.relative_to(native))
    return dict(episode=episode, native=native, export_path=export_path, model_path=model_path, export=export,
                source_ids=ids, source_indices=indices, model=model, extras=extras, poses_w2c=poses.astype(np.float64),
                intrinsics=intrinsics, frames=frames, weights=weights, weight_paths=weight_paths)


def view_matrices(poses_w2c):
    """[t, q_xyzw] rows of the terminal export as 4x4 world-to-camera matrices (OpenCV camera)."""
    q = poses_w2c[:, 3:] / np.linalg.norm(poses_w2c[:, 3:], axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    matrices = np.tile(np.eye(4), (len(q), 1, 1))
    matrices[:, 0, 0], matrices[:, 0, 1], matrices[:, 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    matrices[:, 1, 0], matrices[:, 1, 1], matrices[:, 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    matrices[:, 2, 0], matrices[:, 2, 1], matrices[:, 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    matrices[:, :3, 3] = poses_w2c[:, :3]
    return matrices


def supervision_weights(static_weight, height, width, torch):
    """The fork's dynamic weight at image resolution: (pixel weight, eroded structure weight); None without a map."""
    if static_weight is None:
        return None, None
    import torch.nn.functional as F
    weight = F.interpolate(static_weight[None, None], size=(height, width), mode='bilinear', align_corners=False)[0, 0]
    weight = torch.where(weight >= WEIGHT_FLOOR, weight.square(), torch.zeros_like(weight))
    structure = -F.max_pool2d(-weight[None, None], STRUCTURE_ERODE, stride=1, padding=STRUCTURE_ERODE // 2)[0, 0]
    return weight, structure


def _ssim_map(x, y, window):
    import torch.nn.functional as F
    mu_x, mu_y = F.conv2d(x, window, padding=5, groups=3), F.conv2d(y, window, padding=5, groups=3)
    sxx = F.conv2d(x * x, window, padding=5, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, window, padding=5, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, window, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))


def refinement_loss(image, target, weight, structure_weight, window):
    """image, target: 1x3xHxW in [0, 1]; the fork's get_loss_color_refinement."""
    structure = 1 - _ssim_map(image, target, window)
    if weight is None:
        return (1 - LAMBDA_DSSIM) * (image - target).abs().mean() + LAMBDA_DSSIM * structure.mean()
    return ((1 - LAMBDA_DSSIM) * ((image - target).abs() * weight).mean()
            + LAMBDA_DSSIM * (structure * structure_weight).mean())


def _gsplat_rasterize(params, viewmat, K, width, height, torch):
    from gsplat import rasterization
    rendered, _, _ = rasterization(means=params['means'], quats=torch.nn.functional.normalize(params['quats'], dim=1),
        scales=torch.exp(params['log_scales']), opacities=torch.sigmoid(params['logit_opacities']),
        colors=params['sh0'], sh_degree=0, viewmats=viewmat[None], Ks=K[None], width=width, height=height)
    return rendered[0].permute(2, 0, 1)[None]


def refine(episode, out_dir, *, steps=DEFAULT_STEPS, static_weights=True, seed=0, device='cuda',
           frame_pattern=FRAME_PATTERN, rasterize=None, clock=time.monotonic):
    """Refine the terminal export of the flight in `episode` into `out_dir`; returns the receipt.

    `rasterize(params, viewmat, K, width, height, torch) -> 1x3xHxW` replaces gsplat (tests)."""
    import torch
    from PIL import Image

    if type(steps) is not int or steps < 1:
        raise ValueError('steps must be a positive integer')
    out_dir = Path(out_dir)
    if (out_dir / 'refinement.json').exists() or (out_dir / 'gaussians.npz').exists():
        raise FileExistsError('refinement output exists; preserve the previous result')
    started = clock()
    inputs = load_inputs(episode, static_weights=static_weights, frame_pattern=frame_pattern)
    if rasterize is None:
        try:
            from activebench.eval.gsplat_backend import ensure_gsplat_build_env
            ensure_gsplat_build_env()
        except ImportError:
            pass
        rasterize = _gsplat_rasterize
    torch.manual_seed(seed)
    model = inputs['model']
    params = dict(means=torch.tensor(model['centers']), log_scales=torch.log(torch.tensor(model['scales'])),
                  quats=torch.tensor(model['quats_wxyz']),
                  logit_opacities=torch.logit(torch.tensor(model['opacities'].reshape(-1)).clamp(1e-5, 1 - 1e-5)),
                  sh0=torch.tensor((model['colors'] - 0.5) / SH_C0)[:, None, :])
    params = {name: value.float().to(device).requires_grad_(True) for name, value in params.items()}
    optimizer = torch.optim.Adam([
        dict(params=[params['means']], lr=LEARNING_RATES['position_init']),
        dict(params=[params['sh0']], lr=LEARNING_RATES['colour']),
        dict(params=[params['logit_opacities']], lr=LEARNING_RATES['opacity']),
        dict(params=[params['log_scales']], lr=LEARNING_RATES['scale']),
        dict(params=[params['quats']], lr=LEARNING_RATES['rotation'])], eps=1e-15)
    images = torch.stack([torch.from_numpy(np.array(Image.open(path).convert('RGB'))) for path in inputs['frames']])
    height, width = int(images.shape[1]), int(images.shape[2])
    fx, fy, cx, cy = (float(v) for v in inputs['intrinsics'])
    if not (0 < cx < width and 0 < cy < height):
        raise ValueError('keyframe RGB size does not fit the method calibration')
    images = images.to(device)
    viewmats = torch.tensor(view_matrices(inputs['poses_w2c']), dtype=torch.float32, device=device)
    K = torch.tensor([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], dtype=torch.float32, device=device)
    maps = [None if weight is None else torch.from_numpy(weight).to(device) for weight in inputs['weights']]
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5
    gaussian = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    gaussian = gaussian / gaussian.sum()
    window = (gaussian[:, None] * gaussian[None, :]).expand(3, 1, 11, 11).contiguous()
    suppressed = [float((torch.as_tensor(w) < WEIGHT_FLOOR).float().mean()) for w in inputs['weights'] if w is not None]

    if device != 'cpu':
        torch.cuda.synchronize()
    loaded, order, losses = clock(), [], []
    generator = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        if not order:
            order = torch.randperm(len(inputs['frames']), generator=generator).tolist()
        k = order.pop()
        optimizer.param_groups[0]['lr'] = position_lr(step, steps)
        image = rasterize(params, viewmats[k], K, width, height, torch)
        target = images[k].permute(2, 0, 1)[None].float() / 255.
        weight, structure_weight = supervision_weights(maps[k], height, width, torch)
        loss = refinement_loss(image, target, weight, structure_weight, window)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('nonfinite refinement loss at step %d' % step)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step <= 50 or step > steps - 50:
            losses.append(float(loss.detach()))
    if device != 'cpu':
        torch.cuda.synchronize()
    trained = clock()

    with torch.no_grad():
        sh0 = params['sh0'].detach().cpu().numpy().astype(np.float32)
        arrays = dict(centers=params['means'].detach().cpu().numpy().astype(np.float32),
                      scales=torch.exp(params['log_scales']).detach().cpu().numpy().astype(np.float32),
                      quats_wxyz=torch.nn.functional.normalize(params['quats'], dim=1).detach().cpu().numpy().astype(np.float32),
                      opacities=torch.sigmoid(params['logit_opacities']).detach().cpu().numpy().astype(np.float32),
                      colors=np.clip(sh0[:, 0] * SH_C0 + 0.5, 0., 1.).astype(np.float32), sh0=sh0)
    if not all(np.isfinite(value).all() for value in arrays.values()) or not (arrays['scales'] > 0).all():
        raise FloatingPointError('refined Gaussians are nonfinite')
    arrays.update(inputs['extras'])   # keyframe poses and birth sources, unchanged
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / 'gaussians.npz', **arrays)
    head, tail = losses[:min(50, len(losses) // 2 or 1)], losses[-min(50, len(losses) // 2 or 1):]
    receipt = dict(
        schema=SCHEMA, post_deadline=True, additional_training=True, online_credit=False,
        statement='refinement of the terminal online export after the acquisition ended; a separately labelled '
                  'model, never the method\'s online result',
        input=dict(episode=str(inputs['episode']), gaussians=str(inputs['model_path']),
                   gaussians_sha256=_digest(inputs['model_path']), export_receipt_sha256=_digest(inputs['export_path']),
                   publication_revision=int(inputs['export']['source']['publication']['revision']),
                   gaussian_count=int(len(model['centers'])), keyframes=len(inputs['source_ids']),
                   frame_pattern=frame_pattern, image_size=[width, height], intrinsics_px=[fx, fy, cx, cy],
                   evaluator_data='none: own keyframe RGB, own estimated poses, own calibration, own static weights'),
        dynamic_suppression=dict(enabled=bool(static_weights), maps=len(suppressed),
                                 keyframes_without_map=len(inputs['source_ids']) - len(suppressed),
                                 mean_fraction_below_floor=float(np.mean(suppressed)) if suppressed else None,
                                 keyframes_with_suppressed_pixels=int(sum(value > 0.01 for value in suppressed)),
                                 rule='w^2 where w >= %.1f, else 0; structure term eroded by %d px' % (WEIGHT_FLOOR, STRUCTURE_ERODE)),
        settings=dict(steps=steps, views_per_step=1, loss='(1 - %.1f) L1 + %.1f (1 - SSIM)' % (LAMBDA_DSSIM, LAMBDA_DSSIM),
                      learning_rates=LEARNING_RATES, position_schedule='log-linear over steps + 1000',
                      densification=False, pose_optimisation=False, seed=seed,
                      rasterizer='gsplat rasterization, DC colour' if rasterize is _gsplat_rasterize else 'injected'),
        timing=dict(load_wall_s=round(loaded - started, 3), train_wall_s=round(trained - loaded, 3),
                    steps_per_s=round(steps / max(trained - loaded, 1e-9), 1)),
        loss=dict(first_mean=float(np.mean(head)), last_mean=float(np.mean(tail))),
        device=torch.cuda.get_device_name(0) if device != 'cpu' and torch.cuda.is_available() else 'cpu',
        output=dict(gaussians='gaussians.npz', sha256=_digest(out_dir / 'gaussians.npz'),
                    gaussian_count=int(len(arrays['centers']))),
        code_sha256=_digest(__file__))
    (out_dir / 'refinement.json').write_text(json.dumps(receipt, indent=1, allow_nan=False) + '\n')
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('episode', type=Path, help='episode directory of a finished flight of the method')
    parser.add_argument('--out', type=Path, required=True, help='output directory (must not hold a previous result)')
    parser.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    parser.add_argument('--no-static-weights', action='store_true', help='ablation: no dynamic suppression')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    receipt = refine(args.episode, args.out, steps=args.steps, static_weights=not args.no_static_weights,
                     seed=args.seed, device=args.device)
    print(json.dumps(dict(output=str(args.out), steps=receipt['settings']['steps'], timing=receipt['timing'],
                          dynamic_suppression=receipt['dynamic_suppression'], loss=receipt['loss'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
