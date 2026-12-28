#!/usr/bin/env python3
"""Reload an exported Gaussian PLY and render several reconstructed views."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def load_gaussians(path):
    import numpy as np
    from plyfile import PlyData
    import torch
    sys.path.insert(0, str(ROOT/'estimator'))
    from gaussian.scene.gaussian_model import GaussianModel
    data = PlyData.read(path)['vertex'].data
    if any(name.startswith('f_rest_') for name in data.dtype.names):
        raise ValueError('This preview expects Estimator degree-zero Gaussian exports')
    def columns(names):
        return torch.tensor(np.column_stack([data[n] for n in names]), device='cuda')
    model = GaussianModel(sh_degree=0)
    model._xyz = columns(['x', 'y', 'z'])
    model._features_dc = columns([f'f_dc_{i}' for i in range(3)])[:, None]
    model._features_rest = torch.empty(len(data), 0, 3, device='cuda')
    model._opacity = columns(['opacity'])
    model._scaling = columns([f'scale_{i}' for i in range(3)])
    model._rotation = columns([f'rot_{i}' for i in range(4)])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--views', type=int, default=6)
    parser.add_argument('--image-size', type=int, nargs=2, metavar=('HEIGHT', 'WIDTH'),
                        help='Only needed for older runs without image_size in states.npz')
    args = parser.parse_args()
    if args.views < 1:
        parser.error('--views must be positive')
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    import lietorch
    sys.path.insert(0, str(ROOT/'estimator'))
    from gaussian.renderer import render
    from util.keyframe_view import KeyframeView
    from gaussian.utils.graphics_utils import getProjectionMatrix2
    states = np.load(args.run/'states.npz')
    size = args.image_size if args.image_size is not None else states.get('image_size')
    if size is None:
        parser.error('This run needs --image-size HEIGHT WIDTH')
    h, w = map(int, size)
    fx, fy, cx, cy = map(float, states['intrinsics'])
    model = load_gaussians(args.run/'3dgs_final.ply')
    projection = getProjectionMatrix2(znear=.01, zfar=100, fx=fx, fy=fy, cx=cx, cy=cy, W=w, H=h).T
    indices = np.unique(np.linspace(0, len(states['poses_cw'])-1, args.views).astype(int))
    out = args.run/'preview'
    out.mkdir(exist_ok=True)
    stats, tiles = [], []
    with torch.no_grad():
        poses = lietorch.SE3(torch.tensor(states['poses_cw'], device='cuda')).matrix()
        for index in indices:
            camera = KeyframeView.from_estimate(None, None, None, poses[index], int(index),
                                                projection, [fx, fy, cx, cy, w, h])
            packet = render(camera, model, torch.ones(3, device='cuda'))
            rgb, depth = packet['render'], packet['depth']
            if not torch.isfinite(rgb).all() or not torch.isfinite(depth).all():
                raise ValueError('Reloaded map produced non-finite rendering')
            picture = Image.fromarray((rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy()*255).astype('uint8'))
            picture.save(out/f'view_{index:04d}.png')
            tile = Image.new('RGB', (w, h+28), 'white')
            tile.paste(picture, (0, 28))
            ImageDraw.Draw(tile).text((8, 7), f'Keyframe {index} / frame {int(states["keyframe_ids"][index])}', fill='black')
            tiles.append(tile)
            stats.append(dict(keyframe=int(index), finite=True,
                              rendered_fraction=float((packet['transmittance'] < .5).float().mean())))
    cols = min(3, len(tiles))
    sheet = Image.new('RGB', (w*cols, (h+28)*((len(tiles)+cols-1)//cols)), 'white')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols)*w, (i//cols)*(h+28)))
    sheet.save(out/'contact_sheet.jpg', quality=90)
    (out/'status.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(f'Reloaded {len(model._xyz)} Gaussians; rendered {len(tiles)} finite views to {out}')


if __name__ == '__main__':
    main()
