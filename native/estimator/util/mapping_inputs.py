"""Optional immutable mapping-input cache for controlled offline pose experiments."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_verified_numpy(path, expected):
    """Decode the exact checked bytes; do not reopen an mmap after checking."""
    payload = Path(path).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f'Mapping cache integrity mismatch: {Path(path).name}; expected {expected}, got {actual}')
    return np.load(io.BytesIO(payload), allow_pickle=False)


@torch.no_grad()
def export_mapping_inputs(slam, poses):
    """Export before GS photometric pose refinement; never cache fitted Gaussians."""
    gs = slam.gs
    out = Path(gs.save_dir)/'mapping_inputs'
    out.mkdir(parents=True, exist_ok=False)
    ids = list(slam.images)
    h, w = map(int, gs.K[-2:][::-1])
    shape = (len(ids), h, w)
    specifications = {
        'rgb': (np.uint8, (len(ids), 3, h, w)),
        'depth': (np.float32, shape),
        'normal': (np.float32, (len(ids), 3, h, w)),
        'static_weight': (np.float32, shape),
    }
    arrays = {key: np.lib.format.open_memmap(out/f'{key}.npy', mode='w+', dtype=dtype, shape=size)
              for key, (dtype, size) in specifications.items()}
    rgb_digest = hashlib.sha256()
    for position, index in enumerate(ids):
        view = gs.viewpoints[index]
        arrays['rgb'][position] = slam.images[index][0].cpu().numpy()
        rgb_digest.update(arrays['rgb'][position].transpose(1, 2, 0).tobytes())
        arrays['depth'][position] = view.depth.cpu().numpy()
        arrays['normal'][position] = view.normal.cpu().numpy()
        arrays['static_weight'][position] = (view.static_weight.cpu().numpy()
                                             if view.static_weight is not None else 1.)
    for value in arrays.values():
        value.flush()
        if not np.isfinite(value).all():
            raise FloatingPointError('Non-finite mapping input cache')
    n = slam.video.counter.value
    np.savez_compressed(out/'cameras.npz', frame_ids=np.asarray(ids),
        w2c=poses.matrix().cpu().numpy(), intrinsics=np.asarray(gs.K[:4]), image_size=np.asarray([h, w]),
        keyframe_ids=slam.video.tstamp[:n].cpu().numpy().astype(int),
        keyframe_inverse_depth_scales=slam.video.dscales[:n].cpu().numpy())
    metadata = dict(version=1, frames=len(ids), keyframes=n, prepared_rgb_sha256=rgb_digest.hexdigest(),
        pose_stage='Final Estimator geometric RGB+IMU BA and DROID trajectory filling; before GS color refinement',
        prior_note='Identical cached Estimator/JDSA depths, MoGe normals, and DROID-W weights for both pose sources; '
                   'depths are coupled to Estimator geometry, not independent ground truth',
        checkpoint=slam.filterx.prior_report(),
        files={path.name: file_sha256(path) for path in sorted(out.iterdir()) if path.is_file()})
    (out/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(f'Exported {len(ids)} mapping inputs to {out}', flush=True)
