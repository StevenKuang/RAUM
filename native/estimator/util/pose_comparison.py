"""Pose disagreement after a proper Sim(3), without treating either input as GT."""
import numpy as np


def validate_poses(poses):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError('Expected finite N x 4 x 4 poses')
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid homogeneous transforms')
    rotations = poses[:, :3, :3]
    if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5):
        raise ValueError('Pose rotations must be orthogonal')
    if not np.allclose(np.linalg.det(rotations), 1, atol=1e-5):
        raise ValueError('Pose rotations must be proper')
    return poses


def align_sim3(source_w2c, target_w2c):
    """Umeyama alignment of camera centers; also rotate the camera orientations."""
    source = np.linalg.inv(validate_poses(source_w2c))
    target = np.linalg.inv(validate_poses(target_w2c))
    if len(source) != len(target) or len(source) < 3:
        raise ValueError('Need at least three matched cameras')
    x, y = source[:, :3, 3], target[:, :3, 3]
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x-xm, y-ym
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(x))
    if singular[0] < 1e-12 or singular[1]/singular[0] < 1e-6:
        raise ValueError('Camera-center alignment is degenerate (stationary or collinear motion)')
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vt)
    rotation = (u * signs) @ vt
    scale = float(np.sum(singular*signs)/np.mean(np.sum(xc**2, axis=1)))
    if scale <= 0:
        raise ValueError('Invalid alignment scale')
    translation = ym-scale*(rotation @ xm)
    aligned = source.copy()
    aligned[:, :3, :3] = rotation @ source[:, :3, :3]
    aligned[:, :3, 3] = scale*(x @ rotation.T)+translation
    return np.linalg.inv(aligned), dict(scale=scale, rotation=rotation.tolist(),
        translation=translation.tolist(), center_cross_covariance_singular_values=singular.tolist(),
        second_to_first_singular_ratio=float(singular[1]/singular[0]),
        target_center_rms_radius=float(np.sqrt(np.mean(np.sum(yc**2, axis=1)))))


def angles_deg(rotations):
    return np.rad2deg(np.arccos(np.clip((np.trace(rotations, axis1=-2, axis2=-1)-1)/2, -1, 1)))


def apply_sim3(w2c, transform):
    cameras = np.linalg.inv(validate_poses(w2c))
    rotation = np.asarray(transform['rotation'])
    cameras[:, :3, :3] = rotation @ cameras[:, :3, :3]
    cameras[:, :3, 3] = transform['scale']*(cameras[:, :3, 3] @ rotation.T)+transform['translation']
    return np.linalg.inv(cameras)


def align_sim3_trimmed(source_w2c, target_w2c, keep_fraction=.9):
    """Least-trimmed alignment only; retain ALL cameras for mapping and metrics.

    A failed SfM camera can otherwise collapse the least-squares scale for the
    entire sequence. The 90% fit is an explicit sensitivity check, not GT-based
    deletion of difficult input frames.
    """
    if not 0.5 <= keep_fraction <= 1:
        raise ValueError('Alignment keep fraction must be in [0.5, 1]')
    target = np.linalg.inv(validate_poses(target_w2c))
    aligned, transform = align_sim3(source_w2c, target_w2c)
    count = max(3, int(np.ceil(len(target)*keep_fraction)))
    # Multiple deterministic starts avoid a high-leverage failed camera being
    # fitted by collapsing the scale, which an all-camera initialization can do.
    def score(candidate):
        squared = np.sum((np.linalg.inv(candidate)[:, :3, 3]-target[:, :3, 3])**2, axis=1)
        return np.sort(squared)[:count].mean()
    best_score = score(aligned)
    rng = np.random.default_rng(0)
    for _ in range(64):
        sample = rng.choice(len(target), min(6, len(target)), replace=False)
        try:
            _, candidate_transform = align_sim3(np.asarray(source_w2c)[sample], np.asarray(target_w2c)[sample])
        except ValueError:
            continue  # A sampled near-line is not a valid Sim(3) hypothesis.
        candidate = apply_sim3(source_w2c, candidate_transform)
        candidate_score = score(candidate)
        if candidate_score < best_score:
            aligned, transform, best_score = candidate, candidate_transform, candidate_score
    previous = None
    for _ in range(30):
        centers = np.linalg.inv(aligned)[:, :3, 3]
        residual = np.linalg.norm(centers-target[:, :3, 3], axis=1)
        indices = np.sort(np.argsort(residual)[:count])
        if previous is not None and np.array_equal(previous, indices):
            break
        _, transform = align_sim3(np.asarray(source_w2c)[indices], np.asarray(target_w2c)[indices])
        aligned = apply_sim3(source_w2c, transform)
        previous = indices
    transform.update(method='90-percent least-trimmed camera-center Sim3' if keep_fraction == .9
                      else 'least-trimmed camera-center Sim3',
                      keep_fraction=keep_fraction, fit_positions=indices.tolist())
    return aligned, transform


def stats(values):
    values = np.asarray(values)
    if not len(values):
        return None
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                rmse=float(np.sqrt(np.mean(values**2))), p95=float(np.percentile(values, 95)),
                maximum=float(values.max()), count=len(values))


def disagreement(source_w2c, target_w2c, frame_ids):
    source = np.linalg.inv(validate_poses(source_w2c))
    target = np.linalg.inv(validate_poses(target_w2c))
    ids = list(map(int, frame_ids))
    if len(set(ids)) != len(ids) or len(source) != len(target) or len(ids) != len(source):
        raise ValueError('Matched frame IDs must be unique and match poses')
    position = np.linalg.norm(source[:, :3, 3]-target[:, :3, 3], axis=1)
    orientation = angles_deg(source[:, :3, :3].transpose(0, 2, 1) @ target[:, :3, :3])
    relative = {}
    lookup = {index: position for position, index in enumerate(ids)}
    for lag in (1, 30):
        pairs = [(position, lookup[index+lag]) for position, index in enumerate(ids) if index+lag in lookup]
        if not pairs:
            continue
        a, b = np.asarray(pairs).T
        source_relative = np.linalg.inv(source[a]) @ source[b]
        target_relative = np.linalg.inv(target[a]) @ target[b]
        delta = np.linalg.inv(target_relative) @ source_relative
        relative[str(lag)] = dict(translation=stats(np.linalg.norm(delta[:, :3, 3], axis=1)),
                                  rotation_deg=stats(angles_deg(delta[:, :3, :3])))
    return dict(center_distance=stats(position), orientation_deg=stats(orientation),
        relative_pose_by_frame_gap=relative,
        frames=[dict(frame_id=index, center_distance=float(pos), orientation_deg=float(rot))
                for index, pos, rot in zip(ids, position, orientation)])
