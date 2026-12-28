"""Bounded operational refusal memory; never geometric occupancy evidence."""
import json
import numpy as np

TTL_S, TARGET_M, START_M, MAX_RECORDS = 15., .4, .5, 256


def _pose(value):
    try:
        pose = np.asarray(value, dtype=float)
        if (pose.shape == (4, 4) and np.isfinite(pose).all()
                and np.allclose(pose[3], [0, 0, 0, 1])
                and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
                and np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)):
            return pose
    except (TypeError, ValueError):
        pass
    return None


def make_basis(episode_id, estimator_instance_id, estimator_gauge_generation, gravity_transform):
    gravity = _pose(gravity_transform)
    if (not isinstance(episode_id, str) or not episode_id or not isinstance(estimator_instance_id, str)
            or not estimator_instance_id or type(estimator_gauge_generation) is not int
            or estimator_gauge_generation < 0 or gravity is None):
        return None
    return (episode_id, estimator_instance_id, estimator_gauge_generation,
            json.dumps(gravity.tolist(), separators=(',', ':'), allow_nan=False))


def _basis(value):
    if not isinstance(value, (tuple, list)) or len(value) != 4 or not isinstance(value[3], str):
        return None
    try:
        canonical = make_basis(value[0], value[1], value[2], json.loads(value[3]))
        return canonical if canonical is not None and tuple(value) == canonical else None
    except (TypeError, ValueError):
        return None


def _time(value):
    return type(value) in (int, float) and np.isfinite(value) and value >= 0


def make_refusal_record(basis, start_pose, target_pose, source_ref, dependency_identity, time_s):
    start, target = _pose(start_pose), _pose(target_pose)
    basis = _basis(basis)
    if (basis is None or start is None or target is None or not _time(time_s) or not isinstance(source_ref, dict)
            or not source_ref.get('anchor_id') or not isinstance(dependency_identity, (tuple, list))
            or not dependency_identity):
        return None
    try:
        return json.dumps(dict(basis=basis, start_pose=start.tolist(), target_pose=target.tolist(),
            source_ref=source_ref, dependency_identity=dependency_identity, time_s=time_s),
            sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError):
        return None


def filter_refused_goals(candidates, committed, records, basis, current_pose, now_s):
    current = _pose(current_pose)
    basis = _basis(basis)
    active = []
    if basis is not None and current is not None and _time(now_s):
        for blob in tuple(records)[-MAX_RECORDS:]:
            try:
                row = json.loads(blob)
                start, target = _pose(row['start_pose']), _pose(row['target_pose'])
                if (_basis(row['basis']) == basis and start is not None and target is not None
                        and _time(row['time_s']) and 0 <= now_s-row['time_s'] < TTL_S
                        and np.linalg.norm(current[:3, 3]-start[:3, 3]) <= START_M):
                    active.append(row)
            except (TypeError, ValueError, KeyError, IndexError):
                continue  # Invalid identity is never spatial evidence.
    def blocked(goal):
        target = _pose(goal.get('target_pose_c2w_cv'))
        return target is not None and any(np.linalg.norm(target[:3, 3]-np.asarray(r['target_pose'])[:3, 3]) <= TARGET_M for r in active)
    kept = [g for g in candidates if not blocked(g)]
    committed_blocked = committed is not None and blocked(committed)
    receipt = dict(active=len(active), withheld=len(candidates)-len(kept),
        committed_withheld=bool(committed_blocked),
        reason='missing_basis_or_pose' if basis is None or current is None else
               'recent_refusal_withheld' if len(kept)!=len(candidates) or committed_blocked else 'no_matching_refusal')
    return kept, None if committed_blocked else committed, receipt
