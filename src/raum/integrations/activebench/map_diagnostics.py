"""CPU viewer of authenticated native Gaussian publications, independent of planning."""
from pathlib import Path
import math

import numpy as np

from activebench.ros_observer import LedgerObserver, checked_json
from raum.perception.joint_state import JointStateStore
from raum.perception.joint_client import SHARED_MEMORY_ROOT
from raum.planning.evidence import gravity_alignment, validate_se3
from raum.planning.gaussian_surface import aligned_surface


MAX_GAUSSIANS = 50000


def _time(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid native display timestamp')
    return float(value)


def _members(refs, name, inventory):
    values = refs.get(name, ())
    if (not isinstance(values, (list, tuple)) or any(type(x) is not int for x in values)
            or len(set(values)) != len(values) or not set(values) <= inventory):
        raise ValueError('invalid Gaussian keyframe membership: '+name)
    return set(values)


class NativeMapReader:
    """Read only eligible online publications; never instantiate an estimator or map."""
    def __init__(self, episode_dir):
        self.episode = Path(episode_dir).resolve()
        self.observer = LedgerObserver(self.episode, estimate_decoder=self._decode)
        self._store = self._store_identity = self._native_key = None
        self._native = self._snapshot = None
        self._error = None
        self._generation = 0
        self._publication_key = None

    def read_publication(self, publication, *, epoch_monotonic_s=None, episode_id=None):
        """Decode the viewer's existing ledger pin without tailing either log again."""
        if publication is None:
            self._snapshot = self._publication_key = None
            return None
        key = (epoch_monotonic_s, episode_id, publication['state_ref']['revision'], publication['payload_sha256'])
        if key == self._publication_key:
            return self._snapshot
        self._publication_key = None
        self._decode(publication, episode_root=self.episode,
                     epoch_monotonic_s=epoch_monotonic_s, episode_id=episode_id)
        self._publication_key = key
        return self._snapshot

    def poll(self):
        self._error = None
        previous_errors = self.observer.error_count
        self.observer.poll()
        if self.observer.generation != self._generation:
            self._generation = self.observer.generation
            # A decoder for the new epoch may already have installed its snapshot.
            if self._snapshot is not None and self._snapshot['epoch_monotonic_s'] != self.observer.epoch:
                self._snapshot = None
        if self._error is not None:
            raise ValueError('native diagnostic publication rejected: '+str(self._error)) from self._error
        if self.observer.error_count > previous_errors:
            self._snapshot = None
            raise ValueError('native diagnostic ledger rejected: '+self.observer.errors[-1])
        return self._snapshot

    def _decode(self, publication, *, episode_root, epoch_monotonic_s=None, episode_id=None):
        self._publication_key = None
        self._snapshot = None  # Invalid/new unavailable publications cannot retain an old visible state.
        try:
            return self._decode_checked(publication, episode_root, epoch_monotonic_s, episode_id)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self._error = error
            raise

    def _decode_checked(self, publication, root, epoch, expected_episode):
        reference = publication['state_ref']
        body = checked_json(reference['payload_ref'], root, publication['payload_sha256'])
        identity, host_revision = body['episode_id'], reference['revision']
        if (body.get('schema') != 'activebench_current_pose_composite_v1'
                or body.get('host_revision') != host_revision or expected_episode not in (None, identity)):
            raise ValueError('composite identity mismatch')
        received = body['received_context']
        native_epoch = _time(received['epoch_monotonic_s'])
        if epoch is not None and native_epoch != epoch:
            raise ValueError('composite runtime epoch mismatch')
        # shared_memory_v1 publications live in RAM under their own joint-state root.
        manifest_path = Path(body['native_manifest_path'])
        shared = manifest_path.is_relative_to(SHARED_MEMORY_ROOT)
        native_root = manifest_path.parents[1] if shared else root
        metadata = checked_json(body['native_manifest_path'], native_root, body['native_manifest_sha256'], limit=16*1024**2)
        if metadata['episode_id'] != identity:
            raise ValueError('native cross-episode identity')
        policy = metadata.get('depth_validity_policy', 'strict_positive_v1')
        store_identity = (identity, native_epoch, policy)
        if store_identity != self._store_identity:
            self._store = JointStateStore(native_root, identity, gaussian_surface=True,
                depth_validity_policy=policy, content_audit_policy='shared_memory_v1' if shared else 'content_once')
            self._store_identity = store_identity
            self._native_key = self._native = None
        key = (metadata['revision'], body['native_manifest_sha256'])
        if self._native_key != key:
            snapshot = self._store.load(body['native_manifest_path'], body['native_manifest_sha256'])
            if self._native_key is not None and snapshot.revision < self._native_key[0]:
                raise ValueError('native display revision regressed')
            self._native = self._geometry(snapshot)
            self._native_key = key
        native = self._native
        decoded = dict(episode_id=identity, revision=host_revision, estimate=None,
                       status='native Gaussian diagnostics; independent estimated gauge')
        if native is None:
            decoded['status'] = 'unavailable: no completed metric native Gaussian surface'
            return decoded
        pose_context = body['pose_context']
        if (pose_context.get('native_revision') != metadata['revision']
                or pose_context.get('native_manifest_sha256') != body['native_manifest_sha256']
                or pose_context.get('geometry_signature') != native['geometry_signature']):
            raise ValueError('host pose does not belong to native snapshot')
        if (metadata.get('finite_state_status') is not True or metadata.get('metric_initialized') is not True
                or pose_context.get('kind') not in ('retained_native', 'imu_prediction', 'frontend_native')
                or pose_context.get('native_current_pose_kind') not in ('retained_current', 'retained_stale')):
            decoded['status'] = 'unavailable: not finite metric-initialized retained native pose'
            return decoded
        pose = validate_se3(pose_context['T_world_camera'])
        stamp = _time(pose_context['time_s'])
        if stamp > _time(reference['source_watermark_s']):
            raise ValueError('noncausal host pose timestamp')
        current = native['gravity_transform'] @ pose
        available = _time(publication.get('host_available_monotonic_s', reference['published_monotonic_s']))
        empty = np.empty((0, 3), dtype=np.float32)
        self._snapshot = dict(frame_id='map_est_gravity', episode_id=identity,
            epoch_monotonic_s=native_epoch, native_revision=metadata['revision'],
            host_pose_revision=host_revision, capture_sequence=host_revision,
            source_time_s=stamp, geometry_time_s=native['geometry_time_s'], host_pose_time_s=stamp,
            captured_monotonic_s=native['captured_monotonic_s'], available_monotonic_s=available,
            current_pose=current, voxel_size=np.ones(3),
            arrays=dict(occupied_xyz=empty, free_xyz=empty, ambiguous_xyz=empty,
                        surface_xyz=native['diagnostics']['centers'], current_cell_xyz=empty),
            diagnostics=native['diagnostics'], counts=dict(surface=native['diagnostics']['gaussian_count']),
            displayed_counts=dict(surface=len(native['diagnostics']['centers'])),
            capture_mode='native_gaussian_publication', display_scope='native_gaussian_diagnostics',
            navigation_available=False,
            source_provenance=dict(native_manifest_path=body['native_manifest_path'],
                native_manifest_sha256=body['native_manifest_sha256'],
                host_manifest_path=reference['payload_ref'], host_manifest_sha256=publication['payload_sha256']))
        return decoded

    def _geometry(self, snapshot):
        metadata = snapshot.metadata
        if not metadata['metric_initialized'] or snapshot.gaussian_surface is None:
            return None
        transform = gravity_alignment(metadata['estimated_gravity_direction'])
        surface = snapshot.gaussian_surface
        count = len(surface['centers'])
        step = max(1, math.ceil(count/MAX_GAUSSIANS))
        rows = np.arange(0, count, step, dtype=np.int64)[:MAX_GAUSSIANS]
        sampled = aligned_surface({name: array[rows] for name, array in surface.items()
                                   if name != 'source_poses_w2c'}, transform)
        refs = metadata['gaussian_surface']['metadata']
        inventory = {record['source_index'] for record in snapshot.keyframes}
        training = _members(refs, 'training_source_indices', inventory)
        supervision = _members(refs, 'supervision_source_indices', inventory)
        keyframes = []
        for record in snapshot.keyframes:
            sid, index = record['source_id'], record['source_index']
            keyframes.append(dict(source_id=sid, source_index=index, time_s=float(record['time_s']),
                pose=transform @ snapshot.component(sid, 'pose_c2w_cv'),
                intrinsics=snapshot.component(sid, 'intrinsics_px'), image_size=list(record['image_size']),
                training=index in training, supervision=index in supervision))
        selected = None
        candidates = [frame for frame in keyframes if frame['training']]
        if candidates:
            frame = max(candidates, key=lambda frame: (frame['time_s'], frame['source_index']))
            sid = frame['source_id']
            record = next(record for record in snapshot.keyframes if record['source_id'] == sid)
            selected = dict(frame, selection='latest_training', native_revision=snapshot.revision,
                rgb=snapshot.component(sid, 'prepared_rgb'), static_weight=snapshot.component(sid, 'static_weight'),
                uncertainty_observed=record['uncertainty_observed'],
                component_provenance={name: dict(record['components'][name]) for name in ('prepared_rgb', 'static_weight')},
                reliability_semantics='feature consistency reliability; unobserved is unknown, not dynamic probability')
        diagnostics = dict(sampled, keyframes=keyframes, selected_keyframe=selected,
            gaussian_count=count, total_count=count, displayed_gaussian_count=len(rows),
            estimator_instance_id=metadata['estimator_instance_id'],
            estimator_gauge_generation=metadata['estimator_gauge_generation'],
            surface_revision=refs['surface_revision'], source_manifest_sha256=snapshot.manifest_sha256,
            gravity_transform=transform,
            sampling=dict(method='uniform_stride_source_rows', stride=step, total=count,
                          displayed=len(rows), row_indices=rows),
            renderability=dict(available=False, reason='no completed query attached; no query/render launched'))
        return dict(diagnostics=diagnostics, gravity_transform=transform,
            geometry_signature=snapshot.geometry_signature,
            geometry_time_s=max(float(value) for value in refs['source_times_s']),
            captured_monotonic_s=_time(refs['snapshot_completed_monotonic_s']))
