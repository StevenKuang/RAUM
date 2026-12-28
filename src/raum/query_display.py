"""Bounded CPU snapshots of an already completed, view-dependent room query.

No renderer, estimator or device transfer belongs in this observer. Catalog
arrays are already CPU arrays. Query rows join global map indices before the
same deterministic subset is exported for every field.
"""
from io import BytesIO
from pathlib import Path
from collections import deque
import os
import stat
import threading
import time
import uuid
import zipfile

import numpy as np

from raum.map_display import (
    FRAME, MAX_SOURCE, _digest, _integer, _json, _parse, _se3,
    _sha, _time,
)

SCHEMA = 'raum_query_display_v1'
MAX_POINTS = 50000
MAX_SOURCE_POINTS = 2000000
MAX_PAYLOAD = MAX_POINTS * 44 + 16384
MAX_JSON = 1024 * 1024  # bounded 48-row catalog with unchanged action dictionaries
MAX_CANDIDATES = 48
MAX_ACTION_BYTES = 16384
DEBUG_QUEUE_CAPACITY = 256
DTYPES = dict(map_points='<f4', point_index='<i8', q='<f4', q_known='|b1',
              query='<f4', query_known='|b1', geometric_deficit='<f4', geometry_known='|b1')


class _DebugQueueFull(RuntimeError):
    """A rejected packet whose history gap has already been counted."""


def _owned(value, dtype):
    value = np.asarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=dtype).reshape(value.shape)


def _array(value):
    # Refuse device objects rather than silently adding a CPU/device transfer.
    if not isinstance(value, np.ndarray):
        raise ValueError('query display requires existing CPU numpy arrays')
    return value


def _reference(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError('missing query display reference')
    path = Path(value)
    path = path if path.is_absolute() else root / path
    if '..' in path.parts or not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError('query display reference escaped root or used symlink')
    return path


def _read_regular(path, maximum):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError('query display requires regular owned files')
        if info.st_size > maximum:
            raise ValueError('query display file exceeds size bound')
        with os.fdopen(descriptor, 'rb', closefd=False) as stream:
            blob = stream.read(maximum + 1)
        if len(blob) > maximum:
            raise ValueError('query display file exceeds size bound')
        return blob
    finally:
        os.close(descriptor)


def _surface(metadata):
    surface = metadata.get('gaussian_surface') or {}
    details = surface.get('metadata') or {}
    return details.get('surface_revision'), surface.get('sha256')


def _candidate(row, row_id, *, validate=True):
    """Copy actual fields; expensive pose/action checks stay off the owner path."""
    result = dict(row_id=row_id, position_id=row['position_id'],
        target_pose_c2w_cv=row['target_pose_c2w_cv'],
        feasible=row['feasible'], rejection=row['rejection'],
        priority_class=row['priority_class'], gain=row['gain'])
    if validate:
        _integer(row_id)
        _integer(row['position_id'])
        result['target_pose_c2w_cv'] = _se3(row['target_pose_c2w_cv']).tolist()
    if type(result['feasible']) is not bool:
        raise ValueError('candidate feasibility must be explicit boolean')
    if (result['rejection'] is not None
            and (not isinstance(result['rejection'], str) or len(result['rejection']) > 1024)):
        raise ValueError('invalid candidate rejection')
    if not isinstance(result['priority_class'], str) or not 0 < len(result['priority_class']) <= 128:
        raise ValueError('invalid candidate priority class')
    if 'heading_id' in row:
        result['heading_id'] = _integer(row['heading_id']) if validate else row['heading_id']
    for name in ('gain', 'E', 'G', 'QG'):
        if name in row:
            value = row[name]
            if validate and (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)):
                raise ValueError('candidate score must be finite')
            result[name] = value
    if 'action' in row:
        action = row['action']
        if action is not None:
            if not isinstance(action, dict) or len(_json(action)) > MAX_ACTION_BYTES:
                raise ValueError('candidate action exceeds bounded dictionary contract')
            if validate:
                from raum.ports.api import AgentAction
                AgentAction.from_dict(action)  # retain the original dictionary below
        result['action'] = action
    # The final manifest serialization owns all selected metadata in one copy.
    return result


def _candidates(catalog, metadata):
    committed = catalog.get('catalog_transaction_committed')
    admitted = (catalog.get('qualification') or {}).get('admitted')
    if committed is not None and type(committed) is not bool:
        raise ValueError('catalog commitment must be explicit boolean')
    if admitted is not None and type(admitted) is not bool:
        raise ValueError('catalog qualification must be explicit boolean')
    result = dict(candidate_rows=[], candidates_available=False,
                  catalog_committed=committed, qualification_admitted=admitted)
    rows = catalog.get('rows')
    if not isinstance(rows, list) or len(rows) > MAX_CANDIDATES:
        result['candidates_reason'] = 'catalog_rows_missing_or_exceed_48'
        return result
    required = {'position_id', 'target_pose_c2w_cv', 'feasible', 'rejection', 'priority_class', 'gain'}
    if any(not isinstance(row, dict) or not required <= row.keys() for row in rows):
        result['candidates_reason'] = 'catalog_rows_incomplete'
        return result
    if metadata.get('estimator_instance_id') is None or metadata.get('estimator_gauge_generation') is None:
        result['candidates_reason'] = 'native_estimator_identity_unavailable'
        return result
    # New owner work is only <=48 small metadata selections and one JSON copy. Existing
    # native query arrays are reused; no candidate pose algebra/action parsing.
    result.update(candidate_rows=[_candidate(row, index, validate=False) for index, row in enumerate(rows)],
        candidates_available=True, candidates_reason=_candidate_reason(committed, admitted, rows))
    return result


def _candidate_reason(committed, admitted, rows):
    if committed is False or admitted is False:
        return 'completed_catalog_not_admitted'
    if committed is True and admitted is True:
        return 'completed_actual_catalog' if rows else 'completed_empty_catalog'
    return 'completed_catalog_commitment_unknown'


def _authority_deadline(epoch, source_time, request_deadline, submitted):
    # Without the original request deadline there is no asserted authority.
    if request_deadline is None:
        return None
    limits = [_time(request_deadline), epoch + source_time + 2.]
    if submitted is not None:
        limits.append(_time(submitted) + 2.)
    return min(limits)


def _validate_candidates(manifest, source):
    for name in ('estimator_instance_id', 'estimator_gauge_generation'):
        value = manifest.get(name)
        if name in manifest and value != source.get(name):
            raise ValueError('candidate estimator identity differs from native source')
        if value is not None:
            if name == 'estimator_instance_id':
                if not isinstance(value, str) or not 0 < len(value) <= 512:
                    raise ValueError('invalid candidate estimator instance')
            else:
                _integer(value)
        manifest[name] = value
    if 'candidates_available' not in manifest:
        manifest.update(candidate_rows=[], candidates_available=False,
            candidates_reason='legacy_manifest_without_candidates',
            catalog_committed=None, qualification_admitted=None,
            authority_deadline_monotonic_s=None)
        return
    available, rows = manifest['candidates_available'], manifest.get('candidate_rows')
    reason = manifest.get('candidates_reason')
    if (type(available) is not bool or not isinstance(rows, list) or len(rows) > MAX_CANDIDATES
            or not isinstance(reason, str) or not 0 < len(reason) <= 256):
        raise ValueError('invalid bounded candidate metadata')
    for name in ('catalog_committed', 'qualification_admitted'):
        if manifest.get(name) is not None and type(manifest[name]) is not bool:
            raise ValueError('invalid candidate catalog commitment/qualification')
    if available:
        if manifest['estimator_instance_id'] is None or manifest['estimator_gauge_generation'] is None:
            raise ValueError('available candidates require native estimator identity')
        if reason != _candidate_reason(manifest.get('catalog_committed'), manifest.get('qualification_admitted'), rows):
            raise ValueError('candidate reason differs from catalog commitment/qualification')
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or _candidate(row, index) != row:
                raise ValueError('candidate row identity/fields mismatch')
        selected = manifest['selected_row']
        if selected is not None:
            if _integer(selected) >= len(rows):
                raise ValueError('selected candidate outside actual catalog')
            row = rows[selected]
            if (row['position_id'] != manifest['selected_position_id']
                    or row['target_pose_c2w_cv'] != manifest['selected_target_pose']):
                raise ValueError('selected candidate differs from query target')
    elif rows:
        raise ValueError('unavailable candidates must not include candidate rows')
    request_deadline = manifest.get('request_deadline_monotonic_s')
    submitted = manifest.get('request_submitted_monotonic_s')
    if submitted is not None:
        _time(submitted)
    expected = _authority_deadline(manifest['epoch_monotonic_s'], manifest['source_time_s'], request_deadline, submitted)
    if manifest.get('authority_deadline_monotonic_s') != expected:
        raise ValueError('candidate authority deadline differs from original request bounds')


def _capture(snapshot, evidence, catalog, arrays, request, *, episode_id, epoch, sequence):
    began = time.monotonic()
    native = getattr(snapshot, 'geometry_snapshot', snapshot)
    if native.episode_id != episode_id:
        raise ValueError('cross-episode query display capture')
    points = _array(arrays.get('map_points', np.empty((0, 3), dtype=np.float32)))
    if points.ndim != 2 or points.shape[1] != 3 or len(points) > MAX_SOURCE_POINTS:
        raise ValueError('invalid query display map inventory')
    total = len(points)
    indices = np.arange(0, total, max(1, (total + MAX_POINTS - 1) // MAX_POINTS), dtype=np.int64)
    sampled = points[indices]
    if not np.isfinite(sampled).all():
        raise ValueError('nonfinite query display map points')
    count = len(indices)
    values = dict(map_points=_owned(sampled, '<f4'), point_index=_owned(indices, '<i8'))
    reliability = 'q' in arrays and 'q_known' in arrays
    for field, mask in [('q', 'q_known'), ('query', 'query_known'),
                        ('geometric_deficit', 'geometry_known')]:
        values[field] = np.full(count, np.nan, dtype=np.float32)
        values[mask] = np.zeros(count, dtype=bool)
    if reliability:
        q, known = _array(arrays['q']), _array(arrays['q_known'])
        if q.shape != (total,) or known.shape != (total,) or known.dtype != np.bool_:
            raise ValueError('query display reliability shape/mask mismatch')
        sampled_q, sampled_known = q[indices], known[indices]
        if np.any(sampled_known & ~np.isfinite(sampled_q)):
            raise ValueError('nonfinite known reliability')
        values['q_known'][:] = sampled_known
        values['q'][sampled_known] = sampled_q[sampled_known]
    selected = catalog['room_choice']['selected_row']
    position = target = None
    available, reason = False, 'no_selected_target'
    goal_admission_only = (catalog.get('schema') == 'goal_action_split_admission_v1'
        and catalog.get('native_query_count') == 0)
    if selected is not None:
        row = catalog['rows'][_integer(selected)]
        position_id = _integer(row['position_id'])
        prefix = 'position_%02d_' % position_id
        target = _se3(row['target_pose_c2w_cv']).tolist()
        position = _se3(target)[:3, 3].tolist()
        if goal_admission_only:
            # This stage generated a route from a scored goal. It has no new
            # per-point panorama query; retain actual candidate/selection data
            # without inventing query pixels or rerunning the slow renderer.
            ids = np.empty(0, dtype=np.int64)
            query, valid = np.empty(0), np.empty(0, dtype=bool)
        else:
            ids = _array(arrays[prefix + 'point_index'])
            query, valid = _array(arrays[prefix + 'recomposed_query']), _array(arrays[prefix + 'query_valid'])
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or query.shape != ids.shape or valid.shape != ids.shape or valid.dtype != np.bool_:
            raise ValueError('query display selected query association mismatch')
        if len(ids) > MAX_SOURCE_POINTS:
            raise ValueError('query display query inventory exceeds bound')
        deficit = arrays.get(prefix + 'geometric_deficit')
        geometry = arrays.get(prefix + 'geometry_known')
        if (deficit is None) != (geometry is None):
            raise ValueError('incomplete query display geometry masks')
        if deficit is not None:
            deficit, geometry = _array(deficit), _array(geometry)
            if deficit.shape != ids.shape or geometry.shape != ids.shape or geometry.dtype != np.bool_:
                raise ValueError('query display geometry shape/mask mismatch')
        matched = np.zeros(count, dtype=bool)
        # Bound temporary association arrays even when the original query is large.
        for start in range(0, len(ids), MAX_POINTS):
            stop = min(len(ids), start + MAX_POINTS)
            chunk = ids[start:stop]
            if np.any(chunk < 0) or np.any(chunk >= total):
                raise ValueError('query display point index outside global map')
            offsets = np.searchsorted(indices, chunk)
            inside = offsets < count
            joined = np.zeros(len(chunk), dtype=bool)
            joined[inside] = indices[offsets[inside]] == chunk[inside]
            source = np.flatnonzero(joined) + start
            dest = offsets[joined]
            if len(np.unique(dest)) != len(dest) or np.any(matched[dest]):
                raise ValueError('duplicate sampled query point index')
            matched[dest] = True
            mask = valid[source]
            if np.any(mask & ~np.isfinite(query[source])):
                raise ValueError('nonfinite valid recomposed query')
            values['query_known'][dest] = mask
            values['query'][dest[mask]] = query[source[mask]]
            if deficit is not None:
                mask = geometry[source] & np.isfinite(deficit[source])
                values['geometry_known'][dest] = mask
                values['geometric_deficit'][dest[mask]] = deficit[source[mask]]
        available, reason = (False, 'goal_admission_without_new_point_query') if goal_admission_only else (True, 'completed_selected_position_query')
    for name, dtype in DTYPES.items():
        values[name] = _owned(values[name], dtype)
    surface_revision, surface_identity = _surface(native.metadata)
    manifest = dict(schema=SCHEMA, frame_id=FRAME, episode_id=episode_id,
        epoch_monotonic_s=epoch, capture_sequence=sequence,
        native_revision=_integer(int(native.revision)),
        native_manifest_sha256=_digest(native.manifest_sha256),
        native_manifest_path=str(Path(native.manifest_path).absolute()),
        geometry_signature=_digest(native.geometry_signature),
        surface_revision=surface_revision, surface_identity=surface_identity,
        gravity_transform=_se3(evidence.gravity_transform).tolist(),
        source_time_s=_time(request['reference_time_s']),
        native_source_time_s=_time(native.metadata['current_pose_time_s']),
        query_position=position, selected_target_pose=target,
        query_view_kind=('goal_admission_only' if goal_admission_only else 'selected_target') if selected is not None else None,
        query_position_id=None if selected is None else position_id,
        selected_position_id=None if selected is None else position_id,
        selected_row=selected, request_id=request.get('request_id'),
        available=available, reason=reason, reliability_available=reliability,
        total_points=total, sampled_points=count,
        sampling='deterministic_global_stride; query point_index join to same global subset',
        unknown_semantics='NaN and false; geometry_known additionally requires finite native deficit',
        capture_started_monotonic_s=began, capture_completed_monotonic_s=time.monotonic())
    manifest.update(_candidates(catalog, native.metadata),
        estimator_instance_id=native.metadata.get('estimator_instance_id'),
        estimator_gauge_generation=native.metadata.get('estimator_gauge_generation'),
        request_deadline_monotonic_s=request.get('deadline_monotonic_s'),
        request_submitted_monotonic_s=request.get('submitted_monotonic_s'),
        authority_deadline_monotonic_s=_authority_deadline(epoch, manifest['source_time_s'],
            request.get('deadline_monotonic_s'), request.get('submitted_monotonic_s')))
    return dict(manifest=_parse(_json(manifest)), arrays=values)


def _capture_evaluation(snapshot, evidence, poses, records, request, *, episode_id, epoch, sequence):
    """Copy only sampled rows of the first already completed CPU query."""
    poses = _array(poses)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(records) != len(poses):
        raise ValueError('completed query pose/record population mismatch')
    if not len(records):
        return None
    # Reuse identity metadata only: no synthetic dense map or global indices.
    capture = _capture(snapshot, evidence, dict(room_choice=dict(selected_row=None), rows=[]),
        {}, request, episode_id=episode_id, epoch=epoch, sequence=sequence)
    record = records[0]
    ids = _array(record['point_index'])
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids) > MAX_SOURCE_POINTS:
        raise ValueError('invalid completed query point inventory')
    stride = max(1, (len(ids) + MAX_POINTS - 1) // MAX_POINTS)
    sampled = slice(None, None, stride)
    fields = dict(point_index=('<i8', (len(ids),)), ray_history_direction=('<f4', (len(ids), 3)),
        distance=('<f4', (len(ids),)), query_valid=('|b1', (len(ids),)),
        recomposed_query=('<f4', (len(ids),)), geometric_deficit=('<f4', (len(ids),)),
        geometry_known=('|b1', (len(ids),)))
    owned = {}
    for name, (dtype, shape) in fields.items():
        value = _array(record[name])
        if value.shape != shape or dtype == '|b1' and value.dtype != np.bool_:
            raise ValueError('completed query field shape/mask mismatch: ' + name)
        owned[name] = _owned(value[sampled], dtype)
    native = getattr(snapshot, 'geometry_snapshot', snapshot)
    count = (native.metadata.get('gaussian_surface') or {}).get('metadata', {}).get('gaussian_count')
    basis = 'native_gaussian_count'
    if count is None:
        count = int(owned['point_index'].max()) + 1 if len(owned['point_index']) else 0
        basis = 'sampled_global_index_upper_bound'
    _integer(count, MAX_SOURCE_POINTS)
    manifest = capture['manifest']
    manifest.update(available=True, reason='completed_evaluated_position_query',
        query_view_kind='evaluated_unselected', query_position_id=0,
        query_position=_se3(poses[0])[:3, 3].tolist(),
        candidates_available=False, candidates_reason='evaluation_before_catalog', candidate_rows=[],
        catalog_committed=None, qualification_admitted=None,
        total_points=count, sampled_points=len(owned['point_index']), total_points_basis=basis,
        sampling='first actual evaluated position; deterministic query-row stride before CPU ownership copy',
        point_position_basis='query_position - point_to_camera_unit_ray * distance',
        capture_completed_monotonic_s=time.monotonic())
    return dict(manifest=_parse(_json(manifest)), evaluation=owned)


def _complete_evaluation(capture):
    """Background-only reconstruction in the recorded source gravity basis."""
    raw, manifest = capture['evaluation'], capture['manifest']
    ids, rays, distance = raw['point_index'], raw['ray_history_direction'], raw['distance']
    if (np.any(ids < 0) or np.any(ids >= manifest['total_points'])
            or not np.isfinite(rays).all() or not np.isfinite(distance).all() or np.any(distance < 0)
            or np.any(np.linalg.norm(rays, axis=1) > 1.0001)):
        raise ValueError('invalid completed query ray/distance/global point identity')
    order = np.argsort(ids)
    if np.any(np.diff(ids[order]) <= 0):
        raise ValueError('duplicate completed query global point index')
    count = len(ids)
    arrays = dict(map_points=np.asarray(manifest['query_position']) - rays * distance[:, None], point_index=ids,
        q=np.full(count, np.nan, dtype=np.float32), q_known=np.zeros(count, dtype=bool))
    for field, source, mask, raw_mask in [('query', 'recomposed_query', 'query_known', 'query_valid'),
            ('geometric_deficit', 'geometric_deficit', 'geometry_known', 'geometry_known')]:
        valid = raw[raw_mask]
        if field == 'query' and np.any(valid & ~np.isfinite(raw[source])):
            raise ValueError('nonfinite valid completed query score')
        known = valid & np.isfinite(raw[source])
        arrays[field] = np.where(known, raw[source], np.nan)
        arrays[mask] = known
    arrays = {name: _owned(arrays[name][order], dtype) for name, dtype in DTYPES.items()}
    if not np.isfinite(arrays['map_points']).all():
        raise ValueError('nonfinite reconstructed query points')
    return dict(manifest=manifest, arrays=arrays)


def _validate_source(manifest, root):
    source_blob = _read_regular(_reference(root, manifest['native_manifest_path']), MAX_SOURCE)
    if _sha(source_blob) != _digest(manifest['native_manifest_sha256']):
        raise ValueError('query display native manifest SHA256 mismatch')
    source = _parse(source_blob)
    if (source.get('episode_id') != manifest['episode_id'] or source.get('revision') != manifest['native_revision']
            or source.get('schema') not in ('raum_joint_components_v1', 'raum_joint_components_v2')
            or source.get('finite_state_status') is not True or source.get('metric_initialized') is not True
            or source.get('estimator_world_gauge') != 'native_estimated_world_no_GT_orientation'
            or source.get('current_pose_time_s') != manifest['native_source_time_s']
            or _surface(source) != (manifest['surface_revision'], manifest['surface_identity'])):
        raise ValueError('query display native source identity mismatch')
    from raum.planning.evidence import gravity_alignment
    if not np.allclose(_se3(manifest['gravity_transform']), gravity_alignment(source['estimated_gravity_direction']), atol=1e-6, rtol=0.):
        raise ValueError('query display gravity transform mismatch')
    _validate_candidates(manifest, source)
    return source


class QueryDisplayWriter:
    """Bounded latest-only preview, or explicit FIFO debug history retention."""
    def __init__(self, method_root, *, episode_id, epoch_monotonic_s, retain_all=False):
        if type(retain_all) is not bool:
            raise ValueError('retain_all must be a boolean')
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError('missing query display episode')
        self.root = Path(method_root).resolve() / 'query_display'
        self.root.mkdir(parents=True, exist_ok=False)
        self.episode_id, self.epoch = episode_id, _time(epoch_monotonic_s)
        self.condition = threading.Condition()
        self.retain_all = retain_all
        self.queue = deque()
        self.pending = None
        self.stopping = False
        self.sequence = self.published = self.dropped = 0
        self.accepted = self.errors = self.capture_errors = self.queue_overflows = 0
        self.last_error = None
        self._files = []
        self._catalog_files = []
        self._measurement_files = None
        self.thread = threading.Thread(target=self._run, name='query-display-writer', daemon=not retain_all)
        self.thread.start()

    def capture(self, snapshot, evidence, catalog, arrays, request):
        return self._capture_guard(self._capture_checked, snapshot, evidence, catalog, arrays, request)

    def _capture_guard(self, operation, *args):
        try:
            return operation(*args)
        except _DebugQueueFull:
            raise
        except Exception as error:
            with self.condition:
                self.capture_errors += 1
                self.errors += 1
                self.last_error = '%s: %s' % (type(error).__name__, error)
            raise

    def _capture_checked(self, snapshot, evidence, catalog, arrays, request):
        with self.condition:
            if self.stopping:
                self.dropped += 1
                return False
            self.sequence += 1
            sequence = self.sequence
        capture = _capture(snapshot, evidence, catalog, arrays, request,
            episode_id=self.episode_id, epoch=self.epoch, sequence=sequence)
        return self._submit(capture)

    def capture_evaluation(self, snapshot, evidence, poses, records, request):
        return self._capture_guard(self._capture_evaluation_checked, snapshot, evidence, poses, records, request)

    def _capture_evaluation_checked(self, snapshot, evidence, poses, records, request):
        with self.condition:
            if self.stopping:
                self.dropped += 1
                return False
            self.sequence += 1
            sequence = self.sequence
        capture = _capture_evaluation(snapshot, evidence, poses, records, request,
            episode_id=self.episode_id, epoch=self.epoch, sequence=sequence)
        return False if capture is None else self._submit(capture)

    def _submit(self, capture):
        with self.condition:
            if self.stopping:
                self.dropped += 1
                return False
            if self.retain_all:
                if len(self.queue) >= DEBUG_QUEUE_CAPACITY:
                    self.queue_overflows += 1
                    self.dropped += 1
                    self.errors += 1
                    self.last_error = 'debug query history FIFO full; capture rejected'
                    raise _DebugQueueFull(self.last_error)
                self.queue.append(capture)
                self.accepted += 1
                self.condition.notify()
                return True
            if self.pending is not None:
                self.dropped += 1
                previous = self.pending if self.pending['manifest']['available'] else self.pending.get('renderability_capture')
                if not capture['manifest']['available'] and previous is not None:
                    # One pending packet retains one bounded completed measurement
                    # while a later catalog with no query replaces its main item.
                    capture['renderability_capture'] = previous
            self.pending = capture
            self.accepted += 1
            self.condition.notify()
        return True

    @staticmethod
    def _atomic(path, blob):
        temporary = path.with_name(path.name + '.tmp')
        try:
            with temporary.open('xb') as stream:
                stream.write(blob)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _write(self, capture):
        if capture.get('renderability_capture') is not None:
            self._write(capture['renderability_capture'])
        evaluation = 'evaluation' in capture
        if evaluation:
            capture = _complete_evaluation(capture)
        manifest = dict(capture['manifest'])
        _validate_source(manifest, self.root.parent.parent)
        buffer = BytesIO()
        np.savez(buffer, **capture['arrays'])
        payload = buffer.getvalue()
        if len(payload) > MAX_PAYLOAD:
            raise ValueError('query display payload exceeds bound')
        stem = 'query-%08d-%s' % (manifest['capture_sequence'], uuid.uuid4().hex)
        payload_path, manifest_path = self.root / (stem + '.npz'), self.root / (stem + '.json')
        keep = False
        try:
            self._atomic(payload_path, payload)
            manifest.update(payload=dict(path=str(payload_path), sha256=_sha(payload), bytes=len(payload)),
                            payload_ready_monotonic_s=time.monotonic())
            blob = _json(manifest)
            if len(blob) > MAX_JSON:
                raise ValueError('query display manifest exceeds bound')
            self._atomic(manifest_path, blob)
            pointer = _json(dict(schema=SCHEMA, episode_id=self.episode_id,
                capture_sequence=manifest['capture_sequence'], manifest_path=str(manifest_path),
                manifest_sha256=_sha(blob)))
            pointer_temporary = self.root / (stem + '.pointer.tmp')
            try:
                with pointer_temporary.open('xb') as stream:
                    stream.write(pointer)
                    stream.flush()
                    os.fsync(stream.fileno())
                # Admission/close never wait for payload writes or fsync.
                with self.condition:
                    if self.stopping and not self.retain_all:
                        self.dropped += 1
                        return
                    primary = 'latest_renderability.json' if evaluation else 'latest.json'
                    os.replace(pointer_temporary, self.root / primary)
                    self.published += 1
                    keep = True
            finally:
                pointer_temporary.unlink(missing_ok=True)
            files = (payload_path, manifest_path)
            if not evaluation:
                self._catalog_files.append(files)
                self._catalog_files = self._catalog_files[-2:]
            if manifest['available']:
                measurement_published = evaluation
                if not evaluation:
                    self._atomic(self.root / (stem + '.measurement.tmp'), pointer)
                    with self.condition:
                        if not self.stopping or self.retain_all:
                            os.replace(self.root / (stem + '.measurement.tmp'), self.root / 'latest_renderability.json')
                            measurement_published = True
                    (self.root / (stem + '.measurement.tmp')).unlink(missing_ok=True)
                if measurement_published:
                    self._measurement_files = files
            if self.retain_all:
                return  # Every successfully committed immutable bundle survives.
            self._files.append(files)
            retained = set(self._catalog_files)
            if self._measurement_files is not None:
                retained.add(self._measurement_files)
            for old in list(self._files):
                if old not in retained:
                    for path in old:
                        path.unlink(missing_ok=True)
                    self._files.remove(old)
        finally:
            if not keep:
                payload_path.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or self.pending is not None or self.queue)
                if self.stopping and not (self.retain_all and self.queue):
                    return
                if self.retain_all:
                    capture = self.queue.popleft()
                else:
                    capture, self.pending = self.pending, None
            try:
                self._write(capture)
            except Exception as error:
                with self.condition:
                    self.errors += 1
                    self.last_error = '%s: %s' % (type(error).__name__, error)
            finally:
                del capture

    def stop_admission(self):
        with self.condition:
            self.stopping = True
            if self.pending is not None and not self.retain_all:
                self.dropped += 1
            self.pending = None
            self.condition.notify()

    def close(self, deadline_monotonic_s=None):
        self.stop_admission()
        deadline = time.monotonic() + 2. if deadline_monotonic_s is None else _time(deadline_monotonic_s)
        self.thread.join(timeout=max(0., deadline - time.monotonic()))
        return dict(clean_exit=not self.thread.is_alive(), writer_alive=self.thread.is_alive(),
                    published=self.published, dropped=self.dropped, error=self.last_error,
                    accepted=self.accepted, errors=self.errors, queue_overflows=self.queue_overflows,
                    capture_errors=self.capture_errors,
                    retain_all=self.retain_all, pending_count=len(self.queue),
                    retention_complete=(self.retain_all and not self.thread.is_alive()
                        and self.published == self.accepted and not self.dropped and not self.errors))


def _decode_arrays(payload, count, total):
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        if (len(members) != len(DTYPES)
                or {item.filename for item in members} != {name + '.npy' for name in DTYPES}):
            raise ValueError('query display NPZ members mismatch')
        for item in members:
            if item.flag_bits & 1 or item.file_size > MAX_PAYLOAD or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError('unsupported query display NPZ member')
            with archive.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=1024)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=1024)
                else:
                    raise ValueError('unsupported query display NPY version')
                name = item.filename[:-4]
                expected_shape = (count, 3) if name == 'map_points' else (count,)
                if shape != expected_shape or fortran or dtype.str != DTYPES[name]:
                    raise ValueError('query display NPY shape/dtype mismatch')
                if stream.tell() + int(np.prod(shape)) * dtype.itemsize != item.file_size:
                    raise ValueError('query display NPY byte count mismatch')
        if sum(item.file_size for item in members) > MAX_PAYLOAD:
            raise ValueError('query display NPZ decompressed size exceeds bound')
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        arrays = {name: _owned(archive[name], dtype) for name, dtype in DTYPES.items()}
    ids = arrays['point_index']
    if not np.isfinite(arrays['map_points']).all() or np.any(ids < 0) or np.any(ids >= total) or np.any(np.diff(ids) <= 0):
        raise ValueError('invalid query display global point identities')
    for field, mask in [('q', 'q_known'), ('query', 'query_known'), ('geometric_deficit', 'geometry_known')]:
        known = arrays[mask]
        if np.any(~np.isfinite(arrays[field][known])) or not np.isnan(arrays[field][~known]).all():
            raise ValueError('query display unknown/finite contract violated')
    return arrays


class QueryDisplayReader:
    """Strict observer reader. Invalid or missing publications clear the cache."""
    def __init__(self, episode_root, *, pointer_name='latest.json'):
        if pointer_name not in ('latest.json', 'latest_renderability.json'):
            raise ValueError('unsupported query display pointer name')
        self.root = Path(episode_root).resolve()
        self.latest = self.root / 'method' / 'query_display' / pointer_name
        self.status = dict(state='missing', error=None)
        self._cached = self._pointer = None
        self._episode = self._epoch = None
        self._sequence = self._native = -1
        self._identities = {}

    def poll(self):
        try:
            try:
                blob = _read_regular(_reference(self.root, str(self.latest)), MAX_JSON)
            except FileNotFoundError:
                self._cached = self._pointer = None
                self.status = dict(state='missing', error=None)
                return None
            if blob == self._pointer and self._cached is not None:
                return self._cached
            result = self._decode(_parse(blob))
            self._cached, self._pointer = result, blob
            self._episode, self._epoch = result['episode_id'], result['epoch_monotonic_s']
            self._sequence, self._native = result['capture_sequence'], result['native_revision']
            self._identities[self._native] = (result['native_manifest_sha256'], result['geometry_signature'])
            while len(self._identities) > 8:
                del self._identities[min(self._identities)]
            self.status = dict(state='ready' if result['available'] else 'unavailable', error=None,
                               reason=result['reason'])
            return result
        except Exception as error:
            self._cached = self._pointer = None
            self.status = dict(state='error', error=str(error))
            if isinstance(error, ValueError):
                raise
            raise ValueError('invalid query display: ' + str(error)) from error

    def _decode(self, pointer):
        if pointer.get('schema') != SCHEMA:
            raise ValueError('unsupported query display pointer schema')
        manifest_path = _reference(self.root, pointer['manifest_path'])
        if manifest_path.parent != self.latest.parent:
            raise ValueError('query display manifest outside display directory')
        blob = _read_regular(manifest_path, MAX_JSON)
        if _sha(blob) != _digest(pointer['manifest_sha256']):
            raise ValueError('query display manifest SHA256 mismatch')
        manifest = _parse(blob)
        episode = manifest['episode_id']
        sequence, revision = _integer(manifest['capture_sequence']), _integer(manifest['native_revision'])
        epoch = _time(manifest['epoch_monotonic_s'])
        if (manifest.get('schema') != SCHEMA or manifest.get('frame_id') != FRAME
                or not isinstance(episode, str) or not episode or episode != pointer.get('episode_id')
                or self._episode not in (None, episode) or self._epoch not in (None, epoch)
                or sequence != pointer.get('capture_sequence') or sequence <= self._sequence or revision < self._native):
            raise ValueError('query display episode/revision/frame mismatch')
        for name in ('source_time_s', 'native_source_time_s', 'capture_started_monotonic_s',
                     'capture_completed_monotonic_s', 'payload_ready_monotonic_s'):
            _time(manifest[name])
        if manifest['capture_completed_monotonic_s'] < manifest['capture_started_monotonic_s']:
            raise ValueError('regressed query display capture time')
        native_sha = _digest(manifest['native_manifest_sha256'])
        identity = (native_sha, _digest(manifest['geometry_signature']))
        if revision in self._identities and identity != self._identities[revision]:
            raise ValueError('conflicting query display native identity')
        _validate_source(manifest, self.root)
        if type(manifest['available']) is not bool or type(manifest['reliability_available']) is not bool:
            raise ValueError('invalid query display availability')
        if manifest['available']:
            position = np.asarray(manifest['query_position'], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError('query display selected position mismatch')
            kind = manifest.get('query_view_kind', 'selected_target')
            if kind == 'selected_target':
                target = _se3(manifest['selected_target_pose'])
                if not np.array_equal(position, target[:3, 3]):
                    raise ValueError('query display selected position mismatch')
                _integer(manifest['selected_position_id'])
                _integer(manifest['selected_row'])
                if manifest.get('query_position_id', manifest['selected_position_id']) != manifest['selected_position_id']:
                    raise ValueError('query view differs from selected position')
            elif kind == 'evaluated_unselected':
                _integer(manifest['query_position_id'])
                if any(manifest[name] is not None for name in ('selected_target_pose', 'selected_position_id', 'selected_row')):
                    raise ValueError('evaluated query must not fabricate selected target')
            else:
                raise ValueError('unsupported query view kind')
        elif manifest.get('query_view_kind') == 'goal_admission_only':
            target = _se3(manifest['selected_target_pose'])
            if (manifest['reason'] != 'goal_admission_without_new_point_query'
                    or not np.array_equal(np.asarray(manifest['query_position']), target[:3, 3])
                    or manifest['total_points'] != 0 or manifest['sampled_points'] != 0
                    or not manifest.get('candidates_available')):
                raise ValueError('invalid goal-only candidate display')
        elif any(manifest[name] is not None for name in ('query_position', 'selected_target_pose', 'selected_position_id', 'selected_row')):
            raise ValueError('unavailable query display has selected target')
        count, total = _integer(manifest['sampled_points'], MAX_POINTS), _integer(manifest['total_points'], MAX_SOURCE_POINTS)
        if count > total:
            raise ValueError('query display sampled count exceeds source')
        descriptor = manifest['payload']
        path = _reference(self.root, descriptor['path'])
        if path.parent != self.latest.parent or path.suffix != '.npz':
            raise ValueError('query display payload outside display directory')
        payload = _read_regular(path, MAX_PAYLOAD)
        if len(payload) != _integer(descriptor['bytes'], MAX_PAYLOAD) or _sha(payload) != _digest(descriptor['sha256']):
            raise ValueError('query display payload SHA256/size mismatch')
        arrays = _decode_arrays(payload, count, total)
        if not manifest['available'] and (arrays['query_known'].any() or arrays['geometry_known'].any()):
            raise ValueError('unavailable query display contains known query')
        if not manifest['reliability_available'] and arrays['q_known'].any():
            raise ValueError('unavailable reliability contains known values')
        return dict(manifest, arrays=arrays)
