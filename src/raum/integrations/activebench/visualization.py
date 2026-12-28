"""Explicit read-only decoder for the method's estimated pose publications.

The benchmark observer has no default method dependency. This decoder reads
bounded, hash-checked completed manifests only; it never commands an estimator,
loads native code or aligns the estimated gauge with evaluator coordinates.
"""
import math
import numpy as np

from activebench.ros_observer import checked_json, se3
from raum.map_display import MapDisplayReader
from raum.map_diagnostics import NativeMapReader


class GaussianDisplayReader:
    """Internal reconstruction is independent of planning/query success."""
    def __init__(self, episode_dir):
        from raum.query_display import QueryDisplayReader
        self.native = NativeMapReader(episode_dir)
        self.query = QueryDisplayReader(episode_dir)
        self.measurements = QueryDisplayReader(episode_dir, pointer_name='latest_renderability.json')
        self._renderability_cache = None
        from raum.kf_renderability import KfViewReader
        self.kf_views = KfViewReader(episode_dir)
        from raum.candidate_display import CandidateOverlay
        self.candidates = CandidateOverlay(episode_dir)

    def poll_candidates(self, runtime_status, monotonic_s):
        error = None
        try:
            query = self.query.poll()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            query, error = None, str(exc)
        result = self.candidates.poll(query, self.native._snapshot, runtime_status, monotonic_s)
        if error is not None:
            result.update(state='unavailable', reason='candidate display unavailable: '+error)
        return result

    def poll(self):
        return self._attach_query(self.native.poll())

    def poll_publication(self, publication, *, epoch_monotonic_s=None, episode_id=None):
        return self._attach_query(self.native.read_publication(publication,
            epoch_monotonic_s=epoch_monotonic_s, episode_id=episode_id))

    def _attach_query(self, snapshot):
        if snapshot is None:
            return None
        result = dict(snapshot, query_display=None, query_key=None,
            query_status=dict(available=False, reason='no completed room query'))
        query = None
        try:
            query = self.query.poll()
            if query is not None:
                result['query_key'] = query['capture_sequence']
            if query is not None and (query['episode_id'] != snapshot['episode_id']
                    or query['epoch_monotonic_s'] != snapshot['epoch_monotonic_s']
                    or query['native_manifest_sha256'] != snapshot['diagnostics']['source_manifest_sha256']
                    or not np.allclose(query['gravity_transform'], snapshot['diagnostics']['gravity_transform'], rtol=0, atol=1e-7)):
                result['query_status']['reason'] = 'query r%s differs from displayed native r%s' % (
                    query['native_revision'], snapshot['native_revision'])
            elif query is not None:
                result['query_display'] = query
                result['query_status'] = dict(available=query['available'], reason=query['reason'],
                    native_revision=query['native_revision'], source_time_s=query['source_time_s'],
                    capture_sequence=query['capture_sequence'])
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['query_key'] = str(error)
            result['query_status']['reason'] = 'query unavailable: '+str(error)
        self._attach_kf_view(result)
        return result

    def _attach_kf_view(self, result):
        result['kf_renderability'] = None
        result['kf_view_status'] = dict(available=False, reason='Renderability for this KF has not been computed')
        try:
            bundle = self.kf_views.poll()
            if bundle is None:
                return
            diagnostic = result['diagnostics']
            if (bundle['episode_id'] != result['episode_id']
                    or bundle['epoch_monotonic_s'] != result['epoch_monotonic_s']
                    or bundle['estimator_instance_id'] != diagnostic['estimator_instance_id']
                    or bundle['estimator_gauge_generation'] != diagnostic['estimator_gauge_generation']):
                result['kf_view_status']['reason'] = 'KF view belongs to another episode or estimator gauge'
                return
            selected = bundle['selected_keyframe']
            transform = np.asarray(diagnostic['gravity_transform']) @ np.linalg.inv(bundle['gravity_transform'])
            selected = dict(selected, pose=transform @ np.asarray(selected['pose_c2w_cv']),
                intrinsics=selected['intrinsics_px'])
            result['diagnostics'] = dict(diagnostic, selected_keyframe=selected)
            result['kf_renderability'] = bundle
            result['kf_view_status'] = dict(available=True, source_id=selected['source_id'],
                source_time_s=selected['time_s'], native_revision=bundle['native_revision'],
                historical=bundle['native_revision'] != result['native_revision'],
                reason='RGB, uncertainty and renderability share this completed display KF')
            result['kf_view_key'] = (bundle['native_manifest_sha256'], selected['source_id'], bundle['completed_monotonic_s'])
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['kf_view_status']['reason'] = 'KF renderability unavailable: '+str(error)

    def _attach_renderability(self, result, catalog_query):
        result['renderability_display'] = None
        result['renderability_status'] = dict(available=False, reason='No completed native renderability query yet')
        try:
            query = self.measurements.poll()
            if query is None and catalog_query is not None and catalog_query['available']:
                query = catalog_query  # Older completed catalogs remain inspectable.
            if query is None:
                return
            diagnostic = result['diagnostics']
            if (query['episode_id'] != result['episode_id']
                    or query['epoch_monotonic_s'] != result['epoch_monotonic_s']
                    or query.get('estimator_instance_id') is None
                    or query.get('estimator_instance_id') != diagnostic['estimator_instance_id']
                    or query.get('estimator_gauge_generation') != diagnostic['estimator_gauge_generation']):
                result['renderability_status']['reason'] = 'Measured query belongs to another estimator gauge'
                return
            if not query['available']:
                result['renderability_status']['reason'] = query['reason']
                return
            gravity = np.asarray(diagnostic['gravity_transform'])
            key = (result['episode_id'], query['capture_sequence'], query['native_manifest_sha256'], gravity.tobytes())
            if self._renderability_cache is None or self._renderability_cache[0] != key:
                transform = gravity @ np.linalg.inv(query['gravity_transform'])
                points = np.asarray(query['arrays']['map_points'])
                aligned = dict(query, arrays=dict(query['arrays'],
                    map_points=points @ transform[:3, :3].T + transform[:3, 3]),
                    query_position=(transform @ np.r_[query['query_position'], 1.])[:3].tolist(),
                    source_query_position=query['query_position'])
                self._renderability_cache = key, aligned
            result['renderability_display'] = self._renderability_cache[1]
            historical = query['native_revision'] != result['native_revision']
            result['renderability_status'] = dict(available=True, historical=historical,
                native_revision=query['native_revision'], source_time_s=query['source_time_s'],
                query_view_kind=query.get('query_view_kind', 'selected_target'),
                query_position_id=query.get('query_position_id', query.get('selected_position_id')),
                capture_sequence=query['capture_sequence'], reason=(
                    'Last measured query (older map revision)' if historical else 'Measured query viewpoint; not the current camera'))
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['renderability_status']['reason'] = 'Renderability unavailable: '+str(error)


def decode_current_pose(publication, *, episode_root, epoch_monotonic_s=None, episode_id=None):
    """Decode the retained-native or causal-IMU pose in its independent gauge."""
    reference = publication['state_ref']
    payload = checked_json(reference['payload_ref'], episode_root, publication['payload_sha256'])
    if payload.get('schema') != 'activebench_current_pose_composite_v1':
        raise ValueError('unsupported estimated publication schema')
    if payload.get('host_revision') != reference['revision']:
        raise ValueError('host revision mismatch')
    received = payload.get('received_context') or {}
    if epoch_monotonic_s is not None and received.get('epoch_monotonic_s', epoch_monotonic_s) != epoch_monotonic_s:
        raise ValueError('estimated publication has different runtime epoch')
    native = checked_json(payload['native_manifest_path'], episode_root, payload['native_manifest_sha256'])
    identity = payload['episode_id']
    if native.get('episode_id') != identity or episode_id not in (None, identity):
        raise ValueError('cross-episode estimated publication')
    result = dict(episode_id=identity, revision=reference['revision'], estimate=None,
        intrinsics=(payload.get('calibration') or {}).get('intrinsics_px'))
    gauge = native.get('estimator_world_gauge')
    if gauge != 'native_estimated_world_no_GT_orientation':
        raise ValueError('unknown estimator gauge: ' + str(gauge))
    context = payload.get('pose_context') or {}
    current_kind = context.get('native_current_pose_kind')
    pose_kind = context.get('kind')
    if (native.get('finite_state_status') is not True or native.get('metric_initialized') is not True
            or current_kind not in ('retained_current', 'retained_stale')
            or pose_kind not in ('retained_native', 'imu_prediction', 'frontend_native')):
        result['status'] = 'unavailable: not finite metric-initialized retained native pose'
        return result
    stamp = float(context['time_s'])
    if not math.isfinite(stamp) or stamp < 0:
        raise ValueError('invalid estimated measurement time')
    result['estimate'] = dict(matrix=se3(context['T_world_camera']), time_s=stamp,
        revision=reference['revision'], native_revision=native['revision'],
        kind=pose_kind, native_base_kind=current_kind, gauge=gauge,
        frame='map_est_native', source_watermark_s=reference['source_watermark_s'])
    source = {'imu_prediction': 'causal IMU prediction; native base ',
              'frontend_native': 'native frontend pose commit; '}.get(pose_kind, 'retained native pose; ')
    result['status'] = source + current_kind + '; separate unaligned gauge'
    return result
