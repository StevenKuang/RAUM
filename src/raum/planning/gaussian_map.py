"""One bounded builder for immutable Gaussian query caches in the main method."""
import copy
import os
import threading
import time
from types import MethodType

import numpy as np

from raum.perception.current_pose import is_validated_composite
from raum.planning.evidence import R3ConEvidence, validate_se3
from raum.planning.metrics import AcceptedCapture, merge_accepted
from raum.planning.room_map import CapturedRoomMap, _immutable_arrays


# A consumer that fell behind (e.g. a slow first setup at a fine occupancy grid) may build a snapshot whose surface
# payload the native has already retired: it removes a revision's surface blocks once a newer one is published.
# Such a build waits up to SUPERSEDED_WAIT_S for the newer offer that must follow and is then cancelled as
# superseded; a removed payload without a newer offer stays a fatal builder failure (2026-11-05, D2j-occ01).
SUPERSEDED_WAIT_S = 5.


def surface_payload_removed(error):
    """True when a FileNotFoundError is in the error's cause chain (a retired surface block)."""
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, FileNotFoundError):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


class GaussianCachePending(RuntimeError):
    """Expected cold/cache-generation wait; background admission remains live."""


def gauge_identity(snapshot):
    metadata = snapshot.metadata
    generation = metadata.get('estimator_gauge_generation')
    instance = metadata.get('estimator_instance_id')
    if type(generation) is not int or generation < 0 or not isinstance(instance, str):
        raise ValueError('missing estimator coordinate generation')
    return snapshot.episode_id, instance, generation


def navigation_source_identity(snapshot):
    return (*gauge_identity(snapshot), snapshot.revision, snapshot.manifest_sha256)


def compatible_completed(completed, pin, wanted_gauge):
    """A completed cache usable for a request pin, or None.

    Same coordinate generation as the newest offer and the pin; the cache source is not newer
    than the pin's native revision and has consumed no input after the pin's received watermark.
    The one rule for host admission (GaussianRoomMap) and planner-process admission.
    """
    if completed is None:
        return None
    source = completed[0]
    identity = gauge_identity(pin.geometry_snapshot)
    watermark = pin.pose_context.get('received_input_watermark_s')
    if (wanted_gauge != identity or gauge_identity(source) != identity
            or source.revision > pin.geometry_snapshot.revision
            or type(watermark) not in (int, float) or not np.isfinite(watermark)
            or source.metadata['input_watermark_s'] > watermark):
        return None
    return completed


def drop_point_rows(accepted, points):
    """Accepted support without the rows of the given Gaussian indices (merge_accepted input)."""
    keep = ~np.isin(np.asarray(accepted['accepted_point_index']), np.asarray(points))
    return {key: np.asarray(value)[keep] for key, value in accepted.items() if key.startswith('accepted_')}


def request_evidence(evidence):
    """Keep mutable request wrappers separate from the completed map cache."""
    candidate = copy.copy(evidence)
    if hasattr(evidence, 'voxel_map'):
        candidate.voxel_map = copy.copy(evidence.voxel_map)
        candidate.voxel_map.graph = copy.copy(evidence.voxel_map.graph)
    return candidate


def cpu_admission_evidence(evidence):
    """Private native CPU navigation wrappers from a completed cache's copies.

    This function performs no device read or device-wide synchronization. The
    cache owner prepared all immutable arrays before publishing the map. Native
    class/method identities are retained and request_navigation validates the
    tensors against the genuine original NavigationBundle.
    """
    import torch
    operands = getattr(evidence, '_cpu_admission_operands', None)
    if operands is None or operands['source_identity'] != evidence.navigation_cache.source_identity:
        raise ValueError('completed CPU admission operands unavailable or mismatched')
    candidate = request_evidence(evidence)
    for name, value in operands['voxel'].items():
        if hasattr(getattr(evidence.voxel_map, name), 'detach'):
            setattr(candidate.voxel_map, name, torch.tensor(value))
    for name, value in operands['graph'].items():
        if hasattr(getattr(evidence.voxel_map.graph, name), 'detach'):
            setattr(candidate.voxel_map.graph, name, torch.tensor(value))
    candidate.voxel_map.device = torch.device('cpu')
    candidate.hash_map = copy.copy(evidence.hash_map)
    candidate.hash_map.points = operands['points']
    candidate.diagnostics = copy.deepcopy(evidence.diagnostics)
    return candidate


class GaussianRoomMap(CapturedRoomMap):
    """Build separate objects, then expose a request-owned pose view of a cache.

    Cache source history remains the actual old native revision. Pose/local
    measurements may be newer in the same native coordinate generation.
    """
    def __init__(self, *args, episode_deadline_monotonic_s=None, record=None,
                 prepared_graph_key_table=None, kf_view_sink=None,
                 cpu_admission_operands=False, refresh_interval_s=0., **kwargs):
        if type(cpu_admission_operands) is not bool:
            raise ValueError('CPU admission operand preparation must be explicit')
        if type(refresh_interval_s) not in (int, float) or not 0 <= refresh_interval_s < 60:
            raise ValueError('cache refresh interval must be a finite number of seconds')
        if float(os.environ.get('RAUM_MAP_BUILD_DUTY', '1')) != 1:
            # The builder rebuilds whenever a newer snapshot is offered; the old duty cap
            # (rest 3x each build at 0.25) left every map 20-40 s old and is gone.
            raise ValueError('RAUM_MAP_BUILD_DUTY was removed; the cache builder is not throttled')
        super().__init__(*args, **kwargs)
        self._cpu_admission_operands = cpu_admission_operands
        self._deadline = episode_deadline_monotonic_s
        self._record = record if record is not None else lambda value: None
        self._condition = threading.Condition()
        self._thread = None
        self._pending = self._complete = self._building = None
        self._building_identity = None
        self._wanted_gauge = None
        self._closed = False
        self._failure = None
        self._superseded_wait_s = SUPERSEDED_WAIT_S
        self._submitted_revision = 0
        self._navigation_table = prepared_graph_key_table
        # Freshness bound, not a duty share: a build starts at most every refresh_interval_s
        # (0: whenever a newer snapshot is offered), so the map is at most about that old.
        self._refresh_interval_s = float(refresh_interval_s)
        self._kf_view_sink = kf_view_sink
        self._kf_view_attempt = None
        # Optional build-thread yield point (planner-process admission priority); None: never yields.
        self._yield_point = None

    def _yield_at(self, phase):
        """Build check point: give way to a pending decision when the owner installed a yield point."""
        point = getattr(self, '_yield_point', None)
        if point is not None:
            point('build', None)

    @property
    def current_pose_pin(self):
        if self._owner_thread != threading.get_ident():
            raise RuntimeError('Gaussian map request pose requires planner owner')
        return self._current_pose_pin

    def _kf_view_target(self, snapshot):
        if self._kf_view_sink is None or self._closed or time.monotonic() >= self._deadline:
            return None
        now = time.monotonic()
        if self._kf_view_attempt is not None and now - self._kf_view_attempt < 2.:
            return None
        training = snapshot.metadata['gaussian_surface']['metadata'].get('training_source_indices', [])
        frames = [f for f in snapshot.keyframes if f['source_index'] in training]
        if not frames:
            return None
        self._kf_view_attempt = now
        return max(frames, key=lambda f: (f['time_s'], f['source_id']))['source_id']

    def _emit_kf_view(self, snapshot, candidate, saved):
        """One private-cache-owner view, after all history updates; never a tracking update."""
        if self._kf_view_sink is None:
            return
        started = time.monotonic()
        outcome, reason = 'skipped', None
        error = None
        try:
            if not saved or self._closed or self._deadline - started < .1:
                reason = 'no_selected_visibility' if not saved else 'closed' if self._closed else 'insufficient_deadline_margin'
                return
            import torch
            from utils.operations import get_visible_points, jet_colormap
            frame, out, pose = saved
            with torch.no_grad():
                data = get_visible_points(out=out, c2w=pose, points=candidate.hash_map.points)
                visible = data['hidden_points']
                if len(visible) > int(np.prod(candidate.resolution)):
                    raise ValueError('KF visible point count exceeds native pixel grid')
                scores = candidate.metric_map.query(data)
                surface = candidate.hash_map
                rendered = candidate.observer.render_simple(surface.points[visible], surface.opacities[visible],
                    surface.scales[visible], surface.rotations[visible], pose,
                    jet_colormap(1-scores).float(), render_only=True)
                if self._closed or time.monotonic() >= self._deadline:
                    reason = 'closed_or_deadline_after_render'
                    return
                # Alpha must be the actual rasterizer output, never a depth-derived proxy.
                alpha_tensor = rendered['alpha']
                rgb = rendered['render'].detach().permute(1, 2, 0).cpu().numpy()
                alpha = alpha_tensor.detach().cpu().numpy().squeeze()
                if rgb.shape != (*candidate.resolution, 3) or alpha.shape != tuple(candidate.resolution) or rgb.dtype != np.float32 or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)) or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
                    raise ValueError('KF render output grid/alpha mismatch')
                self._kf_view_sink(snapshot, frame, candidate, rgb, alpha,
                    completed_monotonic_s=time.monotonic())
                outcome = 'completed'
        except Exception as exc:
            outcome, error = 'failed', dict(type=type(exc).__name__, message=str(exc))
        finally:
            completed = time.monotonic()
            self._kf_view_attempt = completed
            try:
                self._record(dict(event='gaussian_kf_view_failed' if error else 'gaussian_kf_view',
                    native_revision=snapshot.revision, status=outcome, reason=reason, error=error,
                    started_monotonic_s=started, completed_monotonic_s=completed,
                    optional_wall_s=completed-started,
                    scope='Intrusive optional query/render/D2H/sink wall; not GPU execution time'))
            except Exception:
                pass  # Optional diagnostic logging cannot invalidate the native cache.

    def _check_merged_accepted(self, previous, accepted, candidate):
        """Diagnostic: run the goal stage's support validation on merged rows."""
        from raum.planning.room_planner import accepted_support
        from raum.planning.metrics import as_array
        ids = np.asarray(accepted['accepted_source_id']).astype(str)
        times = np.asarray(accepted['accepted_time_s'])
        missing = sorted(set(ids) - set(candidate.frames))
        drift = [sid for sid in set(ids) & set(candidate.frames)
                 if np.any(np.abs(times[ids == sid] - candidate.frames[sid].time_s) > 1e-8)]
        receipt = dict(event='render_accepted_check', rows=len(ids),
            previous_rows=None if previous is None else len(previous['accepted_point_index']),
            max_point=int(np.max(accepted['accepted_point_index'])) if len(ids) else None,
            point_count=len(candidate.hash_map), missing_sources=missing[:8], time_drift_sources=drift[:8])
        try:
            accepted_support(accepted, as_array(candidate.hash_map.points), candidate.frames)
            receipt['passed'] = True
        except (KeyError, TypeError, ValueError) as error:
            receipt.update(passed=False, error=str(error))
        self._record(receipt)

    def _build(self, snapshot):
        """No global capture patches; every mutable native object is private."""
        capture = AcceptedCapture(snapshot.keyframes)
        cache_owner = self
        selected = self._kf_view_target(snapshot)
        saved_view = []
        render_instance = []
        class Evidence(R3ConEvidence):
            def _check_deadline(self, deadline_monotonic_s, phase):
                with cache_owner._condition:
                    if cache_owner._closed:
                        raise InterruptedError('Gaussian cache build cancelled at ' + phase)
                cache_owner._yield_at(phase)  # outside the cache lock; a no-op without a yield point
                return super()._check_deadline(deadline_monotonic_s, phase)

            def _new_native_stack(self):
                super()._new_native_stack()
                if selected is not None:
                    original_render = self.observer.render_simple
                    prior = self.observer.__dict__
                    render_instance.append((self.observer, 'render_simple' in prior, prior.get('render_simple')))
                    def render(*args, **kwargs):
                        out = original_render(*args, **kwargs)
                        frame = getattr(self, '_kf_display_frame', None)
                        if frame is not None and frame.source_id == selected:
                            pose = args[4] if len(args) > 4 else kwargs['c2w']
                            saved_view[:] = [(frame, out, pose)]
                        return out
                    self.observer.render_simple = render
                self.metric_map.update_all = MethodType(
                    capture.update_wrapper(type(self.metric_map).update_all), self.metric_map)

            def _get_visible_points(self, *args, **kwargs):
                from utils.operations import get_visible_points
                return capture.visible_wrapper(get_visible_points)(*args, **kwargs)

            def _update_frame(self, frame, *, coded_depth=None, **flags):
                self._kf_display_frame = frame if selected is not None and frame.source_id == selected else None
                try:
                    with capture.frame_context(frame):
                        return super()._update_frame(frame, coded_depth=coded_depth, **flags)
                finally:
                    self._kf_display_frame = None

        sweep = getattr(self, 'ray_depth_sweep', None)
        if sweep is not None:
            try:
                sweep()                      # S6: harvest the frames published since the last rebuild
            except Exception as error:       # the map never fails on the archive; the rebuild records it
                self._record(dict(event='ray_depth_sweep_error', error=dict(type=type(error).__name__,
                                                                            message=str(error)[:200])))
        candidate = Evidence(**self._kwargs)
        candidate.voxel_prefix_cache = getattr(self, '_voxel_prefix', None)
        candidate.render_prefix_cache = getattr(self, '_render_prefix', None)
        candidate.render_gauge = tuple(gauge_identity(snapshot))
        candidate._load = lambda path, rgb=False: snapshot.array_for_path(path)
        candidate.ray_depth_provider = getattr(self, 'ray_depth_provider', None)   # S6
        began = time.monotonic()
        try:
            diagnostics = candidate.rebuild(snapshot.to_legacy_snapshot(), deadline_monotonic_s=self._deadline)
            feed = getattr(self, 'evidence_feed', None)
            if feed is not None:          # evidence grid map lane: the retained keyframes with their refined poses
                diagnostics['evidence_grid'] = feed.rebuild_slow(candidate.frames.values(), candidate.intrinsics_px)
            self._voxel_prefix = getattr(candidate, 'voxel_prefix_out', None)
            accepted = _immutable_arrays(capture.export())
            if len(accepted['accepted_point_index']) != diagnostics['metric_accepted']:
                raise ValueError('Gaussian source observation capture mismatch')
            render = diagnostics.get('render_incremental')
            if render is not None and render['reuse']:
                # Only new and backfill views ran; keep earlier views' support.
                previous = getattr(self, '_render_accepted', None)
                reset = getattr(candidate, 'render_reset_indices', None)
                if previous is not None and reset is not None:
                    # Moved-prefix reset: the reset Gaussians' earlier support went with their
                    # render state; this build's new and backfill rows replace it.
                    previous = drop_point_rows(previous, reset)
                accepted = _immutable_arrays(merge_accepted(previous, accepted, candidate.frames))
                if os.environ.get('RAUM_MAP_RENDER_INCREMENTAL_CHECK') == '1':
                    self._check_merged_accepted(previous, accepted, candidate)
            from raum.planning.navigation_cache import prepare_navigation
            navigation_started = time.monotonic()
            # Incremental: rows and neighbour sets of unchanged cells come from the last build.
            candidate.navigation_cache = prepare_navigation(candidate.voxel_map, self._navigation_table,
                source_identity=navigation_source_identity(snapshot),
                check=lambda phase: candidate._check_deadline(self._deadline, phase),
                previous=getattr(self, '_navigation_previous', None))
            self._navigation_previous = candidate.navigation_cache
            navigation_wall_s = time.monotonic()-navigation_started
            cpu_admission_wall_s = 0.
            if self._cpu_admission_operands:
                # Only the cache builder reads device state. Fast admission must
                # never copy a CUDA tensor and thereby wait on slow GPU work.
                cpu_started = time.monotonic()
                from types import MappingProxyType
                from raum.planning.metrics import as_array
                def owned(value):
                    if isinstance(value, np.ndarray):
                        return np.frombuffer(value.tobytes(order='C'), dtype=value.dtype).reshape(value.shape)
                    return value
                voxel = {}
                for name, value in vars(candidate.voxel_map).items():
                    if hasattr(value, 'detach'):
                        voxel[name] = owned(as_array(value))
                graph = {}
                for name, value in vars(candidate.voxel_map.graph).items():
                    if hasattr(value, 'detach'):
                        graph[name] = owned(as_array(value))
                # Existing bundle arrays have already been authenticated as exact
                # native state. Prefer them to a duplicate device read.
                voxel.update(candidate.navigation_cache.state)
                graph.update(candidate.navigation_cache.graph_state)
                candidate._cpu_admission_operands = MappingProxyType(dict(
                    source_identity=candidate.navigation_cache.source_identity,
                    voxel=MappingProxyType(voxel), graph=MappingProxyType(graph),
                    points=owned(as_array(candidate.hash_map.points))))
                cpu_admission_wall_s = time.monotonic()-cpu_started
                candidate._check_deadline(self._deadline, 'CPU admission copy completion')
            self._emit_kf_view(snapshot, candidate, saved_view[0] if saved_view else None)
            if render is not None:
                # Commit renderability and its accepted support together, only for a completed build.
                self._render_prefix, self._render_accepted = candidate.render_prefix_out, accepted
        finally:
            saved_view.clear()
            for observer, existed, previous in render_instance:
                if existed:
                    observer.render_simple = previous
                else:
                    del observer.render_simple
            render_instance.clear()
        return snapshot, candidate, accepted, dict(
            began_monotonic_s=began, completed_monotonic_s=time.monotonic(),
            map_native_revision=snapshot.revision, surface_generation=snapshot.metadata['gaussian_surface']['metadata']['map_generation'],
            surface_revision=snapshot.metadata['gaussian_surface']['metadata']['surface_revision'],
            map_source_time_s=snapshot.metadata['current_pose_time_s'],
            gauge_identity=list(gauge_identity(snapshot)), native_rebuild=diagnostics,
            navigation_prepare_wall_s=navigation_wall_s,
            cpu_admission_prepare_wall_s=cpu_admission_wall_s)

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                snapshot, self._pending = self._pending, None
                self._building = snapshot.revision
                self._building_identity = (gauge_identity(snapshot), snapshot.geometry_signature)
            began = time.monotonic()
            try:
                completed = self._build(snapshot)
            except BaseException as error:
                with self._condition:
                    self._building = self._building_identity = None
                    cancelled = isinstance(error, InterruptedError) or (
                        time.monotonic() >= self._deadline and 'deadline exhausted' in str(error))
                    if cancelled:
                        self._record(dict(event='gaussian_cache_cancelled', native_revision=snapshot.revision,
                            reason=str(error)))
                        if self._closed or time.monotonic() >= self._deadline:
                            return
                        continue
                    if surface_payload_removed(error) and not self._closed:
                        newer = lambda: self._closed or (self._pending is not None
                                                         and self._pending.revision > snapshot.revision)
                        self._condition.wait_for(newer, timeout=self._superseded_wait_s)
                        if not self._closed and self._pending is not None and self._pending.revision > snapshot.revision:
                            self._record(dict(event='gaussian_cache_cancelled', native_revision=snapshot.revision,
                                reason='superseded_surface_payload_removed', newer_revision=self._pending.revision,
                                error=dict(type=type(error).__name__, message=str(error))))
                            continue
                    self._failure = error
                    self._closed = True
                self._record(dict(event='gaussian_cache_failed', native_revision=snapshot.revision,
                    error=dict(type=type(error).__name__, message=str(error))))
                return
            with self._condition:
                self._building = self._building_identity = None
                admitted = not self._closed and gauge_identity(snapshot) == self._wanted_gauge and time.monotonic() < self._deadline
                if admitted:
                    self._complete = completed
            rest = max(0., self._refresh_interval_s - (time.monotonic() - began))
            self._record(dict(event='gaussian_cache_completed', admitted=admitted, refresh_rest_s=rest, **completed[3]))
            if rest > 0:
                with self._condition:
                    self._condition.wait_for(lambda: self._closed, timeout=rest)

    def _offer_locked(self, snapshot):
        """Mailbox fields only; never mutate the planner owner's request view."""
        identity = gauge_identity(snapshot)
        self._wanted_gauge = identity
        if self._complete is not None and gauge_identity(self._complete[0]) != identity:
            self._complete = None
        queued = False
        if snapshot.gaussian_surface is not None and snapshot.revision > self._submitted_revision:
            if self._pending is not None:
                latest_identity = (gauge_identity(self._pending), self._pending.geometry_signature)
            elif self._building_identity is not None:
                latest_identity = self._building_identity
            elif self._complete is not None:
                latest_identity = (gauge_identity(self._complete[0]), self._complete[0].geometry_signature)
            else:
                latest_identity = None
            if (identity, snapshot.geometry_signature) != latest_identity:
                self._pending = snapshot
                queued = True
            self._submitted_revision = snapshot.revision
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name='Gaussian-cache-builder', daemon=False)
            self._thread.start()
        self._condition.notify_all()
        return dict(queued=queued, reason='queued' if queued else 'deduplicated')

    def bind_episode_deadline(self, episode_deadline_monotonic_s):
        """Setup precedes episode READY; bind its real clock once it exists."""
        deadline = episode_deadline_monotonic_s
        if type(deadline) not in (int, float) or not np.isfinite(deadline):
            raise ValueError('Gaussian map offer requires the actual finite episode deadline')
        with self._condition:
            if self._deadline is None:
                self._deadline = deadline
            elif self._deadline != deadline:
                raise ValueError('Gaussian map offer changed the original episode deadline')

    def offer_composite(self, pin, *, episode_deadline_monotonic_s):
        """Reference-only input from a registered ready-publication owner."""
        if not is_validated_composite(pin):
            raise ValueError('Gaussian map offer requires an authenticated composite pin')
        self.bind_episode_deadline(episode_deadline_monotonic_s)
        with self._condition:
            if self._wanted_gauge is not None and pin.episode_id != self._wanted_gauge[0]:
                raise ValueError('Gaussian map offer changed episode identity')
            if self._failure is not None:
                raise RuntimeError('Gaussian cache builder failed') from self._failure
            if self._closed or time.monotonic() >= self._deadline:
                return dict(queued=False, reason='closed_or_episode_expired')
            return self._offer_locked(pin.geometry_snapshot)

    def _completed_context_locked(self, pin):
        return compatible_completed(self._complete, pin, self._wanted_gauge)

    def completed_context(self, pin):
        """Retain a compatible immutable cache without claiming planner ownership."""
        if not is_validated_composite(pin):
            raise ValueError('Gaussian cache read requires an authenticated composite pin')
        with self._condition:
            if self._failure is not None:
                raise RuntimeError('Gaussian cache builder failed') from self._failure
            if self._closed or self._deadline is None or time.monotonic() >= self._deadline:
                return None
            return self._completed_context_locked(pin)

    def update_composite(self, pin, deadline_monotonic_s=None, *, offer=True):
        if not is_validated_composite(pin):
            raise ValueError('Gaussian map requires an authenticated request pin')
        owner = threading.get_ident()
        if self._owner_thread is None:
            self._owner_thread = owner
        if self._owner_thread != owner:
            raise RuntimeError('Gaussian map requests require one planner owner')
        self._check_deadline(deadline_monotonic_s, 'Gaussian cache request')
        snapshot = pin.geometry_snapshot
        identity = gauge_identity(snapshot)
        if self._deadline is None or not np.isfinite(self._deadline):
            raise ValueError('Gaussian cache requires the actual episode deadline')
        with self._condition:
            if self._failure is not None:
                raise RuntimeError('Gaussian cache builder failed') from self._failure
            if self._closed:
                raise RuntimeError('Gaussian cache admission closed')
            if self._room_pin is not None and gauge_identity(self._room_pin[0]) != identity:
                self._room_pin = self.evidence = self._current_pose_pin = None
                self.committed_derived_revision = self.committed_geometry_signature = None
            if offer:
                # The default RPC path retains its original cache eligibility.
                self._offer_locked(snapshot)
                completed = self._complete
            else:
                completed = self._completed_context_locked(pin)
                if completed is None:
                    self._room_pin = self.evidence = self._current_pose_pin = None
                    self.committed_derived_revision = self.committed_geometry_signature = None
            pending_revision = None if self._pending is None else self._pending.revision
            building_revision = self._building
        if completed is None:
            self.diagnostics = dict(status='pending', committed=False, mode='gaussian_cache_pending',
                reason='no_completed_cache_for_request_coordinate_generation',
                request_native_revision=snapshot.revision, host_pose_revision=pin.host_revision,
                gauge_identity=list(identity), pending_native_revision=pending_revision,
                building_native_revision=building_revision)
            raise GaussianCachePending('Gaussian query cache not yet complete in this coordinate generation')
        source, evidence, accepted, receipt = completed
        # Only this shallow request view receives a new pose. Cache geometry,
        # metric arrays, history, accepted operands and old timestamps stay real.
        candidate = request_evidence(evidence)
        candidate.current_pose = validate_se3(evidence.gravity_transform) @ validate_se3(pin.pose_context['T_world_camera'])
        candidate.current_pose_time_s = float(pin.pose_context['time_s'])
        candidate.diagnostics = copy.deepcopy(evidence.diagnostics)
        self.evidence = candidate
        self._room_pin = source, candidate, accepted
        self._current_pose_pin = pin
        self._current_pose_highwater = pin.host_revision
        self.committed_derived_revision = source.revision
        self.committed_geometry_signature = source.geometry_signature
        self.diagnostics = dict(receipt, committed=True, mode='completed_gaussian_cache',
            host_pose_revision=pin.host_revision, request_native_revision=snapshot.revision,
            effective_pose_time_s=pin.pose_context['time_s'],
            map_cache_age_s=max(0., time.monotonic()-receipt['completed_monotonic_s']),
            pending_native_revision=pending_revision, building_native_revision=building_revision,
            input_watermark_s=source.metadata['input_watermark_s'])
        return self.diagnostics.copy()

    def stop_admission(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()

    def close(self, deadline_monotonic_s):
        self.stop_admission()
        if self._thread is not None:
            self._thread.join(max(0., deadline_monotonic_s-time.monotonic()))
            if self._thread.is_alive():
                raise TimeoutError('Gaussian cache builder did not join before cleanup deadline')
        self._complete = self._room_pin = self.evidence = self._current_pose_pin = None
        return dict(joined=True, builder_failed=self._failure is not None)
