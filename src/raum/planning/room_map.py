"""Owned native map replay with atomic immutable source/pixel operand pins."""
from collections.abc import Mapping
import copy
from types import MappingProxyType
import sys
import threading
import time

import numpy as np

from raum.planning.evidence import R3ConEvidence
from raum.planning.revisioned_map import RevisionedR3ConEvidenceMap
from raum.planning.metrics import AcceptedCapture, PhaseRecorder


def _immutable_arrays(arrays):
    result = {}
    for key, value in arrays.items():
        value = np.asarray(value)
        if value.dtype.hasobject:
            raise ValueError("accepted operands cannot contain Python objects")
        result[key] = np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape)
    return MappingProxyType(result)


class CapturedRoomMap(RevisionedR3ConEvidenceMap):
    """One planner owner commits snapshot/evidence/accepted operands together.

    Native contributor and metric-update functions run unchanged, with scoped
    capture wrappers. A failed export/count/deadline check rolls back the map
    pointer and provenance. No partial capture becomes a committed planning pin.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._room_pin = None
        self._current_pose_pin = None
        self._current_pose_highwater = 0

    @property
    def committed_snapshot(self):
        return None if self._room_pin is None else self._room_pin[0]

    @property
    def accepted(self):
        return MappingProxyType({}) if self._room_pin is None else self._room_pin[2]

    @property
    def current_pose_pin(self):
        pin = self._current_pose_pin
        if pin is not None and (self._owner_thread != threading.get_ident()
                or self._room_pin is None or self._room_pin[0] is not pin.geometry_snapshot
                or self._room_pin[1] is not self.evidence
                or self.evidence.current_pose_time_s != pin.pose_context['time_s']):
            raise RuntimeError("composite pose requires its exact committed planner context")
        return pin

    def planning_context(self):
        if self._owner_thread != threading.get_ident() or self._room_pin is None:
            raise RuntimeError("room map context requires its committed planner owner")
        return self._room_pin

    def update(self, snapshot, deadline_monotonic_s=None):
        started = time.perf_counter()
        timing = PhaseRecorder()
        owner = threading.get_ident()
        if self._owner_thread is not None and self._owner_thread != owner:
            raise RuntimeError("room capture/map mutation requires one planner owner")
        native_root = str(self._kwargs["repo_root"])
        if native_root not in sys.path:
            sys.path.insert(0, native_root)
        import utils.operations as operations
        from mapping.renderability import PointMetrics
        capture = AcceptedCapture(snapshot.keyframes, timing=timing)
        class CapturedEvidence(R3ConEvidence):
            def _update_frame(self, frame, *, coded_depth=None, **flags):
                with capture.frame_context(frame):
                    return super()._update_frame(frame, coded_depth=coded_depth, **flags)
        self._factory = CapturedEvidence
        fields = ("evidence", "committed_derived_revision", "committed_geometry_signature",
                  "_episode_id", "_committed_manifest_sha256", "_replay_count", "_room_pin")
        old = {key: getattr(self, key) for key in fields}
        visible, update = operations.get_visible_points, PointMetrics.update_all
        operations.get_visible_points = capture.visible_wrapper(visible)
        PointMetrics.update_all = capture.update_wrapper(update)
        result = None
        try:
            result = super().update(snapshot, deadline_monotonic_s)
            if result["mode"] == "reuse":
                accepted = self.accepted
            else:
                arrays = timing.call("accepted_capture_export", capture.export)
                accepted = timing.call("accepted_capture_freeze", _immutable_arrays, arrays)
            if len(accepted["accepted_point_index"]) != self.evidence.diagnostics["metric_accepted"]:
                raise ValueError("native accepted support count mismatch")
            self._check_deadline(deadline_monotonic_s, "room_atomic_capture_commit")
            with timing.phase("room_atomic_commit"):
                self._room_pin = (snapshot, self.evidence, accepted)
            self.diagnostics["room_capture_committed"] = True
            result["room_capture_committed"] = True
            return result
        except BaseException as error:
            for key, value in old.items():
                setattr(self, key, value)
            self.diagnostics.update(committed=False, room_capture_committed=False,
                retained_derived_revision=self.committed_derived_revision,
                room_capture_error=dict(type=type(error).__name__, message=str(error)))
            raise
        finally:
            operations.get_visible_points, PointMetrics.update_all = visible, update
            receipt = dict(phases=timing.receipt()["phases"], native_kernel_spans=False,
                nested_wall_spans=True, added_cuda_synchronizations=0,
                total_wall_s=time.perf_counter() - started)
            self.diagnostics["room_capture_timing"] = receipt
            if result is not None:
                result["room_capture_timing"] = copy.deepcopy(receipt)

    def update_composite(self, pin, deadline_monotonic_s=None):
        """Outer transaction; the inner native update and observation pin stay real."""
        from raum.perception.current_pose import is_validated_composite
        from raum.planning.evidence import validate_se3
        if not is_validated_composite(pin):
            raise ValueError("composite map requires an independently validated pose pin")
        owner = threading.get_ident()
        if self._owner_thread is not None and self._owner_thread != owner:
            raise RuntimeError("composite maps have one planner-thread owner")
        previous = self._current_pose_pin
        if (pin.host_revision < self._current_pose_highwater
                or pin.host_revision == self._current_pose_highwater and previous is not None
                and (pin.manifest_sha256 != previous.manifest_sha256
                     or pin.episode_id != previous.episode_id)):
            raise ValueError("composite host revision regressed or changed bytes")
        context, snapshot = pin.pose_context, pin.geometry_snapshot
        if (context['native_revision'] != snapshot.revision
                or context['native_manifest_sha256'] != snapshot.manifest_sha256
                or context['native_manifest_path'] != snapshot.manifest_path
                or context['geometry_signature'] != snapshot.geometry_signature
                or context['host_revision'] != pin.host_revision):
            raise ValueError("composite pose/native identity mismatch")
        # Actual fields mutated by original update (including the factory and
        # first-owner claim), plus the separate pose transaction. Diagnostics may
        # retain a failed attempt; no committed field is allowed to escape it.
        fields = ('evidence', 'committed_derived_revision', 'committed_geometry_signature',
                  '_episode_id', '_committed_manifest_sha256', '_replay_count', '_room_pin',
                  '_factory', '_owner_thread', '_current_pose_pin', '_current_pose_highwater')
        old = {name: getattr(self, name) for name in fields}
        try:
            self._check_deadline(deadline_monotonic_s, 'before_composite_update')
            result = CapturedRoomMap.update(self, snapshot, deadline_monotonic_s)
            candidate = copy.copy(self.evidence)
            candidate.current_pose = (validate_se3(candidate.gravity_transform)
                                      @ validate_se3(context['T_world_camera']))
            candidate.current_pose_time_s = float(context['time_s'])
            candidate.diagnostics = copy.deepcopy(self.evidence.diagnostics)
            candidate.diagnostics.update(effective_current_pose_kind=context['kind'],
                effective_current_pose_time_s=context['time_s'], host_pose_revision=pin.host_revision)
            accepted = self.accepted
            self._check_deadline(deadline_monotonic_s, 'composite_atomic_pose_commit')
            self.evidence = candidate
            self._room_pin = (snapshot, candidate, accepted)
            self._current_pose_pin = pin
            self._current_pose_highwater = pin.host_revision
            result = copy.deepcopy(result)
            result.update(composite_pose_committed=True, host_pose_revision=pin.host_revision,
                          effective_pose_time_s=context['time_s'], effective_pose_kind=context['kind'])
            self.diagnostics = copy.deepcopy(result)
            return result
        except BaseException as error:
            for name, value in old.items():
                setattr(self, name, value)
            self.diagnostics = dict(self.diagnostics, composite_pose_committed=False,
                composite_state_rolled_back=True, committed=False,
                retained_native_revision=self.committed_derived_revision,
                retained_host_pose_revision=self._current_pose_highwater,
                composite_error=dict(type=type(error).__name__, message=str(error)))
            raise
