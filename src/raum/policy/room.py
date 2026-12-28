"""Main real-time sensor-only H4/room-priority frontend acquisition adapter.

One ingest owner keeps the native sequential client; one RPC planner owner keeps
the derived CUDA map. Heavy room work never runs during H4. The existing serial
control transport is not claimed to renew general leases during heavy planning.
"""
import copy
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np

from raum.ports.api import AgentAction, MethodInfo
from raum.ports.realtime_takeoff import ALL_PROFILE_IDS as PROFILE_IDS, get_profile
from raum.planning.base_planner import HARNESS_UNUSED
from raum.policy.joint import RaumJointAgent, JointSensorConsumer, VOLUME
from raum.planning.operational_volume import normalize_planning_volume, is_default_planning_volume
from raum.perception.joint_client import JointNativeWorkerClient
from raum.planning.room_map import CapturedRoomMap
from raum.planning.room_planner import RoomOnlinePolicy
from raum.planning.metrics import serial


NAME = "raum-room-priority-v1"


class TracedJointClient(JointNativeWorkerClient):
    """Actual ingest interval and manifest counters, not a BA kernel profiler."""
    def _record(self, row):
        super()._record(row)
        if row.get("event") == "reply":
            if row.get("op") == "ingest_joint":
                self._room_service_receipt = dict(row)
            elif row.get("op") == "init":
                self._room_init_service_receipt = dict(row)

    def _initialize(self, calibration):
        began = time.monotonic()
        request_id = self._sequence + 1
        try:
            result = super()._initialize(calibration)
            self._room_init_interval = dict(event="room_native_init_interval",
                schema="room_native_init_interval_v1", began_monotonic_s=began,
                ended_monotonic_s=time.monotonic(), native_request_id=request_id,
                native_worker_pid=int(self.native_pid), success=True,
                service_receipt=getattr(self, "_room_init_service_receipt", None),
                service_receipt_path=str(self.output_dir / "rpc.jsonl"), setup_outside_episode=True)
            self._record(self._room_init_interval)
            return result
        except BaseException as error:
            self._record(dict(event="room_native_init_interval", schema="room_native_init_interval_v1",
                began_monotonic_s=began, ended_monotonic_s=time.monotonic(), native_request_id=request_id,
                native_worker_pid=int(self.native_pid), success=False, setup_outside_episode=True,
                error=dict(type=type(error).__name__, message=str(error))))
            raise

    def ingest_joint(self, frames, imu_samples, calibration, snapshot_time_s, **options):
        owner = threading.get_ident()
        if getattr(self, "_room_ingest_owner", owner) != owner:
            raise RuntimeError("traced native client must retain its single ingest owner")
        self._room_ingest_owner = owner
        emit = getattr(self, "_room_trace_emit", None)
        began = time.monotonic()
        before = getattr(self, "_room_last_ba_steps", 0)
        request_id = self._sequence + 1
        identity = dict(schema="room_native_ingest_interval_v1", native_request_id=request_id,
            native_worker_pid=int(self.native_pid), source_ids=[str(frame["source_id"]) for frame in frames],
            snapshot_time_s=float(snapshot_time_s), began_monotonic_s=began,
            inertial_ba_steps_before=before,
            counter_before_basis="previous_completed_manifest" if hasattr(self, "_room_last_ba_steps") else "fresh_worker_no_completed_sources",
            service_receipt_path=str(self.output_dir / "rpc.jsonl"),
            interval_semantics="host client ingest interval; increased counters show contains BA, not BA kernel span")
        if emit:
            emit(dict(event="room_native_ingest_begin", **identity))
        try:
            result = super().ingest_joint(frames, imu_samples, calibration, snapshot_time_s, **options)
            ended = time.monotonic()
            publications = []
            after = before
            parser = getattr(self, "_room_manifest_parser", None)  # JointStateStore.parse_and_offer, wired by the consumer
            for publication in result["publications"]:
                blob = Path(publication["manifest_path"]).read_bytes()
                digest, metadata = (hashlib.sha256(blob).hexdigest(), None) if parser is None else parser(blob, publication["manifest_sha256"])
                if digest != publication["manifest_sha256"]:
                    raise ValueError("native trace manifest changed after ingest")
                if metadata is None:
                    metadata = json.loads(blob)
                count = metadata["inertial_ba_steps"]
                if type(count) is not int or count < after:
                    raise ValueError("native traced inertial BA counter regressed")
                after = count
                publications.append(dict(revision=publication["revision"], manifest_path=publication["manifest_path"],
                    manifest_sha256=publication["manifest_sha256"], inertial_ba_steps=count,
                    completed_monotonic_s=metadata["completed_monotonic_s"], input_watermark_s=metadata["input_watermark_s"],
                    current_pose_time_s=metadata["current_pose_time_s"], current_pose_source_id=metadata["current_pose_source_id"]))
            self._room_last_ba_steps = after
            service = getattr(self, "_room_service_receipt", None)
            if service and service.get("id") != request_id:
                raise ValueError("native trace service receipt request identity mismatch")
            if emit:
                emit(dict(event="room_native_ingest_end", **identity, ended_monotonic_s=ended,
                    trace_completed_monotonic_s=time.monotonic(), interval_wall_s=ended - began,
                    inertial_ba_steps_after=after, inertial_ba_steps_delta=after - before,
                    contains_increased_ba=after > before, ba_kernel_interval_available=False,
                    publications=publications, service_receipt=service, success=True))
            return result
        except BaseException as error:
            if emit:
                emit(dict(event="room_native_ingest_end", **identity, ended_monotonic_s=time.monotonic(),
                    inertial_ba_steps_after=None, contains_increased_ba=False,
                    ba_kernel_interval_available=False, success=False,
                    error=dict(type=type(error).__name__, message=str(error))))
            raise


class RoomSensorConsumer(JointSensorConsumer):
    client_class = TracedJointClient
    def __init__(self, config, record):
        super().__init__(config, record)
        self.client._room_trace_emit = record
        # The trace's strict parse of each new manifest is offered to the store,
        # which reuses it only for bytes hashing to the same digest it reads itself.
        self.client._room_manifest_parser = self.store.parse_and_offer
        if hasattr(self.client, "_room_init_interval"):
            record(self.client._room_init_interval)


class RoomPlanner(RoomOnlinePolicy):
    """Bridge the existing pinned joint _plan hook to the bounded room catalog."""
    def __init__(self, *args, context_provider, trace_sink=None, display_sink=None,
                 query_preview_sink=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_provider = context_provider
        self.trace_sink = trace_sink
        self.display_sink = display_sink
        self.query_preview_sink = query_preview_sink
        self.last_catalog = None

    def query_positions(self, poses):
        result = super().query_positions(poses)
        sink = getattr(self, 'query_preview_sink', None)
        if sink is not None:
            try:
                snapshot, evidence, _, _, _, request = self.context_provider()
                if evidence is not self._evidence:
                    raise ValueError('query preview evidence differs from pinned query')
                if isinstance(poses, np.ndarray):
                    cpu_poses = poses
                else:
                    if getattr(getattr(poses, 'device', None), 'type', None) != 'cpu':
                        raise ValueError('query preview requires poses already resident on CPU')
                    cpu_poses = poses.detach().numpy()
                capture = sink if callable(sink) else sink.capture_evaluation
                capture(snapshot, evidence, cpu_poses, result[0], request)
            except Exception as error:
                trace = getattr(self, 'trace_sink', None)
                if trace is not None:
                    try:
                        trace(dict(event='room_query_preview_error',
                            error=dict(type=type(error).__name__, message=str(error))))
                    except Exception:
                        pass
        return result

    def _accept_planning_revision(self, snapshot, accepted, now, commands):
        return self.accept_revision(snapshot, accepted, now, commands)

    def _plan(self, source_time_s):
        snapshot, evidence, accepted, now, commands, request = self.context_provider()
        if evidence is not self._evidence or request["reference_time_s"] != source_time_s:
            raise RuntimeError("room planning context differs from the pinned native request")
        trace_sink = getattr(self, "trace_sink", None)
        identity = None
        if trace_sink is not None:
            identity = dict(schema="room_catalog_interval_v1", request_id=request["request_id"],
                pinned_revision=int(snapshot.revision), manifest_sha256=snapshot.manifest_sha256,
                source_time_s=float(source_time_s),
                native_source_time_s=float(snapshot.metadata["current_pose_time_s"]),
                began_monotonic_s=time.monotonic(),
                interval_semantics="accept_revision/catalog and diagnostic serialization; not a native kernel span")
            trace_sink(dict(event="room_catalog_begin", **identity))
        try:
            self._accept_planning_revision(snapshot, accepted, now, commands)
            catalog, arrays, anchors = self.catalog()
            self.last_catalog = catalog
            self._diagnostics = dict(room=catalog, pinned_request=copy.deepcopy(request),
                pinned_snapshot_revision=int(snapshot.revision),
                source_time_s=float(source_time_s), accepted_context_episode_time_s=float(now),
                native_array_shapes={key: list(np.asarray(value).shape) for key, value in arrays.items()},
                anchor_count=len(anchors.get("anchor_id", [])))
            selected = catalog["room_choice"]["selected_row"]
            action = AgentAction.hover(.2) if selected is None else AgentAction.from_dict(catalog["rows"][selected]["action"])
            if trace_sink is not None:
                blob = json.dumps(serial(catalog), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                trace_sink(dict(event="room_catalog_end", **identity,
                    ended_monotonic_s=time.monotonic(), success=True, status="completed",
                    catalog_sha256=hashlib.sha256(blob).hexdigest(), row_count=len(catalog["rows"]),
                    position_count=catalog["position_count"], route_count=catalog["route_count"],
                    native_query_count=catalog["native_query_count"], selected_row=selected,
                    returned_action=action.to_dict(), qualification=serial(catalog["qualification"]),
                    local_obstacle_safety=serial(catalog.get('local_obstacle_safety'))))
            display_sink = getattr(self, "display_sink", None)
            if display_sink is not None:
                try:
                    capture = display_sink if callable(display_sink) else display_sink.capture
                    capture(snapshot, evidence, catalog, arrays, request)
                except Exception as error:
                    # An optional observer must never replace a completed action.
                    if trace_sink is not None:
                        try:
                            trace_sink(dict(event="room_query_display_error",
                                request_id=request["request_id"],
                                error=dict(type=type(error).__name__, message=str(error))))
                        except Exception:
                            pass
            return action
        except BaseException as error:
            if trace_sink is not None:
                trace_sink(dict(event="room_catalog_end", **identity,
                    ended_monotonic_s=time.monotonic(), success=False, status="failed",
                    error=dict(type=type(error).__name__, message=str(error)),
                    cancellation_receipt=copy.deepcopy(getattr(self, '_last_catalog_cancel_receipt', None))))
            raise


class RaumRoomAgent(RaumJointAgent):
    supports_planning_volume = True
    consumer_class = RoomSensorConsumer
    maps_class = CapturedRoomMap
    room_planner_type = None

    def __init__(self, *, bootstrap_only=False, room_runtime_policy='strict_v1',
                 planner_timing_policy='cold_independent_load_v1',
                 max_execution_prefix_s=2., **options):
        if planner_timing_policy not in ('cold_independent_load_v1', 'roi_timing_prepared_v1', 'roi_timing_navigation_prepared_v1', 'roi_timing_graph_keys_v1'):
            raise ValueError('unsupported planner timing policy')
        if room_runtime_policy not in ('strict_v1', 'causal_room_runtime_v1'):
            raise ValueError('unsupported room runtime policy')
        expected_prefix = 1.5 if room_runtime_policy == 'causal_room_runtime_v1' else 2.
        if max_execution_prefix_s != expected_prefix:
            raise ValueError('room runtime policy requires its declared execution prefix')
        if type(bootstrap_only) is not bool:
            raise ValueError("bootstrap_only must be explicit boolean")
        options.setdefault("bootstrap_policy", "takeoff_020m_4s_v1")
        if options["bootstrap_policy"] not in PROFILE_IDS:
            raise ValueError("main room method requires a registered takeoff profile")
        options.setdefault('depth_validity_policy', 'native_zero_disparity_unknown_v1')
        if options['depth_validity_policy'] not in ('native_zero_disparity_unknown_v1', 'native_solver_bounds_unknown'):
            raise ValueError('main room method requires a supported estimated depth validity policy')
        fixed = dict(variant="neutral", motion_policy="none")
        for key, value in fixed.items():
            if options.get(key, value) != value:
                raise ValueError("main room method requires " + key + "=" + value)
            options[key] = value
        options.setdefault("rgb_timing_policy", "actual_exposure_bracketed_v1")
        options.setdefault("rgb_queue_policy", "fifo")
        options.setdefault("max_duration_s", 90. if bootstrap_only else 300.)
        if bootstrap_only and options["max_duration_s"] != 90.:
            raise ValueError("bootstrap-only runtime diagnostic requires exactly 90 seconds")
        super().__init__(**options)
        self.room_runtime_policy = room_runtime_policy
        self.max_execution_prefix_s = float(max_execution_prefix_s)
        self.bootstrap_only = bootstrap_only
        self.planner_timing_policy = planner_timing_policy
        if planner_timing_policy != 'cold_independent_load_v1':
            from raum.perception.handoff import SnapshotHandoff
            self.pending_snapshot_handoff = SnapshotHandoff(self.config['episode_id'])
            self.snapshot_handoff = SnapshotHandoff(self.config['episode_id'])
        self._room_active_request = None
        self._room_issued = {}
        self._room_completed_commands = []

    def info(self):
        name = NAME + ("-bootstrap-only" if self.bootstrap_only else "")
        if self.room_runtime_policy != 'strict_v1':
            name += '-' + self.room_runtime_policy
        if self.planner_timing_policy != 'cold_independent_load_v1':
            name += '-' + self.planner_timing_policy
        if self.config["bootstrap_policy"] != "takeoff_020m_4s_v1":
            name += "-" + self.config["bootstrap_policy"]
        priors = ["estimated_gravity_frame_operational_bounds", "native_robot_start_allowance",
                  "authenticated_executed_command_completion"]
        if not is_default_planning_volume(getattr(self, 'planning_volume_m', None)):
            name += self._planning_volume_info_suffix()
            priors.append('explicit_estimated_gravity_frame_planning_volume_m')
        return MethodInfo(name,
            pose_access="none", needs_rgb=True, needs_intrinsics=True, needs_imu=True,
            conda_env="r3con", protocol="realtime_wall_v1", emits_decision_diagnostics=True,
            required_priors=priors, native_reconstruction=None)

    def prepare_planning(self):
        if self.planner_timing_policy == 'cold_independent_load_v1':
            return
        if self.context is not None or self.planner_owner is not None:
            raise RuntimeError('planner preparation must precede sensing on its persistent owner')
        started = time.monotonic()
        self.planner_owner = threading.get_ident()
        import hashlib
        import pickle
        import random
        import sys
        import torch
        root = str(Path(self.config['repo_root']).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        cuda = torch.device(self.config['device']).type == 'cuda'
        py_state, np_state = random.getstate(), np.random.get_state()
        cpu_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(self.config['device']) if cuda else None
        py_np_digest = lambda: hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state()), protocol=4)).hexdigest()
        rng = lambda: hashlib.sha256(pickle.dumps((py_np_digest(),
            torch.random.get_rng_state().numpy().tobytes(),
            torch.cuda.get_rng_state(self.config['device']).cpu().numpy().tobytes() if cuda else None), protocol=4)).hexdigest()
        before, py_np_before = rng(), py_np_digest()
        try:
            # mapping/__init__ imports mapping/utils.py's unused pretrained
            # LPIPS initializer. Its Torch random parameter initialization is
            # setup work; it must not consume the policy's future RNG stream.
            import utils.operations as operations
            import mapping.camera_new_utils as camera
            import mapping.renderability as renderability
            import mapping.voxel_map as voxel_map
            import planning.confidence_panorama as panorama
            import planning.utils as planning_utils
            during = rng()
            unexpected_rng_change = py_np_digest() != py_np_before
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.random.set_rng_state(cpu_state)
            if cuda:
                torch.cuda.set_rng_state(cuda_state, self.config['device'])
        modules = {module.__name__: module for module in (
            operations, camera, renderability, voxel_map, panorama, planning_utils)}
        if any(Path(root) not in Path(module.__file__).resolve().parents for module in modules.values()):
            raise RuntimeError('native preparation imported a module outside the configured R3CON checkout')
        probe = torch.zeros(1, device=self.config['device'])
        probe.add_(1.)
        if cuda:
            torch.cuda.synchronize(torch.device(self.config['device']))
        if unexpected_rng_change or rng() != before:
            raise RuntimeError('native dependency preparation changed RNG state')
        self._record(dict(event='planner_dependencies_prepared', episode_started=False,
            planner_owner_thread=self.planner_owner, device=self.config['device'],
            modules={name: module.__file__ for name, module in modules.items()},
            wall_s=time.monotonic()-started, rng_unchanged=True,
            rng_before_sha256=before, rng_during_import_sha256=during,
            rng_after_sha256=rng(), import_rng_restored=True,
            scientific_map_constructed=False, source_or_scene_data_consumed=False))
        if self.planner_timing_policy in ('roi_timing_navigation_prepared_v1', 'roi_timing_graph_keys_v1'):
            self._prepare_declared_grid(root)

    def _prepare_declared_grid(self, root):
        """Owner-only immutable geometry setup; no native map or observations."""
        if self.planner_owner != threading.get_ident():
            raise RuntimeError('declared grid preparation requires planner owner')
        from omegaconf import OmegaConf
        from raum.planning.navigation import GridCache
        from raum.planning.grid_setup import prime_declared_grid
        from raum.planning.evidence import occupancy_voxel_config, occupancy_grid_contract
        started = time.monotonic()
        config = OmegaConf.load(Path(root)/'config/mapper/incremental.yaml')
        requested = self._planning_map_options().get('occupancy_resolution_m')
        voxel_config = occupancy_voxel_config(config.voxel_map, requested)
        volume = normalize_planning_volume(getattr(self, 'planning_volume_m', None))
        grid_contract = occupancy_grid_contract(volume, voxel_config, requested)
        self.prepared_grid_cache = GridCache()
        receipt = prime_declared_grid(self.prepared_grid_cache, volume, voxel_config.map_resolution)
        receipt['occupancy_grid'] = grid_contract
        self._record(dict(event='declared_grid_header_prepared', planner_owner_thread=self.planner_owner,
            episode_started=False, wall_s=time.monotonic()-started, receipt=receipt,
            observed_masks_or_graph_constructed=False, source_or_scene_data_consumed=False))
        if self.planner_timing_policy == 'roi_timing_graph_keys_v1':
            from raum.planning.graph_keys import prepare_graph_key_table
            started = time.monotonic()
            self.prepared_graph_key_table = prepare_graph_key_table(self.prepared_grid_cache.header)
            if self.prepared_graph_key_table is None:
                raise RuntimeError('declared graph key table did not validate')
            self._record(dict(event='declared_graph_keys_prepared', planner_owner_thread=self.planner_owner,
                episode_started=False, wall_s=time.monotonic()-started,
                header_sha256=self.prepared_grid_cache.digest, cell_count=len(self.prepared_graph_key_table.native_keys),
                observed_masks_or_graph_constructed=False, source_or_scene_data_consumed=False))

    def planner_class(self, **options):
        options.update(self._planning_volume_options())
        limits = getattr(self, 'embodiment', None)
        if limits is None:  # recorded/legacy contexts that declare no motion limits
            options["speed"] = .35
            options.update(yaw_rate=np.pi / 6, pitch_rate=np.pi / 6)
        else:
            options.update(speed=limits['max_speed_m_s'], yaw_rate=limits['max_yaw_rate_rad_s'],
                           pitch_rate=limits['max_pitch_rate_rad_s'])
        options.update(room_runtime_policy=self.room_runtime_policy,
                       max_execution_prefix_s=self.max_execution_prefix_s)
        prepared = self.planner_timing_policy in ('roi_timing_navigation_prepared_v1', 'roi_timing_graph_keys_v1')
        options['neighbor_policy'] = ('canonical_keys_v1' if self.planner_timing_policy == 'roi_timing_graph_keys_v1'
            else 'canonical_native_v1' if prepared else 'original_v1')
        planner_type = self.room_planner_type or RoomPlanner
        planner = planner_type(context_provider=self._room_planning_context, trace_sink=self._record, **options)
        if prepared:
            planner._grid_cache = self.prepared_grid_cache
        if self.planner_timing_policy == 'roi_timing_graph_keys_v1':
            planner._graph_key_table = self.prepared_graph_key_table
        return planner

    def _planning_deadline(self, request):
        if self.room_runtime_policy == 'strict_v1':
            return super()._planning_deadline(request)
        # Original observation and request clocks, never reset at stage entry.
        # Reserve100ms for result serialization/transport/host admission.
        return min(self.context['deadline_monotonic_s'],
                   self.context['epoch_monotonic_s']+request['reference_time_s']+2.-.1,
                   request['submitted_monotonic_s']+2.-.1)

    def _room_planning_context(self):
        if self.bootstrap_only or self.takeoff_goal is None or self.takeoff_goal["terminal"] != "command_completed":
            raise RuntimeError("heavy room work forbidden before completed H4 or in bootstrap-only mode")
        snapshot, evidence, accepted = self.maps.planning_context()
        if self._room_active_request is None or threading.get_ident() != self.planner_owner:
            raise RuntimeError("room context requires one active pinned planner request")
        return (snapshot, evidence, accepted, time.monotonic() - self.context["epoch_monotonic_s"],
                copy.deepcopy(self._room_completed_commands), copy.deepcopy(self._room_active_request))

    def _room_issued_row(self, catalog, action):
        """Return only the selected row whose action is the exact issued reply."""
        selected=catalog['room_choice']['selected_row']
        if selected is not None:
            row=catalog['rows'][selected]
            if row['action']==action.to_dict():
                return copy.deepcopy(row)
        return None

    def plan(self, observation, *, state_ref, request):
        # H4's short control path remains in super.plan; never warm/rebuild a map
        # while the finite takeoff authority still needs lease renewals.
        if self.bootstrap_only and self.takeoff_goal is not None and self.takeoff_goal["terminal"] == "command_completed":
            owner = threading.get_ident()
            if self.planner_owner is not None and self.planner_owner != owner:
                raise RuntimeError("bootstrap-only replies retain the planner owner")
            with self.condition:
                if self.context is None or self.error:
                    raise RuntimeError("bootstrap diagnostic is outside its live episode")
                if (request["deadline_monotonic_s"] != self.context["deadline_monotonic_s"]
                    or request["state_ref"] != state_ref):
                    raise ValueError("bootstrap diagnostic request changed deadline or source")
                self._diagnostics = dict(bootstrap_only=True, metric_acquisition_released=False,
                                         heavy_catalog_invoked=False, startup_terminal=self.takeoff_goal["terminal"],
                                         startup_profile=get_profile(self.config["bootstrap_policy"]).to_dict())
            return self._hover("bootstrap-only post-H4 diagnostic hover", request)
        self._diagnostics = {}
        if self.planner is not None:
            self.planner.last_catalog = None
        self._room_active_request = copy.deepcopy(request)
        try:
            action = super().plan(observation, state_ref=state_ref, request=request)
            if isinstance(action, AgentAction) and self.planner is not None and self.planner.last_catalog is not None:
                catalog = self.planner.last_catalog
                row = self._room_issued_row(catalog,action)
                if row is not None and self._diagnostics.get("state") != "hover":
                    self._room_issued[request["request_id"]] = dict(request=copy.deepcopy(request),
                        source_ref=dict(anchor_id=request["anchor_id"], reference_time_s=request["reference_time_s"],
                                        state_ref=copy.deepcopy(state_ref)),
                        row=row, accepted=False, started=False, terminal=False, command_id=None)
            return action
        finally:
            self._room_active_request = None

    def on_action_feedback(self, feedback):
        super().on_action_feedback(feedback)  # Wire allowlist, chronology, H4 identity.
        issued = self._room_issued.get(feedback["request_id"])
        if issued is None:
            return  # No attempted/unowned command supplies room completion credit.
        if feedback["source_ref"] != issued["source_ref"] or issued["terminal"]:
            raise ValueError("room feedback changed pinned source or follows terminal command")
        event, command = feedback["event"], feedback["command_id"]
        if feedback["episode_time_s"] < issued["source_ref"]["reference_time_s"]:
            raise ValueError("room execution feedback predates its pinned source")
        if issued["command_id"] is not None and command != issued["command_id"]:
            raise ValueError("room feedback command identity mismatch")
        if event == "command_accepted":
            if issued["accepted"] or not command:
                raise ValueError("room command acceptance duplicated or missing identity")
            issued.update(accepted=True, command_id=command, accepted_time_s=feedback["episode_time_s"])
        elif event == "command_started":
            if not issued["accepted"] or issued["started"]:
                raise ValueError("room command start lacks matching acceptance")
            if feedback["episode_time_s"] < issued["accepted_time_s"]:
                raise ValueError("room command start precedes acceptance")
            issued["started"] = True
            issued["started_time_s"] = feedback["episode_time_s"]
        elif event in ("command_completed", "command_expired", "command_rejected"):
            issued["terminal"] = True
            if event == "command_completed":
                if not issued["accepted"] or not issued["started"] or command != issued["command_id"]:
                    raise ValueError("room completion lacks authenticated acceptance/start")
                if feedback["episode_time_s"] < issued["started_time_s"]:
                    raise ValueError("room completion precedes its actual start")
                start = issued["request"]["submitted_monotonic_s"] - self.context["epoch_monotonic_s"]
                completed = dict(action_id=command, region_id=issued["row"]["region_id"], completed=True,
                    terminal_boundary_s=feedback["episode_time_s"], source_start_s=start,
                    request_id=feedback["request_id"], source_ref=copy.deepcopy(issued["source_ref"]))
                self._room_command_completed(completed, issued["row"])
                self._room_completed_commands.append(completed)
                self._record(dict(event="room_authenticated_command_completed", command=completed))

    def _room_command_completed(self, completed, row):
        """Default single-owner policy credit; split variants hand off feedback."""
        if self.planner is not None:
            self.planner._choice_history[completed['source_start_s']] = copy.deepcopy(row)


def build(options):
    options = dict(options)
    if options.pop("input_mode", "minimal") != "minimal":
        raise ValueError("main room method requires minimal causal sensor inputs")
    for key in HARNESS_UNUSED:
        options.pop(key, None)
    return RaumRoomAgent(**options)


build.activebench_factory_inputs = {"schema": "activebench_factory_inputs_v1", "requires": []}
