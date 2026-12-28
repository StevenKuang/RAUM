import torch
from lietorch import SE3
from modules.droid_net import DroidNet
from depth_video import DepthVideo
from motion_filter import MotionFilter
from track_frontend import TrackFrontend
from track_backend import TrackBackend, bounded_gba_settings, PassTrigger, PassJournal, pose_change, WindowedBackend, StoredFlowResolver
from util.trajectory_filler import PoseTrajectoryFiller
from util.utils import load_config

from collections import OrderedDict
from torch.multiprocessing import Process, Queue
from gs_backend import GSBackEnd
from pgo_buffer import PGOBuffer

import numpy as np
import os
import json
import threading
import queue
import time
from util.poses import to_se3_vec
from modules.trt_runner import UpdateModuleTRTRunner
def parse_extra_params(args, config):
    args.init_g = np.array(config['IMU']['init_g'])
    args.init_bg = np.array(config['IMU']['init_bg'])
    args.init_ba = np.array(config['IMU']['init_ba'])
    args.imu_scale = config.get('IMU', {}).get('imu_scale', 1.0)
    if 'livo2' in args.imagedir.lower():    
        args.Tcb_np = np.loadtxt(os.path.join(args.imagedir, '..', 'extrinsics.txt'))        
    else:
        args.Tcb_np = np.array(config['IMU']['Tcb_np'])
    if args.imus is not None:
        args.imus = np.array(args.imus, dtype=np.float64, copy=True)
        if args.imus.ndim != 2 or args.imus.shape[1] != 7:
            raise ValueError('IMU input must have columns [t,gx,gy,gz,ax,ay,az]')
        if not np.isfinite(args.imus).all() or np.any(np.diff(args.imus[:, 0]) <= 0):
            raise ValueError('IMU input must be finite with strictly increasing timestamps')
        if not getattr(args, 'imu_is_si_seconds', False):
            if config['IMU']['imu_in_nanoseconds']:
                args.imus[:, 0] /= 1e9
            args.imus[:, 0] += config['IMU']['imu_time_offset']
            args.imus[:, -3:] *= args.imu_scale
    args.Tcb = SE3(torch.tensor(to_se3_vec(args.Tcb_np), dtype=torch.float, device='cuda')[None, None])
    return args

class Estimator:
    def __init__(self, args):
        super(Estimator, self).__init__()
        prepared = getattr(args, 'prewarmed_models', None)
        if prepared is None:
            self.load_weights(args.weights)
        else:
            self.net = prepared['net']
        self.config = config = load_config(args.config)
        args = parse_extra_params(args, config)
        self.args = args
        self.online_surface_only = GSBackEnd.validate_online_surface_owner(config, args)
        self.gsmapping = args.gsmapping
        self.shared_surface = config.get('Mapping', {}).get('shared_surface', False)
        if type(self.shared_surface) is not bool:
            raise ValueError('Mapping.shared_surface must be Boolean')
        if self.shared_surface and (not self.gsmapping or config.get('Training', {}).get('parallel', False)):
            raise ValueError('Shared surface requires Gaussian mapping with one synchronous owner')
        self.async_surface = config.get('Mapping', {}).get('async_surface', False)
        if type(self.async_surface) is not bool:
            raise ValueError('Mapping.async_surface must be Boolean')
        if self.async_surface and not (self.shared_surface and self.online_surface_only):
            raise ValueError('Asynchronous surface mapping requires the online shared-surface owner')
        self.surface_context = {}
        self.surface_source_lookup = None
        self._surface_ba_steps = None
        self._surface_noop_skips = 0
        from util.frame_store import DiskFrameStore
        self.images = DiskFrameStore(args.output)
        self.final_frame_policy = config.get('Mapping', {}).get('final_frames', 'keyframes')
        if self.final_frame_policy not in ('keyframes', 'all'):
            raise ValueError('Mapping.final_frames must be keyframes or all')
        if (self.final_frame_policy == 'all' and
                not config.get('Mapping', {}).get('final_refinement', True)):
            raise ValueError('All-frame mapping requires final refinement')
        self.all_frame_mapping_report = None

        # store images, depth, poses, intrinsics (shared between processes)
        self.video = DepthVideo(config, args, args.image_size, args.buffer)

        # filter incoming frames so that there is enough motion
        self.filterx = MotionFilter(self.net, self.video, config, config["Tracking"]["disable_mono"])
        if prepared is not None:
            if prepared.get('moge_prior') is not None:
                self.filterx.moge_prior = prepared['moge_prior']
            if self.video.dynamics is not None:
                self.video.dynamics.model = prepared['dynamic_model']

        update_op = UpdateModuleTRTRunner.try_create(self.net)
        # update_op = None # use original update operator
        # frontend process
        self.frontend = TrackFrontend(self.net, self.video, config["Tracking"]["frontend"], args, update_op=update_op)

        # backend process
        self.backend = TrackBackend(self.net, self.video, config["Tracking"]["backend"])

        # 3dgs
        self.gs = GSBackEnd(config, self.args.output, args, args.gsvis)
        training_cfg = config.get("Training", {})
        self._gs_parallel = training_cfg.get("parallel", False)
        self._gs_error = None
        if self.gsmapping:
            self.video.gs = self.gs
            self.gs.video = self.video
            if self._gs_parallel:
                queue_size = training_cfg.get("queue_size", 2)
                self._gs_queue = queue.Queue(maxsize=queue_size)  # keep at most queue_size pending packets; older ones are dropped
                self._gs_thread = threading.Thread(target=self._gs_worker, daemon=True)
                self._gs_thread.start()
            if self.async_surface:
                self._start_surface_worker()
        # post processor - fill in poses for non-keyframes
        self.traj_filler = PoseTrajectoryFiller(self.net, self.video)

        # # visualizer
        if args.droidvis:
            from util.estimator_visualization import estimator_visualization
            self.visualizer = Process(target=estimator_visualization, args=(self.video,))
            self.visualizer.start()
    
        # visualizer
        if args.rerunvis or getattr(args, 'rerun_record', False):
            from util.estimator_visualization_rerun import estimator_visualization_rerun
            self.visualizer = Process(
                target=estimator_visualization_rerun,
                args=(self.video,),
                kwargs=dict(
                    web_port=9876,                           # HTTP port for the web viewer
                    grpc_port=9877,                          # gRPC port for the data stream
                    enable_viewer=args.rerunvis,
                    record_path=(f"{self.args.output}/rerun_stream.rrd"
                                 if getattr(args, 'rerun_record', False) else None),
                )
            )
            self.visualizer.start()
        # global PGBA backend
        self.pgba = config["Tracking"]["pgba"]["active"]
        # ActiveBench (opt-in): the same loop detection and PGBA run inline on the
        # estimator owner thread inside track(); no background thread.
        self.pgba_synchronous = bool(config["Tracking"]["pgba"].get("synchronous", False)) and not self.pgba
        # Optional bound: a synchronous PGBA run that rescales any keyframe by more than
        # this factor (either way) is reverted and its loop edges dropped.
        self.pgba_max_scale_ratio = config["Tracking"]["pgba"].get("max_scale_ratio")
        if self.pgba_max_scale_ratio is not None and not float(self.pgba_max_scale_ratio) > 1.:
            raise ValueError('pgba max_scale_ratio must exceed 1')
        # Optional bound (ActiveBench, bounded_gba_v1): a synchronous PGBA run that moves any keyframe
        # (w2c translation) by more than this many metres is reverted and its loop edges dropped: a
        # loop correction cannot exceed the accumulated drift, so a larger move is a wrong loop edge.
        self.pgba_max_move_m = config["Tracking"]["pgba"].get("max_move_m")
        if self.pgba_max_move_m is not None and (isinstance(self.pgba_max_move_m, bool)
                                                 or not float(self.pgba_max_move_m) > 0.):
            raise ValueError('pgba max_move_m must be a positive number of metres')
        self.pgba_rejected = 0
        # ActiveBench (opt-in): periodic global (inertial) BA on the owner thread, every
        # this many seconds of keyframe time after metric initialization, at the start of
        # a track (before its frontend). The final global BA stays configured separately.
        backend_config = config["Tracking"].get("backend", {})
        self.periodic_global_ba_s = backend_config.get("periodic_global_ba_s")
        self.periodic_global_ba_steps = int(backend_config.get("periodic_global_ba_steps", 7))
        if self.periodic_global_ba_s is not None and not float(self.periodic_global_ba_s) > 0:
            raise ValueError('periodic_global_ba_s must be positive')
        self._last_global_ba_s = None
        self.global_ba_runs = 0
        # Cumulative PGBA scale per keyframe source; the shared surface applies it to
        # Gaussians by birth source (absolute values: surface packets may be replaced).
        self._source_scales = {}
        if self.pgba or self.pgba_synchronous:
            pgba_update_op = UpdateModuleTRTRunner.try_create(self.net, pgba=True)
            self.video.pgobuf = PGOBuffer(
                self.net, self.video, self.frontend,
                config["Tracking"]["pgba"], args, update_op=pgba_update_op
            )

            # Use a thread-safe queue for communication *within the same process*
            self.LC_data_queue = queue.Queue()
            self.video.pgobuf.set_LC_data_queue(self.LC_data_queue)
        if self.pgba:
            # Detect loop candidates in a background thread; track() applies PGBA.
            self.mp_backend = threading.Thread(
                target=self.video.pgobuf.spin,
                daemon=True,
            )
            torch.cuda.set_device(0)
            _ = torch.empty(1, device="cuda")
            torch.cuda.synchronize()
            self.mp_backend.start()
        # ActiveBench (opt-in, bounded_gba_v1): bounded global-BA variants of the 2026-11-03 GBA study.
        # None of their keys is present by default; then nothing below runs (see track_backend.py).
        self.bounded_gba = bounded_gba_settings(config["Tracking"])
        self._bounded_passes = []   # (name, tag, PassTrigger, runner) in execution order
        self._lc_triggers = []      # triggers fed by loop-candidate events
        self._lc_detector = None    # standalone PGOBuffer detector (never video.pgobuf, never solving)
        self._periodic_lc = None    # lc_queue gate of the periodic GBA (V3)
        self._periodic_nms = self._periodic_radius = None
        self._pgba_min_interval_s = None
        self._last_pgba_s = None
        self.lc_events = 0
        self._bounded_runs = {}
        self.bounded_gba_pose_revisions = 0  # passes that rewrote keyframe poses (not a gauge change)
        self._gba_journal = PassJournal(args.output)
        if self.bounded_gba is not None:
            settings = self.bounded_gba
            self._pgba_min_interval_s = settings['pgba_min_interval_s']
            if settings['windowed_gba'] is not None:
                pass_settings = settings['windowed_gba']
                self._bounded_passes.append(('windowed_gba', 'WGBA',
                    PassTrigger(pass_settings['trigger'], pass_settings['min_interval_s']),
                    WindowedBackend(self.net, self.video, config["Tracking"]["backend"], pass_settings)))
            if settings['stored_flow_resolve'] is not None:
                pass_settings = settings['stored_flow_resolve']
                self._bounded_passes.append(('stored_flow_resolve', 'SFR',
                    PassTrigger(pass_settings['trigger'], pass_settings['min_interval_s']),
                    StoredFlowResolver(self.video, lambda: self.frontend.graph, pass_settings)))
            self._lc_triggers = [trigger for _, _, trigger, _ in self._bounded_passes if trigger.mode == 'lc_queue']
            if settings['periodic_trigger'] == 'lc_queue':
                self._periodic_lc = PassTrigger('lc_queue', self.periodic_global_ba_s)
                self._lc_triggers.append(self._periodic_lc)
            self._periodic_nms, self._periodic_radius = settings['periodic_nms'], settings['periodic_radius']
            if self._lc_triggers and not (self.pgba or self.pgba_synchronous):
                # The same loop-candidate detector as synchronous PGBA (PGOBuffer.spin_once), run inline
                # after the frontend. It is deliberately not video.pgobuf: that attribute makes the
                # frontend's retired edges feed relative-pose factors, and no PGBA solve runs here.
                self._lc_detector = PGOBuffer(self.net, self.video, self.frontend,
                                              dict(pgba_thresh=settings['lc_thresh']), args)
                self._lc_detector.set_LC_data_queue(queue.Queue())

    def load_weights(self, weights):
        """ load trained model weights """
        self.net = DroidNet()
        state_dict = OrderedDict([
            (k.replace("module.", ""), v) for (k, v) in torch.load(weights).items()])
        state_dict["update.weight.2.weight"] = state_dict["update.weight.2.weight"][:2]
        state_dict["update.weight.2.bias"] = state_dict["update.weight.2.bias"][:2]
        state_dict["update.delta.2.weight"] = state_dict["update.delta.2.weight"][:2]
        state_dict["update.delta.2.bias"] = state_dict["update.delta.2.bias"][:2]
        self.net.load_state_dict(state_dict)
        self.net.to("cuda:0").eval()
    
    def _gs_worker(self):
        """Background thread: consumes mapping packets and runs GS optimization."""
        while True:
            data = self._gs_queue.get()
            try:
                if data is None:
                    return
                if self._gs_error is None:
                    self.gs.process_track_data(data)
            except Exception as exc:
                # Keep draining the queue so a failed worker cannot deadlock join().
                self._gs_error = exc
            finally:
                self._gs_queue.task_done()

    def _start_surface_worker(self):
        """Asynchronous online surface: one mapping thread owns GS transactions."""
        self._surface_condition = threading.Condition()
        self._surface_mailbox = None          # latest packet only
        self._surface_stop = False
        self._surface_busy = False
        self._surface_stats = dict(posted=0, replaced=0, stale=0, completed=0)
        self.latest_surface = None            # (token, snapshot) of the newest completed transaction
        self._surface_view = self._read_surface_view(0)
        self._surface_thread = threading.Thread(target=self._surface_worker, name='estimator-surface', daemon=True)
        self._surface_thread.start()

    def _read_surface_view(self, revision):
        """GS state the tracking thread may read while a transaction runs."""
        gs = self.gs
        with gs._gaussian_lock:
            return dict(revision=revision, seeded=frozenset(gs._surface_seeded),
                        pose_keys=frozenset(gs._surface_poses.keys()), nonempty=bool(len(gs.gaussians.get_xyz)),
                        map_generation=gs._map_generation)

    def _post_surface(self, packet):
        with self._surface_condition:
            if self._gs_error is not None:
                raise RuntimeError('Background Gaussian mapping failed: %r' % (self._gs_error,)) from self._gs_error
            self._surface_stats['replaced'] += self._surface_mailbox is not None
            self._surface_stats['posted'] += 1
            self._surface_mailbox = packet
            self._surface_condition.notify()

    def _surface_worker(self):
        while True:
            with self._surface_condition:
                while self._surface_mailbox is None and not self._surface_stop:
                    self._surface_condition.wait()
                if self._surface_stop:
                    return
                packet, self._surface_mailbox = self._surface_mailbox, None
                self._surface_busy = True
            try:
                view = self._surface_view
                if packet['surface_view_revision'] != view['revision']:
                    self._surface_stats['stale'] += 1  # built from an older GS state
                    continue
                # Same (default) stream as tracking: the native extensions assume it.
                # Host-side work overlaps; mapping needs autograd, as when inline.
                before = self.gs._surface_revision
                self.gs.process_track_data(packet)
                snapshot = (self.gs.surface_snapshot(native_context=packet['native_context'],
                                **({'device_copy': True} if getattr(self, 'incremental_surface', False) else {}))
                            if self.gs._surface_revision != before and self.gs.initialized
                            and self.gs._surface_metadata is not None else None)
                if snapshot is not None:
                    snapshot['metadata']['asynchronous'] = True
                    self.latest_surface = (object(), snapshot)
                    self._surface_stats['completed'] += 1
                self._surface_view = self._read_surface_view(view['revision'] + 1)
            except Exception as error:
                import traceback
                with open(os.path.join(self.args.output, 'surface-worker-error.txt'), 'w') as stream:
                    stream.write(traceback.format_exc())
                self._gs_error = error
                return
            finally:
                with self._surface_condition:
                    self._surface_busy = False
                    self._surface_condition.notify_all()

    def stop_surface_worker(self):
        if getattr(self, '_surface_thread', None) is None:
            return
        with self._surface_condition:
            self._surface_stop = True
            self._surface_condition.notify_all()
        self._surface_thread.join()
        self._surface_thread = None

    def _online_surface_state(self, lookup):
        """Exact mutation witnesses for the synchronous online surface owner.

        Keep references alongside identity/version witnesses so replacement
        tensors cannot recycle a cached Python identity. No payload is copied.
        Missing counters or unversioned tensors disable reuse conservatively.
        """
        video, gs = self.video, self.gs
        references = [video, gs, video.dynamics]
        def tensors(owner, names):
            result = []
            for name in names:
                value = getattr(owner, name, None)
                if value is None:
                    result.append(None)
                else:
                    references.append(value)
                    result.append((id(value), value._version, tuple(value.shape)))
            return tuple(result)
        try:
            n = video.counter.value
            inventory = tuple((video.kf_source_indices[i], float(video.kf_stamps[i]),
                lookup.get(video.kf_source_indices[i], {}).get('source_id')) for i in range(n))
            updates = video.dynamics.updates if video.dynamics is not None else None
            inputs = (id(video), inventory,
                tuple(video.solver_stats[k] for k in ('visual_ba_steps', 'inertial_ba_steps')),
                video.dynamics_geometry_generation, video.dynamics_geometry_revision,
                id(video.dynamics), updates,
                self.surface_context.get('depth_validity_policy', 'native_zero_disparity_unknown_v1'),
                tensors(video, ('tstamp', 'poses', 'disps_up', 'intrinsics', 'images', 'normals')),
                tensors(video.dynamics, ('uncertainties', 'observed', 'theta')))
            with gs._gaussian_lock:
                model = gs.gaussians
                references.extend((model, getattr(model, 'optimizer', None), gs._surface_metadata))
                state = (id(gs), gs._map_generation, gs._surface_revision, gs.iteration_count,
                    gs.initialized, gs.online_iterations, gs.max_views, id(gs._surface_metadata),
                    tuple(sorted(gs._surface_seeded)), tensors(model, ('_xyz', '_scaling', '_rotation',
                        '_features_dc', '_features_rest', '_opacity', 'unique_kfIDs', 'n_obs',
                        'max_radii2D', 'xyz_gradient_accum', 'denom')),
                    id(model), id(getattr(model, 'optimizer', None)),
                    tuple((source, id(value), value._version, tuple(value.shape))
                          for source, value in gs._surface_poses.items()))
                references.extend(gs._surface_poses.values())
            return (inputs, state), references
        except (AttributeError, KeyError, RuntimeError, TypeError):
            return None

    def _seed_support_maps(self, frames):
        """Mapping.seed_support_policy disparity_information_v1 (2026-11-05): for each seed candidate keyframe with
        active frontend edges, the relative disparity standard deviation 1/sqrt(C)/disparity on the 1/8 BA grid,
        C being the BA's per-pixel disparity information summed over the edges ii == k (raum_backends.proj_trans,
        w * Jz^2 with the current flow weights, as in JDSA). Low flow weight (textureless or unmatched pixels) and
        missing translation to the neighbours both give large values. Keyed by source index (video.tstamp);
        frames without active edges are absent and the backend leaves them unmasked."""
        import raum_backends
        graph = self.frontend.graph
        wanted = sorted({int(k) for k in torch.as_tensor(frames).reshape(-1).tolist()})
        if not wanted or graph.ii.numel() == 0:
            return {}
        with self.video.get_lock():
            selected = torch.isin(graph.ii, torch.as_tensor(wanted, device=graph.ii.device))
            if not bool(selected.any()):
                return {}
            ii, jj = graph.ii[selected], graph.jj[selected]
            t1 = int(max(ii.max().item(), jj.max().item())) + 1
            ht, wd = self.video.disps.shape[1:]
            target = graph.target[:, selected].reshape(-1, ht, wd, 2).permute(0, 3, 1, 2).contiguous()
            weight = graph.weight[:, selected].reshape(-1, ht, wd, 2).permute(0, 3, 1, 2).contiguous()
            information, _ = raum_backends.proj_trans(self.video.poses[:t1].contiguous(), self.video.disps[:t1].contiguous(),
                                                      self.video.intrinsics, target, weight, ii, jj)
            keyframes = torch.unique(ii)
            information = information.reshape(len(keyframes), ht, wd)
            disparity = self.video.disps[keyframes]
            rel = information.clamp_min(1e-12).rsqrt() / disparity.clamp_min(1e-6)
            sources = self.video.tstamp[keyframes].long().tolist()
        rel = rel.float().cpu().numpy()
        if getattr(self, 'config', {}).get('Mapping', {}).get('seed_support_dump', False):
            # Calibration diagnostic (evaluation only, off by default): each candidate's map, the disparity and the
            # information it was computed from, once per source, beside the worker outputs.
            directory = os.path.join(self.args.output, 'seed_support_dump')
            os.makedirs(directory, exist_ok=True)
            disparity, information = disparity.float().cpu().numpy(), information.float().cpu().numpy()
            for row, source in enumerate(sources):
                path = os.path.join(directory, 'source_%08d.npz' % int(source))
                if not os.path.exists(path):
                    np.savez_compressed(path, rel_sigma=rel[row].astype(np.float16), disparity=disparity[row],
                                        information=information[row], source_index=int(source))
        return {int(source): rel[row] for row, source in enumerate(sources)}

    def _moge_surface_depths(self, rows):
        """Mapping.surface_depth_source moge_jdsa_v1 / moge_median_v1: camera-z depth of the keyframe rows from their
        full-resolution MoGe-2 inverse depth, scaled by the JDSA field or by the windowed median BA / MoGe ratio."""
        from depth_video import moge_agreement_mask, moge_median_scales, moge_supported_scales, moge_surface_depth
        rows = torch.as_tensor(rows, dtype=torch.long).cpu()
        unscaled = torch.zeros(len(rows), dtype=torch.bool)
        rel_maps = None
        if self.video.surface_depth_source == 'moge_median_v1' and self.video.surface_moge_support is not None:
            # The scale is measured only where the BA constrains the disparity (seed-support maps); a keyframe
            # without enough such pixels borrows the scale of the recent measured ones, or is not seeded.
            sources = self.video.tstamp[rows.to(self.video.tstamp.device)].long().tolist()
            device_rows = rows.to(self.video.disps.device)
            rel_maps = self._seed_support_maps(rows)
            values, kinds = moge_supported_scales(sources, self.video.disps[device_rows], self.video.disps_prior[device_rows],
                rel_maps, self.video.surface_moge_scale_cache, self.video.surface_moge_support,
                self.video.surface_moge_window if self.video.surface_moge_window > 1 else 10)
            for kind in kinds:
                self.video.surface_moge_stats[kind] += 1
            for source, value in zip(sources, values):
                if value is not None:
                    self.video.surface_moge_seed_scale.setdefault(int(source), float(value))
            unscaled = torch.tensor([v is None for v in values], dtype=torch.bool)
            grids = torch.tensor([1. if v is None else v for v in values])[:, None, None].expand(-1, 2, 2)
        elif self.video.surface_depth_source == 'moge_median_v1':
            n = int(rows.max()) + 1 if len(rows) else 0
            scales = moge_median_scales(self.video.disps[:n], self.video.disps_prior[:n], rows.tolist(),
                                        self.video.surface_moge_window)
            grids = scales[:, None, None].expand(-1, 2, 2)
        else:
            grids = self.video.dscales[rows.to(self.video.dscales.device)].to(device='cpu')
        depth = moge_surface_depth(self.video.mono_disps_full[rows], grids)
        depth[unscaled] = 0.  # no metric scale for this keyframe yet: not seeded, not supervised
        stats = self.video.surface_moge_stats
        stats['rows'] += len(rows)
        stats['valid'] += int((depth > 0).sum())
        if self.video.surface_moge_agreement is not None:
            from native_joint_state import disparity_depth
            policy = self.surface_context.get('depth_validity_policy', 'native_zero_disparity_unknown_v1')
            ba = torch.from_numpy(disparity_depth(self.video.disps_up[rows].numpy(), policy)[0])
            disagree = moge_agreement_mask(depth, ba, self.video.surface_moge_agreement)
            stats['disagreeing'] += int(disagree.sum())
            depth[disagree] = 0.
        if getattr(self.video, 'publish_surface_depth', False):
            # Mapping.publish_surface_depth: the scaled rows, exactly as the map receives them here (committed
            # scale, agreement-masked), recorded on the native 1/8 grid for the joint-state publication
            # (depth_video.surface_depth_publication); unscaled rows stay pending until a dispatch scales them.
            from depth_video import surface_depth_publication
            scaled = [k for k, u in enumerate(unscaled.tolist()) if not u]
            if scaled:
                sources = self.video.tstamp[rows.to(self.video.tstamp.device)].long().tolist()
                mapping = getattr(self, 'config', {}).get('Mapping', {})
                support, max_rel = None, None
                if mapping.get('seed_support_policy', 'none') != 'none':
                    support = rel_maps if rel_maps is not None else self._seed_support_maps(rows)
                    max_rel = float(mapping.get('seed_support_max_rel_sigma', .25))
                self.video.surface_published.update(surface_depth_publication(
                    depth[scaled].numpy(), [sources[k] for k in scaled], support, max_rel))
        return depth

    def call_gs(self, viz_idx, dposes=None, dscale=None, final=False, update_idx=None, blocking=False):
        timing = getattr(self, '_gs_export_timing', None)
        if timing is not None:
            timing['spans']['gs_dispatch']['start'] = time.monotonic()
            timing['gs_outcome'] = 'failed_or_incomplete_dispatch'
            before_surface_revision = getattr(self.gs, '_surface_revision', None)
            # Diagnostic only (timing mode): how long the shared default stream is busy
            # with queued work (e.g. the asynchronous surface mapping) at dispatch entry.
            if torch.cuda.is_initialized():  # never initialize CUDA for a diagnostic
                torch.cuda.synchronize()
            timing['gs_dispatch_stream_wait_s'] = time.monotonic() - timing['spans']['gs_dispatch']['start']
        try:
            reuse_owner = self.shared_surface and getattr(self, 'online_surface_only', False)
            previous = getattr(self, '_surface_noop_state', None) if reuse_owner else None
            previous_token = getattr(self, '_surface_content_token', None) if reuse_owner else None
            if reuse_owner:
                # An exception, gated return or uncommitted attempt must not leave
                # an older successful signature available for the next call.
                self._surface_noop_state = None
                self._surface_content_token = None
            if not self.gsmapping:
                if timing is not None: timing['gs_outcome'] = 'mapping_disabled'
                return
            preparation_started = time.monotonic()
            if self.shared_surface:
                # This is independent of the GUI and includes BA-only/cull transactions.
                if not self.video.IMU_initialized or self.video.solver_stats['inertial_ba_steps'] <= 0:
                    if timing is not None: timing['gs_outcome'] = 'not_metric_or_no_inertial_ba'
                    return
                if dscale is not None and not torch.all(dscale == 1):
                    raise ValueError('Shared surface supports rigid BA corrections; non-rigid PGBA scale updates are unsupported')
                # Synchronous PGBA scales reach the surface as absolute per-source values.
                original_idx = torch.as_tensor(viz_idx, dtype=torch.long, device='cpu')
                n = self.video.counter.value
                viz_idx = torch.arange(n, device=self.video.poses.device)
                steps = tuple(self.video.solver_stats[k] for k in ('visual_ba_steps', 'inertial_ba_steps'))
                lookup = self.surface_source_lookup
                if lookup is None:
                    lookup = getattr(self.video.dynamics, 'source_lookup', {})
                asynchronous = getattr(self, 'async_surface', False)
                reuse = reuse_owner and not final and not self._gs_parallel and not asynchronous
                view = self._surface_view if asynchronous else None
                if reuse:
                    current = self._online_surface_state(lookup)
                    if (not len(original_idx) and dposes is None and dscale is None and update_idx is None
                            and self._gs_error is None and current is not None and previous is not None
                            and current[0] == previous[0] and self.gs._surface_metadata is not None):
                        self._surface_noop_state = current
                        self._surface_content_token = previous_token
                        self._surface_noop_skips = getattr(self, '_surface_noop_skips', 0) + 1
                        if timing is not None: timing['gs_outcome'] = 'noop_unchanged_surface'
                        return
                    previous_revision = getattr(self.gs, '_surface_revision', None)
                # Release old tensor references before allocating real transaction
                # payloads, including when the map/storage has been replaced.
                previous = current = None
                from native_joint_state import disparity_depth
                depth_policy = self.surface_context.get('depth_validity_policy', 'native_zero_disparity_unknown_v1')
                if getattr(self.gs, 'local_updates', False):
                    # Same checks and counts, recomputed only for frames whose disparity
                    # changed since the last call (byte comparison); the count is a pure
                    # function of the frame, so buffer shifts only cost a recount.
                    from native_joint_state import STRICT_POLICY, SOLVER_BOUNDS_POLICY
                    cache = getattr(self, '_disparity_counts', None)
                    if cache is None or cache[0] != depth_policy:
                        cache = self._disparity_counts = (depth_policy, {})
                    counts = cache[1]
                    for index in [i for i in counts if i >= n]:
                        del counts[index]
                    valid_counts = []
                    for index in range(n):
                        frame = self.video.disps_up[index]
                        entry = counts.get(index)
                        if entry is None or not torch.equal(entry[0], frame):
                            values = frame.numpy()
                            if values.dtype.kind != 'f' or not np.isfinite(values).all() or np.any(values < 0):
                                raise FloatingPointError('nonfinite or negative native disparity')
                            valid = values > 0
                            if depth_policy == STRICT_POLICY and not valid.all():
                                raise FloatingPointError('nonpositive native disparity')
                            if depth_policy == SOLVER_BOUNDS_POLICY:
                                valid &= (values > np.float32(.001)) & (values < 10)
                            entry = counts[index] = (frame.clone(), int(np.count_nonzero(valid)))
                        valid_counts.append(entry[1])
                    pixels_per_frame = int(self.video.disps_up.shape[1]) * int(self.video.disps_up.shape[2])
                    depths = None
                else:
                    disparity = self.video.disps_up[:n].to(device='cpu')
                    depth_array, valid_array = disparity_depth(disparity.numpy(), depth_policy)
                    depths, valid = torch.from_numpy(depth_array), torch.from_numpy(valid_array)
                    valid_counts = np.count_nonzero(valid_array, axis=(1, 2)).tolist()
                    pixels_per_frame = int(valid_array.shape[1]) * int(valid_array.shape[2])
                    if getattr(self.video, 'surface_depth_source', 'ba_v1') != 'ba_v1':
                        depths = self._moge_surface_depths(torch.arange(n))
                        valid_counts = (depths > 0).sum(dim=(1, 2)).tolist()
                if timing is not None: timing.setdefault('gs_dispatch_marks', {})['depth_ready'] = time.monotonic()
                surface_data = dict(
                    seed_source_indices=[self.video.kf_source_indices[int(i)] for i in original_idx.tolist()],
                    source_times_s=[float(self.video.kf_stamps[i]) for i in range(n)],
                    source_ids=[lookup.get(self.video.kf_source_indices[i], {}).get('source_id') for i in range(n)],
                    depth_valid_pixel_counts=valid_counts,
                    depth_unknown_pixel_counts=[pixels_per_frame - count for count in valid_counts],
                    native_context=dict(self.surface_context),
                    frontend_dirty=bool(len(original_idx)) or steps != self._surface_ba_steps)
                source_scales = getattr(self, '_source_scales', None)
                if source_scales:
                    surface_data['source_scales'] = torch.tensor(
                        [source_scales.get(int(source), 1.) for source in self.video.tstamp[:n].tolist()],
                        dtype=torch.float64)
                if not reuse:
                    self._surface_ba_steps = steps
                supervision_positions = torch.arange(n, dtype=torch.long)
                if getattr(self, 'online_surface_only', False) and not final:
                    sources = self.video.tstamp[:n].to(device='cpu').long().tolist()
                    candidates = set(surface_data['seed_source_indices'])
                    seeded = view['seeded'] if view is not None else self.gs._surface_seeded
                    retained_seeded = [source for source in sources if source in seeded]
                    required = candidates | set(retained_seeded[-self.gs.max_views:])
                    supervision_positions = torch.tensor([k for k, source in enumerate(sources)
                                                         if source in required], dtype=torch.long)
                    if getattr(self.gs, 'surface_supervision_policy', 'candidate_union_v1') == 'unseeded_window_v1':
                        from gs_backend import surface_supervision_positions
                        selected, supervision = surface_supervision_positions(sources, candidates, seeded,
                            view['pose_keys'] if view is not None else self.gs._surface_poses.keys(),
                            view['nonempty'] if view is not None else bool(len(self.gs.gaussians.get_xyz)), self.gs.max_views,
                            policy=self.gs.surface_supervision_policy, online=True)
                        supervision_positions = torch.tensor(selected, dtype=torch.long)
                        if timing is not None: timing['surface_supervision'] = supervision
                surface_data['supervision_source_positions'] = supervision_positions
                if timing is not None: timing.setdefault('gs_dispatch_marks', {})['supervision_ready'] = time.monotonic()
                supervision_depths = None
                if depths is None:
                    rows = supervision_positions.to(self.video.disps_up.device)
                    if getattr(self.video, 'surface_depth_source', 'ba_v1') != 'ba_v1':
                        # The map's depth: MoGe-2 at full resolution, aligned to the BA metric scale.
                        supervision_depths = self._moge_surface_depths(rows.cpu())
                    else:
                        supervision_depths = torch.from_numpy(disparity_depth(
                            self.video.disps_up[rows].to(device='cpu').numpy(), depth_policy)[0])
            if (self.config.get('LivePreview', {}).get('defer_mapping_until_imu', False)
                    and not self.video.IMU_initialized and not final):
                if timing is not None: timing['gs_outcome'] = 'preview_metric_gate'
                return
            if self._gs_error is not None:
                raise RuntimeError('Background Gaussian mapping failed') from self._gs_error
            if timing is not None: timing.setdefault('gs_dispatch_marks', {})['payload_start'] = time.monotonic()
            payload_idx = (supervision_positions if self.shared_surface else viz_idx.to(device='cpu'))
            data = {'viz_idx':  viz_idx.to(device='cpu'),
                    'tstamp':   self.video.tstamp[viz_idx].to(device='cpu'),
                    'poses':    self.video.poses[viz_idx].to(device='cpu'),
                    'images':   self.video.images[payload_idx],
                    'normals':  self.video.normals[payload_idx],
                    'depths':   ((supervision_depths if depths is None else depths[supervision_positions])
                                 if self.shared_surface else 1./self.video.disps_up[viz_idx.cpu()].to(device='cpu')),
                    'intrinsics':   self.video.intrinsics[viz_idx].to(device='cpu') * 8,
                    'pose_updates':  dposes.to(device='cpu') if dposes is not None else None,
                    'scale_updates': dscale.to(device='cpu') if dscale is not None else None,
                    'update_idx': update_idx.to(device='cpu') if update_idx is not None else None}
            if self.gs.live_preview:
                data['sensor_ns'] = [round(self.video.kf_stamps[int(i)]*1e9) for i in viz_idx.cpu().tolist()]

            if timing is not None: timing.setdefault('gs_dispatch_marks', {})['tensors_ready'] = time.monotonic()
            recording = getattr(self.gs, 'mapper_recorder', None) is not None
            if recording and self.video.dynamics is None:
                raise ValueError('Mapper recording requires actual dynamics observation flags')
            if self.video.dynamics and (not self.shared_surface or len(payload_idx)):
                data['static_weights'] = self.video.dynamics.weights(
                    payload_idx.to(viz_idx.device), mapping=True, upsample=(self.video.ht, self.video.wd)).cpu()
                if getattr(self.gs, 'carve_policy', 'none') == 'contested_seen_through_v1' or recording:
                    observed = self.video.dynamics.observed
                    data['uncertainty_observed'] = observed[payload_idx.to(observed.device)].cpu().tolist()
            elif recording:
                data['uncertainty_observed'] = []  # Real empty supervision inventory, not static evidence.
            if timing is not None: timing.setdefault('gs_dispatch_marks', {})['weights_ready'] = time.monotonic()
            if (self.shared_surface and not final
                    and self.config.get('Mapping', {}).get('seed_support_policy', 'none') != 'none'):
                data['seed_support'] = self._seed_support_maps(original_idx)
                if timing is not None: timing.setdefault('gs_dispatch_marks', {})['seed_support_ready'] = time.monotonic()
            data['final'] = final
            data['map_generation'] = (self._surface_view['map_generation'] if getattr(self, 'async_surface', False)
                                      else self.gs._map_generation)
            if self.shared_surface and getattr(self.video, 'surface_moge_rescale', False):
                # Early seeds follow the refined MoGe scale of their source (combined with any PGBA scale).
                from depth_video import moge_rescale_factors
                packet_sources = self.video.tstamp[:len(surface_data['source_times_s'])].long().tolist()
                base = surface_data.get('source_scales')
                base = base.tolist() if base is not None else [1.] * len(packet_sources)
                factors = moge_rescale_factors(packet_sources, self.video.surface_moge_seed_scale,
                                               self.video.surface_moge_scale_cache)
                surface_data['source_scales'] = torch.tensor([b * f for b, f in zip(base, factors)], dtype=torch.float64)
            if self.shared_surface:
                data.update(surface_data)
                data['preparation_started_monotonic_s'] = preparation_started
                data['preparation_completed_monotonic_s'] = time.monotonic()
                if getattr(self, 'async_surface', False):
                    data.update(surface_view_revision=view['revision'], native_context=dict(self.surface_context))
                    if timing is not None: timing['gs_outcome'] = 'posted_async_surface'
                    self._post_surface(data)
                    return
                if timing is not None: timing['gs_outcome'] = 'process_track_data'
                self.gs.process_track_data(data)
                if (reuse and isinstance(previous_revision, int)
                        and self.gs._surface_revision == previous_revision + 1
                        and self.gs._surface_metadata is not None):
                    self._surface_ba_steps = steps
                    self._surface_noop_state = self._online_surface_state(lookup)
                    if self._surface_noop_state is not None:
                        # CPU identity only: publication caches must not retain old
                        # tensor witnesses across the next real map transaction.
                        self._surface_content_token = object()
                return
            if 'livo2' in self.args.imagedir.lower():
                if viz_idx.max() <= 8:
                    if timing is not None: timing['gs_outcome'] = 'livo_startup_gate'
                    return

            # IMU initialization rescales/resets the map. Keep its mapping synchronous
            # so queued packets in the old coordinate system cannot survive the reset.
            if blocking or not self._gs_parallel or not self.video.IMU_initialized:
                if timing is not None: timing['gs_outcome'] = 'process_track_data'
                self.gs.process_track_data(data)
            else:
                # Drop oldest pending packets to keep only the most recent ones
                while self._gs_queue.full():
                    try:
                        self._gs_queue.get_nowait()
                        self._gs_queue.task_done()
                    except queue.Empty:
                        break
                self._gs_queue.put_nowait(data)
                if timing is not None: timing['gs_outcome'] = 'queued_async_not_normal_shared_owner'

        finally:
            if timing is not None:
                timing['spans']['gs_dispatch']['end'] = time.monotonic()
                timing['surface_revision'] = getattr(self.gs, '_surface_revision', None)
                m = getattr(self.gs, '_surface_metadata', None)
                if (timing['gs_outcome'] == 'process_track_data' and isinstance(before_surface_revision,int)
                        and timing['surface_revision'] == before_surface_revision+1 and m is not None
                        and m.get('native_context') == self.surface_context):
                    timing['gs_subspans'] = {name:dict(start=m.get(name+'_started_monotonic_s'),
                        end=m.get(name+'_completed_monotonic_s'))
                        for name in ('preparation','reconciliation','camera_seed','mapping')}
                    timing['gs_transaction_context'] = dict(m['native_context'])
                else:
                    timing['missing_reasons']['gs_subspans'] = 'no_current_completed_shared_transaction'

    @torch.no_grad()
    def _periodic_global_ba(self):
        video = self.video
        n = video.counter.value
        if not video.IMU_initialized or video.solver_stats['inertial_ba_steps'] <= 0 or not n:
            return
        latest = float(video.kf_stamps[n - 1])
        if self._last_global_ba_s is None:
            self._last_global_ba_s = latest  # the first global BA follows one period after initialization
            return
        first = getattr(self.frontend, 'imu_init_window_start', 0)
        if latest - self._last_global_ba_s < float(self.periodic_global_ba_s) or n < first + 8:
            return
        periodic_lc = getattr(self, '_periodic_lc', None)
        if periodic_lc is not None and periodic_lc.pending <= 0:
            return  # opt-in periodic_global_ba_trigger lc_queue: wait for loop-closure candidates
        radius, nms = getattr(self, '_periodic_radius', None), getattr(self, '_periodic_nms', None)
        started = time.monotonic()
        before = video.poses[:n, :3].clone()
        self.backend(self.periodic_global_ba_steps, inertial=True, first=first, radius=radius, nms=nms)
        moved = torch.linalg.norm(video.poses[:n, :3] - before, dim=1)
        self._last_global_ba_s = latest
        if periodic_lc is not None:
            periodic_lc.fired(latest)
        self.global_ba_runs += 1
        wall = time.monotonic() - started
        print('[GBA] periodic run %d at keyframe time %.1f s: %d keyframes from %d, %d steps, %.2f s, '
              'w2c translation change median %.3f max %.3f' % (self.global_ba_runs, latest, n, first,
              self.periodic_global_ba_steps, wall, float(moved.median()), float(moved.max())), flush=True)
        journal = getattr(self, '_gba_journal', None)
        if journal is not None:
            last_pass = getattr(self.backend, 'last_pass', None)
            journal.write(kind='GBA', name='periodic_global_ba', run=self.global_ba_runs, kf_time_s=latest,
                keyframes=int(n), first=int(first), steps=int(self.periodic_global_ba_steps), wall_s=wall,
                trigger='timer' if periodic_lc is None else 'lc_queue', nms=nms, radius=radius,
                edges=None if last_pass is None else last_pass['edges'],
                finite=bool(torch.isfinite(video.poses[:n]).all()), accepted=True, **pose_change(before, video.poses[:n, :3]))

    def _note_lc_event(self, count=1):
        """Loop-closure candidates were queued by the detector: arm the lc_queue triggers."""
        self.lc_events += int(count)
        for trigger in self._lc_triggers:
            trigger.note_lc_event(count)

    @torch.no_grad()
    def _bounded_gba_passes(self):
        """Opt-in V2/V4 passes, at the top of track() like _periodic_global_ba (owner thread, before
        the frontend; the post-metric entry has frontend_path not_called here)."""
        video = self.video
        n = video.counter.value
        if not video.IMU_initialized or video.solver_stats['inertial_ba_steps'] <= 0 or not n:
            return
        first = getattr(self.frontend, 'imu_init_window_start', 0)
        latest = float(video.kf_stamps[n - 1])
        for name, tag, trigger, runner in self._bounded_passes:
            if n < first + 8 or not trigger.due(latest):
                continue
            self._run_bounded_pass(name, tag, trigger, runner, first, latest)

    def _run_bounded_pass(self, name, tag, trigger, runner, first, latest):
        video = self.video
        n = video.counter.value
        saved = dict(poses=video.poses[:n].clone(), disps=video.disps[:n].clone(),
                     velos=video.velos_w[:n].clone(), biases=video.biass_w[:n].clone())
        started = time.monotonic()
        result = runner(first)
        torch.cuda.synchronize()
        wall = time.monotonic() - started
        trigger.fired(latest)
        if video.counter.value != n:
            raise RuntimeError('bounded GBA pass changed the keyframe count')
        finite = bool(torch.isfinite(video.poses[:n]).all() and torch.isfinite(video.disps[:n]).all()
                      and torch.isfinite(video.velos_w[:n]).all() and torch.isfinite(video.biass_w[:n]).all())
        if result is not None and not finite:
            # Reject: restore the pre-pass state (disps_up keeps the pass's upsampling; the frontend
            # re-upsamples its window) and keep the failure in the journal.
            video.poses[:n] = saved['poses']
            video.disps[:n] = saved['disps']
            video.velos_w[:n] = saved['velos']
            video.biass_w[:n] = saved['biases']
            video.dirty[:n] = True
        accepted = bool(result is not None and finite)
        self.bounded_gba_pose_revisions += int(accepted)
        self._bounded_runs[name] = self._bounded_runs.get(name, 0) + 1
        change = pose_change(saved['poses'][:, :3], video.poses[:n, :3])
        # The runner's result repeats the keyframe count (same n); the row keeps one copy.
        details = {key: value for key, value in (result or {}).items() if key != 'keyframes'}
        row = self._gba_journal.write(kind=tag, name=name, run=self._bounded_runs[name], trigger=trigger.mode,
            lc_events=trigger.events, kf_time_s=latest, keyframes=int(n), first=int(first), wall_s=wall,
            finite=finite, accepted=accepted, skipped=result is None, **details, **change)
        print('[%s] run %d at keyframe time %.1f s: %d keyframes, t0 %s, %s edges, %s steps, %.2f s, '
              'w2c translation change median %s max %s%s' % (tag, row['run'], latest, n, row.get('t0'),
              row.get('edges'), row.get('steps'), wall,
              'nan' if change['moved_median_m'] is None else '%.3f' % change['moved_median_m'],
              'nan' if change['moved_max_m'] is None else '%.3f' % change['moved_max_m'],
              '' if accepted else (' skipped: no edges' if result is None else ' rejected: non-finite state restored')),
              flush=True)

    def track(self, t, tstamp, image, intrinsics=None, is_last=False, *, frontend_commit=None,
              first_phase_commit=None):
        """ main thread - update map """
        timing = getattr(self, '_gs_export_timing', None)

        if frontend_commit is not None and (not callable(frontend_commit) or self.pgba
                or self._gs_parallel or not self.shared_surface or not self.gsmapping):
            raise ValueError('frontend pose requires synchronous shared surface without PGBA')
        if first_phase_commit is not None and (frontend_commit is None or not callable(first_phase_commit)):
            raise ValueError('first VI phase requires the qualified frontend commit path')
        if self._gs_error is not None:
            raise RuntimeError('Background Gaussian mapping failed') from self._gs_error
        if self.video.counter.value >= self.args.buffer - 16:
            raise RuntimeError('Keyframe buffer is full; stop this scan or increase --buffer')
        self.video.ensure_capacity(self.video.counter.value + 2)

        if getattr(self, 'periodic_global_ba_s', None) is not None:
            self._periodic_global_ba()
        if getattr(self, '_bounded_passes', None):
            self._bounded_gba_passes()

        with torch.no_grad():
            # t is the index, frame ID
            # tstamp is the actual time in seconds
            self.images[t] = image

            # check there is enough motion
            count_before = self.video.counter.value
            if timing is not None: timing['spans']['motion_filter']['start'] = time.monotonic()
            self.filterx.track(t, tstamp, image, intrinsics, is_last)
            if timing is not None:
                timing['spans']['motion_filter']['end'] = time.monotonic()
                timing['retained_count_before_filter'] = count_before
                timing['retained_count_after_filter'] = self.video.counter.value
                timing['new_frame_admitted'] = self.video.counter.value > count_before
            if self.video.dynamics and self.video.counter.value > count_before:
                self.video.dynamics.add_frame(count_before, self.video.images[count_before])

            # local bundle adjustment
            if timing is not None:
                timing['spans']['frontend']['start'] = time.monotonic()
                self.video._ba_trace = []  # diagnostic: per graph update network/BA/upsample
            if first_phase_commit is None:
                viz_idx = self.frontend(is_last=is_last)
            else:
                viz_idx = self.frontend(is_last=is_last, first_phase_commit=first_phase_commit)
            if timing is not None:
                timing['spans']['frontend']['end'] = time.monotonic()
                timing['retained_count_after_frontend'] = self.video.counter.value
                timing['frontend_graph_updates'] = self.video._ba_trace
                self.video._ba_trace = None
            if self.gs.live_preview and self.video.counter.value:
                k = self.video.counter.value - 1
                # This is the most recent estimated keyframe pose, never a
                # fabricated pose at the timestamp of a motion-filtered image.
                pose = SE3(self.video.poses[k]).matrix().detach().cpu()
                self.gs.publish_pose(pose, int(self.video.tstamp[k].item()),
                                     round(self.video.kf_stamps[k]*1e9))

        if len(viz_idx) and self.pgba:
            dposes, dscale, lcii, lcjj, local_ii, local_jj = self.video.pgobuf.run_pgba(self.LC_data_queue)
            if dposes is not None:
                update_idx = torch.unique(torch.cat([lcii, lcjj]))
                if self._gs_parallel:
                    # Drain stale pre-PGBA packets so they don't overwrite the correction
                    while not self._gs_queue.empty():
                        try:
                            self._gs_queue.get_nowait()
                            self._gs_queue.task_done()
                        except queue.Empty:
                            break
                    self._gs_queue.join()  # wait for any currently-executing GS step
                self.call_gs(torch.arange(0, self.video.counter.value-1, device='cuda'), dposes[:-1], dscale[:-1], update_idx=update_idx, blocking=True)
        elif len(viz_idx) and self.pgba_synchronous:
            pgobuf = self.video.pgobuf
            pgobuf.spin_once(self.video.poses.device)
            if getattr(self, '_lc_triggers', None) and not self.LC_data_queue.empty():
                self._note_lc_event()  # opt-in lc_queue triggers share the detector's queue state
            saved = None
            bounded = self.pgba_max_scale_ratio is not None or getattr(self, 'pgba_max_move_m', None) is not None
            if bounded and not self.LC_data_queue.empty():
                # Everything a PGBA run changes, restored if it is rejected below.
                n, rel_n = self.video.counter.value, pgobuf.rel_N.value
                saved = dict(n=n, rel_n=rel_n, poses=self.video.poses[:n].clone(), disps=self.video.disps[:n].clone(),
                             disps_up=self.video.disps_up[:n].clone(), dscales=self.video.dscales[:n].clone(),
                             rel_poses=pgobuf.rel_poses[:rel_n].clone())
            runs = pgobuf.pgba_runs
            n_before = self.video.counter.value
            kf_time = float(self.video.kf_stamps[n_before - 1])
            before = self.video.poses[:n_before, :3].clone()
            started = time.monotonic()
            pgba_interval = getattr(self, '_pgba_min_interval_s', None)
            last_pgba_s = getattr(self, '_last_pgba_s', None)
            if pgba_interval is not None and last_pgba_s is not None and kf_time - last_pgba_s < pgba_interval:
                # opt-in Tracking.pgba.min_interval_s: the queued candidates wait for a later track
                dposes = dscale = lcii = lcjj = local_ii = local_jj = None
            else:
                dposes, dscale, lcii, lcjj, local_ii, local_jj = pgobuf.run_pgba(self.LC_data_queue)
            if dposes is not None:
                pgba_wall = time.monotonic() - started
                self._last_pgba_s = kf_time
                ratios = dscale.reshape(-1).tolist()
                worst = max(max(r, 1. / r) for r in ratios)
                ordered = sorted(ratios)
                summary = '[PGBA] synchronous run %d: %d loop edges, keyframes %d, scale ratio %.4f-%.4f (p5 %.3f p50 %.3f p95 %.3f, %d beyond 1.25x)' % (
                    runs + 1, len(lcii), len(ratios), min(ratios), max(ratios), ordered[len(ordered) // 20],
                    ordered[len(ordered) // 2], ordered[-1 - len(ordered) // 20], sum(max(r, 1. / r) > 1.25 for r in ratios))
                # Proposed move, measured before any revert so a rejected run's journal row keeps it.
                change = pose_change(before, self.video.poses[:n_before, :3])
                max_move = getattr(self, 'pgba_max_move_m', None)
                rejection = None
                if saved is not None and self.pgba_max_scale_ratio is not None and worst > self.pgba_max_scale_ratio:
                    rejection = '%.3fx exceeds max_scale_ratio %.3f' % (worst, self.pgba_max_scale_ratio)
                elif saved is not None and max_move is not None and (change['moved_max_m'] is None
                                                                      or change['moved_max_m'] > float(max_move)):
                    rejection = 'max keyframe move %s m exceeds max_move_m %.3f' % (
                        'nan' if change['moved_max_m'] is None else '%.3f' % change['moved_max_m'], float(max_move))
                if rejection is not None:
                    n = saved['n']
                    if self.video.counter.value != n:
                        raise RuntimeError('PGBA changed the keyframe count')
                    self.video.poses[:n] = saved['poses']
                    self.video.disps[:n] = saved['disps']
                    self.video.disps_up[:n] = saved['disps_up']
                    self.video.dscales[:n] = saved['dscales']
                    pgobuf.rel_poses[:saved['rel_n']] = saved['rel_poses']
                    pgobuf.rel_N.value = saved['rel_n']  # drops this run's loop edges
                    self.video.dirty[:n] = True
                    self.pgba_rejected += 1
                    print(summary + ' rejected: ' + rejection, flush=True)
                    dposes = None
                else:
                    print(summary + ' accepted', flush=True)
                journal = getattr(self, '_gba_journal', None)
                if journal is not None:
                    journal.write(kind='PGBA', name='synchronous_pgba', run=runs + 1, kf_time_s=kf_time,
                        keyframes=len(ratios), loop_edges=int(len(lcii)), wall_s=pgba_wall, se3=bool(getattr(pgobuf, 'se3', False)),
                        accepted=dposes is not None, rejected_reason=rejection,
                        scale_ratio_min=min(ratios), scale_ratio_max=max(ratios),
                        beyond_125=sum(max(r, 1. / r) > 1.25 for r in ratios),
                        finite=bool(torch.isfinite(self.video.poses[:n_before]).all()), **change)
            if dposes is not None:
                for index, ratio in enumerate(ratios):
                    source = int(self.video.tstamp[index].item())
                    self._source_scales[source] = self._source_scales.get(source, 1.) * float(ratio)
                if not self.shared_surface:
                    self.call_gs(torch.arange(0, self.video.counter.value-1, device='cuda'), dposes[:-1], dscale[:-1],
                                 update_idx=torch.unique(torch.cat([lcii, lcjj])), blocking=True)
        elif len(viz_idx) and getattr(self, '_lc_detector', None) is not None:
            # Opt-in loop-candidate detection only (no PGBA): arm the lc_queue triggers of V2/V3/V4.
            self._lc_detector.spin_once(self.video.poses.device)
            events = 0
            while not self._lc_detector.LC_data_queue.empty():
                try:
                    self._lc_detector.LC_data_queue.get_nowait()
                    events += 1
                except queue.Empty:
                    break
            if events:
                self._note_lc_event(events)

        if frontend_commit is not None:
            if timing is not None: timing['spans']['frontend_callback']['start'] = time.monotonic()
            with torch.no_grad():
                frontend_commit()
            if timing is not None: timing['spans']['frontend_callback']['end'] = time.monotonic()
        elif timing is not None:
            timing['missing_reasons']['frontend_callback'] = 'callback_not_registered'
        if len(viz_idx) or self.shared_surface:
            self.call_gs(viz_idx)

    def terminate(self, inertial=False):
        """ terminate the visualization process, return poses [t, q] """
        if getattr(self, 'online_surface_only', False):
            raise RuntimeError('Online surface owner exports through worker close; terminate is forbidden')
        backend_config = self.config['Tracking']['backend']
        final_ba = backend_config.get('final_ba', True)
        final_inertial = backend_config.get('final_ba_inertial', inertial)
        final_refinement = self.config.get('Mapping', {}).get('final_refinement', True)
        self.finalization_report = dict(global_ba=bool(final_ba),
            global_ba_inertial=bool(final_ba and final_inertial),
            gs_refinement=bool(self.gsmapping and final_refinement))
        del self.frontend
        if not self._gs_parallel:
            self.gs.camera_cache.clear()
        all_frames = self.gsmapping and self.final_frame_policy == 'all'
        if not all_frames:
            self.monocular_prior_report = self.filterx.prior_report()
            del self.filterx

        dposes = dscale = None
        if final_ba:
            poses_pre = self.video.poses[:self.video.counter.value].clone()
            self.backend(7, inertial=final_inertial)
            self.backend(12, inertial=final_inertial)
            poses_pos = self.video.poses[:self.video.counter.value].clone()
            dposes = SE3(poses_pos) * SE3(poses_pre).inv()
            dscale = torch.ones(self.video.counter.value, 1)
        del self.backend
        torch.cuda.empty_cache()

        # Final Color Refinement
        if self.gsmapping:
            if self._gs_parallel:
                # Wait for background mapping thread to finish all queued packets
                self._gs_queue.join()
                self._gs_queue.put(None)  # stop the worker thread
                self._gs_thread.join()
                if self._gs_error is not None:
                    raise RuntimeError('Background Gaussian mapping failed') from self._gs_error
            # Export the online map as-is when both post-scan stages are off.
            # Even an identity correction packet would otherwise run 20 GS steps.
            if final_ba or final_refinement:
                self.call_gs(torch.arange(0, self.video.counter.value, device='cuda'), dposes, dscale, final=True, blocking=True)
            if all_frames:
                from util.all_frame_mapping import prepare_all_frame_mapping, poses_for_frames
                # Fill poses before refinement so non-keyframes can supervise GS.
                registered = self.traj_filler(self.images)
                self.all_frame_mapping_report = prepare_all_frame_mapping(self, registered)
                if self.config.get('Mapping', {}).get('export_inputs', False):
                    from util.mapping_inputs import export_mapping_inputs
                    export_mapping_inputs(self, registered)
                self.monocular_prior_report = self.filterx.prior_report()
                del self.filterx
                torch.cuda.empty_cache()
            updated_poses = self.gs.finalize()
            if all_frames:
                kf_ids = self.video.tstamp[:self.video.counter.value].tolist()
                self.video.poses[:self.video.counter.value] = torch.as_tensor(
                    poses_for_frames(updated_poses, kf_ids), device='cuda', dtype=torch.float32)
                traj_full = SE3(torch.as_tensor(poses_for_frames(updated_poses, self.images),
                                               device='cuda', dtype=torch.float32))
                self.all_frame_mapping_report['final_view_visits'] = {
                    int(k): v for k, v in self.gs.final_frame_visits.items()}
                with open(os.path.join(self.args.output, 'all_frame_mapping.json'), 'w') as f:
                    json.dump(self.all_frame_mapping_report, f, indent=2)
                    f.write('\n')
            elif final_refinement:
                self.video.poses[:self.video.counter.value] = torch.tensor(updated_poses[:,1:])
                    
        if not all_frames:
            traj_full = self.traj_filler(self.images)
        if self.video.dynamics:
            self.video.dynamics.export(self.args.output, self.video.counter.value, self.video.tstamp)
        self.images.close()
        return traj_full.inv().data.cpu().numpy()
