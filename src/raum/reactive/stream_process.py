"""The reactive-depth child process.

One process with its own CUDA context, started by ``reactive.client.ReactiveClient`` with the absolute
venv interpreter (``python -m raum.reactive.stream_process``). Host -> child messages are JSON
lines on stdin (one lossless FIFO: offers with their IMU rows, commit references, plan references,
control); child -> host events are JSON lines on a private copy of stdout (fd 1 itself is redirected to
stderr, so stray library prints cannot corrupt the event stream).

Rerun 1 (review C1, C3, S3, L10), all behind explicit setup
options whose defaults keep the first-pass behaviour (``premetric_frames`` False, ``anchor_state_table`` False):
- plans and plan ends are routed through T3 (same lossless event queue as offers and commits); T4 reads only the
  immutable ``T4Snapshot`` T3 hands over (frame head, table revision, forwarding log copy, plan) and pins exactly
  that head and table with ``contract.pin_bank``, like the goal child; it never reads provider or chain state;
- ``anchor_state_table``: T3 publishes the contract's seqlocked anchor/state table into the ring (version 2) after
  every offer and commit: the newest pose of the last 64 packets (a rolling TABLE_ROW_DTYPE array kept by the pose
  provider; re-posed packets replaced in place) and the state at the newest IMU row;
- ``premetric_frames``: before the first metric commit a frame is published camera-relative
  (``camera_relative_v1``: odometry's accelerometer gravity, no translation) with the declared raw-MoGe scale
  (``raw_conservative_v1``, raw x ``raw_conservative_factor`` 0.85), for the takeoff overhead query only; such
  frames never take odo pose overlays;
- the setup identity declares k, the grid convention and the raw factor (C3), and the child's self-check uses the
  consumers' expectation built from it;
- the scale tracker's near-range margin (``near_divisor`` of its estimate, rerun1_v1 recipe) is applied by T3 to
  every pyramid level (a monotone division of the pixels nearer than 1.5 m, so it commutes with the 2 x 2 order
  statistics).
Per-call costs are in close.json ``latency_s`` (``table``, ``snapshot``, ``offer_event``, ``t3``, ``verdict_pin``,
``verdict``, ``verdict_bank``, ``verdict_monitor``; p50 / p90 / p99).

Threads (section 2):
- T1 intake (main thread): validates every offer (``contract.OfferValidator``: the joint.py privilege
  assertions), keeps the IMU log lossless, re-validates commits (``contract.CommitValidator`` with the
  production ``_frontend_local`` sidecar hook) and plans, and puts RGB into a one-slot mailbox
  (latest-only; a replaced RGB is a counted drop in drops.jsonl). Offers, commits, plans and plan ends go to T3
  in arrival order.
- T2 infer: PNG read + sha256 -> cv2 decode -> ``reconstruct.prepare_image`` -> uint8 upload to the GPU,
  then /255 on the device -> ``MoGePrior`` (1600 tokens, bf16, local fork, its source and checkpoint
  guards) -> pinned D2H of the 400 x 536 camera-z depth. CUDA events give ``gpu_inference_s``.
- T3 publish: the sole owner of the pose and scale providers. Processes intake events and inferred
  frames in arrival order: pose, scale (with its lower bound s_lo), pyramid L1-L5 (``contract.depth_pyramid``
  with ``scale=s_lo``), a self-check with ``validate_reactive_frame``, ring publication (seqlock slot, head
  last), frames.jsonl / scale.jsonl, pose overlays after a commit re-seed (poses.jsonl), and the archive.
- T4 verdict: only with an explicit ``verdict_provider`` (its ``verdict(bank=, plan=, plan_end=,
  now_monotonic_s=, snapshot=)`` must take the snapshot); certifies the running plan on each new revision
  and writes the verdict slot. Without a provider nothing is written, so a translating plan's verdict is
  'missing' at the host, which brakes it (6.6 "no judgement, no permission"). The production provider is
  ``frame_bank_monitor_v1`` (``FrameBankMonitorVerdict``: the local layer's 6.6 ``monitor_verdict`` on the pinned
  bank and anchor/state table, as replay_layer.py computes it; needs ``anchor_state_table``). A provider may return a
  ``receipt`` dict next to the slot fields: it goes to verdicts.jsonl (``provider_receipt``), never into the slot;
  its ``timing_s`` bank_s / monitor_s feed close.json ``latency_s`` ``verdict_bank`` / ``verdict_monitor``.
- health: health.jsonl at 1 Hz (inference p50/p90 over 10 s, GPU duty, intake lag, mailbox drops, mode,
  GPU memory reserved and per PID).
- archive: frames.bin (each published slot body exactly as published) and, optionally, the raw prepared
  depth as float16 (depth_f16.bin) for equivalence checks; written off the publish path.

Pose and scale (sections 4.1-4.4) are injected providers so the local-layer modules (``reactive/odometry.py``
and ``reactive/scale.py``, built in parallel) plug in through a ``'module:attr'`` factory spec. Two labelled
stand-ins exist for F0 and tests only; neither is the design's estimator:
- ``standin_gyro_cv_v0``: pose_latency.py ``gyro_cv`` (gyro rotation minus the commit gyro bias, translation
  at the commit velocity), re-seeded at each commit with the odo frame kept continuous (4.1 rule);
- ``standin_commit_median_v0``: the newest commit's 67 x 50 BA depth against the MoGe depth at [::8, ::8]
  without reprojection; every frame is labelled ``occupancy_only`` so it can never certify FREE space.

Lifecycle: 'setup' (load + 3 warm-ups, charged to setup; the ring and verdict files are created under
``shm_dir`` because the episode id is known at setup) -> 'begin_episode' (epoch, deadline, calibration,
commit root) -> offers ... -> 'close' (drain, close.json, archive ring.bin / verdict.bin to the receipt
directory, unlink /dev/shm). Stdin EOF closes the same way.

Receipts under ``receipt_dir`` (the host's method/reactive_stream/): setup.json, frames.jsonl, scale.jsonl,
poses.jsonl, verdicts.jsonl, drops.jsonl, health.jsonl, close.json, frames.bin (+ depth_f16.bin),
ring.bin, verdict.bin, stderr.log (written by the host).

The test-only depth backend ``synthetic_test_only_v1`` (no torch, no GPU) exists so CPU tests exercise the
real process, IPC, ring and archive paths; the child refuses it unless the setup message sets
``allow_test_backend`` and every frame then carries its synthetic model identity.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import dataclasses
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from types import MappingProxyType

import numpy as np

from raum.reactive import contract as C

CONTROL_SCHEMA = 'raum_reactive_control_v1'
EVENT_SCHEMA = 'raum_reactive_event_v1'
SETUP_RECEIPT_SCHEMA = 'raum_reactive_stream_setup_v1'
CLOSE_RECEIPT_SCHEMA = 'raum_reactive_stream_close_v1'
FRAME_LOG_SCHEMA = 'raum_reactive_frame_log_v1'
ARCHIVE_SCHEMA = 'raum_reactive_frame_archive_v1'
DEPTH_BACKENDS = ('moge2_v1', 'synthetic_test_only_v1')
STANDIN_POSE = 'standin_gyro_cv_v0'
STANDIN_SCALE = 'standin_commit_median_v0'
REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / 'src/raum/native/abi312_v1/manifest.json'
CAMERA_SIZE = (640, 480)
CONTROL_TYPES = ('setup', 'begin_episode', 'close')
SETUP_FIELDS = frozenset((
    'schema', 'type', 'episode_id', 'receipt_dir', 'shm_dir', 'depth_backend', 'allow_test_backend', 'num_tokens',
    'precision', 'device', 'warmup', 'repo_root', 'pose_provider', 'pose_options', 'scale_provider', 'scale_options',
    'verdict_provider', 'verdict_options', 'n_slots', 'bank_frames', 'archive_frames', 'archive_prepared_depth',
    'archive_queue_frames', 'health_period_s', 'a1_s', 'cv2_threads', 'torch_threads', 'host_spawn_monotonic_s',
    'premetric_frames', 'raw_conservative_factor', 'anchor_state_table', 'min_inference_interval_s'))
# Rerun 1 (shared interface names, contract.py defines the frame kinds):
POSE_KIND_ODO = 'odo_v1'                          # metric odometry-chain pose
POSE_KIND_CAMERA_RELATIVE = 'camera_relative_v1'  # pre-metric: camera frame + accelerometer gravity, no translation
SCALE_RAW_CONSERVATIVE = 'raw_conservative_v1'    # pre-metric frames: raw MoGe x 0.85, takeoff query only
SCALE_UNSCALED = 'unscaled'                       # sigma_s > 0.05 after metric init: OCC only, never FREE
FREE_CAPABLE_SCALES = frozenset(('s3_ba_reprojection_v1', 'sim3_chain_v1', 'relative_chain_v1'))
RAW_CONSERVATIVE_FACTOR = 0.85                    # declared (rerun 1): raw MoGe sits near
# The T3 forwarding log keeps every commit of the episode up to the contract's pin bound (~630 commits per 300 s
# were forwarded in one flight): a chain / unscaled frame names the commit of its last s3, which can be old.
FORWARDING_LOG_COMMITS = getattr(C, 'PIN_FORWARDED_MAX', 4096)
TABLE_PACKETS = 64                                # anchor/state table rows (6.4 s of 10 Hz packets, 4.2)
BEGIN_FIELDS = frozenset((
    'schema', 'type', 'episode_id', 'epoch_monotonic_s', 'deadline_monotonic_s', 'calibration_ids',
    'camera_intrinsics', 'initial_calibration', 'max_duration_s', 'rgb_timing_policy', 'commit_root',
    'depth_validity_policy', 'require_local_commits', 'embodiment', 'host_sent_monotonic_s'))
DEFAULT_SETUP = dict(depth_backend='moge2_v1', allow_test_backend=False, num_tokens=1600, precision='bf16',
                     device='cuda:0', warmup=3, repo_root=None, pose_provider=None, pose_options={},
                     scale_provider=None, scale_options={}, verdict_provider=None, verdict_options={},
                     n_slots=C.RING_SLOTS, bank_frames=C.BANK_FRAMES, archive_frames=True,
                     archive_prepared_depth=False, archive_queue_frames=64, health_period_s=1.0, a1_s=0.25,
                     cv2_threads=1, torch_threads=1, host_spawn_monotonic_s=None,
                     # Rerun-1 options, all off by default (first-pass behaviour unchanged):
                     premetric_frames=False, raw_conservative_factor=RAW_CONSERVATIVE_FACTOR,
                     anchor_state_table=False,
                     # rerun 1b: GPU budget (F1: 10 Hz at 1600 tokens slowed the native until its planning state
                     # was ~10 s old); frames closer than this to the last inferred one are not inferred
                     min_inference_interval_s=0.)


class StreamFailure(RuntimeError):
    def __init__(self, code, message):
        super().__init__('%s: %s' % (code, message))
        self.code = code


def _now():
    return time.monotonic()


def _quantiles(values, qs=(50, 90)):
    if not values:
        return {('p%d' % q): None for q in qs} | dict(n=0)
    array = np.asarray(values, dtype=np.float64)
    out = {('p%d' % q): float(np.percentile(array, q)) for q in qs}
    out.update(n=int(array.size), max=float(array.max()), mean=float(array.mean()))
    return out


def file_sha256(path):
    return C.file_sha256(path)


def _finite_or_none(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite_or_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(v) for v in value]
    return value


# ---------------------------------------------------------------------------------------------
# Small concurrency primitives
# ---------------------------------------------------------------------------------------------

class LatestMailbox:
    """One-slot, latest-only mailbox (section 2: RGB is latest-only inside the child). ``put`` returns the
    replaced item (a counted drop) or None; ``take`` blocks up to ``timeout`` and returns an item or None."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item = None
        self._closed = False
        self.puts = self.replaced = self.taken = 0

    def put(self, item):
        with self._cond:
            if self._closed:
                return item
            old, self._item = self._item, item
            self.puts += 1
            if old is not None:
                self.replaced += 1
            self._cond.notify_all()
            return old

    def take(self, timeout=None):
        with self._cond:
            if self._item is None and not self._closed:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            if item is not None:
                self.taken += 1
            return item

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self):
        return self._closed

    def occupied(self):
        with self._cond:
            return self._item is not None


class EventQueue:
    """Lossless FIFO between threads (T1/T2 -> T3)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._items = deque()
        self._closed = False
        self.max_depth = 0

    def put(self, item):
        with self._cond:
            self._items.append(item)
            self.max_depth = max(self.max_depth, len(self._items))
            self._cond.notify_all()

    def get(self, timeout=None):
        with self._cond:
            if not self._items and not self._closed:
                self._cond.wait(timeout)
            return self._items.popleft() if self._items else None

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def drained_and_closed(self):
        with self._cond:
            return self._closed and not self._items

    def __len__(self):
        with self._cond:
            return len(self._items)


class Jsonl:
    """Append-only JSON lines receipt; thread-safe; flushed by the health thread and at close."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stream = open(self.path, 'a', buffering=1 << 16)
        self.lines = 0

    def write(self, record):
        plain = C._plain(record)
        try:
            line = json.dumps(plain, sort_keys=True, allow_nan=False, default=str)
        except ValueError:          # a non-finite diagnostic value: stored as null, never as NaN
            line = json.dumps(_finite_or_none(plain), sort_keys=True, allow_nan=False, default=str)
        with self._lock:
            if self._stream is None:
                return
            self._stream.write(line + '\n')
            self.lines += 1

    def flush(self):
        with self._lock:
            if self._stream is not None:
                self._stream.flush()

    def close(self):
        with self._lock:
            if self._stream is not None:
                self._stream.flush()
                self._stream.close()
                self._stream = None


class ArchiveWriter(threading.Thread):
    """Writes published slot bodies (and optional float16 prepared depth) off the publish path. A full queue
    drops the archive record (counted; the archive is then reported incomplete), never the frame."""

    def __init__(self, directory, *, record_bytes, depth_bytes=None, max_queue=64):
        super().__init__(name='reactive-archive', daemon=True)
        self.directory = Path(directory)
        self.record_bytes, self.depth_bytes, self.max_queue = record_bytes, depth_bytes, max_queue
        self._cond = threading.Condition()
        self._items = deque()
        self._stopping = False
        self.frames = open(self.directory / 'frames.bin', 'wb')
        self.depth = open(self.directory / 'depth_f16.bin', 'wb') if depth_bytes else None
        self.frames_sha = hashlib.sha256()
        self.depth_sha = hashlib.sha256() if depth_bytes else None
        self.written = self.depth_written = self.dropped = 0
        self.bytes = 0
        self.max_depth = 0
        self.error = None

    def submit(self, revision, body, depth_f16=None):
        with self._cond:
            if self._stopping or len(self._items) >= self.max_queue:
                self.dropped += 1
                return None
            index = self.written + len(self._items)
            self._items.append((revision, body, depth_f16))
            self.max_depth = max(self.max_depth, len(self._items))
            self._cond.notify_all()
            return index

    def run(self):
        while True:
            with self._cond:
                while not self._items and not self._stopping:
                    self._cond.wait(0.2)
                if not self._items and self._stopping:
                    break
                revision, body, depth = self._items.popleft()
            try:
                if len(body) != self.record_bytes:
                    raise ValueError('archive record size %d != %d' % (len(body), self.record_bytes))
                self.frames.write(body)
                self.frames_sha.update(body)
                self.written += 1
                self.bytes += len(body)
                if self.depth is not None:
                    blob = depth.tobytes() if depth is not None else bytes(self.depth_bytes)
                    self.depth.write(blob)
                    self.depth_sha.update(blob)
                    self.depth_written += 1
                    self.bytes += len(blob)
            except Exception as error:      # disk full or similar: reported in close.json
                self.error = '%s: %s' % (type(error).__name__, error)
                with self._cond:
                    self._stopping = True
                break

    def close(self, timeout=30.):
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        self.join(timeout)
        for stream in (self.frames, self.depth):
            if stream is not None:
                stream.flush()
                stream.close()
        return dict(frames_written=self.written, depth_written=self.depth_written, dropped=self.dropped,
                    bytes=self.bytes, frames_sha256=self.frames_sha.hexdigest(),
                    depth_sha256=self.depth_sha.hexdigest() if self.depth_sha is not None else None,
                    record_bytes=self.record_bytes, depth_record_bytes=self.depth_bytes, max_queue_depth=self.max_depth,
                    error=self.error, joined=not self.is_alive())


# ---------------------------------------------------------------------------------------------
# Depth backends
# ---------------------------------------------------------------------------------------------

def _module_under(module, root):
    path = Path(module.__file__).resolve()
    return path.is_relative_to(Path(root).resolve()), str(path)


class MoGeBackend:
    """MoGe-2 from the local fork, read-only (as moge_cache.py imports it): MoGePrior with its source
    (verify_moge_source) and checkpoint SHA-256 guards, and reconstruct.prepare_image."""

    name = 'moge2_v1'

    def __init__(self, *, repo_root, device, num_tokens, precision, torch_threads, cv2_threads):
        self.repo_root = Path(repo_root).resolve()
        estimator = self.repo_root / 'native'
        sys.path[:0] = [str(estimator), str(estimator / 'estimator')]
        import cv2
        import torch
        self.torch, self.cv2 = torch, cv2
        if torch_threads is not None:
            torch.set_num_threads(int(torch_threads))
        if cv2_threads is not None:
            cv2.setNumThreads(int(cv2_threads))
        mono_priors = importlib.import_module('mono_priors')
        reconstruct = importlib.import_module('reconstruct')
        guards = {}
        for label, module in (('mono_priors', mono_priors), ('reconstruct', reconstruct)):
            inside, path = _module_under(module, estimator)
            guards[label + '_path'] = path
            if not inside:
                raise StreamFailure('model', '%s was not imported from the local fork %s: %s' % (label, estimator, path))
        self.mono_priors, self.prepare_image = mono_priors, reconstruct.prepare_image
        config = None
        if (num_tokens, precision) != (1600, 'bf16'):
            config = dict(num_tokens=num_tokens, precision=precision)
        self.prior = mono_priors.MoGePrior('moge2', config, device)
        self.device = torch.device(device)
        self.sources = {key: str(self.repo_root / rel) for key, rel in C.MODEL_SOURCE_FILES.items()}
        self.guards = guards
        self.pinned = None

    def load(self):
        started = time.perf_counter()
        self.prior.load()      # verify_moge_source + load_verified_checkpoint (exact checked bytes)
        load_s = time.perf_counter() - started
        report = self.prior.report()
        report.pop('calls', None)
        expected = self.mono_priors.MOGE_SHA256['moge2']
        if report.get('checkpoint_sha256') != expected:
            raise StreamFailure('model', 'MoGe checkpoint sha256 %s != pinned %s' % (report.get('checkpoint_sha256'), expected))
        identity = C.model_identity(report, mono_priors_sha256=file_sha256(self.sources['mono_priors_sha256']),
                                    reconstruct_sha256=file_sha256(self.sources['reconstruct_sha256']))
        C.check_model_sources(identity, C.load_manifest(MANIFEST))
        self.guards.update(verify_moge_source='passed (MoGePrior.load)', checkpoint_sha256_pinned=expected,
                           checkpoint_sha256_loaded=report['checkpoint_sha256'], manifest=str(MANIFEST),
                           manifest_sources='matched', torch=self.torch.__version__, torch_cuda=self.torch.version.cuda,
                           cv2=self.cv2.__version__, gpu=self.torch.cuda.get_device_name(self.device),
                           torch_threads=self.torch.get_num_threads(), cv2_threads=self.cv2.getNumThreads())
        self.pinned = self.torch.empty((C.PREPARED_SIZE[1], C.PREPARED_SIZE[0]), dtype=self.torch.float32,
                                       pin_memory=True)
        return identity, dict(report=report, load_s=load_s, guards=dict(self.guards))

    def decode(self, payload):
        return self.cv2.imdecode(np.frombuffer(payload, np.uint8), self.cv2.IMREAD_COLOR)

    def infer(self, bgr, calibration):
        """bgr uint8 H x W x 3 -> dict(depth float32 400 x 536 (0 = unknown), timings)."""
        torch = self.torch
        t0 = time.perf_counter()
        image, intrinsics = self.prepare_image(bgr, calibration)       # CPU uint8 [1, 3, 400, 536]
        t1 = time.perf_counter()
        rgb = image.to(self.device).float().div_(255.)                 # upload uint8 first, /255 on the device
        torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        started = _now()
        start.record()
        depth, _ = self.prior(rgb, intrinsics[0])
        end.record()
        end.synchronize()
        completed = _now()
        t3 = time.perf_counter()
        self.pinned.copy_(depth, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        host = self.pinned.numpy().copy()
        t4 = time.perf_counter()
        call = self.prior.calls[-1] if self.prior.calls else {}
        self.prior.calls.clear()
        return dict(depth=host, prepare_s=t1 - t0, h2d_s=t2 - t1, prior_s=t3 - t2, d2h_s=t4 - t3,
                    gpu_inference_s=start.elapsed_time(end) / 1e3, inference_started_monotonic_s=started,
                    inference_completed_monotonic_s=completed, fov_x_deg=call.get('fov_x_deg'),
                    prepared_intrinsics_f32=[float(v) for v in intrinsics[0].tolist()])

    def memory(self):
        torch = self.torch
        free, total = torch.cuda.mem_get_info(self.device)
        return dict(allocated_mib=torch.cuda.memory_allocated(self.device) / 2 ** 20,
                    reserved_mib=torch.cuda.memory_reserved(self.device) / 2 ** 20,
                    max_allocated_mib=torch.cuda.max_memory_allocated(self.device) / 2 ** 20,
                    max_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2 ** 20,
                    device_free_mib=free / 2 ** 20, device_total_mib=total / 2 ** 20)


class SyntheticBackend:
    """Test-only depth (no torch, no GPU): camera-z = 1 + 2 * gray / 255 m on the prepared grid, with an
    8 px unknown border. Exercises the real child, IPC, ring and archive paths in CPU tests."""

    name = 'synthetic_test_only_v1'

    def __init__(self, *, repo_root, cv2_threads, **_):
        import cv2
        self.cv2 = cv2
        if cv2_threads is not None:
            cv2.setNumThreads(int(cv2_threads))
        self.repo_root = Path(repo_root).resolve()
        self.guards = dict(backend='synthetic_test_only_v1', cv2=cv2.__version__)

    def load(self):
        report = dict(checkpoint_sha256=hashlib.sha256(b'synthetic_test_only_v1:checkpoint').hexdigest(),
                      source_commit=hashlib.sha1(b'synthetic_test_only_v1').hexdigest(),
                      source_manifest_sha256=hashlib.sha256(b'synthetic_test_only_v1:manifest').hexdigest(),
                      num_tokens=1600, precision='fp32')
        sources = {key: file_sha256(self.repo_root / rel) for key, rel in C.MODEL_SOURCE_FILES.items()}
        identity = C.model_identity(report, **sources)
        C.check_model_sources(identity, C.load_manifest(MANIFEST))
        self.guards.update(manifest_sources='matched', checkpoint='synthetic (test only)')
        return identity, dict(report=report, load_s=0.0, guards=dict(self.guards))

    def decode(self, payload):
        return self.cv2.imdecode(np.frombuffer(payload, np.uint8), self.cv2.IMREAD_COLOR)

    def infer(self, bgr, calibration):
        t0 = time.perf_counter()
        w, h = C.PREPARED_SIZE
        rgb = self.cv2.cvtColor(self.cv2.resize(bgr, (w, h)), self.cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        started = _now()
        depth = (1.0 + 2.0 * rgb.mean(axis=2) / 255.).astype(np.float32)
        depth[:8], depth[-8:], depth[:, :8], depth[:, -8:] = 0, 0, 0, 0
        completed = _now()
        t2 = time.perf_counter()
        return dict(depth=depth, prepare_s=t1 - t0, h2d_s=0.0, prior_s=t2 - t1, d2h_s=0.0, gpu_inference_s=0.0,
                    inference_started_monotonic_s=started, inference_completed_monotonic_s=completed, fov_x_deg=None,
                    prepared_intrinsics_f32=None)

    def memory(self):
        return dict(backend='synthetic_test_only_v1')


def warmup_frame(width=CAMERA_SIZE[0], height=CAMERA_SIZE[1]):
    """Deterministic textured BGR frame for setup warm-ups (no recorded data enters setup)."""
    y, x = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(0)
    base = (127 + 60 * np.sin(x / 23.) * np.cos(y / 17.)).astype(np.float32)
    noise = rng.normal(0, 12, (height, width, 3)).astype(np.float32)
    return np.clip(base[..., None] + noise + np.array([0, 20, -20], np.float32), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------
# Labelled stand-in providers (F0 and tests only; the design's estimators are reactive/odometry.py and
# reactive/scale.py, plugged in through 'module:attr' factory specs)
# ---------------------------------------------------------------------------------------------

def _exp_so3(w):
    th = float(np.linalg.norm(w))
    k = np.array([[0., -w[2], w[1]], [w[2], 0., -w[0]], [-w[1], w[0], 0.]])
    if th < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + math.sin(th) / th * k + (1. - math.cos(th)) / th ** 2 * k @ k


def _orthonormal(rotation):
    u, _, vt = np.linalg.svd(rotation)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def _inverse(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


class StandinGyroCvPose:
    """Stand-in pose provider = pose_latency.py ``gyro_cv``: rotation from the gyro rows (minus the commit's
    gyro bias; the row nearest each 10 ms step's midpoint, the last available row beyond), translation at the
    commit's world velocity. Re-seeded at each commit with T_odo<-world = T_odo(t_c) . T_world(t_c)^-1 so the
    odo frame (the first commit's camera frame) stays continuous (4.1). No accelerometer, no online sigma_v:
    sigma_v is the declared bootstrap, sigma_a = 0, sigma_R = gyro noise density * sqrt(|t - t_c|). Labelled
    ``standin_gyro_cv_v0``; never the acting recipe."""

    name = STANDIN_POSE

    def __init__(self, options, context):
        calibration = context['initial_calibration']
        self.gyro_nd = float(calibration['config']['gyroscope_noise_density'])
        self.sigma_v = float(options.get('sigma_v_bootstrap_m_s', 0.1))
        self.imu = np.empty((0, 7), np.float64)
        self._rows = []
        self.base = None
        self.counter = 0
        self.reseeds = 0

    def on_offer(self, accepted):
        if len(accepted.new_imu):
            self._rows.append(np.asarray(accepted.new_imu, np.float64))

    def is_metric(self):
        return self.base is not None

    def _imu(self):
        if self._rows:
            self.imu = np.concatenate([self.imu] + self._rows)
            self._rows = []
        return self.imu

    def _last_row(self, t):
        """Index of the newest IMU row available at t ((tick + 1) / 100 <= t)."""
        imu = self._imu()
        if not len(imu):
            return None
        k = min(len(imu) - 1, int(math.floor(t * C.IMU_RATE_HZ + 1e-9)) - 1)
        return k if k >= 0 else None

    def _rotate(self, R, t0, t1, k_last, bias):
        imu = self.imu
        if t1 >= t0:
            grid = np.arange(math.floor(t0 * 100) / 100 + .01, t1, .01)
            stamps = np.concatenate(([t0], grid[grid > t0], [t1]))
            for a, b in zip(stamps[:-1], stamps[1:]):
                if b - a <= 0:
                    continue
                k = min(int(round((a + b) * 50)), k_last)
                R = R @ _exp_so3((imu[k, 1:4] - bias) * (b - a))
        else:   # backwards (a frame older than its base keyframe): undo the forward steps from t1 to t0
            forward = self._rotate(np.eye(3), t1, t0, k_last, bias)
            R = R @ forward.T
        return R

    def _propagate(self, base, t):
        k_last = self._last_row(t)
        if k_last is None:
            return None, None
        end = float(self.imu[k_last, 0])
        R = self._rotate(base['T_wc'][:3, :3].copy(), base['t_c'], t, k_last, base['bg'])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = base['T_wc'][:3, 3] + base['v'] * (t - base['t_c'])
        return base['T_odo_world'] @ T, end

    def on_commit(self, commit):
        T_wc = np.asarray(commit.T_world_camera, np.float64)
        t_c = float(commit.record['source_time_s'])
        report = dict(commit_revision=commit.commit_revision, source_time_s=t_c, provider=self.name)
        if self.base is None:
            T_odo_world = _inverse(T_wc)
            report.update(event='odo_defined')
        else:
            chain, _ = self._propagate(self.base, t_c)
            if chain is None:
                chain = self.base['T_odo_world'] @ T_wc
            T_odo_world = chain @ _inverse(T_wc)
            previous_v = self.base['T_odo_world'][:3, :3] @ self.base['v']
            new_v = T_odo_world[:3, :3] @ np.asarray(commit.velocity_world_body_m_s, np.float64)
            report.update(event='reseed', velocity_innovation_m_s=float(np.linalg.norm(new_v - previous_v)),
                          note='stand-in: innovation against the previous commit velocity (no accelerometer chain)')
            self.reseeds += 1
        T_odo_world[:3, :3] = _orthonormal(T_odo_world[:3, :3])
        self.base = dict(revision=commit.commit_revision, t_c=t_c, T_wc=T_wc, T_odo_world=T_odo_world,
                         v=np.asarray(commit.velocity_world_body_m_s, np.float64),
                         bg=np.asarray(commit.gyro_bias_body_rad_s, np.float64))
        report.update(sigma_v_m_s=self.sigma_v)
        return report

    def pose_for(self, *, sequence, measurement_time_s):
        if self.base is None:
            return None, 'no_commit'
        t = float(measurement_time_s)
        T, end = self._propagate(self.base, t)
        if T is None:
            return None, 'no_imu'
        hold = t - end
        if hold > C.MAX_HOLD_S + 1e-9:
            return None, 'hold_exceeded'
        T[:3, :3] = _orthonormal(T[:3, :3])
        T[3] = (0., 0., 0., 1.)
        self.counter += 1
        dt = abs(t - self.base['t_c'])
        return dict(T_odo_camera=T.tolist(), sigma_v_m_s=self.sigma_v, sigma_a_m_s2=0.0,
                    sigma_R_rad=self.gyro_nd * math.sqrt(dt), pose_revision=self.counter,
                    base_commit_revision=self.base['revision'], imu_end_s=end, hold_s=hold), None

    def reposed(self, resident):
        """resident: [(revision, sequence, measurement_time_s)] of frames still in the ring. Frames after the
        new base keyframe get a new pose revision; older frames keep theirs (the odo frame is continuous)."""
        out = []
        if self.base is None:
            return out
        for revision, sequence, t in resident:
            if t > self.base['t_c']:
                pose, _ = self.pose_for(sequence=sequence, measurement_time_s=t)
                if pose is not None:
                    out.append((revision, pose))
        return out


class StandinCommitMedianScale:
    """Stand-in scale = the newest commit (accepted before inference completed) with its 67 x 50 BA depth
    (depth_valid, 0.3-5 m) against the frame's MoGe depth at [::8, ::8], WITHOUT reprojection between the
    commit's keyframe and this frame. Median log ratio, sigma_stat = 1.4826 MAD / sqrt(n), shape margin
    = 1.4826 MAD, s_lo = value * exp(-k sigma). Because it is not the design's s3, every frame is labelled
    ``occupancy_only`` (OCC allowed, FREE never). Labelled ``standin_commit_median_v0``."""

    name = STANDIN_SCALE

    declared_grid_convention = 'stride8_offset0_v1'

    def __init__(self, options, context):
        self.min_cells = int(options.get('min_cells', 30))
        self.k = float(options.get('lower_bound_sigmas', 2.0))
        self.commits = deque(maxlen=16)

    @property
    def declared_lower_bound_sigmas(self):
        return self.k

    def premetric_estimate(self, *, depth, measurement_time_s, factor):
        return _premetric_scale(self, factor=factor)

    def on_commit(self, commit, accepted_monotonic_s):
        if commit.local is not None:
            self.commits.append((accepted_monotonic_s, commit))

    def estimate(self, *, depth, measurement_time_s, not_after_monotonic_s, pose, prepared_intrinsics,
                 sequence=None):
        usable = [c for accepted, c in self.commits if accepted <= not_after_monotonic_s]
        if not usable:
            return None, dict(status='rejected', reason='no_commit_before_inference_completed')
        commit = usable[-1]
        arrays = commit.local['arrays']
        ba = np.asarray(arrays['depth'], np.float64)
        moge = np.asarray(depth[::8, ::8], np.float64)
        if moge.shape != ba.shape:
            return None, dict(status='rejected', reason='grid_shape', shape=list(moge.shape))
        ok = np.asarray(arrays['depth_valid'], bool) & (ba >= 0.3) & (ba <= 5.0) & (moge > 0) & np.isfinite(moge)
        n = int(ok.sum())
        attempt = dict(commit_revision=commit.commit_revision, n_cells=n, grid_convention='stride8_offset0_v1')
        if n < self.min_cells:
            return None, dict(attempt, status='rejected', reason='n_cells_below_min')
        r = np.log(ba[ok]) - np.log(moge[ok])
        med = float(np.median(r))
        mad = float(np.median(np.abs(r - med)))
        value = math.exp(med)
        sigma = 1.4826 * mad / math.sqrt(n)
        scale = dict(value=value, lower=value * math.exp(-self.k * sigma), sigma_stat=sigma, sigma_s=sigma,
                     lower_bound_sigmas=self.k, shape_margin=1.4826 * mad, method='occupancy_only',
                     commit_revision=commit.commit_revision, commit_source_id=commit.ref['source_id'],
                     commit_host_forwarded_monotonic_s=commit.host_forwarded_monotonic_s, n_points=n, n_cells=n,
                     n_occluded_rejected=0, grid_convention='stride8_offset0_v1',
                     guard_status='standin_unreprojected_v0')
        return scale, dict(attempt, status='accepted', value=value, sigma_s=sigma, mad=mad)


def raw_conservative_scale(*, factor, lower_bound_sigmas, grid_convention, guard_status='premetric_raw_moge_v1'):
    """The scale group of a pre-metric frame (contract ``raw_conservative_v1``, a declared-factor method): no BA
    anchor exists, depth = raw MoGe x the setup factor (value 1 = unaligned, lower = factor), no commit, zero
    counts; the sigma terms are zero (diagnostics only for declared-factor methods)."""
    return C.declared_factor_scale(SCALE_RAW_CONSERVATIVE, raw_conservative_factor=float(factor),
                                   lower_bound_sigmas=float(lower_bound_sigmas), grid_convention=grid_convention,
                                   guard_status=guard_status)


def _premetric_scale(provider, *, factor):
    scale = raw_conservative_scale(factor=factor, lower_bound_sigmas=provider.declared_lower_bound_sigmas,
                                   grid_convention=provider.declared_grid_convention)
    return scale, dict(status='accepted', method=SCALE_RAW_CONSERVATIVE, factor=float(factor), reason='premetric')


STANDINS = {STANDIN_POSE: StandinGyroCvPose, STANDIN_SCALE: StandinCommitMedianScale}


# ---------------------------------------------------------------------------------------------
# Adapters to the local-layer modules (reactive/odometry.py 4.1-4.3, reactive/scale.py 4.4), owned by Agent A.
# They only translate this child's provider protocol to those modules' documented APIs.
# ---------------------------------------------------------------------------------------------

ODOMETRY_POSE = 'odometry_chain_v1'
TRACKER_SCALE = 'scale_tracker_v1'


class OdometryChainPose:
    """Pose provider = ``reactive.odometry.OdometryChain`` (4.1-4.3): add_packet per accepted offer (lossless IMU),
    apply_commit per validated commit (re-seed; re-posed entries become pose overlays), pose(sequence) per frame.
    Options are passed to OdometryChain unchanged (anchor_table, sigma_a, consistency_check, ...)."""

    name = ODOMETRY_POSE

    def __init__(self, options, context):
        from raum.reactive import odometry
        self.odometry = odometry
        config = context['initial_calibration']['config']
        self.chain = odometry.OdometryChain(imu_noise=dict(
            gyroscope_noise_density=config['gyroscope_noise_density'],
            accelerometer_noise_density=config['accelerometer_noise_density']), **dict(options or {}))
        self.status = {}             # sequence -> add_packet status (bounded)
        self._reposed = {}
        self._premetric_revision = 0
        self.table = TableRows()     # rolling anchor-table rows (T3 only)
        self._camera_relative = OrderedDict()   # sequence -> odometry camera-relative material (pre-metric only)

    def on_offer(self, accepted):
        try:
            result = self.chain.add_packet(accepted)
            status = result.status
        except C.ReactiveContractError as error:
            # The startup packet(s) before the first IMU row (recorded: packet 0 carries no rows) cannot be posed;
            # add_packet appended the (empty) rows before refusing, so the chain state is unchanged.
            if error.code != 'imu_availability' or len(accepted.new_imu):
                raise
            status, result = 'no_imu_row', None
        self.status[accepted.sequence] = status
        if len(self.status) > 512:
            self.status.pop(next(iter(self.status)))
        # The anchor-table row of this packet: its chain pose, or before the first metric commit its camera-relative
        # pose (computed once; a pre-metric row never changes). Unposed packets have no row.
        if result is not None and result.pose is not None:
            self.table.put(accepted.sequence, odo_row(result.pose))
        elif status != 'no_imu_row' and not self.chain.metric and hasattr(self.chain, 'camera_relative'):
            material = self.chain.camera_relative(accepted.sequence)
            self._camera_relative[accepted.sequence] = material
            while len(self._camera_relative) > 2 * TABLE_PACKETS:
                self._camera_relative.popitem(last=False)
            row = camera_relative_row(accepted.controller_anchor_id, accepted.sequence, accepted.measurement_time_s,
                                      material)
            if row is not None:
                self.table.put(accepted.sequence, row)

    # -- rerun 1: metric flag, anchor/state table, pre-metric pose -----------------------------------
    def is_metric(self):
        return bool(self.chain.metric)

    def table_arrays(self):
        """(rows view, (1,) state array) for ``ReactiveRing.publish_table``, or (rows, None) before any IMU row.
        State at the newest IMU row: the chain's current revision (odo_v1; gravity = the commit gravity rotated into
        the camera) once metric, else camera-relative with the accelerometer direction."""
        log = self.chain.imu_rows
        if not len(log):
            return self.table.view(), None
        t = (len(log) - 1) / C.IMU_RATE_HZ
        state = np.zeros(1, C.TABLE_STATE_DTYPE)
        s = state[0]
        s['time_s'], s['imu_end_s'] = t, t
        chain = self.chain
        if chain.metric and t >= chain.seed_time_s - 1e-9:
            T, v = chain.state_at(t)
            g = T[:3, :3].T @ np.asarray(chain.gravity_odo, np.float64)
            s['kind'], s['T_odo_camera'], s['velocity_odo_m_s'] = 0, T, v
            s['gravity_camera_unit'] = g / np.linalg.norm(g)
            s['pose_revision'], s['base_commit_revision'] = chain.revision, chain.seed_commit_revision
            s['sigma_v_m_s'], s['sigma_a_m_s2'] = chain.sigma_v_m_s, chain.sigma_a
            s['sigma_R_rad'] = chain.sigma_R(t - chain.seed_time_s)
            return self.table.view(), state
        if chain.metric:            # rows before the seed only (cannot happen after a re-seed): no state yet
            return self.table.view(), None
        material = self.odometry.gravity_up_camera(log[-64:], t) if hasattr(self.odometry, 'gravity_up_camera') else None
        if material is None or material.get('up_camera') is None:
            return self.table.view(), None
        up = np.asarray(material['up_camera'], np.float64)
        s['kind'], s['T_odo_camera'], s['velocity_odo_m_s'] = C.POSE_KINDS.index(POSE_KIND_CAMERA_RELATIVE), np.eye(4), np.nan
        s['gravity_camera_unit'] = -up / np.linalg.norm(up)
        s['pose_revision'], s['base_commit_revision'] = 1, 0
        s['sigma_R_rad'] = float(material.get('spread_rad') or 0.)
        return self.table.view(), state

    def premetric_pose_for(self, *, sequence, measurement_time_s):
        """Pre-metric pose (``camera_relative_v1``) from odometry's ``camera_relative``: no translation, the
        accelerometer gravity direction at the frame time. Only before the first metric commit. Returns
        (pose, diagnostics dict) or (None, reason)."""
        if self.chain.metric:
            return None, 'metric_chain'
        method = getattr(self.chain, 'camera_relative', None)
        if method is None:
            return None, 'premetric_unsupported_by_odometry'
        material = self._camera_relative.get(sequence)
        if material is None:
            material = method(sequence)
        if material is None:
            return None, self.status.get(sequence, 'unknown_sequence')
        pose, diagnostics = camera_relative_header_pose(material, pose_revision=self._premetric_revision + 1)
        if pose is None:
            return None, 'premetric_no_gravity'
        self._premetric_revision += 1
        return pose, diagnostics

    def on_commit(self, commit):
        result = self.chain.apply_commit(commit)
        self._reposed = {pose.sequence: pose for pose in result.reposed}
        for pose in result.reposed:          # re-posed packets inside the table window take their new revision
            self.table.put(pose.sequence, odo_row(pose))
        return dict(provider=self.name, **self.chain.receipts[-1])

    def last_reposed(self):
        """ChainPose revisions created by the last commit's re-seed (for the scale tracker's references)."""
        return tuple(self._reposed.values())

    def pose_for(self, *, sequence, measurement_time_s):
        pose = self.chain.pose(sequence)
        if pose is None:
            return None, self.status.get(sequence, 'unknown_sequence')
        return pose.contract_pose(), None

    def reposed(self, resident):
        out = []
        for revision, sequence, _ in resident:
            pose = self._reposed.get(sequence)
            if pose is not None:
                out.append((revision, pose.contract_pose()))
        self._reposed = {}
        return out

    def commit_camera_pose(self, commit_revision):
        return self.chain.commit_camera_pose(commit_revision)


class ScaleTrackerScale:
    """Scale provider = ``reactive.scale.ScaleTracker`` (4.4, s3 with guards, chain fallback, occupancy_only
    breaks). The anchor is the newest commit with a validated sidecar accepted before inference completed; its
    keyframe pose comes from the pose provider's chain (``commit_camera_pose``), so this provider requires
    ``odometry_chain_v1``. Options: grid_convention (settled in G1; declared here until then),
    lower_bound_sigmas, max_commit_age_s."""

    name = TRACKER_SCALE

    def __init__(self, options, context):
        from raum.reactive import scale
        self.scale = scale
        pose = context.get('pose_provider')
        if not hasattr(pose, 'commit_camera_pose'):
            raise StreamFailure('provider', '%s needs the %s pose provider' % (self.name, ODOMETRY_POSE))
        self.pose = pose
        options = dict(options or {})
        parameters = inspect.signature(scale.ScaleTracker).parameters
        factor = context.get('raw_conservative_factor')
        if factor is not None and 'raw_factor' in parameters:
            if 'raw_factor' in options and float(options['raw_factor']) != float(factor):
                raise StreamFailure('provider', 'scale_options raw_factor %r differs from the setup '
                                                'raw_conservative_factor %r' % (options['raw_factor'], factor))
            options['raw_factor'] = float(factor)
        if 'epoch_monotonic_s' in parameters and options.get('epoch_monotonic_s') is None:
            # The latest_forwarded_v1 commit age compares the frame's exposure with a host forwarding time.
            options['epoch_monotonic_s'] = float(context['epoch_monotonic_s'])
        self.tracker = scale.ScaleTracker(K_prepared=context['prepared_intrinsics'], **options)
        self.commits = deque(maxlen=16)          # (accepted monotonic, CommitDepth) of anchors applied by the chain
        self.forwarded = deque(maxlen=64)        # (accepted monotonic, host forwarded monotonic) of every commit
        self.declared_lower_bound_sigmas = float(self.tracker.k)
        self.declared_grid_convention = self.tracker.grid_convention
        self.declared_factor = float(getattr(self.tracker, 'raw_factor', RAW_CONSERVATIVE_FACTOR))

    def premetric_estimate(self, *, depth, measurement_time_s, factor):
        """Pre-metric frames (no metric commit yet): the tracker's declared raw_conservative_v1 estimate (no state
        change; there is no BA anchor to align to)."""
        if float(factor) != self.declared_factor:
            raise StreamFailure('provider', 'pre-metric factor %r differs from the tracker factor %r'
                                % (factor, self.declared_factor))
        method = getattr(self.tracker, 'pre_metric_estimate', None)
        if method is None:
            return _premetric_scale(self, factor=factor)
        estimate = method()
        attempt = estimate.receipt()
        attempt.update(status='accepted')
        return estimate.contract_scale(), attempt

    def on_commit(self, commit, accepted_monotonic_s):
        self.forwarded.append((accepted_monotonic_s, commit.host_forwarded_monotonic_s))
        # Re-posed chain entries (this commit's re-seed) replace the stored poses of the sim3 references.
        reposed = getattr(self.pose, 'last_reposed', None)
        if reposed is not None and hasattr(self.tracker, 'repose'):
            self.tracker.repose(reposed())
        if commit.local is None:
            return
        T = self.pose.commit_camera_pose(commit.commit_revision)
        if T is None:       # not applied by the chain (not newer / outside history): not an anchor
            return
        self.commits.append((accepted_monotonic_s, self.scale.CommitDepth.from_commit_record(commit, T)))

    def estimate(self, *, depth, measurement_time_s, not_after_monotonic_s, pose, prepared_intrinsics,
                 sequence=None):
        usable = [c for accepted, c in self.commits if accepted <= not_after_monotonic_s]
        latest = [f for accepted, f in self.forwarded if accepted <= not_after_monotonic_s]
        options = {}
        parameters = self._update_parameters()
        if 'latest_forwarded_monotonic_s' in parameters:
            options['latest_forwarded_monotonic_s'] = latest[-1] if latest else None
        if 'sequence' in parameters:
            options['sequence'] = sequence
        if 'motion_time_s' in parameters and isinstance(pose, dict):
            options['motion_time_s'] = pose.get('motion_time_s')     # reference_age_v2 (scale.py)
        estimate = self.tracker.update(measurement_time_s=measurement_time_s, moge=depth,
                                       T_odo_camera=np.asarray(pose['T_odo_camera'], np.float64),
                                       commit=usable[-1] if usable else None, **options)
        if estimate is None:
            return None, dict(status='rejected', reason='no_commit_before_inference_completed')
        if estimate.method == SCALE_RAW_CONSERVATIVE:
            # A metric (odo) pose never carries the pre-metric scale (contract: both kinds or neither).
            return None, dict(status='rejected', reason='premetric_scale_for_metric_pose')
        attempt = estimate.receipt()
        attempt.update(status='accepted')
        return estimate.contract_scale(), attempt

    def _update_parameters(self):
        cached = getattr(self, '_parameters', None)
        if cached is None:
            cached = self._parameters = frozenset(inspect.signature(self.tracker.update).parameters)
        return cached


TEST_VERDICT = 'test_only_constant_verdict_v0'


class ConstantVerdictForTests:
    """Test-only verdict provider (refused unless the setup sets allow_test_backend): returns the configured
    verdict for every running plan. It exercises the T4 path (plan reference -> pinned bank -> verdict slot ->
    host status) and certifies nothing; the design's verdict is the local layer's (reactive/layer.py)."""

    name = TEST_VERDICT

    def __init__(self, options, context):
        self.value = options.get('verdict', 'ok')
        self.epoch = float(context['epoch_monotonic_s'])
        self.seen = deque(maxlen=64)     # what T4 handed over (tests check the snapshot plumbing)

    def verdict(self, *, bank, plan, plan_end, now_monotonic_s, snapshot):
        newest = bank.newest
        occ = self.value != 'ok'
        self.seen.append(dict(head=snapshot.head_revision, table=snapshot.table_revision, plan_id=plan.plan_id,
                              bank_table=None if bank.table is None else bank.table.revision))
        newest = newest if newest is not None else bank.newest_any
        return dict(verdict=self.value, reason='occ' if occ else None, s_obs_m=0.5 if occ else None, s_now_m=0.,
                    envelope_m=0., t_r_s=None, frames_used=len(bank.frames),
                    newest_age_s=max(0., now_monotonic_s - (self.epoch + newest.measurement_time_s)))


# ---------------------------------------------------------------------------------------------
# The production T4 verdict provider: the local layer's 6.6 monitor verdict (reactive/layer.py ``monitor_verdict``)
# on the pinned bank, as the offline replay computes it:
# plan samples placed in odo by the anchor's chain pose, the body at the table state.
# ---------------------------------------------------------------------------------------------

MONITOR_VERDICT = 'frame_bank_monitor_v1'
T_R_BOOTSTRAP_S = 0.7          # declared: 1 / decision_hz (2 Hz) + 0.2 s (layer.ReactionTime bootstrap; DESIGN 6.7)
MONITOR_ACCEL_M_S2 = 0.5       # declared method-side braking profile (DESIGN 6.2 / 6.6; replay_layer.py ACCEL)
VERDICT_SLOT_FIELDS = ('verdict', 'reason', 's_obs_m', 's_now_m', 'envelope_m', 't_r_s', 'frames_used', 'newest_age_s')
ANCHOR_CACHE_PLANS = 16        # plans whose anchor row is kept after it leaves the 64-packet table


@dataclasses.dataclass(frozen=True)
class CachedAnchor:
    """A private copy of the plan anchor's newest table row (the anchor leaves the 64-packet table after ~6.4 s)."""
    anchor_id: str
    sequence: int
    measurement_time_s: float
    T_odo_camera: np.ndarray
    pose_revision: int
    base_commit_revision: object
    sigma_v_m_s: float
    table_revision: int

    def receipt(self, source):
        return dict(source=source, anchor_id=self.anchor_id, sequence=self.sequence,
                    measurement_time_s=self.measurement_time_s, pose_revision=self.pose_revision,
                    base_commit_revision=self.base_commit_revision, sigma_v_m_s=self.sigma_v_m_s,
                    table_revision=self.table_revision)


def _nonneg_or_none(value):
    """Plain float for the verdict slot (the contract takes only Python int / float). The layer's freshness test
    allows tau <= now + 1e-9, so a newest age of -1e-9 is clamped to 0."""
    return None if value is None else max(0., float(value))


class FrameBankMonitorVerdict:
    """Production verdict provider ``frame_bank_monitor_v1`` (DESIGN 6.6; the local layer's ``monitor_verdict``).

    Per call (T4, on the snapshot's pinned bank): the layer ``FrameBank`` lineage is refreshed from the pinned bank
    (``FrameBank.from_pinned`` with the previous bank and, by default, the decision-8 ``SpatialMemory``; both reset
    when the stream instance changes; an unchanged pin snapshot reuses the previous bank). The plan's anchor row
    comes from the pinned anchor/state table (``table.anchor``); its newest row is cached per plan, because the
    anchor leaves the 64-packet table after ~6.4 s. The samples (``samples_anchor_cv``) are placed in odo by the
    anchor's T_odo_camera, the body centre is the table state's camera centre, now = now_monotonic_s - epoch, and a
    ``hover_hold`` plan end holds the plan at its end_s (any other end cause leaves the samples unchanged).

    No judgement with slot reason 'pose' (the detail is in verdicts.jsonl ``provider_receipt.detail``): no table
    pinned yet ('no_table'), the anchor neither in the table nor cached, or pre-metric ('anchor_unavailable'), the
    table state not metric ('state_not_metric'). The slot's reasons are the contract's occ / stream_stale / pose /
    scale only.

    Setup: ``LayerParams.from_setup(calibration=<begin_episode initial_calibration>, embodiment=<begin_episode
    embodiment>)``; without an embodiment the labelled synthetic body radius (layer FALLBACK_BODY_RADIUS_M) is used
    and recorded in ``setup_source`` (``setup_receipt``: close.json and health.jsonl episode_begun). A1 is the setup
    ``a1_s``. Options (unknown ones are refused): ``memory`` (bool, default True), ``t_r_s`` (default 0.7, the
    declared bootstrap), ``accel_m_s2`` (default 0.5, the declared braking profile) and any LayerParams field as an
    explicit override (recorded as 'explicit'). Requires ``anchor_state_table`` (the anchor rows and the body
    state). The provider runs only in T4 and reads only what T4 hands it."""

    name = MONITOR_VERDICT
    OPTIONS = frozenset(('memory', 't_r_s', 'accel_m_s2', 'placement', 'new_frames_only'))

    def __init__(self, options, context):
        from raum.reactive import layer, odometry
        self.layer, self.odometry = layer, odometry
        options = dict(options or {})
        param_fields = frozenset(f.name for f in dataclasses.fields(layer.LayerParams)) - {'setup_source'}
        unknown = set(options) - self.OPTIONS - param_fields
        if unknown:
            raise StreamFailure('provider', '%s: unknown verdict_options %s (options: %s and the LayerParams fields)'
                                % (self.name, sorted(unknown), sorted(self.OPTIONS)))
        if not context.get('anchor_state_table'):
            raise StreamFailure('provider', '%s needs anchor_state_table (the anchor rows and the body state)'
                                % self.name)
        sources = dict(t_r_s='option' if 't_r_s' in options else 'declared_bootstrap_1_over_decision_hz_plus_0.2',
                       accel_m_s2='option' if 'accel_m_s2' in options else 'declared_method_braking_profile',
                       a1_s='setup a1_s')
        memory = options.pop('memory', True)
        # Rerun 1b (F1 shadow + M10b replay): remaining samples at the current state, newer frames than the plan's
        # decision only (layer.monitor_verdict placement / new_since_s); the first-pass reading is anchor_v0 / False.
        placement_explicit = 'placement' in options
        self.placement = options.pop('placement', 'current_state_v1')
        self.new_frames_only = options.pop('new_frames_only', True)
        if self.placement not in layer.MONITOR_PLACEMENTS or type(self.new_frames_only) is not bool:
            raise StreamFailure('provider', '%s: placement must be one of %s and new_frames_only a bool'
                                % (self.name, layer.MONITOR_PLACEMENTS))
        sources.update(placement='option' if placement_explicit else 'rerun1b_default')
        t_r, accel = options.pop('t_r_s', T_R_BOOTSTRAP_S), options.pop('accel_m_s2', MONITOR_ACCEL_M_S2)
        a1 = context.get('a1_s')
        if type(memory) is not bool:
            raise StreamFailure('provider', '%s: memory must be true or false, got %r' % (self.name, memory))
        for key, value in (('t_r_s', t_r), ('accel_m_s2', accel), ('a1_s', a1)):
            if not (type(value) in (int, float) and math.isfinite(value) and value > 0):
                raise StreamFailure('provider', '%s: %s must be finite and > 0, got %r' % (self.name, key, value))
        embodiment = context.get('embodiment')
        overrides = dict(options)
        if embodiment is None and 'body_radius_m' not in overrides:
            overrides['body_radius_m'] = None      # LayerParams labels it synthetic_fallback_v1 in setup_source
            sources['embodiment'] = 'missing: synthetic fallback body radius'
        else:
            sources['embodiment'] = 'begin_episode' if embodiment is not None else 'explicit body_radius_m'
        try:
            self.params = layer.LayerParams.from_setup(calibration=context['initial_calibration'],
                                                       embodiment=embodiment, **overrides)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise StreamFailure('provider', '%s: layer parameters: %s: %s'
                                % (self.name, type(error).__name__, error)) from None
        self.memory_enabled = memory
        self.t_r, self.accel, self.a1 = float(t_r), float(accel), float(a1)
        self.epoch = float(context['epoch_monotonic_s'])
        self.instance = None
        self.memory = None
        self._bank = self._snapshot = None
        self._anchors = OrderedDict()          # plan_id -> CachedAnchor (the newest table row seen)
        self.counts = dict(calls=0, bank_built=0, bank_reused=0, instance_resets=0, anchor_table=0, anchor_cached=0,
                           no_judgement_pose=0)
        self.setup_receipt = dict(
            provider=self.name, params=dataclasses.asdict(self.params), setup_source=dict(self.params.setup_source),
            sources=sources, explicit_layer_overrides=sorted(options), t_r_s=self.t_r, accel_m_s2=self.accel,
            a1_s=self.a1, memory=self.memory_enabled, placement=self.placement, new_frames_only=self.new_frames_only,
            memory_policy=layer.MEMORY_POLICY if self.memory_enabled else None,
            reason_mapping=dict(no_table='pose', anchor_unavailable='pose', state_not_metric='pose'))

    # -- lineage and anchor ------------------------------------------------------------------------
    def _lineage(self, pinned):
        """The layer bank of this pin: a new stream instance resets the lineage, the memory and the anchor cache;
        an unchanged pin snapshot (same frames, pose revisions and table) reuses the previous bank."""
        if pinned.instance != self.instance:
            if self.instance is not None:
                self.counts['instance_resets'] += 1
            self.instance = pinned.instance
            self._bank = self._snapshot = None
            self._anchors.clear()
            self.memory = self.layer.SpatialMemory(self.params) if self.memory_enabled else None
        snapshot = pinned.snapshot()
        if self._bank is not None and snapshot == self._snapshot:
            self.counts['bank_reused'] += 1
            return self._bank, True
        bank = self.layer.FrameBank.from_pinned(pinned, params=self.params, previous=self._bank, memory=self.memory)
        self._bank, self._snapshot = bank, snapshot
        self.counts['bank_built'] += 1
        return bank, False

    def _anchor(self, table, plan):
        """(CachedAnchor, 'table' | 'cached') or (None, None). The newest metric row in the pinned table refreshes
        the plan's cache entry; outside the table the cached row of the same plan and anchor is used."""
        if table is not None:
            try:
                row = table.anchor(plan.anchor_id)
            except C.ReactiveContractError as error:
                if error.code != 'anchor_unavailable':
                    raise
                row = None
            if row is not None:
                T = np.array(row.T_odo_camera, dtype=np.float64)
                T.flags.writeable = False
                entry = CachedAnchor(anchor_id=row.anchor_id, sequence=row.sequence,
                                     measurement_time_s=row.measurement_time_s, T_odo_camera=T,
                                     pose_revision=row.pose_revision, base_commit_revision=row.base_commit_revision,
                                     sigma_v_m_s=row.sigma_v_m_s, table_revision=table.revision)
                self._anchors[plan.plan_id] = entry
                self._anchors.move_to_end(plan.plan_id)
                while len(self._anchors) > ANCHOR_CACHE_PLANS:
                    self._anchors.popitem(last=False)
                self.counts['anchor_table'] += 1
                return entry, 'table'
        cached = self._anchors.get(plan.plan_id)
        if cached is not None and cached.anchor_id == plan.anchor_id:
            self.counts['anchor_cached'] += 1
            return cached, 'cached'
        return None, None

    # -- the verdict -------------------------------------------------------------------------------
    def verdict(self, *, bank, plan, plan_end, now_monotonic_s, snapshot):
        started = time.perf_counter()
        self.counts['calls'] += 1
        layer_bank, reused = self._lineage(bank)
        banked = time.perf_counter()
        now_s = float(now_monotonic_s) - self.epoch
        cause = None if plan_end is None else plan_end.get('cause')
        end_s = float(plan_end['end_s']) if cause == 'hover_hold' else None
        newest = layer_bank.newest
        receipt = dict(now_s=now_s, started_s=float(plan.started_s), tau_now_s=now_s - float(plan.started_s),
                       end_s=end_s, plan_end_cause=cause, bank_frames=len(layer_bank.frames),
                       retained_frames=len(layer_bank.retained), bank_reused=reused,
                       newest_revision=None if newest is None else newest.revision,
                       memory_frames=None if self.memory is None else len(self.memory))
        table = bank.table
        anchor, source = self._anchor(table, plan)
        state = None if table is None else table.state
        detail = ('no_table' if table is None else 'anchor_unavailable' if anchor is None
                  else 'state_not_metric' if not state.metric else None)
        receipt.update(anchor=None if anchor is None else anchor.receipt(source),
                       state=None if state is None else dict(time_s=state.time_s, age_s=now_s - state.time_s,
                                                             pose_kind=state.pose_kind,
                                                             pose_revision=state.pose_revision,
                                                             base_commit_revision=state.base_commit_revision))
        if detail is not None:
            self.counts['no_judgement_pose'] += 1
            age = None if newest is None else _nonneg_or_none(now_s - newest.tau)
            done = time.perf_counter()
            receipt.update(detail=detail, timing_s=dict(bank_s=banked - started, monitor_s=None,
                                                        total_s=done - started))
            return dict(verdict='no_judgement', reason='pose', s_obs_m=None, s_now_m=None, envelope_m=None,
                        t_r_s=self.t_r, frames_used=0, newest_age_s=age, receipt=receipt)
        P_odo, taus = self.odometry.place_samples(anchor.T_odo_camera, plan.samples_anchor_cv)
        body = np.array(state.T_odo_camera[:3, 3], dtype=np.float64)
        out = self.layer.monitor_verdict(layer_bank, P_odo, taus, started_s=float(plan.started_s), now_s=now_s,
                                         end_s=end_s, t_r=self.t_r, accel=self.accel,
                                         anchor_time_s=anchor.measurement_time_s,
                                         anchor_sigma_v_m_s=anchor.sigma_v_m_s, body_center_odo=body, a1_s=self.a1,
                                         plan_id=plan.plan_id, placement=self.placement, body_time_s=float(state.time_s),
                                         new_since_s=float(plan.reference_time_s) if self.new_frames_only else None)
        done = time.perf_counter()
        receipt.update(detail=out['reason'], body_center_odo=body, certification=out.get('certification'),
                       turn_radius_m=out.get('turn_radius_m'),
                       timing_s=dict(bank_s=banked - started, monitor_s=float(out['wall_s']), total_s=done - started))
        return dict(verdict=out['verdict'], reason=out['reason'], s_obs_m=_nonneg_or_none(out['s_obs_m']),
                    s_now_m=_nonneg_or_none(out['s_now_m']), envelope_m=_nonneg_or_none(out['envelope_m']),
                    t_r_s=float(out['t_r_s']), frames_used=int(out['frames_used']),
                    newest_age_s=_nonneg_or_none(out['newest_age_s']), receipt=receipt)


PROVIDERS = dict(STANDINS, **{ODOMETRY_POSE: OdometryChainPose, TRACKER_SCALE: ScaleTrackerScale,
                              TEST_VERDICT: ConstantVerdictForTests, MONITOR_VERDICT: FrameBankMonitorVerdict})


def declared_scale_setup(settings):
    """(lower_bound_sigmas k, grid_convention, raw_conservative_factor) the setup identity declares (review C3),
    from the scale provider's options at setup (the provider itself is built at begin_episode and must agree):
    the registered providers' defaults when an option is absent; an explicit 'module:attr' provider must state
    lower_bound_sigmas and grid_convention in its options."""
    name, options = settings['scale_provider'], dict(settings.get('scale_options') or {})
    factor = float(settings['raw_conservative_factor'])
    if name == TRACKER_SCALE:
        from raum.reactive import scale
        parameters = inspect.signature(scale.ScaleTracker).parameters
        k = options.get('lower_bound_sigmas', parameters['lower_bound_sigmas'].default)
        grid = options.get('grid_convention', parameters['grid_convention'].default)
    elif name == STANDIN_SCALE:
        k = options.get('lower_bound_sigmas', 2.0)
        grid = StandinCommitMedianScale.declared_grid_convention
    else:
        if 'lower_bound_sigmas' not in options or 'grid_convention' not in options:
            raise StreamFailure('setup', 'scale provider %r must declare lower_bound_sigmas and grid_convention in '
                                         'scale_options (setup identity)' % (name,))
        k, grid = options['lower_bound_sigmas'], options['grid_convention']
    return float(k), grid, factor


def load_provider(spec, options, context, *, kind):
    """A provider from a registered name (stand-ins, the odometry / scale adapters) or an explicit
    'raum.module:attr' factory(options, context)."""
    if spec in PROVIDERS:
        provider = PROVIDERS[spec](dict(options or {}), context)
    elif isinstance(spec, str) and spec.count(':') == 1 and spec.split(':')[0].startswith('raum.'):
        module, attr = spec.split(':')
        provider = getattr(importlib.import_module(module), attr)(dict(options or {}), context)
    else:
        raise StreamFailure('provider', '%s provider must be a stand-in name or a raum module:attr '
                                        'factory, got %r' % (kind, spec))
    name = getattr(provider, 'name', None)
    if not isinstance(name, str) or not name:
        raise StreamFailure('provider', '%s provider has no name' % kind)
    if kind == 'verdict':
        # S3: T4 hands the provider T3's immutable snapshot (anchor row, state now, table, forwarding log); a
        # provider that cannot take it would have to read mutable chain state, which T4 never does.
        try:
            parameters = inspect.signature(provider.verdict).parameters
        except (AttributeError, TypeError, ValueError):
            raise StreamFailure('provider', 'verdict provider %s has no inspectable verdict()' % name) from None
        if 'snapshot' not in parameters and not any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            raise StreamFailure('provider', 'verdict provider %s must accept snapshot= (T4 reads only T3 snapshots)'
                                % name)
    return provider


# ---------------------------------------------------------------------------------------------
# Frame bookkeeping
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass
class RgbJob:
    accepted: object             # contract.AcceptedOffer
    rgb_ordinal: int             # source index of the RGB in the joint numbering
    put_monotonic_s: float


@dataclasses.dataclass
class FrameJob:
    rgb: RgbJob
    rgb_sha256: str
    depth: np.ndarray
    clocks: dict
    timing: dict


# ---------------------------------------------------------------------------------------------
# Rerun 1: the anchor/state table (review C1) and the immutable T3 -> T4 snapshot (review S3)
#
# T3 is the only owner of the pose and scale providers. After every event that changes them (an offer, a commit,
# a published frame) and after every plan reference / plan end (which T1 now routes through the same lossless
# event queue as offers and commits), T3
# - publishes the next anchor/state table version into the ring (``anchor_state_table`` on; contract.py's
#   seqlocked table: the newest pose of the last 64 packets as a rolling TABLE_ROW_DTYPE array the pose provider
#   keeps, and the state at the newest IMU row), and
# - hands T4 one immutable ``T4Snapshot``: the frame head and the table revision it just published, the
#   forwarding log (commit revision -> host forwarded monotonic, a mapping proxy of a copy) and the running plan.
# T4 pins exactly that (head, table revision) with ``contract.pin_bank`` like the goal child does, so the
# provider reads the anchor row and the body state from the pinned, validated table (``bank.table``); T4 never
# touches the providers, the chain or any T3 dict.
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class T4Snapshot:
    """Everything T4 may read, built by T3 (frozen; the forwarding log is a mapping proxy of a private copy)."""
    built_monotonic_s: float
    head_revision: int
    head_published_monotonic_s: object
    table_revision: object         # None: the ring has no table; 0: none published yet; else the revision
    forwarded: object              # MappingProxyType: commit revision -> host forwarded monotonic
    plan: object                   # contract.PlanReference (frozen) or None
    plan_ended: object             # MappingProxyType of the plan_ended record or None
    plan_received_monotonic_s: object
    newest_kind: object            # pose kind of the newest published frame


def snapshot_pin(snapshot, instance):
    """The decision pin of exactly the snapshot's frame head and table revision (contract PIN_FIELDS). The
    forwarding evidence is T4's own log (``pin_bank(commits=snapshot.forwarded)``), so the pin carries none."""
    return dict(instance=instance, head_revision=snapshot.head_revision,
                published_monotonic_s=snapshot.head_published_monotonic_s, table_revision=snapshot.table_revision,
                forwarded_commits=None)


class TableRows:
    """The rolling anchor-table rows of the last 64 packets as one TABLE_ROW_DTYPE array (oldest first, sequences
    strictly increasing). Appending a packet and replacing a re-posed packet are O(1) record writes plus, when
    full, one 64-record shift; publication passes the array view as is (no per-row Python on the publish path)."""

    def __init__(self, size=None):
        self.size = int(C.TABLE_ROWS if size is None else size)
        self.rows = np.zeros(self.size, C.TABLE_ROW_DTYPE)
        self.n = 0

    def view(self):
        return self.rows[:self.n]

    def put(self, sequence, record):
        """Insert the row of a new packet (sequence beyond the newest) or replace the row of a retained one."""
        n, seqs = self.n, self.rows['sequence']
        if n and sequence <= seqs[n - 1]:
            i = int(np.searchsorted(seqs[:n], sequence))
            if i < n and seqs[i] == sequence:
                self.rows[i] = record
            return
        if n == self.size:
            self.rows[:-1] = self.rows[1:].copy()
            n -= 1
        self.rows[n] = record
        self.n = n + 1


def odo_row(pose):
    """TABLE_ROW_DTYPE record of an odometry ChainPose (kind odo_v1)."""
    return (str(pose.controller_anchor_id).encode('utf-8'), int(pose.sequence), float(pose.measurement_time_s), 0,
            pose.T_odo_camera, int(pose.pose_revision), int(pose.base_commit_revision), float(pose.sigma_v_m_s),
            float(pose.sigma_a_m_s2), float(pose.sigma_R_rad), float(pose.imu_end_s), float(pose.hold_s))


def camera_relative_row(anchor_id, sequence, t, material):
    """TABLE_ROW_DTYPE record of a pre-metric packet (kind camera_relative_v1: identity, no commit, no translation
    model, sigma_R = the accelerometer direction spread); None without an accelerometer direction."""
    if material is None or material.get('up_camera') is None or material.get('imu_end_s') is None:
        return None
    return (str(anchor_id).encode('utf-8'), int(sequence), float(t), C.POSE_KINDS.index(POSE_KIND_CAMERA_RELATIVE),
            np.eye(4), 1, 0, 0., 0., float(material.get('spread_rad') or 0.), float(material['imu_end_s']),
            float(material['hold_s']))


PREMETRIC_DIAGNOSTICS = ('specific_force_m_s2', 'spread_rad', 'rotation_in_window_rad', 'rows_used', 'window_s',
                         'biases_subtracted')


def camera_relative_header_pose(material, *, pose_revision):
    """Header pose group of a pre-metric frame (contract ``camera_relative_v1``) from odometry's camera-relative
    material (``up_camera`` = the unit 'up' vector in the camera axes at the frame time, ``imu_end_s``,
    ``hold_s``, ``spread_rad``): T_odo_camera = identity (the frame's own camera; no translation is known before
    metric init), sigma_v = sigma_a = 0 (no translation is claimed), no base commit, ``gravity_camera_unit`` = the
    direction gravity pulls (OpenCV camera axes) and sigma_R_rad = its direction uncertainty, declared as the
    largest angle between a rotated accelerometer row and the mean (horizontal accelerations and vibration widen
    it). The odometry diagnostics are returned separately for frames.jsonl. (None, None) when the accelerometer
    gave no direction."""
    up = material.get('up_camera')
    if up is None or material.get('imu_end_s') is None:
        return None, None
    up = np.asarray(up, np.float64)
    gravity = -up / np.linalg.norm(up)
    pose = C.camera_relative_pose(gravity_camera_unit=gravity, sigma_R_rad=float(material.get('spread_rad') or 0.0),
                                  pose_revision=int(pose_revision), imu_end_s=float(material['imu_end_s']),
                                  hold_s=float(material['hold_s']))
    diagnostics = {k: _plain_value(material.get(k)) for k in PREMETRIC_DIAGNOSTICS}
    return pose, diagnostics


def _plain_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def gpu_process_memory_mib(pid=None):
    """Per-PID GPU memory from nvidia-smi (no pynvml in the method venv); None when unavailable."""
    pid = os.getpid() if pid is None else pid
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------------------------------------
# The child
# ---------------------------------------------------------------------------------------------

class StreamChild:
    def __init__(self, events_stream, start_monotonic_s):
        self.events_stream = events_stream
        self._event_lock = threading.Lock()
        self.start_monotonic_s = start_monotonic_s
        self.pid = os.getpid()
        self.instance = C.make_stream_instance_id(self.pid, start_monotonic_s)
        self.settings = None
        self.backend = None
        self.model = None
        self.ring = self.verdict = None
        self.episode = None
        self.failed = None
        self.closing = False
        self.mailbox = LatestMailbox()
        self.events = EventQueue()
        self.threads = []
        self.counts = dict(offers_received=0, offers_accepted=0, rgb_offers=0, commits_accepted=0,
                           plans_accepted=0, plan_ends=0, frames_published=0, overlays_written=0,
                           verdicts_written=0, inference_errors=0, read_errors=0)
        self.rejected = {}           # (kind, code) -> count
        self.drops = {}              # reason -> count
        self.lock = threading.Lock()
        self.recent = deque(maxlen=4096)    # (completed_monotonic_s, gpu_s, prior_s, published_monotonic_s, ...)
        self.intake_lag = deque(maxlen=2048)
        self.rgb_window = deque(maxlen=4096)        # received_monotonic_s of each RGB offer (drop share)
        self.published_window = deque(maxlen=4096)  # published_monotonic_s of each frame
        self.receipts = None
        # (revision, measurement_time_s, occupancy_only, published_monotonic_s, pose kind)
        self.newest = None
        self.mode = 'setup'
        self.mode_since = start_monotonic_s
        self.mode_time = {}
        # T3-owned state (only the T3 thread reads or writes it; T4 receives immutable T4Snapshot copies):
        self.forwarded = OrderedDict()   # commit revision -> host forwarded monotonic (bounded forwarding log)
        self.resident = deque()      # (revision, sequence, measurement_time_s, pose kind) of ring-resident frames
        self.last_published_ordinal = -1
        self.head = (0, None)        # (revision, published_monotonic_s) of the newest published frame
        self.plan_state = None       # (PlanReference, ended record or None, received monotonic) — T3 only
        self.forwarded_view = MappingProxyType({})   # immutable copy of the forwarding log, renewed per commit
        # T3 -> T4 hand-over: the newest immutable snapshot, under plan_cond.
        self.plan_cond = threading.Condition()
        self.t4_snapshot = None
        self.gpu_pid_mib = None
        self.gpu_pid_peak_mib = None
        self.latencies = dict(read_to_publish=[], offered_to_published=[], exposure_to_published=[],
                              gpu_inference=[], prior_wall=[], read_decode=[], t3=[], table=[], snapshot=[],
                              offer_event=[], verdict=[], verdict_pin=[], verdict_bank=[], verdict_monitor=[])

    # -- events and receipts ----------------------------------------------------------------------
    def emit(self, type_, **fields):
        line = json.dumps(C._plain(dict(schema=EVENT_SCHEMA, type=type_, monotonic_s=_now(), **fields)),
                          sort_keys=True, allow_nan=False, default=str)
        with self._event_lock:
            try:
                self.events_stream.write(line.encode() + b'\n')
                self.events_stream.flush()
            except (OSError, ValueError):
                pass

    def _reject(self, kind, code, detail, **extra):
        key = '%s:%s' % (kind, code)
        with self.lock:
            self.rejected[key] = self.rejected.get(key, 0) + 1
        if self.receipts:
            self.receipts['drops'].write(dict(event='%s_rejected' % kind, code=code, detail=str(detail)[:500],
                                              monotonic_s=_now(), **extra))

    def _drop(self, reason, job=None, **extra):
        with self.lock:
            self.drops[reason] = self.drops.get(reason, 0) + 1
        record = dict(event='rgb_dropped', reason=reason, monotonic_s=_now(), **extra)
        if job is not None:
            record.update(sequence=job.accepted.sequence, source_id=job.accepted.source_id,
                          measurement_time_s=job.accepted.measurement_time_s)
        self.receipts['drops'].write(record)

    def fail(self, code, detail):
        if self.failed is None:
            self.failed = dict(code=code, detail=str(detail)[:2000], monotonic_s=_now())
            self.emit('failure', code=code, detail=str(detail)[:2000])
            if getattr(self, 'receipts', None):
                self.receipts['health'].write(dict(event='failure', **self.failed))
            self._set_mode('failed', reason=code)

    def _set_mode(self, mode, *, reason=None):
        now = _now()
        with self.lock:
            if mode == self.mode:
                return
            previous = self.mode
            self.mode_time[previous] = self.mode_time.get(previous, 0.) + now - self.mode_since
            self.mode, self.mode_since = mode, now
        if getattr(self, 'receipts', None):
            self.receipts['health'].write(dict(event='mode_change', mode=mode, previous=previous, reason=reason,
                                               monotonic_s=now))
        self.emit('state', mode=mode, previous=previous, reason=reason)

    # -- setup ------------------------------------------------------------------------------------
    def setup(self, message):
        started = _now()
        extra = set(message) - SETUP_FIELDS
        if extra or message.get('type') != 'setup':
            raise StreamFailure('setup', 'unknown setup fields %s' % sorted(extra))
        settings = dict(DEFAULT_SETUP)
        settings.update({k: v for k, v in message.items() if k not in ('schema', 'type')})
        for key in ('episode_id', 'receipt_dir', 'shm_dir', 'pose_provider', 'scale_provider'):
            if not isinstance(settings.get(key), str) or not settings[key]:
                raise StreamFailure('setup', '%s is required and explicit' % key)
        if settings['depth_backend'] not in DEPTH_BACKENDS:
            raise StreamFailure('setup', 'unknown depth backend %r' % settings['depth_backend'])
        if settings['depth_backend'] == 'synthetic_test_only_v1' and settings['allow_test_backend'] is not True:
            raise StreamFailure('setup', 'the synthetic test backend needs allow_test_backend')
        receipt_dir, shm_dir = Path(settings['receipt_dir']), Path(settings['shm_dir'])
        if not receipt_dir.is_absolute() or not shm_dir.is_absolute():
            raise StreamFailure('setup', 'receipt_dir and shm_dir must be absolute')
        receipt_dir.mkdir(parents=True, exist_ok=True)
        for name in ('frames.jsonl', 'scale.jsonl', 'poses.jsonl', 'verdicts.jsonl', 'drops.jsonl', 'health.jsonl',
                     'setup.json', 'close.json', 'frames.bin', 'ring.bin', 'verdict.bin'):
            if (receipt_dir / name).exists():
                raise StreamFailure('setup', 'receipt %s already exists: never overwrite an experiment' % name)
        self.settings = settings
        self.repo_root = Path(settings['repo_root'] or REPO_ROOT).resolve()
        self.receipt_dir, self.shm_dir = receipt_dir, shm_dir
        self.receipts = {name: Jsonl(receipt_dir / ('%s.jsonl' % name))
                         for name in ('frames', 'scale', 'poses', 'verdicts', 'drops', 'health')}
        backend_class = MoGeBackend if settings['depth_backend'] == 'moge2_v1' else SyntheticBackend
        construct = _now()
        self.backend = backend_class(repo_root=self.repo_root, device=settings['device'],
                                     num_tokens=settings['num_tokens'], precision=settings['precision'],
                                     torch_threads=settings['torch_threads'], cv2_threads=settings['cv2_threads'])
        imported = _now()
        self.model, load = self.backend.load()
        loaded = _now()
        warmups = []
        frame = warmup_frame()
        calibration = [415.69219381653056, 415.69219381653056, 319.5, 239.5]
        for _ in range(int(settings['warmup'])):
            t0 = time.perf_counter()
            out = self.backend.infer(frame, calibration)
            pyramid = C.depth_pyramid(out['depth'])
            warmups.append(dict(wall_s=time.perf_counter() - t0, prior_s=out['prior_s'],
                                gpu_inference_s=out['gpu_inference_s'], valid_l1=float((pyramid['depth_l1'] > 0).mean())))
        warmed = _now()
        # The ring and verdict files exist from setup on: the episode id is known, so begin_episode only binds
        # the clock and calibration (no allocation inside the episode budget).
        shm_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.ring_path, self.verdict_path = shm_dir / 'ring.bin', shm_dir / 'verdict.bin'
        # anchor_state_table on: ring version 2 with the seqlocked anchor/state table region (contract); off: the
        # first-pass version 1 layout (n_tables 0).
        self.ring = C.ReactiveRing.create_file(self.ring_path, episode_id=settings['episode_id'],
                                               stream_instance_id=self.instance, n_slots=int(settings['n_slots']),
                                               bank_frames=int(settings['bank_frames']),
                                               n_tables=C.TABLE_VERSIONS if settings['anchor_state_table'] else 0)
        self.verdict = C.VerdictSlot.create_file(self.verdict_path)
        k, grid, factor = self.scale_declaration = declared_scale_setup(settings)
        self.setup_identity = C.make_setup_identity(stream_instance_id=self.instance, model_identity=self.model,
                                                    lower_bound_sigmas=k, grid_convention=grid,
                                                    raw_conservative_factor=factor)
        memory = self.backend.memory()
        self.gpu_pid_mib = gpu_process_memory_mib() if settings['depth_backend'] == 'moge2_v1' else None
        self.gpu_pid_peak_mib = self.gpu_pid_mib
        layout = self.ring.layout
        self.setup_receipt = dict(
            schema=SETUP_RECEIPT_SCHEMA, pid=self.pid, stream_instance_id=self.instance,
            start_monotonic_s=self.start_monotonic_s, setup_started_monotonic_s=started,
            host_spawn_monotonic_s=settings['host_spawn_monotonic_s'], python=sys.executable,
            python_version=sys.version.split()[0], argv=sys.argv, cwd=os.getcwd(), repo_root=str(self.repo_root),
            source_sha256_at_start=STARTUP_SOURCES,
            settings={k: v for k, v in settings.items() if k != 'receipt_dir'}, receipt_dir=str(receipt_dir),
            depth_backend=self.backend.name, model_identity=self.model, setup_identity=self.setup_identity,
            moge_report=load['report'], guards=load['guards'],
            timings=dict(construct_s=imported - construct, load_s=loaded - imported, warmup_s=warmed - loaded,
                         setup_total_s=warmed - started, since_spawn_s=None if settings['host_spawn_monotonic_s'] is None
                         else warmed - settings['host_spawn_monotonic_s'], warmups=warmups),
            memory_after_warmup=memory, gpu_process_mib=self.gpu_pid_mib, ring_path=str(self.ring_path),
            verdict_path=str(self.verdict_path), ring_bytes=self.ring.required_size(int(settings['n_slots'])),
            slot_bytes=layout.slot_size, archive=dict(frames=bool(settings['archive_frames']),
                                                      prepared_depth=bool(settings['archive_prepared_depth'])),
            providers=dict(pose=settings['pose_provider'], scale=settings['scale_provider'],
                           verdict=settings['verdict_provider']),
            standin_labels={k: STANDINS[k].__doc__.split('.')[0] for k in STANDINS
                            if k in (settings['pose_provider'], settings['scale_provider'])},
            charged_to='setup (before the episode epoch)')
        (receipt_dir / 'setup.json').write_text(json.dumps(C._plain(self.setup_receipt), indent=1, default=str))
        self._set_mode('ready', reason='setup_completed')
        self.emit('ready', setup_identity=self.setup_identity, stream_instance_id=self.instance, pid=self.pid,
                  ring_path=str(self.ring_path), verdict_path=str(self.verdict_path),
                  timings=self.setup_receipt['timings'], memory=memory, gpu_process_mib=self.gpu_pid_mib,
                  depth_backend=self.backend.name, model_identity=self.model)

    # -- episode ----------------------------------------------------------------------------------
    def begin(self, message):
        if self.episode is not None or self.settings is None:
            raise StreamFailure('episode', 'begin_episode before setup or twice')
        extra = set(message) - BEGIN_FIELDS
        if extra:
            raise StreamFailure('episode', 'unknown begin fields %s' % sorted(extra))
        if message.get('episode_id') != self.settings['episode_id']:
            raise StreamFailure('episode', 'begin_episode for another episode')
        received = _now()
        camera = dict(message['camera_intrinsics'])
        calibration = dict(message['initial_calibration'])
        intrinsics_px = [float(v) for v in calibration['intrinsics_px']]
        if intrinsics_px != [float(camera[k]) for k in ('fx', 'fy', 'cx', 'cy')]:
            raise StreamFailure('episode', 'camera intrinsics differ from the IMU calibration intrinsics')
        size = (int(camera['width']), int(camera['height']))
        prepared = C.prepared_intrinsics(intrinsics_px, image_size=size)
        commit_root = Path(message['commit_root'])
        epoch, deadline = float(message['epoch_monotonic_s']), float(message['deadline_monotonic_s'])
        self.offers = C.OfferValidator(episode_id=self.settings['episode_id'], epoch_monotonic_s=epoch,
                                       deadline_monotonic_s=deadline, calibration_ids=message['calibration_ids'],
                                       camera_intrinsics=camera, initial_calibration=calibration,
                                       max_duration_s=float(message['max_duration_s']),
                                       rgb_timing_policy=message.get('rgb_timing_policy'))
        self.commits = C.CommitValidator(
            episode_id=self.settings['episode_id'], epoch_monotonic_s=epoch, commit_root=commit_root,
            sidecar_validator=C.frontend_local_sidecar(message.get('depth_validity_policy') or 'strict_positive_v1'),
            require_local=bool(message.get('require_local_commits', False)))
        # The child's self-check uses exactly the consumers' expectation (setup identity incl. the C3 declarations).
        self.expectation = C.expectation_from_setup(self.setup_identity, episode_id=self.settings['episode_id'],
                                                    epoch_monotonic_s=epoch, prepared_intrinsics=prepared)
        context = dict(initial_calibration=calibration, camera_intrinsics=camera, prepared_intrinsics=prepared,
                       epoch_monotonic_s=epoch, embodiment=message.get('embodiment'),
                       episode_id=self.settings['episode_id'], stream_instance_id=self.instance,
                       raw_conservative_factor=float(self.settings['raw_conservative_factor']),
                       a1_s=self.settings['a1_s'], anchor_state_table=bool(self.settings['anchor_state_table']))
        self.pose = load_provider(self.settings['pose_provider'], self.settings['pose_options'], context, kind='pose')
        self.scale = load_provider(self.settings['scale_provider'], self.settings['scale_options'],
                                   dict(context, pose_provider=self.pose), kind='scale')
        k, grid, factor = self.scale_declaration
        provider_k = getattr(self.scale, 'declared_lower_bound_sigmas', k)
        provider_grid = getattr(self.scale, 'declared_grid_convention', grid)
        if float(provider_k) != k or provider_grid != grid:
            raise StreamFailure('provider', 'scale provider declares k=%r grid=%r, the setup identity k=%r grid=%r'
                                % (provider_k, provider_grid, k, grid))
        if self.settings['verdict_provider'] == TEST_VERDICT and self.settings['allow_test_backend'] is not True:
            raise StreamFailure('provider', 'the test-only verdict provider needs allow_test_backend')
        self.verdict_provider = (None if self.settings['verdict_provider'] is None else load_provider(
            self.settings['verdict_provider'], self.settings['verdict_options'], context, kind='verdict'))
        if not callable(getattr(self.pose, 'is_metric', None)):
            raise StreamFailure('provider', 'pose provider %s lacks is_metric()' % self.pose.name)
        if self.ring.has_table and not callable(getattr(self.pose, 'table_arrays', None)):
            raise StreamFailure('provider', 'anchor_state_table needs a pose provider with table_arrays() (%s has '
                                            'none; the stand-ins do not)' % self.pose.name)
        if self.settings['premetric_frames']:
            if (SCALE_RAW_CONSERVATIVE not in C.SCALE_METHODS
                    or POSE_KIND_CAMERA_RELATIVE not in getattr(C, 'POSE_KINDS', ())):
                raise StreamFailure('setup', 'premetric_frames needs the contract pre-metric frame kinds '
                                             '(%s / %s)' % (POSE_KIND_CAMERA_RELATIVE, SCALE_RAW_CONSERVATIVE))
            for provider, method in ((self.pose, 'premetric_pose_for'), (self.scale, 'premetric_estimate')):
                if not callable(getattr(provider, method, None)):
                    raise StreamFailure('provider', '%s provider %s lacks %s() (premetric_frames)'
                                        % ('pose' if provider is self.pose else 'scale', provider.name, method))
            factor = self.settings['raw_conservative_factor']
            if not (isinstance(factor, (int, float)) and 0 < float(factor) <= 1):
                raise StreamFailure('setup', 'raw_conservative_factor must be in (0, 1]')
        self.episode = dict(epoch=epoch, deadline=deadline, calibration=intrinsics_px, camera=camera,
                            prepared_intrinsics=prepared, image_size=size, begun_monotonic_s=received)
        record_bytes = self.ring.layout.slot_size - 16
        if self.settings['archive_frames']:
            self.archive = ArchiveWriter(self.receipt_dir, record_bytes=record_bytes,
                                         depth_bytes=(C.PREPARED_SIZE[0] * C.PREPARED_SIZE[1] * 2
                                                      if self.settings['archive_prepared_depth'] else None),
                                         max_queue=int(self.settings['archive_queue_frames']))
            self.archive.start()
        else:
            self.archive = None
        for name, target in (('reactive-t2-infer', self._infer_loop), ('reactive-t3-publish', self._publish_loop),
                             ('reactive-health', self._health_loop)):
            thread = threading.Thread(target=self._guard(target, name), name=name, daemon=True)
            thread.start()
            self.threads.append(thread)
        if self.verdict_provider is not None:
            thread = threading.Thread(target=self._guard(self._verdict_loop, 'reactive-t4-verdict'),
                                      name='reactive-t4-verdict', daemon=True)
            thread.start()
            self.threads.append(thread)
        self._set_mode('unavailable', reason='episode_begun_no_metric_commit')
        self.receipts['health'].write(dict(event='episode_begun', epoch_monotonic_s=epoch, deadline_monotonic_s=deadline,
                                           received_monotonic_s=received, prepared_intrinsics=prepared,
                                           commit_root=str(commit_root), pose_provider=self.pose.name,
                                           scale_provider=self.scale.name,
                                           verdict_provider=None if self.verdict_provider is None
                                           else self.verdict_provider.name,
                                           verdict_provider_setup=getattr(self.verdict_provider, 'setup_receipt',
                                                                          None)))
        self.emit('episode_ready', episode_id=self.settings['episode_id'], stream_instance_id=self.instance,
                  prepared_intrinsics=prepared, setup_identity=self.setup_identity, ring_path=str(self.ring_path),
                  verdict_path=str(self.verdict_path), pose_provider=self.pose.name, scale_provider=self.scale.name,
                  verdict_provider=None if self.verdict_provider is None else self.verdict_provider.name)

    def _guard(self, target, name):
        def run():
            try:
                target()
            except Exception as error:
                self.fail('thread_error', '%s: %s\n%s' % (name, error, traceback.format_exc()))
        return run

    # -- T1 intake --------------------------------------------------------------------------------
    def intake(self, line, received):
        message = C.decode_message(line)
        schema = message['schema']
        if schema == CONTROL_SCHEMA:
            kind = message.get('type')
            if kind == 'setup':
                self.setup(message)
            elif kind == 'begin_episode':
                self.begin(message)
            elif kind == 'close':
                return 'close'
            else:
                raise StreamFailure('control', 'unknown control type %r' % kind)
            return None
        if self.episode is None:
            raise StreamFailure('episode', '%s before begin_episode' % schema)
        if schema == C.OFFER_SCHEMA:
            self.counts['offers_received'] += 1
            if self.failed is not None:
                return None
            try:
                accepted = self.offers.validate(message, received_monotonic_s=received)
            except C.ReactiveContractError as error:
                self._reject('offer', error.code, error, sequence=message.get('sequence'))
                # The FIFO is lossless and the validator state is unchanged on failure, so every later offer
                # would fail too: a contract violation fails the stream (hover-only planner, no fallback).
                self.fail('offer_%s' % error.code, str(error))
                return None
            self.counts['offers_accepted'] += 1
            self.intake_lag.append((received, received - accepted.host_ack_monotonic_s))
            self.events.put(('offer', accepted))
            if accepted.rgb_ref:
                self.counts['rgb_offers'] += 1
                ordinal = int(accepted.source_id.split(':')[1])
                with self.lock:
                    self.rgb_window.append(received)
                replaced = self.mailbox.put(RgbJob(accepted, ordinal, _now()))
                if replaced is not None:
                    self._drop('mailbox_replaced', replaced, replaced_by_sequence=accepted.sequence)
            return None
        if schema == C.COMMIT_REF_SCHEMA:
            try:
                commit = self.commits.validate(message, received_monotonic_s=received)
            except C.ReactiveContractError as error:
                self._reject('commit', error.code, error, commit_revision=message.get('commit_revision'))
                return None
            self.counts['commits_accepted'] += 1
            self.events.put(('commit', commit, _now()))
            return None
        if schema == C.PLAN_REF_SCHEMA:
            try:
                plan = C.validate_plan_reference(message, episode_id=self.settings['episode_id'])
            except C.ReactiveContractError as error:
                self._reject('plan', error.code, error, plan_id=message.get('plan_id'))
                return None
            self.counts['plans_accepted'] += 1
            # S3: plans go through T3 (same lossless FIFO as offers and commits), which hands T4 an immutable
            # snapshot (T4 resolves the anchor in the pinned table); T1 never writes T4 state directly.
            self.events.put(('plan', plan, received))
            return None
        if schema == C.PLAN_ENDED_SCHEMA:
            try:
                ended = C.validate_plan_ended(message, episode_id=self.settings['episode_id'])
            except C.ReactiveContractError as error:
                self._reject('plan_ended', error.code, error, plan_id=message.get('plan_id'))
                return None
            self.counts['plan_ends'] += 1
            self.events.put(('plan_ended', ended, received))
            return None
        raise StreamFailure('schema', 'unknown message schema %r' % schema)

    # -- T2 infer ---------------------------------------------------------------------------------
    def _infer_loop(self):
        consecutive = 0
        while True:
            job = self.mailbox.take(timeout=0.1)
            if job is None:
                if self.mailbox.closed:
                    break
                continue
            if self.failed is not None:
                self._drop('stream_failed', job)
                continue
            taken = _now()
            accepted = job.accepted
            interval = float(self.settings.get('min_inference_interval_s') or 0.)
            last = getattr(self, '_last_inferred_time_s', None)
            if interval > 0. and last is not None and accepted.measurement_time_s - last < interval - 1e-6:
                self._drop('rate_cap', job, interval_s=interval)
                continue
            self._last_inferred_time_s = accepted.measurement_time_s
            read_started = _now()
            try:
                payload = Path(accepted.rgb_ref).read_bytes()
            except OSError as error:
                self.counts['read_errors'] += 1
                self._drop('rgb_unreadable', job, error=str(error), age_since_ack_s=read_started - accepted.host_ack_monotonic_s)
                continue
            read_done = _now()
            digest = hashlib.sha256(payload).hexdigest()
            bgr = self.backend.decode(payload)
            decoded = _now()
            expected = (self.episode['image_size'][1], self.episode['image_size'][0], 3)
            if bgr is None or bgr.shape != expected:
                self._drop('rgb_undecodable', job, shape=None if bgr is None else list(bgr.shape))
                continue
            try:
                out = self.backend.infer(bgr, self.episode['calibration'])
                consecutive = 0
            except Exception as error:
                consecutive += 1
                self.counts['inference_errors'] += 1
                self._drop('inference_error', job, error='%s: %s' % (type(error).__name__, error))
                if consecutive >= 3:
                    self.fail('inference', '3 consecutive inference errors: %s' % error)
                continue
            infer_done = _now()
            read_decode_s = (decoded - read_started) + out['prepare_s'] + out['h2d_s']
            clocks = dict(availability_monotonic_s=accepted.availability_monotonic_s,
                          host_ack_monotonic_s=accepted.host_ack_monotonic_s,
                          child_received_monotonic_s=accepted.received_monotonic_s,
                          mailbox_wait_s=max(0., taken - job.put_monotonic_s), read_decode_s=read_decode_s,
                          inference_started_monotonic_s=out['inference_started_monotonic_s'],
                          inference_completed_monotonic_s=out['inference_completed_monotonic_s'],
                          gpu_inference_s=out['gpu_inference_s'])
            timing = dict(read_started_monotonic_s=read_started, read_s=read_done - read_started,
                          sha_decode_s=decoded - read_done, prepare_s=out['prepare_s'], h2d_s=out['h2d_s'],
                          prior_s=out['prior_s'], d2h_s=out['d2h_s'], t2_done_monotonic_s=infer_done,
                          fov_x_deg=out['fov_x_deg'], png_bytes=len(payload))
            self.events.put(('frame', FrameJob(job, digest, out['depth'], clocks, timing)))
        self.events.put(('t2_done',))

    # -- T3 publish -------------------------------------------------------------------------------
    def _publish_loop(self):
        t2_done = False
        while True:
            item = self.events.get(timeout=0.1)
            if item is None:
                if t2_done and self.closing:
                    break
                continue
            kind = item[0]
            if kind == 'offer':
                started = _now()
                self.pose.on_offer(item[1])
                self.latencies['offer_event'].append(_now() - started)
                self._refresh(table_changed=True)
            elif kind == 'commit':
                self._on_commit(item[1], item[2])
                self._refresh(table_changed=True)
            elif kind == 'frame':
                if self._publish(item[1]):
                    self._refresh(table_changed=False)
            elif kind == 'plan':
                self.plan_state = (item[1], None, item[2])
                self._refresh(table_changed=False)
            elif kind == 'plan_ended':
                ended = item[1]
                if self.plan_state is not None and self.plan_state[0].plan_id == ended['plan_id']:
                    self.plan_state = (self.plan_state[0], ended, self.plan_state[2])
                    self._refresh(table_changed=False)
            elif kind == 't2_done':
                t2_done = True
                if self.closing and not len(self.events):
                    break

    # -- T3 -> T4 snapshot and the anchor/state table ----------------------------------------------
    def _refresh(self, *, table_changed):
        """T3 only. After an offer or a commit (``table_changed``) publish the next anchor/state table version
        (ring with a table); after any event hand T4 a new immutable snapshot (frame head, table revision,
        forwarding log, plan). Measured per call: ``table`` (rows + state + seqlock write) and ``snapshot``."""
        started = _now()
        table_revision = None
        if self.ring.has_table:
            table_revision = self.ring.read_table_head().revision if self.t4_snapshot is None \
                else self.t4_snapshot.table_revision
            if table_changed:
                rows, state = self.pose.table_arrays()
                if state is not None:
                    try:
                        table_revision = self.ring.publish_table(rows, state).revision
                        self.counts['tables_published'] = self.counts.get('tables_published', 0) + 1
                    except C.ReactiveContractError as error:
                        # Refused before anything was written (the previous version stays the newest): counted.
                        self._reject('table', error.code, error, rows=int(len(rows)))
        tabled = _now()
        plan, ended, received = self.plan_state if self.plan_state is not None else (None, None, None)
        snapshot = T4Snapshot(built_monotonic_s=tabled, head_revision=self.head[0],
                              head_published_monotonic_s=self.head[1], table_revision=table_revision,
                              forwarded=self.forwarded_view, plan=plan,
                              plan_ended=None if ended is None else MappingProxyType(dict(ended)),
                              plan_received_monotonic_s=received,
                              newest_kind=None if self.newest is None else self.newest[4])
        with self.plan_cond:
            self.t4_snapshot = snapshot
            self.plan_cond.notify_all()
        done = _now()
        with self.lock:
            if table_changed and table_revision is not None:
                self.latencies['table'].append(tabled - started)
            self.latencies['snapshot'].append(done - started)

    def _on_commit(self, commit, accepted):
        self.forwarded[commit.commit_revision] = commit.host_forwarded_monotonic_s
        while len(self.forwarded) > FORWARDING_LOG_COMMITS:
            self.forwarded.popitem(last=False)
        self.forwarded_view = MappingProxyType(dict(self.forwarded))     # T4 only ever sees this private copy
        report = self.pose.on_commit(commit) or {}
        self.scale.on_commit(commit, accepted)
        written = []
        if self.ring is not None and self.resident:
            # Only metric frames take pose overlays: a pre-metric (camera_relative_v1) frame stays camera-relative
            # even when the first commit re-poses its packet in odo.
            odo_resident = [(r, s, t) for r, s, t, k in self.resident if k == POSE_KIND_ODO]
            for revision, pose in self.pose.reposed(odo_resident):
                try:
                    self.ring.write_pose_overlay(revision, pose)
                    written.append(dict(revision=revision, pose_revision=pose['pose_revision'], pose=pose))
                    self.counts['overlays_written'] += 1
                except C.ReactiveContractError as error:
                    self._reject('overlay', error.code, error, revision=revision)
        self.receipts['poses'].write(dict(event='commit', commit_revision=commit.commit_revision,
                                          source_id=commit.ref['source_id'], source_time_s=commit.ref['source_time_s'],
                                          host_forwarded_monotonic_s=commit.host_forwarded_monotonic_s,
                                          accepted_monotonic_s=accepted, has_local=commit.local is not None,
                                          provider=self.pose.name, reseed=report, overlays=written))

    def _publish(self, frame):
        """T3: pose, scale, pyramid, self-check, ring publication. Returns True when a frame was published."""
        t3_started = _now()
        job, accepted = frame.rgb, frame.rgb.accepted
        pose, reason = self.pose.pose_for(sequence=accepted.sequence, measurement_time_s=accepted.measurement_time_s)
        kind, premetric = POSE_KIND_ODO, None
        if pose is None and self.settings['premetric_frames'] and not self.pose.is_metric():
            # Rerun 1 (takeoff without refusals): before the first metric commit the frame is published
            # camera-relative with the declared raw-MoGe factor; never after metric init (then no pose = drop).
            pose, info = self.pose.premetric_pose_for(sequence=accepted.sequence,
                                                      measurement_time_s=accepted.measurement_time_s)
            if pose is None:
                reason = info
            else:
                kind, premetric = POSE_KIND_CAMERA_RELATIVE, info
        posed = _now()
        if pose is None:
            self._drop('pose_unavailable', job, detail=reason)
            return False
        if kind == POSE_KIND_CAMERA_RELATIVE:
            scale, attempt = self.scale.premetric_estimate(depth=frame.depth,
                                                           measurement_time_s=accepted.measurement_time_s,
                                                           factor=float(self.settings['raw_conservative_factor']))
        else:
            scale, attempt = self.scale.estimate(depth=frame.depth, measurement_time_s=accepted.measurement_time_s,
                                                 not_after_monotonic_s=frame.clocks['inference_completed_monotonic_s'],
                                                 pose=pose, prepared_intrinsics=self.episode['prepared_intrinsics'],
                                                 sequence=accepted.sequence)
        scaled = _now()
        self.receipts['scale'].write(dict(attempt or {}, sequence=accepted.sequence, source_id=accepted.source_id,
                                          measurement_time_s=accepted.measurement_time_s, provider=self.scale.name,
                                          provider_call_s=scaled - posed, pose_kind=kind))
        if scale is None:
            self._drop('scale_unavailable', job, detail=(attempt or {}).get('reason'))
            return False
        pyramid = C.depth_pyramid(frame.depth, scale=scale['lower'])
        # Rerun 1, the one predeclared MoGe-side mitigation (scale.py ``near_margin``): metric pixels nearer than
        # 1.5 m are published divided by 1 + max(e, e_near), for OCC and FREE. The division is monotone (and
        # leaves 0 = unknown), so it commutes with the pyramid's 2 x 2 order statistics: applying it to every
        # level equals building the pyramid from the divided L0, at a third of the pixels.
        divisor = float((attempt or {}).get('near_divisor') or 1.0)
        if divisor > 1.0:
            from raum.reactive import scale as scale_module
            for k in C.LEVELS:
                level = pyramid['depth_l%d' % k]
                scale_module.apply_near_margin(level, divisor, out=level)
            pyramid['valid_l1'] = C.pack_valid(pyramid['depth_l1'])
        pyramided = _now()
        dropped = job.rgb_ordinal - self.last_published_ordinal - 1
        identity = dict(episode_id=self.settings['episode_id'], stream_instance_id=self.instance,
                        sequence=accepted.sequence, source_id=accepted.source_id,
                        measurement_time_s=accepted.measurement_time_s,
                        controller_anchor_id=accepted.controller_anchor_id,
                        motion_generation=accepted.motion_generation, rgb_sha256=frame.rgb_sha256)
        clocks = dict(frame.clocks, dropped_since_previous=max(0, dropped))
        header = C.make_frame_header(identity=identity, clocks=clocks, model=self.model, scale=scale, pose=pose,
                                     prepared_intrinsics=self.episode['prepared_intrinsics'])
        revision = self.counts['frames_published'] + 1
        published = _now()
        try:
            raw = C.frame_from_parts(header, pyramid, revision=revision, published_monotonic_s=published)
            C.validate_reactive_frame(raw, expectation=self.expectation, consumption_monotonic_s=published,
                                      previous_revision=revision - 1 if revision > 1 else None, commits=self.forwarded)
        except C.ReactiveContractError as error:
            self._reject('self_check', error.code, error, sequence=accepted.sequence, pose_kind=kind)
            self._drop('self_check_failed', job, code=error.code, pose_kind=kind)
            return False
        checked = _now()
        result = self.ring.publish(header, pyramid, published_monotonic_s=published)
        done = _now()
        self.counts['frames_published'] += 1
        if kind == POSE_KIND_CAMERA_RELATIVE:
            self.counts['premetric_frames_published'] = self.counts.get('premetric_frames_published', 0) + 1
        self.last_published_ordinal = job.rgb_ordinal
        self.head = (result.revision, published)
        self.resident.append((result.revision, accepted.sequence, accepted.measurement_time_s, kind))
        while len(self.resident) > self.ring.n_slots:
            self.resident.popleft()
        with self.lock:
            self.newest = (result.revision, accepted.measurement_time_s, scale['method'] not in FREE_CAPABLE_SCALES,
                           published, kind)
            self.recent.append((frame.clocks['inference_completed_monotonic_s'], frame.clocks['gpu_inference_s'],
                                frame.timing['prior_s'], published))
            self.published_window.append(published)
            for key, value in (('read_to_publish', published - frame.timing['read_started_monotonic_s']),
                               ('offered_to_published', published - accepted.host_ack_monotonic_s),
                               ('exposure_to_published', published - (self.episode['epoch'] + accepted.measurement_time_s)),
                               ('gpu_inference', frame.clocks['gpu_inference_s']),
                               ('prior_wall', frame.timing['prior_s']),
                               ('read_decode', frame.clocks['read_decode_s']), ('t3', done - t3_started)):
                self.latencies[key].append(value)
        archive = None
        if self.archive is not None:
            depth16 = None
            if self.settings['archive_prepared_depth']:
                depth16 = frame.depth.astype(np.float16)
                depth16[~np.isfinite(depth16)] = 0
            index = self.archive.submit(result.revision, raw.body, depth16)
            archive = dict(index=index, archived=index is not None)
        timing = dict(frame.timing, t3_queue_wait_s=t3_started - frame.timing['t2_done_monotonic_s'],
                      pose_s=posed - t3_started, scale_s=scaled - posed, pyramid_s=pyramided - scaled,
                      self_check_s=checked - published, publish_s=done - checked, published_monotonic_s=published,
                      read_to_publish_s=published - frame.timing['read_started_monotonic_s'], near_divisor=divisor)
        self.receipts['frames'].write(dict(schema=FRAME_LOG_SCHEMA, revision=result.revision, slot=result.slot,
                                           header=result.header, timing=timing, archive=archive,
                                           pose_provider=self.pose.name, scale_provider=self.scale.name,
                                           pose_kind=kind, premetric=premetric))
        if kind == POSE_KIND_CAMERA_RELATIVE:
            if self.mode == 'unavailable':
                self._set_mode('premetric', reason='first_premetric_frame_published')
        elif self.mode in ('unavailable', 'premetric'):
            self._set_mode('N', reason='first_frame_published')
        return True

    # -- T4 verdict -------------------------------------------------------------------------------
    def _verdict_loop(self):
        """T4 (S3): reads only the immutable ``T4Snapshot`` T3 hands over; pins exactly its head (never a newer
        slot than its table), validates every pinned frame against the snapshot's forwarding log and gives the
        provider the snapshot (anchor row, state now, table). It never touches the providers or T3 state."""
        reader = C.ReactiveRing.open_file(self.ring_path)
        bank, last = None, None
        try:
            while not self.closing:
                with self.plan_cond:
                    while not self.closing and (self.t4_snapshot is None or self._t4_key(self.t4_snapshot) == last):
                        self.plan_cond.wait(0.1)
                    snapshot = self.t4_snapshot
                # Closing also ends the wait: a key already handled is never judged twice (it was, once, at close).
                if snapshot is None or self._t4_key(snapshot) == last:
                    continue
                last = self._t4_key(snapshot)        # every key is handled once (never a busy loop)
                if snapshot.plan is None or snapshot.head_revision == 0 or self.failed is not None:
                    continue
                if snapshot.plan_ended is not None and snapshot.plan_ended.get('cause') != 'hover_hold':
                    continue    # the plan is over (completed / expired / superseded ...): nothing left to judge
                started = _now()
                try:
                    pin = self._snapshot_pin(snapshot)
                    bank = C.pin_bank(reader, pin, expectation=self.expectation, consumption_monotonic_s=started,
                                      commits=snapshot.forwarded, previous_bank=bank)
                except C.ReactiveContractError as error:
                    self._reject('verdict_pin', error.code, error, head_revision=snapshot.head_revision)
                    bank = None
                    continue
                pinned = _now()
                result = dict(self.verdict_provider.verdict(bank=bank, plan=snapshot.plan,
                                                            plan_end=snapshot.plan_ended, now_monotonic_s=pinned,
                                                            snapshot=snapshot))
                computed = _now()
                # The slot takes exactly the contract verdict fields (an unknown key still fails make_verdict); a
                # provider's optional 'receipt' goes to verdicts.jsonl only.
                provider_receipt = result.pop('receipt', None)
                record = C.make_verdict(episode_id=self.settings['episode_id'], stream_instance_id=self.instance,
                                        plan_id=snapshot.plan.plan_id, revision=bank.head_revision,
                                        computed_monotonic_s=computed, **result)
                self.verdict.write(record)
                self.counts['verdicts_written'] += 1
                timing = (provider_receipt or {}).get('timing_s') or {}
                with self.lock:
                    self.latencies['verdict_pin'].append(pinned - started)
                    self.latencies['verdict'].append(computed - pinned)
                    for key in ('bank', 'monitor'):
                        if timing.get(key + '_s') is not None:
                            self.latencies['verdict_' + key].append(float(timing[key + '_s']))
                self.receipts['verdicts'].write(dict(record, provider=self.verdict_provider.name,
                                                     pin_copy_s=bank.copy_s, reused_frames=bank.reused_frames,
                                                     table_revision=snapshot.table_revision,
                                                     anchor=self._anchor_receipt(bank, snapshot.plan),
                                                     snapshot_age_s=started - snapshot.built_monotonic_s,
                                                     provider_s=computed - pinned, provider_receipt=provider_receipt))
        finally:
            reader.close()

    @staticmethod
    def _anchor_receipt(bank, plan):
        """What the pinned table says about the plan's anchor (verdicts.jsonl; the provider reads the same)."""
        table = bank.table
        if table is None:
            return dict(available=False, reason='no_table')
        try:
            row = table.anchor(plan.anchor_id)
        except C.ReactiveContractError as error:
            return dict(available=False, reason=error.code)
        return dict(available=True, pose_revision=row.pose_revision, base_commit_revision=row.base_commit_revision,
                    measurement_time_s=row.measurement_time_s, state_time_s=table.state.time_s)

    @staticmethod
    def _t4_key(snapshot):
        """A verdict is recomputed on a new frame head, a new plan or a plan end (DESIGN 6.6)."""
        if snapshot.plan is None:
            return (snapshot.head_revision, None, None)
        return (snapshot.head_revision, snapshot.plan.plan_id,
                None if snapshot.plan_ended is None else snapshot.plan_ended['cause'])

    def _snapshot_pin(self, snapshot):
        """The pin of exactly the snapshot's head and table (contract make_decision_pin semantics, without a
        second head read that could be newer than the snapshot)."""
        return snapshot_pin(snapshot, self.instance)

    # -- health -----------------------------------------------------------------------------------
    def _mode_now(self, now):
        if self.failed is not None:
            return 'failed', self.failed['code']
        with self.lock:
            newest = self.newest
            offered = sum(1 for r in self.rgb_window if now - 2.0 <= r <= now)
            published = sum(1 for p in self.published_window if now - 2.0 <= p <= now)
            duty = sum(g for c, g, _, _ in self.recent if c >= now - 10.) / 10.
        if newest is None:
            return 'unavailable', 'no_metric_frame'
        age = now - (self.episode['epoch'] + newest[1])
        if age > 1.0:
            return 'S2', 'newest_age_s=%.3f' % age
        # Over 2 s the ~0.05 s pipeline delay shifts at most one frame between the two windows.
        drop_share = 1. - min(1., published / offered) if offered else 0.
        if age > self.settings['a1_s'] or drop_share > 0.3 or duty > 0.35:
            return 'S1', 'age=%.3f drop_share=%.2f duty=%.2f' % (age, drop_share, duty)
        if newest[4] == POSE_KIND_CAMERA_RELATIVE:
            return 'premetric', 'camera_relative_v1'
        if newest[2]:
            return 'C', 'not_free_capable'
        return 'N', None

    def health_record(self, now):
        with self.lock:
            recent = [r for r in self.recent if r[0] >= now - 10.]
            lags = [lag for r, lag in self.intake_lag if r >= now - 10.]
            newest = self.newest
            drops = dict(self.drops)
            rejected = dict(self.rejected)
        memory = self.backend.memory() if self.backend is not None else None
        record = dict(event='health', monotonic_s=now, mode=self.mode,
                      inference_gpu_s=_quantiles([g for _, g, _, _ in recent]),
                      inference_wall_s=_quantiles([p for _, _, p, _ in recent]),
                      gpu_duty=sum(g for _, g, _, _ in recent) / 10., frames_10s=len(recent),
                      intake_lag_s=_quantiles(lags), t3_queue_depth=len(self.events),
                      mailbox_occupied=self.mailbox.occupied(), mailbox_replaced=self.mailbox.replaced,
                      drops=drops, rejected=rejected, counts=dict(self.counts),
                      newest_revision=None if newest is None else newest[0],
                      newest_exposure_age_s=None if newest is None or self.episode is None
                      else now - (self.episode['epoch'] + newest[1]),
                      memory=memory, gpu_process_mib=self.gpu_pid_mib,
                      archive_queue=None if self.archive is None else len(self.archive._items),
                      archive_dropped=None if self.archive is None else self.archive.dropped)
        return record

    def _health_loop(self):
        period = float(self.settings['health_period_s'])
        next_due, next_smi = _now() + period, _now() + 10.
        while not self.closing:
            time.sleep(max(0., min(0.1, next_due - _now())))
            now = _now()
            if now < next_due:
                continue
            next_due += period
            if self.settings['depth_backend'] == 'moge2_v1' and now >= next_smi:
                next_smi = now + 10.
                value = gpu_process_memory_mib()
                if value is not None:
                    self.gpu_pid_mib = value
                    self.gpu_pid_peak_mib = max(value, self.gpu_pid_peak_mib or 0.)
            mode, reason = self._mode_now(now)
            if mode != self.mode and self.mode not in ('failed',):
                self._set_mode(mode, reason=reason)
            self.receipts['health'].write(self.health_record(now))
            for stream in self.receipts.values():
                stream.flush()

    # -- close ------------------------------------------------------------------------------------
    def close(self, reason):
        started = _now()
        self.closing = True
        self.mailbox.close()
        joined = {}
        if self.episode is not None:
            for thread in self.threads:
                thread.join(20.)
                joined[thread.name] = not thread.is_alive()
        self.events.close()
        now = _now()
        with self.lock:
            self.mode_time[self.mode] = self.mode_time.get(self.mode, 0.) + now - self.mode_since
            self.mode_since = now
        final_health = self.health_record(now) if self.settings is not None else None
        if self.receipts:
            self.receipts['health'].write(dict(final_health or {}, event='final_health'))
        archive = self.archive.close() if getattr(self, 'archive', None) is not None else None
        if self.settings is not None and self.settings['depth_backend'] == 'moge2_v1':
            value = gpu_process_memory_mib()
            if value is not None:
                self.gpu_pid_mib = value
                self.gpu_pid_peak_mib = max(value, self.gpu_pid_peak_mib or 0.)
        head = self.ring.read_head().revision if self.ring is not None else None
        ring_archive = self._archive_shm(head)
        closed = _now()
        receipt = dict(
            schema=CLOSE_RECEIPT_SCHEMA, reason=reason, stream_instance_id=self.instance, pid=self.pid,
            close_started_monotonic_s=started, close_completed_monotonic_s=closed, close_wall_s=closed - started,
            threads_joined=joined, failed=self.failed, counts=dict(self.counts), drops=dict(self.drops),
            rejected=dict(self.rejected), mailbox=dict(puts=self.mailbox.puts, replaced=self.mailbox.replaced,
                                                       taken=self.mailbox.taken),
            t3_queue_max_depth=self.events.max_depth, head_revision=head,
            latency_s={k: _quantiles(v, (50, 90, 99)) for k, v in self.latencies.items()},
            mode_time_s=dict(self.mode_time), archive=archive, shm=ring_archive,
            gpu_process_mib=dict(last=self.gpu_pid_mib, peak_sampled=self.gpu_pid_peak_mib),
            memory=self.backend.memory() if self.backend is not None else None,
            providers=None if self.episode is None else dict(
                pose=self.pose.name, scale=self.scale.name,
                verdict=None if self.verdict_provider is None else self.verdict_provider.name),
            verdict_provider_setup=getattr(getattr(self, 'verdict_provider', None), 'setup_receipt', None),
            verdict_provider_counts=dict(getattr(getattr(self, 'verdict_provider', None), 'counts', None) or {}),
            clean=self.failed is None and all(joined.values()) and (archive is None or (
                archive['error'] is None and archive['dropped'] == 0)) and bool(ring_archive.get('unlinked', True)))
        for stream in (self.receipts or {}).values():
            stream.close()
        if self.settings is not None:
            (self.receipt_dir / 'close.json').write_text(json.dumps(C._plain(receipt), indent=1, default=str))
        self.emit('closed', receipt=receipt)
        return receipt

    def _archive_shm(self, head):
        """Archive ring.bin / verdict.bin to the receipt directory, verify, then unlink /dev/shm."""
        if self.ring is None:
            return dict(archived=False, unlinked=True, reason='no ring')
        out = dict(archived=False, unlinked=False)
        try:
            self.ring.close()
            self.verdict.close()
            for path in (self.ring_path, self.verdict_path):
                shutil.copyfile(path, self.receipt_dir / path.name)
            copy = C.ReactiveRing.open_file(self.receipt_dir / 'ring.bin')
            try:
                archived_head = copy.read_head().revision
            finally:
                copy.close()
            out.update(archived=True, ring_head_revision=head, archived_head_revision=archived_head,
                       head_matches=archived_head == head, ring_sha256=file_sha256(self.receipt_dir / 'ring.bin'),
                       verdict_sha256=file_sha256(self.receipt_dir / 'verdict.bin'))
            for path in (self.ring_path, self.verdict_path):
                path.unlink()
            try:
                self.shm_dir.rmdir()
            except OSError:
                pass
            out.update(unlinked=not self.ring_path.exists() and not self.verdict_path.exists(),
                       shm_dir_removed=not self.shm_dir.exists())
        except Exception as error:
            out.update(error='%s: %s' % (type(error).__name__, error))
        return out


def source_hashes():
    """sha256 of the reactive sources this child process imports, read at process start (provenance)."""
    names = ('stream_process.py', 'contract.py', 'odometry.py', 'scale.py', 'layer.py', 'client.py')
    root = Path(__file__).resolve().parent
    return {'src/raum/reactive/' + n: file_sha256(root / n) for n in names if (root / n).is_file()}


STARTUP_SOURCES = None


def main():
    global STARTUP_SOURCES
    start = _now()
    STARTUP_SOURCES = source_hashes()
    events_fd = os.dup(1)
    os.dup2(2, 1)                 # stray prints go to the stderr log, never into the event stream
    events = os.fdopen(events_fd, 'wb', buffering=0)
    child = StreamChild(events, start)
    stdin = sys.stdin.buffer
    reason = 'stdin_eof'
    code = 0
    try:
        while True:
            line = stdin.readline()
            received = _now()
            if not line:
                break
            try:
                if child.intake(line, received) == 'close':
                    reason = 'close'
                    break
            except StreamFailure as error:
                child.fail(error.code, str(error))
                if child.settings is None or child.backend is None:
                    code = 2
                    break
            except C.ReactiveContractError as error:
                child._reject('message', error.code, error) if child.receipts else None
                child.fail('message_%s' % error.code, str(error))
    except Exception as error:
        child.fail('intake_error', '%s\n%s' % (error, traceback.format_exc()))
        code = 3
    receipt = child.close(reason) if child.settings is not None else None
    if receipt is not None and not receipt['clean'] and code == 0:
        code = 1
    events.close()
    return code


if __name__ == '__main__':
    sys.exit(main())
