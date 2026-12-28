"""Bounded, immutable completed-estimator component inventories for joint M1.

The store never estimates geometry. Every array is hash-checked and detached
from the publisher; even a pinned old revision survives later file mutation.
"""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Any
import hashlib
import json
import math
import os
import re
import stat
import threading
import weakref
import zipfile

import numpy as np

from raum.planning.evidence import gravity_alignment, validate_se3, validate_depth_mask

SCHEMA = "raum_joint_components_v1"
SCHEMA_V2 = "raum_joint_components_v2"
STRICT_POLICY = "strict_positive_v1"
UNKNOWN_POLICY = "native_zero_disparity_unknown_v1"
SOLVER_BOUNDS_POLICY = "native_solver_bounds_unknown"
UNKNOWN_POLICIES = (UNKNOWN_POLICY, SOLVER_BOUNDS_POLICY)
PUBLICATION_BOUNDARY = "completed_track_cuda_sync_pgba_off_mapping_off"
GAUSSIAN_BOUNDARY = "completed_track_cuda_sync_pgba_off_shared_mapping"
COMPONENT_NAMES = ("pose_c2w_cv", "prepared_rgb", "depth", "static_weight", "intrinsics_px")
# Mapping.publish_surface_depth (fork native_joint_state.SURFACE_COMPONENTS, 2026-11-08): a manifest that declares
# surface_depth_publication carries two more components per keyframe, the keyframe's MoGe surface depth as the map
# received it at its newest mapping dispatch (float32 [h, w] camera-z metres on the native 1/8 grid, 0 = unknown)
# and its suppression mask (bool [h, w]), with surface_depth_state 'pending' (a placeholder: no mapping dispatch has
# scaled the keyframe yet) or 'exact'. The inventory is the declared set; records without the declaration are
# unchanged and stay valid.
SURFACE_COMPONENT_NAMES = ("surface_depth", "surface_valid")
SURFACE_DEPTH_POLICY = "moge_surface_v1"
SURFACE_DEPTH_STATES = ("pending", "exact")


def validate_surface_depth(depth, valid, state):
    if state not in SURFACE_DEPTH_STATES:
        raise ValueError("invalid surface depth state")
    if (depth.ndim != 2 or depth.dtype.kind != "f" or valid.dtype != np.bool_ or valid.shape != depth.shape
            or not np.isfinite(depth).all() or np.any(depth < 0) or not np.array_equal(valid, depth > 0)
            or np.any(np.signbit(depth[~valid]))):
        raise ValueError("invalid published surface depth/validity")
    if state == "pending" and valid.any():
        raise ValueError("pending surface depth must be a placeholder")


def surface_depth_declared(metadata):
    """The validated surface_depth_publication declaration of a manifest, or None when it has none."""
    declared = metadata.get("surface_depth_publication")
    if declared is None:
        return None
    if (not isinstance(declared, dict) or declared.get("policy") != SURFACE_DEPTH_POLICY
            or declared.get("components") != list(SURFACE_COMPONENT_NAMES)):
        raise ValueError("unsupported surface depth publication")
    for name in ("exact_keyframes", "pending_keyframes", "surface_valid_pixel_count"):
        _integer(declared.get(name), "surface depth " + name)
    return declared

# Identity receipts for successful loads, without retaining their large arrays.
# A public frozen dataclass (including dataclasses.replace) is not a load proof.
_validated_pins = {}
_validated_pins_lock = threading.Lock()


def is_validated_snapshot(snapshot):
    with _validated_pins_lock:
        reference = _validated_pins.get(id(snapshot))
        return reference is not None and reference() is snapshot


def _register_validated_snapshot(snapshot):
    identity = id(snapshot)
    def expired(reference):
        with _validated_pins_lock:
            if _validated_pins.get(identity) is reference:
                del _validated_pins[identity]
    with _validated_pins_lock:
        _validated_pins[identity] = weakref.ref(snapshot, expired)


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _sid(value):
    if type(value) not in (str, int) or isinstance(value, str) and not value:
        raise ValueError("source identity must be a nonempty string or integer")
    return (type(value).__name__, value)


def _source_order(value):
    identity = _sid(value)
    return (0, identity[1]) if type(value) is int else (1, identity[1])


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid " + name)
    return value


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid finite " + name)
    return float(value)


def _canonical(value):
    if type(value) is dict:
        # Parsed manifest dictionaries already contain plain JSON operands.
        # Frozen nested mappings still use the original recursive conversion.
        try:
            return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            # Invalid operands retain the recursive path's exact error too
            # (including a self-referential dictionary's RecursionError).
            pass
    return json.dumps(_thaw(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _k_matrix(value):
    k = np.asarray(value, dtype=float)
    if k.shape == (4,):
        fx, fy, cx, cy = k
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[0, 1], k[1, 0]], 0)):
        raise ValueError("intrinsics must be finite calibrated non-skew K")
    return k


def shared_npy(data):
    """A read-only array over the raw bytes of one npy file (no hashing or decoding copy)."""
    stream = BytesIO(data)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError('unsupported npy component version')
    if fortran or dtype.hasobject or len(data) - stream.tell() != math.prod(shape) * dtype.itemsize:
        raise ValueError('shared-memory npy payload is not a C-ordered numeric array')
    return np.frombuffer(data, dtype=dtype, count=math.prod(shape), offset=stream.tell()).reshape(shape)


class LazyGaussianSurface(Mapping):
    """Gaussian surface arrays read and authenticated on first access.

    Loading a snapshot runs every check that needs only the manifest; the surface
    payload (tens of MB per revision) is read, hashed, decoded and validated by
    whichever consumer first uses it, so publication does not wait for it. A
    failed authentication is raised to every later access.
    """
    def __init__(self, load, declared_bytes):
        self._load, self._lock, self._values, self._error = load, threading.Lock(), None, None
        self.declared_bytes = declared_bytes

    def materialized(self):
        return self._values

    def _get(self):
        with self._lock:
            if self._values is None and self._error is None:
                try:
                    self._values = self._load()
                except Exception as error:
                    self._error = error
                self._load = None
            if self._error is not None:
                raise ValueError('Gaussian surface authentication failed: %s' % self._error) from self._error
            return self._values

    def __getitem__(self, key):
        return self._get()[key]

    def __iter__(self):
        return iter(self._get())

    def __len__(self):
        return len(self._get())


def surface_gaussian_count(snapshot):
    """Gaussian count without loading a deferred surface: its declared count (>= 1,
    checked against the arrays when they load); otherwise the arrays' own count."""
    surface = snapshot.gaussian_surface
    if surface is None:
        return 0
    if isinstance(surface, LazyGaussianSurface) and surface.materialized() is None:
        return snapshot.metadata['gaussian_surface']['metadata']['gaussian_count']
    return len(surface['centers'])


@dataclass(frozen=True)
class JointSnapshot:
    """An immutable pin; arrays have immutable bytes as their backing storage."""
    metadata: Mapping[str, Any]
    arrays: Mapping[Any, Mapping[str, np.ndarray]]
    geometry_signature: str
    manifest_sha256: str
    manifest_path: str
    diagnostics: Mapping[str, Any]
    _path_arrays: Mapping[str, np.ndarray] = field(repr=False)
    gaussian_surface: Any = field(default=None, repr=False)

    @property
    def revision(self):
        return self.metadata["revision"]

    @property
    def episode_id(self):
        return self.metadata["episode_id"]

    @property
    def keyframes(self):
        return self.metadata["keyframes"]

    def component(self, source_id, name):
        return self.arrays[_sid(source_id)][name]

    def array_for_path(self, path):
        try:
            return self._path_arrays[str(path)]
        except KeyError as error:
            raise ValueError("replay requested a component outside its pinned inventory") from error

    def to_legacy_snapshot(self):
        """Fresh metadata bridge; retained poses/calibration come from components."""
        view = _thaw(self.metadata)
        view.update(schema_version=1, snapshot_id=self.revision, map_revision=self.revision,
                    retained_keyframe_count=len(self.keyframes))
        for record in view["keyframes"]:
            sid = record["source_id"]
            for name in ("pose_c2w_cv", "intrinsics_px"):
                record[name] = self.component(sid, name).tolist()
            for name in ("prepared_rgb", "depth", "static_weight"):
                record[name + "_path"] = record["components"][name]["path"]
            if "depth_valid" in record["components"]:
                record["depth_valid_path"] = record["components"]["depth_valid"]["path"]
            for name in SURFACE_COMPONENT_NAMES:
                if name in record["components"]:
                    record[name + "_path"] = record["components"][name]["path"]
            record["payload_revision"] = max(item["revision"] for item in record["components"].values())
        if view["keyframes"]:
            latest = view["keyframes"][-1]
            view["image_size"] = latest["image_size"].copy()
            view["intrinsics_px"] = latest["intrinsics_px"]
        if self.gaussian_surface is not None:
            view['gaussian_surface_ref'] = view.get('gaussian_surface')
            view['gaussian_surface'] = dict(self.gaussian_surface)
        return view


class JointStateStore:
    """Validate full inventories, with bounded content cache and revision registry.

    Full audit rehashes files on every load. Explicit content_once trusts only
    resident authenticated immutable bytes; it does not attest later disk bytes.
    Resident exact-descriptor hits perform no filesystem access: later removal,
    replacement or path changes on disk are outside that trust boundary. Unknown
    references authenticate bounded owned files; manifests always authenticate.
    """
    def __init__(self, root, episode_id, *, max_component_bytes=64 * 1024**2,
                 max_snapshot_bytes=512 * 1024**2, max_cache_bytes=256 * 1024**2,
                 max_manifest_bytes=16 * 1024**2, max_keyframes=4096,
                 max_revisions=10000, max_source_ids=4096, depth_validity_policy=STRICT_POLICY,
                 gaussian_surface=False, content_audit_policy='full', defer_surface=False):
        if type(content_audit_policy) is not str or content_audit_policy not in ('full', 'content_once', 'shared_memory_v1'):
            raise ValueError('unsupported content audit policy')
        self.content_audit_policy = content_audit_policy
        # shared_memory_v1: write-once RAM publications, relative paths, memory-mapped reads;
        # descriptors carry an identity (source:name:revision) instead of a content hash.
        self._content_key = 'identity' if content_audit_policy == 'shared_memory_v1' else 'sha256'
        # Opt-in: surface payloads are authenticated by their first consumer
        # (LazyGaussianSurface) instead of inside load().
        if type(defer_surface) is not bool:
            raise ValueError('defer_surface must be a boolean')
        self.defer_surface = defer_surface
        if type(gaussian_surface) is not bool:
            raise ValueError('gaussian_surface must be a boolean')
        self.gaussian_surface = gaussian_surface
        if depth_validity_policy not in (STRICT_POLICY,) + UNKNOWN_POLICIES:
            raise ValueError("unsupported depth validity policy")
        self.depth_validity_policy = depth_validity_policy
        self.schema = SCHEMA_V2 if depth_validity_policy in UNKNOWN_POLICIES else SCHEMA
        self.components = COMPONENT_NAMES + (("depth_valid",) if depth_validity_policy in UNKNOWN_POLICIES else ())
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir() or type(episode_id) is not str or not episode_id:
            raise ValueError("owned root directory and nonempty episode_id required")
        for name, value in locals().copy().items():
            if name.startswith("max_"):
                _integer(value, name, 1)
                setattr(self, name, value)
        self.episode_id = episode_id
        self.latest_snapshot = None
        self._revision_hashes = {}
        self._snapshots = {}  # manifest sha256 -> weak reference to the snapshot minted from it
        self._source_identities = {}
        self._source_indices = {}
        self._cache = OrderedDict()
        self._cache_bytes = 0

    def _read(self, path, limit):
        raw = Path(path)
        if not raw.is_absolute():
            raise ValueError("component/manifest paths must be absolute")
        resolved = raw.resolve(strict=True)
        if not resolved.is_relative_to(self.root):
            raise ValueError("component/manifest escaped owned root")
        # Nonblocking open rejects FIFOs without hanging. Resolve the opened FD
        # again so a parent-directory swap cannot escape containment mid-open.
        descriptor = os.open(resolved, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            opened = Path("/proc/self/fd/%d" % handle.fileno()).resolve()
            info = os.fstat(handle.fileno())
            if (not opened.is_relative_to(self.root) or not stat.S_ISREG(info.st_mode)
                    or info.st_size > limit):
                raise ValueError("component/manifest is not a bounded contained regular file")
            data = handle.read(limit + 1)
        if len(data) > limit:
            raise ValueError("component/manifest exceeds byte bound")
        return data

    def _shared_path(self, relative):
        path = Path(relative)
        if type(relative) is not str or path.is_absolute() or '..' in path.parts:
            raise ValueError('shared-memory paths must be relative to the owned root')
        resolved = (self.root / path).resolve(strict=True)
        if not resolved.is_relative_to(self.root) or not resolved.is_file():
            raise ValueError('shared-memory component escaped owned root')
        return resolved

    def _shared_array(self, descriptor, revision, counts):
        if set(descriptor) != {'revision', 'identity', 'path', 'dtype', 'shape'}:
            raise ValueError('invalid shared-memory component descriptor fields')
        component_revision = _integer(descriptor['revision'], 'component revision', 1)
        if component_revision > revision:
            raise ValueError('component revision exceeds manifest revision')
        shape, dtype = descriptor['shape'], np.dtype(descriptor['dtype'])
        if type(shape) is not list or not 1 <= len(shape) <= 3 or dtype.hasobject or math.prod(shape) * dtype.itemsize > self.max_component_bytes:
            raise ValueError('invalid or oversized component dtype/shape')
        key = (descriptor['path'], component_revision, descriptor['identity'], descriptor['dtype'], tuple(shape))
        if key in self._cache:
            counts['reused_components'] += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        array = shared_npy(self._shared_path(descriptor['path']).read_bytes())
        if array.shape != tuple(shape) or array.dtype != dtype:
            raise ValueError('component header disagrees with descriptor')
        if not np.isfinite(array).all():
            raise ValueError('component contains nonfinite values')
        counts['decoded_components'] += 1
        if array.nbytes <= self.max_cache_bytes:
            while self._cache and self._cache_bytes + array.nbytes > self.max_cache_bytes:
                _, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= evicted.nbytes
            self._cache[key] = array
            self._cache_bytes += array.nbytes
        return array

    def _array(self, descriptor, revision, counts, kinds="fiu"):
        if self.content_audit_policy == 'shared_memory_v1':
            return self._shared_array(descriptor, revision, counts)
        if set(descriptor) != {"revision", "sha256", "path", "dtype", "shape"}:
            raise ValueError("invalid component descriptor fields")
        component_revision = _integer(descriptor["revision"], "component revision", 1)
        if component_revision > revision:
            raise ValueError("component revision exceeds manifest revision")
        digest = descriptor["sha256"]
        if type(digest) is not str or re.fullmatch("[0-9a-f]{64}", digest) is None:
            raise ValueError("invalid component SHA256")
        shape = descriptor["shape"]
        if type(shape) is not list or not 1 <= len(shape) <= 3:
            raise ValueError("invalid component shape")
        for size in shape:
            _integer(size, "component dimension", 1)
        dtype = np.dtype(descriptor["dtype"])
        if dtype.hasobject or dtype.kind not in ("fiub" if self.depth_validity_policy in UNKNOWN_POLICIES else kinds) or math.prod(shape) * dtype.itemsize > self.max_component_bytes:
            raise ValueError("invalid or oversized component dtype/shape")
        if Path(descriptor["path"]).suffix != ".npy":
            raise ValueError("joint components must be numeric npy files")
        key = (digest, dtype.str, tuple(shape))
        if self.content_audit_policy == 'content_once':
            # Full raw descriptor association lives only in the bounded LRU.
            # Exact hits trust original immutable bytes, never current disk state.
            # New paths/revisions/descriptors authenticate even with a known SHA.
            key = (descriptor['path'], component_revision, digest,
                   descriptor['dtype'], tuple(shape))
            if key in self._cache:
                counts['reused_components'] += 1
                counts['content_once_component_hits'] += 1
                self._cache.move_to_end(key)
                return self._cache[key]
        blob = self._read(descriptor["path"], self.max_component_bytes + 65536)
        counts["hashed_component_bytes"] += len(blob)
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("component SHA256 mismatch")
        if key in self._cache:
            counts["reused_components"] += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        stream = BytesIO(blob)
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            header_shape, _, header_dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            header_shape, _, header_dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError("unsupported npy component version")
        if tuple(shape) != header_shape or dtype != header_dtype:
            raise ValueError("component header disagrees with descriptor")
        expected_bytes = math.prod(shape) * dtype.itemsize
        if len(blob) - stream.tell() != expected_bytes:
            raise ValueError("component payload size mismatch")
        array = np.load(BytesIO(blob), allow_pickle=False)
        if not np.isfinite(array).all():
            raise ValueError("component contains nonfinite values")
        # A readonly owning ndarray can have writeability re-enabled. bytes cannot.
        array = np.frombuffer(array.tobytes(order="C"), dtype=dtype).reshape(shape)
        counts["decoded_components"] += 1
        if array.nbytes <= self.max_cache_bytes:
            while self._cache and self._cache_bytes + array.nbytes > self.max_cache_bytes:
                _, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= evicted.nbytes
            self._cache[key] = array
            self._cache_bytes += array.nbytes
        return array

    def _resident_frame(self, record, values, previous, prior, canonical, old_canonical):
        """Reuse numbers only from the exact prior, still-resident immutable pin.

        Every descriptor has already passed through _array. No extra array
        references or cache entries outlive this load; eviction forces validation.
        """
        if (self.content_audit_policy != 'content_once' or prior is None
                or not is_validated_snapshot(previous) or canonical != old_canonical):
            return False
        previous_values = previous.arrays.get(_sid(record['source_id']))
        if previous_values is None:
            return False
        for name, array in values.items():
            descriptor = record['components'][name]
            key = (descriptor['path'], descriptor['revision'], descriptor['sha256'],
                   descriptor['dtype'], tuple(descriptor['shape']))
            if (type(array) is not np.ndarray or array.flags.writeable
                    or previous_values.get(name) is not array or self._cache.get(key) is not array):
                return False
            backing = array
            while isinstance(backing, np.ndarray):
                backing = backing.base
            if type(backing) is not bytes:
                return False
        return True

    def _registered(self, digest, manifest_path):
        """The live snapshot this store minted from exactly these manifest bytes at
        this path, if any: same bytes, same validation, same pin contents. Only
        under shared_memory_v1, whose resident exact-descriptor hits already perform
        no filesystem access; full and content_once audits re-read on every load."""
        if self.content_audit_policy != 'shared_memory_v1':
            return None
        reference = self._snapshots.get(digest) if hasattr(self, '_snapshots') else None
        snapshot = None if reference is None else reference()
        if snapshot is None or not is_validated_snapshot(snapshot) or snapshot.manifest_path != str(Path(manifest_path).resolve()):
            return None
        return snapshot

    def _remember(self, digest, snapshot):
        if not hasattr(self, '_snapshots'):
            return
        snapshots = self._snapshots
        def expired(reference):
            if snapshots.get(digest) is reference:
                del snapshots[digest]
        snapshots[digest] = weakref.ref(snapshot, expired)

    @staticmethod
    def parse_manifest(blob):
        """The store's strict manifest parse: no nonfinite constants, no duplicate fields."""
        def reject_constant(value):
            raise ValueError("nonfinite JSON constant: " + value)
        def unique_object(pairs):
            out = {}
            for key, value in pairs:
                if key in out:
                    raise ValueError("duplicate JSON field")
                out[key] = value
            return out
        return json.loads(blob, parse_constant=reject_constant, object_pairs_hook=unique_object)

    def parse_and_offer(self, blob, expected_sha256):
        """(sha256, metadata) of ``blob`` for a caller that has just read a manifest
        the store will load next; (sha256, None) when the bytes are not the expected
        ones. load() reuses the parse only when the bytes it reads hash to the same
        digest, so it never trusts the caller's read."""
        digest = hashlib.sha256(blob).hexdigest()
        if digest != expected_sha256:
            return digest, None
        metadata = self.parse_manifest(blob)
        self._offered_manifest = (digest, metadata)
        return digest, metadata

    def load(self, manifest_path, expected_sha256=None):
        blob = self._read(manifest_path, self.max_manifest_bytes)
        digest = hashlib.sha256(blob).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("manifest SHA256 mismatch")
        registered = self._registered(digest, manifest_path)
        if registered is not None:
            return registered
        offered = getattr(self, '_offered_manifest', None)
        if offered is not None and offered[0] == digest:  # strict parse of exactly these bytes (parse_and_offer)
            metadata, self._offered_manifest = offered[1], None
        else:
            metadata = self.parse_manifest(blob)
        # Reject nonfinite numeric overflow in every metadata field. The same bytes
        # already passed this dump when their revision was registered with this digest.
        known = metadata.get("revision") if type(metadata) is dict else None
        if not (type(known) is int and self._revision_hashes.get(known) == digest):
            _canonical(metadata)
        revision = _integer(metadata["revision"], "manifest revision", 1)
        if (metadata.get("schema") != self.schema or metadata.get("episode_id") != self.episode_id
                or metadata.get("full_inventory") is not True
                or metadata.get("worker_preset") != ("activebench_sync_v1" if self.gaussian_surface else "activebench_frontend_only_v1")
                or metadata.get("online_gaussian_mapping") is not self.gaussian_surface
                or metadata.get("publication_boundary") != (GAUSSIAN_BOUNDARY if self.gaussian_surface else PUBLICATION_BOUNDARY)
                or metadata.get("finite_state_status") is not True):
            raise ValueError("invalid completed joint estimator boundary")
        if metadata.get("depth_validity_policy", STRICT_POLICY) != self.depth_validity_policy:
            raise ValueError("depth validity policy mismatch")
        declared = surface_depth_declared(metadata)
        components = self.components + (SURFACE_COMPONENT_NAMES if declared is not None else ())
        kinds = "fiub" if declared is not None else "fiu"
        surface_counts = dict(exact=0, pending=0, pixels=0)
        base = metadata["base_revision"]
        if revision == 1 and base is not None or revision > 1 and (type(base) is not int or base != revision - 1):
            raise ValueError("invalid publication base revision")
        known_hash = self._revision_hashes.get(revision)
        if known_hash is not None and known_hash != digest:
            raise ValueError("same revision has different manifest bytes")
        if known_hash is None and len(self._revision_hashes) >= self.max_revisions:
            raise ValueError("revision registry capacity exhausted")
        _finite(metadata["completed_monotonic_s"], "completion time")
        watermark = _finite(metadata["input_watermark_s"], "RGB watermark")
        tracking = _finite(metadata["tracking_watermark_s"], "tracking watermark")
        imu = _finite(metadata["imu_watermark_s"], "IMU watermark")
        cutoff = _finite(metadata.get("snapshot_time_s", max(watermark, imu)), "snapshot cutoff")
        if tracking != watermark or watermark > cutoff or imu > cutoff or imu < tracking:
            raise ValueError("noncausal RGB/tracking/IMU timestamps")
        if metadata.get("pending_gpu_count", 0) != 0:
            raise ValueError("publication has pending GPU mutation")
        if type(metadata["metric_initialized"]) is not bool:
            raise ValueError("metric initialization must be boolean")
        ba_steps = _integer(metadata["inertial_ba_steps"], "inertial BA steps")
        gravity = metadata["estimated_gravity_direction"]
        if metadata["metric_initialized"]:
            gravity_alignment(gravity)
        elif gravity is not None:
            gravity_alignment(gravity)
        current = metadata["current_pose_c2w_cv"]
        stamp = metadata["current_pose_time_s"]
        kind = metadata["current_pose_kind"]
        source = metadata["current_pose_source_id"]
        if current is None:
            if stamp is not None or source is not None or kind != "unavailable":
                raise ValueError("unavailable current pose has fabricated source")
        else:
            validate_se3(current)
            _sid(source)
            if _finite(stamp, "current pose time") > tracking:
                raise ValueError("current pose is later than completed tracking")
            if kind not in ("retained_current", "retained_stale"):
                raise ValueError("invalid current pose kind")
            if kind == "retained_current" and stamp != watermark:
                raise ValueError("stale pose mislabeled as current")
            if kind == "retained_stale" and stamp >= watermark:
                raise ValueError("current pose mislabeled as stale")
        records = metadata["keyframes"]
        if type(records) is not list or len(records) > self.max_keyframes:
            raise ValueError("unbounded full inventory")
        counts = dict(decoded_components=0, reused_components=0, reused_frame_validations=0, hashed_component_bytes=0,
            content_once_component_hits=0, surface_hashed_bytes=0, surface_content_once_hit=False,
            manifest_read_bytes=len(blob), content_audit_policy=self.content_audit_policy)
        arrays, inventory, byte_count = {}, {}, 0
        source_indices = set()
        source_identities = {}
        order = []
        geometry_frames = []
        previous = self.latest_snapshot
        prior_records = ({_sid(record['source_id']): record for record in previous.keyframes}
                         if self.content_audit_policy == 'content_once' and is_validated_snapshot(previous) else {})
        record_canonical, prior_canonical = {}, {}
        for record in records:
            identity = _sid(record["source_id"])
            if identity in inventory:
                raise ValueError("duplicate source identity")
            # Legacy R3CON indexes IDs by str; prohibit mixed types that alias.
            if any(str(old[1]) == str(identity[1]) for old in inventory):
                raise ValueError("source identities alias in legacy planner")
            source_index = _integer(record["source_index"], "source index")
            if source_index in source_indices:
                raise ValueError("duplicate source index")
            source_indices.add(source_index)
            if source_index in self._source_indices and self._source_indices[source_index] != identity:
                raise ValueError("source index reused for another identity")
            source_time = _finite(record["time_s"], "keyframe time")
            if source_time > tracking:
                raise ValueError("keyframe is later than completed tracking")
            order.append((source_time, _source_order(record["source_id"])))
            source_identities[identity] = (source_index, source_time)
            if identity in self._source_identities and self._source_identities[identity] != (source_index, source_time):
                raise ValueError("retained source identity changed")
            size = record["image_size"]
            if type(size) is not list or len(size) != 2:
                raise ValueError("invalid image size")
            for value in size:
                _integer(value, "image dimension", 1)
            prepared = record["prepared_image_size"]
            if type(prepared) is not list or len(prepared) != 2:
                raise ValueError("invalid prepared image size")
            for value in prepared:
                _integer(value, "prepared image dimension", 1)
            if prepared != [size[0] * 8, size[1] * 8]:
                raise ValueError("prepared RGB size must equal native depth grid times eight")
            if (record["depth_kind"] != "native_video_inverse_disparity_camera_z"
                    or record["rgb_grid"] != "prepared_RGB_sampled_at_integer_native_disparity_grid_times_8"):
                raise ValueError("invalid native depth/RGB grid declaration")
            if (type(record["uncertainty_observed"]) is not bool or type(record["depth_metric"]) is not bool
                    or record["depth_metric"] != metadata["metric_initialized"]):
                raise ValueError("invalid observed/metric flag")
            if set(record["components"]) != set(components):
                raise ValueError("incomplete component inventory")
            values = {name: self._array(record["components"][name], revision, counts, kinds=kinds) for name in components}
            prior = prior_records.get(identity)
            if prior is not None:
                record_canonical[identity] = _canonical(record)
                prior_canonical[identity] = _canonical(prior)
            reuse_numbers = self._resident_frame(record, values, previous, prior,
                record_canonical.get(identity), prior_canonical.get(identity))
            width, height = size
            if (values["prepared_rgb"].shape != (height, width, 3) or values["prepared_rgb"].dtype != np.uint8
                    or values["depth"].shape != (height, width) or values["static_weight"].shape != (height, width)
                    or values["depth"].dtype.kind != "f" or values["static_weight"].dtype.kind != "f"):
                raise ValueError("prepared RGB/depth/reliability grid mismatch")
            if reuse_numbers:
                counts['reused_frame_validations'] += 1
            else:
                validate_se3(values["pose_c2w_cv"])
                _k_matrix(values["intrinsics_px"])
                if np.any(values["depth"] <= 0) and self.depth_validity_policy == STRICT_POLICY or np.any(values["static_weight"] < 0) or np.any(values["static_weight"] > 1):
                    raise ValueError("invalid positive depth or bounded reliability")
            if self.depth_validity_policy in UNKNOWN_POLICIES:
                mask, depth = values["depth_valid"], values["depth"]
                if not reuse_numbers:
                    validate_depth_mask(depth, mask, self.depth_validity_policy)
                expected_counts = ((field, prior[field]) for field in ('valid_depth_pixel_count', 'unknown_depth_pixel_count')) if reuse_numbers else (
                    ("valid_depth_pixel_count", int(mask.sum())), ("unknown_depth_pixel_count", int((~mask).sum())))
                for field, expected in expected_counts:
                    if type(record.get(field)) is not int or record[field] != expected:
                        raise ValueError("depth validity count mismatch")
            if declared is not None:
                state = record.get("surface_depth_state")
                if state not in SURFACE_DEPTH_STATES:
                    raise ValueError("invalid surface depth state")
                surface, surface_valid = values["surface_depth"], values["surface_valid"]
                if surface.shape != (height, width) or surface_valid.shape != (height, width):
                    raise ValueError("surface depth grid mismatch")
                if not reuse_numbers:
                    validate_surface_depth(surface, surface_valid, state)
                expected = prior["surface_valid_pixel_count"] if reuse_numbers else int(surface_valid.sum())
                if type(record.get("surface_valid_pixel_count")) is not int or record["surface_valid_pixel_count"] != expected:
                    raise ValueError("surface validity count mismatch")
                surface_counts[state] += 1
                surface_counts["pixels"] += record["surface_valid_pixel_count"]
            for name in ("pose_c2w_cv", "intrinsics_px"):
                if name in record and not np.array_equal(np.asarray(record[name]), values[name]):
                    raise ValueError("inline geometry disagrees with component")
            byte_count += sum(value.nbytes for value in values.values())
            if byte_count > self.max_snapshot_bytes:
                raise ValueError("full inventory exceeds snapshot byte bound")
            inventory[identity], arrays[identity] = record, MappingProxyType(values)
            geometry_frames.append({key: record[key] for key in ("source_id", "image_size", "prepared_image_size", "depth_kind", "depth_metric", "rgb_grid", "uncertainty_observed")})
            geometry_frames[-1]["components"] = {name: {field: record["components"][name][field] for field in (self._content_key, "dtype", "shape")} for name in components}
        if self.depth_validity_policy in UNKNOWN_POLICIES:
            for field in ("valid_depth_pixel_count", "unknown_depth_pixel_count"):
                if type(metadata.get(field)) is not int or metadata[field] != sum(r[field] for r in records):
                    raise ValueError("inventory depth validity count mismatch")
        if declared is not None and (declared["exact_keyframes"] != surface_counts["exact"]
                                     or declared["pending_keyframes"] != surface_counts["pending"]
                                     or declared["surface_valid_pixel_count"] != surface_counts["pixels"]):
            raise ValueError("inventory surface depth count mismatch")
        if order != sorted(order):
            raise ValueError("inventory is not in canonical source order")
        if current is not None and kind.startswith("retained_"):
            retained = inventory.get(_sid(source))
            if retained is None or retained["time_s"] != stamp or not np.array_equal(np.asarray(current), arrays[_sid(source)]["pose_c2w_cv"]):
                raise ValueError("current retained pose/source disagrees with inventory")
        deltas = {}
        for name in ("added_source_ids", "changed_source_ids", "removed_source_ids"):
            entries = metadata[name]
            if type(entries) is not list or len(entries) > self.max_keyframes:
                raise ValueError("invalid source delta list")
            ids = {_sid(value) for value in entries}
            if len(ids) != len(entries):
                raise ValueError("duplicate source delta identity")
            deltas[name] = ids
        added, changed, removed = (deltas[name] for name in deltas)
        if added & changed or removed & set(inventory) or not (added | changed) <= set(inventory):
            raise ValueError("source deltas contradict full inventory")
        if previous is not None and revision > previous.revision:
            for field in ("input_watermark_s", "tracking_watermark_s", "imu_watermark_s", "completed_monotonic_s"):
                if metadata[field] < previous.metadata[field]:
                    raise ValueError("completed publication timestamp regressed")
        exact_base = previous is not None and previous.revision == base
        if exact_base:
            old = {_sid(record["source_id"]): record for record in previous.keyframes}
            expected_changed = {key for key in set(old) & set(inventory)
                if (prior_canonical[key] if key in prior_canonical else _canonical(old[key]))
                != (record_canonical[key] if key in record_canonical else _canonical(inventory[key]))}
            if (added != set(inventory) - set(old) or removed != set(old) - set(inventory) or changed != expected_changed):
                raise ValueError("source deltas do not match known base inventory")
            for key in set(old) & set(inventory):
                for field in ("source_index", "time_s"):
                    if old[key][field] != inventory[key][field]:
                        raise ValueError("retained source identity changed")
                for name in components:
                    before, after = old[key]["components"][name], inventory[key]["components"][name]
                    if before[self._content_key] == after[self._content_key] and _canonical(before) != _canonical(after):
                        raise ValueError("unchanged component descriptor changed")
                    if before[self._content_key] != after[self._content_key] and after["revision"] != revision:
                        raise ValueError("changed component lacks current revision")
        elif revision == 1 and (added != set(inventory) or changed or removed):
            raise ValueError("initial inventory delta is incorrect")
        signature_fields = {} if self.depth_validity_policy == STRICT_POLICY else dict(schema=self.schema, depth_validity_policy=self.depth_validity_policy)
        surface = None
        if self.gaussian_surface:
            surface = self._load_surface(metadata, arrays, counts)
            descriptor = metadata.get('gaussian_surface')
            # Bind geometry to semantic content, not publication time/path/context.
            surface_identity = None if descriptor is None else dict(
                sha256=descriptor['sha256'], **{name: descriptor['metadata'][name]
                    for name in ('map_generation', 'surface_revision', 'gaussian_count',
                                 'source_mapping_complete', 'source_indices', 'source_ids', 'source_times_s')})
            signature_fields.update(gaussian_surface=surface_identity,
                estimator_instance_id=metadata['estimator_instance_id'],
                estimator_gauge_generation=metadata['estimator_gauge_generation'])
        signature = hashlib.sha256(_canonical(dict(**signature_fields, keyframes=geometry_frames,
            metric_initialized=metadata["metric_initialized"], estimated_gravity_direction=gravity,
            estimator_world_gauge=metadata.get("estimator_world_gauge"))).encode()).hexdigest()
        diagnostics = dict(counts, full_inventory_resync=bool(revision > 1 and not exact_base and known_hash is None),
                           exact_base_validated=exact_base, pinned_older_revision=bool(previous and revision < previous.revision),
                           snapshot_bytes=byte_count, cached_bytes=self._cache_bytes,
                           payload_read_bytes=len(blob)+counts['hashed_component_bytes']+counts['surface_hashed_bytes'])
        path_arrays = {record["components"][name]["path"]: arrays[_sid(record["source_id"])][name]
                       for record in records for name in components}
        snapshot = JointSnapshot(_freeze(metadata), MappingProxyType(arrays), signature, digest,
                                 str(Path(manifest_path).resolve()), _freeze(diagnostics),
                                 MappingProxyType(path_arrays), surface)
        if len(set(self._source_identities) | set(source_identities)) > self.max_source_ids:
            raise ValueError("source identity registry capacity exhausted")
        self._source_identities.update(source_identities)
        self._source_indices.update({value[0]: key for key, value in source_identities.items()})
        self._revision_hashes[revision] = digest
        if previous is None or revision > previous.revision:
            self.latest_snapshot = snapshot
        _register_validated_snapshot(snapshot)
        self._remember(digest, snapshot)
        return snapshot

    def _load_surface(self, metadata, frames, counts=None):
        """Check the surface descriptor now; its bytes and retained source poses are
        authenticated by ``LazyGaussianSurface`` on first access."""
        instance = metadata.get('estimator_instance_id')
        if not isinstance(instance, str) or not instance.startswith(self.episode_id + ':native:'):
            raise ValueError('missing Gaussian estimator instance')
        generation = _integer(metadata.get('estimator_gauge_generation'), 'estimator gauge generation', 0)
        if metadata.get('estimator_world_gauge') != 'native_estimated_world_no_GT_orientation':
            raise ValueError('Gaussian surface requires the native estimated world gauge')
        previous = self.latest_snapshot
        forward = previous is not None and metadata['revision'] > previous.revision
        if forward and (instance != previous.metadata.get('estimator_instance_id')
                or generation < previous.metadata.get('estimator_gauge_generation', 0)):
            raise ValueError('Gaussian estimator instance/gauge generation regressed')
        descriptor = metadata.get('gaussian_surface')
        if descriptor is None:
            return None
        if set(descriptor) != {'path', 'sha256', 'metadata'}:
            raise ValueError('invalid Gaussian surface descriptor')
        prior_surface = None if previous is None else previous.metadata.get('gaussian_surface')
        prior_values = None if previous is None else previous.gaussian_surface
        if isinstance(prior_values, LazyGaussianSurface):
            prior_values = prior_values.materialized()  # never load an older surface just to reuse it
        refs = descriptor['metadata']
        map_generation = _integer(refs.get('map_generation'), 'Gaussian map generation', 0)
        surface_revision = _integer(refs.get('surface_revision'), 'Gaussian surface revision', 1)
        count = _integer(refs.get('gaussian_count'), 'Gaussian count', 1)
        if refs.get('source_mapping_complete') is not True:
            raise ValueError('Gaussian count/source mapping incomplete')
        if forward and prior_surface is not None:
            prior = prior_surface['metadata']
            if map_generation < prior['map_generation'] or surface_revision < prior['surface_revision']:
                raise ValueError('Gaussian map generation/surface revision regressed')
        built_for = refs.get('native_context', {}).get('native_revision')
        # An asynchronous surface was built for an earlier native revision: its pose
        # table matches that revision's keyframes, not necessarily this one's.
        asynchronous = refs.get('asynchronous') is True
        if not (built_for == metadata['revision'] or asynchronous and type(built_for) is int
                and 1 <= built_for < metadata['revision']):
            raise ValueError('Gaussian surface/native revision mismatch')
        exact = built_for == metadata['revision']
        indices, ids, times = refs['source_indices'], refs['source_ids'], refs['source_times_s']
        if len(indices) != len(ids) or len(times) != len(ids) or len(set(indices)) != len(indices):
            raise ValueError('invalid Gaussian source pose table')
        inventory = {record['source_index']: record for record in metadata['keyframes']}
        if exact and set(indices) != set(inventory):
            raise ValueError('Gaussian source inventory mismatch')
        for index, sid, stamp in zip(indices, ids, times):
            if index in inventory and (inventory[index]['source_id'] != sid or inventory[index]['time_s'] != stamp):
                raise ValueError('Gaussian source identity/time mismatch')
        cache_bytes = self._cache_bytes
        load = lambda counts=None: self._materialize_surface(
            descriptor, frames if exact else None, prior_surface, prior_values, cache_bytes, count, counts)
        if not self.defer_surface:
            return load(counts)
        # Handoff budgets charge the uncompressed payload size until it is decoded.
        path = Path(descriptor['path'])
        if self.content_audit_policy == 'shared_memory_v1':
            path = self._shared_path(descriptor['path'])
        if not path.is_absolute() or not path.resolve(strict=True).is_relative_to(self.root):
            raise ValueError('Gaussian surface path escaped owned root')
        declared = path.resolve(strict=True).stat().st_size
        if descriptor['metadata'].get('surface_format') == 'gaussian_surface_blocks_v1':
            declared = _integer(descriptor['metadata'].get('surface_blocks', {}).get('declared_bytes'),
                                'Gaussian surface declared bytes', 1)
        if declared > self.max_snapshot_bytes:
            raise ValueError('Gaussian surface exceeds byte bound')
        if counts is not None:
            counts['surface_deferred'] = True
        return LazyGaussianSurface(load, declared)

    def _materialize_surface(self, descriptor, frames, prior_surface, prior_values, cache_bytes, count, counts=None):
        # The previous validated snapshot already owns these immutable backings.
        # Share the component-cache budget conservatively without retaining a
        # second surface cache. Fast audit trusts only the same authenticated
        # path/content association, while full audit still reads every payload.
        blocks = descriptor['metadata'].get('surface_format') == 'gaussian_surface_blocks_v1'
        if blocks:
            # Changed-block surface (Mapping.local_updates): unchanged blocks reuse
            # already authenticated decoded arrays; new blocks are read and hashed.
            from raum.perception.surface_blocks import SurfaceBlockCache, load_block_surface
            from raum.planning.gaussian_surface import validate_surface_arrays
            if getattr(self, '_surface_block_cache', None) is None:
                self._surface_block_cache = SurfaceBlockCache(self.max_snapshot_bytes)
            shared = self.content_audit_policy == 'shared_memory_v1'
            values, _ = load_block_surface(str(self._shared_path(descriptor['path'])) if shared else descriptor['path'],
                descriptor['sha256'], read=self._read,
                root=self.root, max_bytes=self.max_snapshot_bytes, cache=self._surface_block_cache,
                audit_full=self.content_audit_policy == 'full', counts=counts)
            validate_surface_arrays(values)
            reuse = False
        else:
            reuse = (prior_surface is not None and prior_values is not None
                     and prior_surface['sha256'] == descriptor['sha256']
                     and cache_bytes + sum(value.nbytes for value in prior_values.values())
                         <= self.max_cache_bytes)
            content_hit = (self.content_audit_policy == 'content_once' and reuse
                and prior_surface['path'] == descriptor['path'])
            if not content_hit:
                blob = self._read(descriptor['path'], self.max_snapshot_bytes)
                if counts is not None:
                    counts['surface_hashed_bytes'] += len(blob)
                if hashlib.sha256(blob).hexdigest() != descriptor['sha256']:
                    raise ValueError('Gaussian surface SHA256 mismatch')
            if counts is not None:
                counts['surface_content_once_hit'] = bool(content_hit)
                counts['surface_decode_hit'] = bool(reuse)
            if reuse:
                values = prior_values
            else:
                with zipfile.ZipFile(BytesIO(blob)) as archive:
                    if sum(item.file_size for item in archive.infolist()) > self.max_snapshot_bytes:
                        raise ValueError('Gaussian surface exceeds decoded bound')
                with np.load(BytesIO(blob), allow_pickle=False) as archive:
                    values = {name: archive[name] for name in archive.files}
                if set(values) != {'centers', 'scales', 'rotations', 'opacities', 'colors',
                                   'birth_source_indices', 'source_poses_w2c'}:
                    raise ValueError('undeclared Gaussian surface artifact fields')
                from raum.planning.gaussian_surface import validate_surface_arrays
                validate_surface_arrays(values)
        if count != len(values['centers']):
            raise ValueError('Gaussian count/source mapping incomplete')
        refs = descriptor['metadata']
        indices, ids = refs['source_indices'], refs['source_ids']
        poses = values.get('source_poses_w2c')
        if poses is None or poses.shape != (len(ids), 7):
            raise ValueError('invalid Gaussian source pose table')
        from scipy.spatial.transform import Rotation
        for sid, pose in zip(ids, poses):
            if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-4):
                raise ValueError('invalid Gaussian source rotation')
            if frames is None:  # asynchronous surface for an earlier revision: no current pose to match
                continue
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
            matrix[:3, 3] = pose[:3]
            if not np.allclose(matrix @ frames[_sid(sid)]['pose_c2w_cv'], np.eye(4), atol=2e-4, rtol=2e-5):
                residual = np.abs(matrix @ frames[_sid(sid)]['pose_c2w_cv'] - np.eye(4))
                raise ValueError('Gaussian source pose differs from native geometry: source %s (%d of %d), '
                                 'max |T_w2c·T_c2w − I| %.3g (rotation %.3g, translation %.3g), surface revision %s, '
                                 'map generation %s, native revision %s' % (sid, list(ids).index(sid), len(ids),
                                 residual.max(), residual[:3, :3].max(), residual[:3, 3].max(),
                                 refs.get('surface_revision'), refs.get('map_generation'),
                                 refs.get('native_context', {}).get('native_revision')))
        if not set(values['birth_source_indices'].tolist()) <= set(indices):
            raise ValueError('Gaussian references a removed source')
        if reuse:
            return values
        if self.content_audit_policy == 'shared_memory_v1':
            return MappingProxyType(dict(values))  # already immutable bytes-backed (shared_npy)
        return MappingProxyType({name: np.frombuffer(value.tobytes(order='C'), dtype=value.dtype).reshape(value.shape)
                                 for name, value in values.items()})
