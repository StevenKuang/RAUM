"""Reactive-depth data contracts (section 3 of the reactive layer's design).

Pure Python + numpy. No torch, no platform imports and no shared-memory side effects at import.

Contents (numbered by the design's sections):
- 3.1 offer record (host -> child, one per sensor packet) and ``OfferValidator``, which repeats
  the privilege assertions of policy/joint.py ``_validate_sensor`` in the child;
- 3.2 commit reference and ``CommitValidator`` (record re-validation; the 67 x 50 sidecar is
  re-validated through an explicit hook, ``frontend_local_sidecar()`` = perception/current_pose
  ``_frontend_local``);
- 3.3 plan reference and plan_ended;
- 3.4 frame slot ``raum_reactive_depth_frame_v1`` in a seqlock ring (``ReactiveRing``) of 48
  slots ``[seq_begin u64 | header JSON <= 16 KB | arrays | seq_end u64]``, head pointer written
  last; usable on /dev/shm files (``create_file`` / ``open_file``) and on in-memory buffers;
- 3.5 decision pin (``make_decision_pin``, ``pin_bank``; ``layer_slot_recycled`` refusal);
- 3.6 verdict slot (``VerdictSlot``);
- 3.7 ``validate_reactive_frame``.

Conventions (binding, section 3): camera axes OpenCV (x right, y down, z forward); ``odo`` is the
child's odometry frame (full SE(3), roll kept); ``*_time_s`` is episode time on the platform clock,
``*_monotonic_s`` the single host monotonic clock. Depth 0 means unknown, never free.

Declared interpretations of the design text (reported, not hidden):
- Pose overlay. Depth arrays are immutable, but frames are re-posed when a newer commit re-seeds
  the chain (3.4, 4.1). Each slot therefore has a small seqlocked pose overlay bound to the frame
  revision; the pin copies the newest overlay pose revision at copy time (3.5).
- Revisions are contiguous (previous + 1), which makes them strictly increasing and lets a
  reader address a revision's slot as (revision - 1) % n_slots.
- Pyramid: L1 = second-smallest of each 2 x 2 block of the prepared depth with unknown (0 or
  non-finite) sorted as nearest, so one unknown child is dropped like a 1-px spike and two or more
  make the cell unknown; L2-L5 = min of 2 x 2 (unknown 0 propagates; odd edges take the min of the
  existing children). Level intrinsics use block centres: f/2^k, (c + 0.5)/2^k - 0.5.
- Fields added to the section 3 tables: scale ``sigma_s`` (total scale sigma, sigma_stat plus chain
  growth) and ``lower_bound_sigmas`` k (2 in L1; 0 is the "no s_lo" ablation), checked as
  lower = value * exp(-k * sigma_s); geometry ``camera_axes`` and ``pixel_convention``; verdicts carry
  episode and instance; plan_ended carries a ``cause`` ('hover_hold' = the plan is held at end_s,
  others end it); the offer carries privilege presence flags and counts, never privileged values.
- Setup receipt: frames must carry the setup model identity or one of the ladder identities declared
  at setup (``fallback_model_identities``, e.g. 1200 tokens); anything else is a changed model. The setup
  identity (schema v2) also fixes the declared lower_bound_sigmas k, the grid convention and the
  conservative raw-MoGe factor; a frame that differs is rejected (review C3). A first-pass (v1) setup
  declares none of them: k is then the design's 2, the grid is undeclared (any convention passes; recorded
  by ``ReactiveExpectation.grid_declared``) and the factor is 0.85.
- ``pin_bank(previous_bank=...)`` reuses the previous decision's immutable, validated copies by exact
  revision (slot still checked for recycling, overlay re-read): measured 2.1 ms instead of 13 ms per
  32-frame pin on this host (5 new frames per decision).
- Memory ordering: the seqlock relies on x86-64 TSO (stores and loads are not reordered with
  other stores / loads); this host is x86-64. A weakly ordered CPU would need explicit fences.
- Seqlock readers back off by default (spin, then yield, then sleeps of 0.1-1 ms; about 45 ms in all over
  64 attempts): a writer descheduled between seq_begin and seq_end used to turn 64 back-to-back spins into a
  TornRead within microseconds (seen once in the concurrent-writer test under load).

Rerun-1 additions (review items C1-C4):
- Scale methods. FREE-capable: ``s3_ba_reprojection_v1``, ``sim3_chain_v1`` (robust 1-DOF scale against the
  last 2-3 scaled frames) and the first-pass ``relative_chain_v1``. Never FREE: ``unscaled`` (sigma_s above
  the publish bound; OCC only), ``raw_conservative_v1`` (pre-metric, takeoff query only) and the first-pass
  ``occupancy_only``. The two declared-factor methods publish depth = raw MoGe x the setup factor: value 1
  (unaligned), lower = factor; their sigma terms are diagnostics only. ``ReactiveFrame.occupancy_only`` is
  True for every method that is not FREE-capable, so a consumer that reads it never derives FREE from them.
- Pose kinds. ``odo_v1``: the metric chain (the first-pass pose group without ``kind`` reads as odo_v1).
  ``camera_relative_v1``: pre-metric; T_odo_camera is the identity (the frame's own camera; no translation),
  sigma_v = sigma_a = 0, no base commit, ``gravity_camera_unit`` (OpenCV camera axes, the direction gravity
  pulls, from the accelerometer) required and sigma_R_rad = its direction uncertainty. A frame is pre-metric
  exactly when its pose is camera_relative_v1 and its scale raw_conservative_v1 (both or neither). Before the
  first metric commit only such frames are published; ``PinnedBank.frames`` holds the odo_v1 frames and
  ``premetric_frames`` the others, so a consumer placing frames in odo never mixes the two.
- Anchor/state table (C1): T3 publishes seqlocked versions of {rows of the last 64 packets, state at the newest
  IMU row} into a region of the ring file (ring version 2; ``n_tables=0`` keeps the first-pass version 1
  layout). Rows and state are fixed-size numpy records (no JSON on this path). The decision pin carries the
  table revision read right after the frame head, and ``pin_bank`` copies exactly that version.
- Forwarding evidence (C2): the pin ships the host's forwarding log (the newest ``PIN_FORWARDED_TAIL`` entries,
  commit revision -> host_forwarded_monotonic_s). ``pin_bank`` refuses (``forwarding_evidence``) when neither
  the pin nor the caller supplies a log: a consumer can no longer fall back to the header's own claim.
  ``validate_reactive_frame(commits=None)`` remains the header-only check of producer self-checks and tests.
- Verdict freshness (C4): current only while newest_age_s + (now - computed_monotonic_s) <= A1.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import dataclasses
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
import time
from types import MappingProxyType

import numpy as np

from raum.calibration import same_calibration

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------

OFFER_SCHEMA = 'raum_reactive_offer_v1'
COMMIT_REF_SCHEMA = 'raum_reactive_commit_ref_v1'
PLAN_REF_SCHEMA = 'raum_reactive_plan_ref_v1'
PLAN_ENDED_SCHEMA = 'raum_reactive_plan_ended_v1'
FRAME_SCHEMA = 'raum_reactive_depth_frame_v1'
POSE_OVERLAY_SCHEMA = 'raum_reactive_pose_overlay_v1'
RING_SCHEMA = 'raum_reactive_depth_ring_v1'
VERDICT_SCHEMA = 'raum_reactive_verdict_v1'
SETUP_IDENTITY_SCHEMA = 'raum_reactive_setup_identity_v2'
SETUP_IDENTITY_SCHEMA_V1 = 'raum_reactive_setup_identity_v1'   # first pass: no scale declarations
TABLE_SCHEMA = 'raum_reactive_anchor_state_table_v1'

RING_SLOTS = 48              # 32 in the bank plus 16 spare (3.4)
BANK_FRAMES = 32             # newest <= 32 published frames, 3.2 s (5.1)
TABLE_VERSIONS = 32          # anchor/state table versions kept in the ring, addressed by table revision
TABLE_ROWS = 64              # rows of the last 64 packets, 6.4 s (4.2)
ANCHOR_ID_BYTES = 96         # controller anchor ids are 'sensor-%d' (realtime_runner.py SensorPacket)
PIN_FORWARDED_TAIL = 128     # newest forwarding-log entries shipped with a decision pin
PIN_FORWARDED_MAX = 4096     # bound on a pin's forwarding log
HEADER_CAPACITY = 16384      # header JSON <= 16 KB (3.4)
PREPARED_SIZE = (536, 400)   # (width, height) of reconstruct.prepare_image output
LEVELS = (1, 2, 3, 4, 5)
DEPTH_UNITS = 'camera_z_m_scaled_lo'
CAMERA_AXES = 'opencv_x_right_y_down_z_forward'
PIXEL_CONVENTION = 'block_center_v1'
IMU_RATE_HZ = 100
IMU_PERIOD_S = 0.01
MAX_HOLD_S = 0.02            # 4.1: holds longer than 0.02 s are refused
SCALE_METHODS = ('s3_ba_reprojection_v1', 'relative_chain_v1', 'occupancy_only', 'sim3_chain_v1', 'unscaled',
                 'raw_conservative_v1')
FREE_CAPABLE_SCALE_METHODS = frozenset(('s3_ba_reprojection_v1', 'relative_chain_v1', 'sim3_chain_v1'))
DECLARED_FACTOR_SCALE_METHODS = frozenset(('unscaled', 'raw_conservative_v1'))   # depth = raw MoGe x factor
PREMETRIC_SCALE_METHOD = 'raw_conservative_v1'
POSE_KINDS = ('odo_v1', 'camera_relative_v1')
PREMETRIC_POSE_KIND = 'camera_relative_v1'
RAW_CONSERVATIVE_FACTOR = 0.85   # declared: raw MoGe sits near (rerun 1)
LOWER_BOUND_SIGMAS = 2.0         # k of s_lo = s exp(-k sigma_s) in L1 (4.4)
UNIT_TOL = 1e-6
GRID_CONVENTIONS = ('stride8_offset0_v1', 'stride8_offset3_v1', 'block8_median_v1')  # 4.4, settled in G1
VERDICTS = ('ok', 'brake', 'shorten', 'no_judgement')
VERDICT_REASONS = ('occ', 'stream_stale', 'pose', 'scale')
# own_non_progress: plan_terminal_policy own_progress_v1 ended the plan host-side from the method's own pose estimates
# (policy/own_progress.py); like every non-hover cause it ends the plan for the child.
PLAN_END_CAUSES = ('hover_hold', 'command_completed', 'command_expired', 'command_rejected',
                   'nonplan_motion', 'superseded', 'own_non_progress')

# Mirrors of the platform-side field sets (tests assert equality with the originals).
OBS_FIELDS = frozenset(('pose', 'time', 'step', 'rgb_path', 'depth_path', 'intrinsics', 'task',
                        'stream_frames', 'action_candidates', 'imu_samples', 'imu_calibration'))
FRONTEND_COMMIT_FIELDS = frozenset((
    'schema policy boundary episode_id native_child_pid estimator_instance_id estimator_gauge_generation '
    'commit_revision target_joint_revision input_source_id input_source_index input_time_s input_rgb_sha256 '
    'source_id source_index source_time_s source_rgb_sha256 keyframe_slot retained_keyframe_count imu_count '
    'imu_end_s imu_sha256 calibration_sha256 metric_initialized inertial_ba_steps finite_state_status '
    'finite_state_scope T_world_camera velocity_world_body_m_s gyro_bias_body_rad_s acc_bias_body_m_s2 '
    'gravity_world_m_s2 state_storage_dtype cpu_completed_monotonic_s').split())
FRONTEND_COMMIT_SCHEMA = 'activebench_frontend_pose_commit_v1'
FRONTEND_COMMIT_POLICY = 'frontend_pose_commit_v1'
FRONTEND_BOUNDARIES = ('frontend_complete_before_shared_surface', 'first_vi_phase_complete_before_culling')

MODEL_IDENTITY_FIELDS = ('checkpoint_sha256', 'source_commit', 'source_manifest_sha256', 'num_tokens',
                         'precision', 'mono_priors_sha256', 'reconstruct_sha256')
MODEL_SOURCE_FILES = {'mono_priors_sha256': 'native/estimator/mono_priors.py',
                      'reconstruct_sha256': 'native/reconstruct.py'}

OFFER_FIELDS = frozenset(('schema', 'episode_id', 'packet_id', 'sequence', 'source_id', 'measurement_time_s',
                          'availability_monotonic_s', 'host_ack_monotonic_s', 'calibration_id', 'rgb_ref', 'imu_ref',
                          'controller_anchor_id', 'motion_generation', 'imu_samples', 'privileges'))
PRIVILEGE_FIELDS = frozenset(('observation_fields', 'pose_present', 'depth_path_present', 'task_present',
                              'stream_frame_count', 'action_candidate_count', 'observation_time_s', 'step',
                              'rgb_path', 'intrinsics', 'imu_calibration'))
COMMIT_REF_FIELDS = frozenset(('schema', 'episode_id', 'path', 'sha256', 'commit_revision', 'source_id',
                               'source_index', 'source_time_s', 'estimator_gauge_generation',
                               'host_forwarded_monotonic_s'))
PLAN_REF_FIELDS = frozenset(('schema', 'episode_id', 'plan_id', 'anchor_id', 'reference_time_s', 'motion_generation',
                             'started_s', 'end_s', 'turn_end_s', 'samples_anchor_cv'))
PLAN_ENDED_FIELDS = frozenset(('schema', 'episode_id', 'plan_id', 'end_s', 'cause'))
FRAME_FIELDS = frozenset(('schema', 'identity', 'clocks', 'model', 'geometry', 'scale', 'pose', 'arrays'))
IDENTITY_FIELDS = frozenset(('episode_id', 'stream_instance_id', 'revision', 'sequence', 'source_id',
                             'measurement_time_s', 'controller_anchor_id', 'motion_generation', 'rgb_sha256'))
CLOCK_FIELDS = frozenset(('availability_monotonic_s', 'host_ack_monotonic_s', 'child_received_monotonic_s',
                          'mailbox_wait_s', 'read_decode_s', 'inference_started_monotonic_s',
                          'inference_completed_monotonic_s', 'gpu_inference_s', 'published_monotonic_s',
                          'dropped_since_previous'))
GEOMETRY_FIELDS = frozenset(('prepared_size', 'intrinsics', 'depth_units', 'camera_axes', 'pixel_convention'))
SCALE_FIELDS = frozenset(('value', 'lower', 'sigma_stat', 'sigma_s', 'lower_bound_sigmas', 'shape_margin', 'method',
                          'commit_revision', 'commit_source_id', 'commit_host_forwarded_monotonic_s', 'n_points',
                          'n_cells', 'n_occluded_rejected', 'grid_convention', 'guard_status'))
POSE_FIELDS = frozenset(('T_odo_camera', 'sigma_v_m_s', 'sigma_a_m_s2', 'sigma_R_rad', 'pose_revision',
                         'base_commit_revision', 'imu_end_s', 'hold_s'))           # first pass: odo_v1 implied
POSE_KIND_FIELDS = POSE_FIELDS | {'kind', 'gravity_camera_unit'}
POSE_OPTIONAL_FIELDS = frozenset(('motion_time_s',))     # motion time (odometry REST_*; absent in older archives)
ARRAY_ENTRY_FIELDS = frozenset(('dtype', 'shape', 'offset', 'nbytes', 'sha256'))
OVERLAY_FIELDS = frozenset(('schema', 'revision', 'pose', 'updated_monotonic_s'))
VERDICT_FIELDS = frozenset(('schema', 'episode_id', 'stream_instance_id', 'plan_id', 'revision',
                            'computed_monotonic_s', 'verdict', 'reason', 's_obs_m', 's_now_m', 'envelope_m',
                            't_r_s', 'frames_used', 'newest_age_s'))
PIN_FIELDS = frozenset(('instance', 'head_revision', 'published_monotonic_s', 'table_revision', 'forwarded_commits'))
PIN_FIELDS_V1 = frozenset(('instance', 'head_revision', 'published_monotonic_s'))   # first pass
TABLE_ROW_FIELDS = frozenset(('anchor_id', 'sequence', 'measurement_time_s', 'kind', 'T_odo_camera', 'pose_revision',
                              'base_commit_revision', 'sigma_v_m_s', 'sigma_a_m_s2', 'sigma_R_rad', 'imu_end_s',
                              'hold_s'))
TABLE_STATE_FIELDS = frozenset(('time_s', 'kind', 'T_odo_camera', 'velocity_odo_m_s', 'gravity_camera_unit',
                                'pose_revision', 'base_commit_revision', 'sigma_v_m_s', 'sigma_a_m_s2', 'sigma_R_rad',
                                'imu_end_s'))

_SOURCE_ID = re.compile(r'stream:\d{6,}\Z')
_HEX = re.compile(r'[0-9a-f]+\Z')
_EYE4 = np.eye(4)
_EYE4.flags.writeable = False

# Anchor/state table records (fixed size, little endian; kind codes index POSE_KINDS; base commit 0 = none).
TABLE_ROW_DTYPE = np.dtype([
    ('anchor_id', 'S%d' % ANCHOR_ID_BYTES), ('sequence', '<i8'), ('measurement_time_s', '<f8'), ('kind', 'u1'),
    ('T_odo_camera', '<f8', (4, 4)), ('pose_revision', '<i8'), ('base_commit_revision', '<i8'),
    ('sigma_v_m_s', '<f8'), ('sigma_a_m_s2', '<f8'), ('sigma_R_rad', '<f8'), ('imu_end_s', '<f8'), ('hold_s', '<f8')])
TABLE_STATE_DTYPE = np.dtype([
    ('time_s', '<f8'), ('kind', 'u1'), ('T_odo_camera', '<f8', (4, 4)), ('velocity_odo_m_s', '<f8', (3,)),
    ('gravity_camera_unit', '<f8', (3,)), ('pose_revision', '<i8'), ('base_commit_revision', '<i8'),
    ('sigma_v_m_s', '<f8'), ('sigma_a_m_s2', '<f8'), ('sigma_R_rad', '<f8'), ('imu_end_s', '<f8')])
TABLE_LAYOUT_SHA256 = hashlib.sha256(repr((TABLE_SCHEMA, TABLE_ROWS, TABLE_ROW_DTYPE.descr,
                                           TABLE_STATE_DTYPE.descr)).encode()).hexdigest()


def default_backoff(attempt):
    """Seqlock reader backoff after a torn attempt: spin 4, yield 12, then sleep 0.1 ms doubling to 1 ms
    (about 45 ms over 64 attempts), so a writer descheduled mid-write does not exhaust the retries."""
    if attempt < 4:
        return
    if attempt < 16:
        time.sleep(0)
        return
    time.sleep(min(1e-4 * (1 << min(attempt - 16, 4)), 1e-3))


# ---------------------------------------------------------------------------------------------
# Errors and small checks
# ---------------------------------------------------------------------------------------------

class ReactiveContractError(ValueError):
    """A contract violation. ``code`` is a short stable reason for counting in receipts."""

    def __init__(self, code, message):
        super().__init__('%s: %s' % (code, message))
        self.code, self.detail = code, message

    def __reduce__(self):            # picklable across process boundaries (pool workers, child pipes)
        return ReactiveContractError, (self.code, self.detail)


class TornRead(ReactiveContractError):
    def __init__(self, message):
        super().__init__('torn', message)

    def __reduce__(self):
        return TornRead, (self.detail,)


class SlotRecycled(ReactiveContractError):
    """A requested (pinned) revision was overwritten by a newer frame (3.5 ``layer_slot_recycled``)."""

    def __init__(self, message):
        super().__init__('layer_slot_recycled', message)


class RevisionUnavailable(ReactiveContractError):
    def __init__(self, message):
        super().__init__('revision_unavailable', message)


def _require(ok, code, message):
    if not ok:
        raise ReactiveContractError(code, message)


def _is_int(value, minimum=0):
    return type(value) is int and value >= minimum


def _is_real(value):
    return type(value) in (int, float) and math.isfinite(value)


def _is_nonneg(value):
    return _is_real(value) and value >= 0


def _digest(value, length=64):
    return type(value) is str and len(value) == length and _HEX.match(value) is not None


def _unit3(value):
    """``value`` as a finite float64 unit 3-vector (norm within UNIT_TOL of 1), or None."""
    if not (isinstance(value, (list, tuple)) and len(value) == 3 and all(_is_real(v) for v in value)):
        return None
    vector = np.asarray(value, dtype=np.float64)
    return vector if abs(float(np.linalg.norm(vector)) - 1.) <= UNIT_TOL else None


def _setup_real(value):
    if isinstance(value, np.generic):
        value = value.item()
    return float(value) if _is_real(value) else None


def _text(value):
    return type(value) is str and bool(value)


def source_id_for(rgb_index):
    """The stream source id of the rgb_index-th RGB packet, identical to policy/joint.py."""
    return 'stream:%06d' % rgb_index


def make_stream_instance_id(pid, start_monotonic_s):
    """Stream instance identity: child pid plus its start on the host monotonic clock (3.4)."""
    _require(_is_int(pid, 1) and _is_real(start_monotonic_s), 'instance', 'pid and start time required')
    return 'reactive-depth:%d:%.9f' % (pid, start_monotonic_s)


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def canonical_json(value):
    """Canonical JSON bytes (sorted keys, compact, no NaN), as perception/current_pose uses."""
    return json.dumps(_plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def encode_message(record):
    """One JSON line of the host -> child FIFO (lossless; numpy values become lists)."""
    return canonical_json(record) + b'\n'


def decode_message(line, max_bytes=1 << 22):
    _require(isinstance(line, (bytes, bytearray)) and 0 < len(line) <= max_bytes, 'schema', 'message size')
    try:
        value = json.loads(bytes(line))
    except ValueError as error:
        raise ReactiveContractError('schema', 'message is not JSON: %s' % error) from None
    _require(isinstance(value, dict) and type(value.get('schema')) is str, 'schema', 'message without schema')
    return value


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.ndarray):
        out = np.array(value, copy=True)
        out.flags.writeable = False
        return out
    return value


def _readonly(array):
    out = np.array(array, copy=True)
    out.flags.writeable = False
    return out


def _real_matrix(value, shape, code, name):
    rows, cols = shape
    _require(isinstance(value, (list, tuple)) and len(value) == rows
             and all(isinstance(r, (list, tuple)) and len(r) == cols and all(_is_real(x) for x in r) for r in value),
             code, '%s must be a %d x %d list of finite reals' % (name, rows, cols))
    return np.asarray(value, dtype=np.float64)


def proper_se3(value, *, code='pose', orth_tol=1e-6, row_tol=0.):
    """A finite 4 x 4 proper rigid transform (R^T R = I, det R = +1, last row [0, 0, 0, 1])."""
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ReactiveContractError(code, 'pose is not numeric') from None
    _require(matrix.shape == (4, 4) and np.isfinite(matrix).all(), code, 'pose must be a finite 4 x 4 matrix')
    _require(float(np.abs(matrix[3] - (0., 0., 0., 1.)).max()) <= row_tol, code, 'pose homogeneous row is not [0,0,0,1]')
    rotation = matrix[:3, :3]
    _require(float(np.abs(rotation.T @ rotation - np.eye(3)).max()) <= orth_tol
             and abs(float(np.linalg.det(rotation)) - 1.) <= orth_tol, code, 'pose rotation is not proper SO(3)')
    return matrix


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------
# Model identity and the setup receipt (3.4 model group; 3.7 "model identity equals the setup receipt")
# ---------------------------------------------------------------------------------------------

def model_identity(report, *, mono_priors_sha256, reconstruct_sha256):
    """The frame-header model group from ``MoGePrior.report()`` plus the two source file hashes."""
    _require(isinstance(report, Mapping), 'model', 'MoGePrior report must be a mapping')
    identity = dict(checkpoint_sha256=report.get('checkpoint_sha256'), source_commit=report.get('source_commit'),
                    source_manifest_sha256=report.get('source_manifest_sha256'), num_tokens=report.get('num_tokens'),
                    precision=report.get('precision'), mono_priors_sha256=mono_priors_sha256,
                    reconstruct_sha256=reconstruct_sha256)
    return validate_model_identity(identity)


def validate_model_identity(identity):
    _require(isinstance(identity, Mapping) and set(identity) == set(MODEL_IDENTITY_FIELDS), 'model',
             'model identity fields differ from the contract')
    _require(_digest(identity['checkpoint_sha256']) and _digest(identity['source_manifest_sha256'])
             and _digest(identity['mono_priors_sha256']) and _digest(identity['reconstruct_sha256'])
             and (_digest(identity['source_commit'], 40) or _digest(identity['source_commit'])), 'model',
             'model identity hashes must be lowercase hex digests')
    _require(_is_int(identity['num_tokens'], 1200) and identity['num_tokens'] <= 3600
             and identity['precision'] in ('bf16', 'fp32'), 'model', 'model tokens/precision outside MoGePrior limits')
    return {k: identity[k] for k in MODEL_IDENTITY_FIELDS}


def check_model_sources(identity, manifest):
    """Match the identity's source hashes against abi312_v1/manifest.json local_sources (read-only)."""
    identity = validate_model_identity(identity)
    sources = manifest.get('local_sources') if isinstance(manifest, Mapping) else None
    _require(isinstance(sources, Mapping), 'model', 'manifest without local_sources')
    for key, path in MODEL_SOURCE_FILES.items():
        _require(sources.get(path) == identity[key], 'model', '%s does not match the ABI manifest pin' % path)
    return identity


def load_manifest(path):
    with open(path, 'rb') as stream:
        value = json.loads(stream.read())
    _require(isinstance(value, dict), 'model', 'manifest must be a JSON object')
    return value


def _scale_setup(lower_bound_sigmas, grid_convention, raw_conservative_factor, code):
    """The declared scale settings of a setup: (k >= 0, grid convention or None = undeclared, factor in (0, 1])."""
    k, factor = _setup_real(lower_bound_sigmas), _setup_real(raw_conservative_factor)
    _require(k is not None and k >= 0, code, 'lower_bound_sigmas k must be finite and >= 0')
    _require(grid_convention is None or grid_convention in GRID_CONVENTIONS, code,
             'grid convention must be one of %s (or None: undeclared)' % (GRID_CONVENTIONS,))
    _require(factor is not None and 0 < factor <= 1, code, 'raw conservative factor must be in (0, 1]')
    return k, grid_convention, factor


def make_setup_identity(*, stream_instance_id, model_identity, fallback_model_identities=(),
                        lower_bound_sigmas=LOWER_BOUND_SIGMAS, grid_convention=None,
                        raw_conservative_factor=RAW_CONSERVATIVE_FACTOR):
    """The subset of the child's setup receipt every consumer validates frames against.

    ``fallback_model_identities`` declares, at setup, the identities of the section 1 ladder
    (for example 1200 tokens) that frames may carry; anything else is a changed model. The scale
    declarations (C3): ``lower_bound_sigmas`` k of every frame (2 in L1; 0 only for the declared "no s_lo"
    ablation), ``grid_convention`` of the s3 / chain fits (the child's configured one; None leaves it
    undeclared, which only first-pass recipes do) and ``raw_conservative_factor`` (the depth factor of
    ``unscaled`` and ``raw_conservative_v1`` frames)."""
    _require(_text(stream_instance_id), 'instance', 'stream instance id required')
    k, grid, factor = _scale_setup(lower_bound_sigmas, grid_convention, raw_conservative_factor, 'setup')
    return dict(schema=SETUP_IDENTITY_SCHEMA, stream_instance_id=stream_instance_id,
                model_identity=validate_model_identity(model_identity),
                fallback_model_identities=[validate_model_identity(m) for m in fallback_model_identities],
                lower_bound_sigmas=k, grid_convention=grid, raw_conservative_factor=factor)


@dataclasses.dataclass(frozen=True)
class ReactiveExpectation:
    """What a consumer knows independently of the ring: episode, instance, clock and setup receipt
    (model identity and the scale declarations of ``make_setup_identity``)."""
    episode_id: str
    stream_instance_id: str
    epoch_monotonic_s: float
    model_identity: Mapping
    prepared_intrinsics: tuple
    prepared_size: tuple = PREPARED_SIZE
    fallback_model_identities: tuple = ()
    lower_bound_sigmas: float = LOWER_BOUND_SIGMAS
    grid_convention: object = None
    raw_conservative_factor: float = RAW_CONSERVATIVE_FACTOR

    def __post_init__(self):
        _require(_text(self.episode_id) and _text(self.stream_instance_id), 'expectation', 'episode/instance')
        _require(_is_real(self.epoch_monotonic_s), 'expectation', 'epoch must be finite')
        object.__setattr__(self, 'model_identity', MappingProxyType(validate_model_identity(self.model_identity)))
        object.__setattr__(self, 'fallback_model_identities', tuple(
            MappingProxyType(validate_model_identity(m)) for m in self.fallback_model_identities))
        k = tuple(float(v) for v in self.prepared_intrinsics)
        _require(len(k) == 4 and all(math.isfinite(v) and v > 0 for v in k), 'expectation', 'prepared intrinsics')
        object.__setattr__(self, 'prepared_intrinsics', k)
        size = tuple(self.prepared_size)
        _require(len(size) == 2 and all(_is_int(v, 2) for v in size), 'expectation', 'prepared size')
        object.__setattr__(self, 'prepared_size', size)
        sigmas, grid, factor = _scale_setup(self.lower_bound_sigmas, self.grid_convention,
                                            self.raw_conservative_factor, 'expectation')
        object.__setattr__(self, 'lower_bound_sigmas', sigmas)
        object.__setattr__(self, 'raw_conservative_factor', factor)

    @property
    def grid_declared(self):
        """False for a first-pass setup without a grid declaration (any convention then passes)."""
        return self.grid_convention is not None


_SETUP_V1_KEYS = frozenset(('schema', 'stream_instance_id', 'model_identity', 'fallback_model_identities'))
_SETUP_KEYS = _SETUP_V1_KEYS | {'lower_bound_sigmas', 'grid_convention', 'raw_conservative_factor'}


def expectation_from_setup(setup, *, episode_id, epoch_monotonic_s, prepared_intrinsics, prepared_size=PREPARED_SIZE):
    """The consumer expectation from a setup identity (v2; a first-pass v1 identity reads with k 2, the grid
    undeclared and factor 0.85, see the module notes)."""
    v2 = isinstance(setup, Mapping) and setup.get('schema') == SETUP_IDENTITY_SCHEMA and set(setup) == _SETUP_KEYS
    v1 = isinstance(setup, Mapping) and setup.get('schema') == SETUP_IDENTITY_SCHEMA_V1 and set(setup) == _SETUP_V1_KEYS
    _require(v1 or v2, 'expectation', 'setup identity schema')
    scale = {} if v1 else dict(lower_bound_sigmas=setup['lower_bound_sigmas'], grid_convention=setup['grid_convention'],
                               raw_conservative_factor=setup['raw_conservative_factor'])
    return ReactiveExpectation(episode_id=episode_id, stream_instance_id=setup['stream_instance_id'],
                               epoch_monotonic_s=epoch_monotonic_s, model_identity=setup['model_identity'],
                               prepared_intrinsics=tuple(prepared_intrinsics), prepared_size=tuple(prepared_size),
                               fallback_model_identities=tuple(setup['fallback_model_identities']), **scale)


def prepared_intrinsics(intrinsics_px, *, image_size=(640, 480), prepared_size=PREPARED_SIZE):
    """fx/cx scale by prepared/image width, fy/cy by prepared/image height (anisotropic; reconstruct.py)."""
    fx, fy, cx, cy = (float(v) for v in intrinsics_px)
    sx, sy = prepared_size[0] / image_size[0], prepared_size[1] / image_size[1]
    return (fx * sx, fy * sy, cx * sx, cy * sy)


# ---------------------------------------------------------------------------------------------
# 3.1 Offer record (host -> child, one per sensor packet, FIFO)
# ---------------------------------------------------------------------------------------------

def _count(value):
    if not value:
        return 0
    try:
        return len(value)
    except TypeError:
        return 1


def make_offer_record(packet, *, episode_id, rgb_index, host_ack_monotonic_s):
    """Build the offer from a joint sensor wire packet (policy/joint.py fields) without copying arrays.

    Privileged observation content never reaches the child: only presence flags and counts of
    pose / depth path / task / stream frames / action candidates are carried, so the child can
    repeat the joint.py assertions. Never raises for a mapping packet; malformed packets produce a
    record the child rejects."""
    obs = packet.get('observation') if isinstance(packet, Mapping) else None
    obs = obs if isinstance(obs, Mapping) else {}
    get = packet.get if isinstance(packet, Mapping) else (lambda key, default=None: default)
    rgb_ref = get('rgb_ref')
    privileges = dict(
        observation_fields=sorted(str(k) for k in obs), pose_present=obs.get('pose') is not None,
        depth_path_present=obs.get('depth_path') is not None, task_present=obs.get('task') is not None,
        stream_frame_count=_count(obs.get('stream_frames')), action_candidate_count=_count(obs.get('action_candidates')),
        observation_time_s=obs.get('time'), step=obs.get('step'), rgb_path=obs.get('rgb_path'),
        intrinsics=obs.get('intrinsics'), imu_calibration=obs.get('imu_calibration'))
    return dict(schema=OFFER_SCHEMA, episode_id=episode_id, packet_id=get('packet_id'), sequence=get('sequence'),
                source_id=source_id_for(rgb_index) if rgb_ref and type(rgb_index) is int else None,
                measurement_time_s=get('measurement_time_s'), availability_monotonic_s=get('availability_monotonic_s'),
                host_ack_monotonic_s=host_ack_monotonic_s, calibration_id=get('calibration_id'), rgb_ref=rgb_ref,
                imu_ref=get('imu_ref'), controller_anchor_id=get('controller_anchor_id'),
                motion_generation=get('motion_generation'), imu_samples=obs.get('imu_samples'), privileges=privileges)


@dataclasses.dataclass(frozen=True)
class AcceptedOffer:
    sequence: int
    source_id: object           # 'stream:%06d' or None for a packet without RGB
    measurement_time_s: float
    availability_monotonic_s: float
    host_ack_monotonic_s: float
    received_monotonic_s: float
    rgb_ref: str
    controller_anchor_id: str
    motion_generation: int
    new_imu: np.ndarray         # (n, 7) rows appended to the lossless episode IMU log
    imu_end_s: object           # newest IMU row time after this packet, None before any row


class OfferValidator:
    """Child-side repetition of policy/joint.py ``_validate_sensor`` (l.276-340) on each offer.

    Checks: exact fields; episode; sequence continuity; measurement non-decreasing; packet id;
    fresh anchor; known calibration id; causal availability epoch + t <= availability <= ack <=
    received < deadline; observation privileges (no pose, no depth path, task None, no stream
    frames or action candidates, observation time = measurement, intrinsics and IMU calibration
    unchanged, rgb_path = rgb_ref); IMU finite N x 7 on the 100 Hz grid, ordered, available
    ((tick + 1) / 100 <= t), continuous from tick 0, immutable overlaps; RGB absolute, existing,
    source id = joint.py numbering, strictly increasing time. State changes only on success."""

    def __init__(self, *, episode_id, epoch_monotonic_s, deadline_monotonic_s, calibration_ids, camera_intrinsics,
                 initial_calibration, max_duration_s, rgb_timing_policy=None, check_rgb_exists=True):
        _require(_text(episode_id) and _is_real(epoch_monotonic_s) and _is_real(deadline_monotonic_s)
                 and deadline_monotonic_s > epoch_monotonic_s and _is_real(max_duration_s) and max_duration_s > 0,
                 'offer', 'offer validator context')
        _require(isinstance(initial_calibration, Mapping) and 'intrinsics_px' in initial_calibration, 'offer',
                 'initial calibration with intrinsics_px required')
        self.episode_id, self.epoch, self.deadline = episode_id, float(epoch_monotonic_s), float(deadline_monotonic_s)
        self.calibration_ids = frozenset(calibration_ids)
        self.camera_intrinsics = copy.deepcopy(dict(camera_intrinsics))
        imu = copy.deepcopy(dict(initial_calibration))
        imu.pop('intrinsics_px')
        self.imu_calibration = imu
        self.max_rows = int(max_duration_s * IMU_RATE_HZ)
        self.rgb_timing_policy, self.check_rgb_exists = rgb_timing_policy, check_rgb_exists
        self.last_sequence, self.last_measurement, self.last_tick = -1, -math.inf, -1
        self.rows = []
        self.anchor_ids = set()
        self.rgb_count, self.last_rgb_time = 0, None

    def validate(self, record, *, received_monotonic_s):
        _require(isinstance(record, Mapping) and set(record) == OFFER_FIELDS and record['schema'] == OFFER_SCHEMA,
                 'offer', 'offer wire fields differ from the contract')
        _require(record['episode_id'] == self.episode_id, 'episode', 'offer from another episode')
        seq, t = record['sequence'], record['measurement_time_s']
        _require(_is_int(seq) and seq == self.last_sequence + 1, 'offer', 'missing or regressed sensor sequence')
        _require(_is_nonneg(t) and t >= self.last_measurement, 'offer', 'regressed measurement time')
        _require(record['packet_id'] == '%s:sensor:%d' % (self.episode_id, seq), 'offer', 'packet identity')
        anchor = record['controller_anchor_id']
        _require(_text(anchor) and anchor not in self.anchor_ids, 'offer', 'missing or reused controller anchor')
        _require(record['calibration_id'] in self.calibration_ids and type(record['imu_ref']) is str
                 and _is_int(record['motion_generation']), 'offer', 'calibration id / imu ref / motion generation')
        available, ack = record['availability_monotonic_s'], record['host_ack_monotonic_s']
        _require(_is_real(available) and _is_real(ack) and _is_real(received_monotonic_s)
                 and self.epoch + t <= available <= ack <= received_monotonic_s < self.deadline, 'clock',
                 'offer availability/ack/receipt is noncausal or past the deadline')
        self._privileges(record)
        additions, last_tick = self._imu(record['imu_samples'], t)
        rgb = record['rgb_ref']
        _require(type(rgb) is str, 'offer', 'rgb_ref must be a string')
        if rgb:
            path = Path(rgb)
            _require(path.is_absolute() and (not self.check_rgb_exists or path.is_file()), 'offer',
                     'RGB must be an existing absolute file')
            _require(record['source_id'] == source_id_for(self.rgb_count), 'offer',
                     'source id differs from the joint.py numbering')
            _require(self.last_rgb_time is None or t > self.last_rgb_time, 'offer', 'RGB timestamp reused or regressed')
            if self.rgb_timing_policy == 'uniform_10hz_v1':
                _require(abs(t * 10 - round(t * 10)) <= 1e-7, 'offer', 'RGB is off the frozen 10 Hz grid')
        else:
            _require(record['source_id'] is None, 'offer', 'source id without RGB')
        # Commit state only after every check passed.
        self.rows.extend(additions)
        self.last_tick = last_tick
        self.last_sequence, self.last_measurement = seq, t
        self.anchor_ids.add(anchor)
        if rgb:
            self.rgb_count += 1
            self.last_rgb_time = t
        new = np.asarray(additions, dtype=np.float64).reshape(-1, 7)
        new.flags.writeable = False
        return AcceptedOffer(sequence=seq, source_id=record['source_id'], measurement_time_s=t,
                             availability_monotonic_s=available, host_ack_monotonic_s=ack,
                             received_monotonic_s=received_monotonic_s, rgb_ref=rgb, controller_anchor_id=anchor,
                             motion_generation=record['motion_generation'], new_imu=new,
                             imu_end_s=self.last_tick / IMU_RATE_HZ if self.last_tick >= 0 else None)

    def _privileges(self, record):
        p = record['privileges']
        _require(isinstance(p, Mapping) and set(p) == PRIVILEGE_FIELDS, 'privilege', 'privilege fields missing')
        _require(isinstance(p['observation_fields'], list) and set(p['observation_fields']) == OBS_FIELDS
                 and len(p['observation_fields']) == len(OBS_FIELDS), 'privilege', 'observation fields differ')
        _require(p['pose_present'] is False, 'privilege', 'observation carries a pose')
        _require(p['depth_path_present'] is False, 'privilege', 'observation carries a depth path')
        _require(p['task_present'] is False, 'privilege', 'observation carries a task')
        _require(p['stream_frame_count'] == 0 and p['action_candidate_count'] == 0, 'privilege',
                 'observation carries stream frames or action candidates')
        _require(type(p['observation_time_s']) in (int, float) and p['observation_time_s'] == record['measurement_time_s'],
                 'privilege', 'observation time differs from the measurement time')
        _require(same_calibration(p['intrinsics'], self.camera_intrinsics)
                 and same_calibration(p['imu_calibration'], self.imu_calibration),
                 'privilege', 'calibration or intrinsics changed')
        _require((p['rgb_path'] or '') == record['rgb_ref'], 'privilege', 'observation rgb_path differs from rgb_ref')
        _require(_is_int(p['step']), 'privilege', 'observation step must be an integer >= 0')

    def _imu(self, samples, t):
        if samples is None or (isinstance(samples, (list, tuple)) and not samples):
            rows = np.empty((0, 7), dtype=np.float64)
        else:
            try:
                rows = np.asarray(samples, dtype=np.float64)
            except (TypeError, ValueError):
                raise ReactiveContractError('imu', 'IMU must be numeric N x 7') from None
            if not rows.size:
                rows = np.empty((0, 7), dtype=np.float64)
        _require(rows.ndim == 2 and rows.shape[1] == 7 and np.isfinite(rows).all(), 'imu', 'IMU must be finite N x 7')
        previous, additions, last_tick = -1., [], self.last_tick
        for row in rows:
            stamp = float(row[0])
            tick = round(stamp * IMU_RATE_HZ)
            _require(stamp > previous and tick >= 0 and abs(stamp - tick / IMU_RATE_HZ) <= 1e-10, 'imu',
                     'IMU unordered or off the 100 Hz grid')
            _require((tick + 1) / IMU_RATE_HZ <= t + 1e-9, 'imu', 'IMU row beyond the availability rule (t - 0.01)')
            previous = stamp
            if tick <= self.last_tick:
                _require(np.array_equal(row, self.rows[tick]), 'imu', 'conflicting immutable IMU overlap')
            else:
                _require(tick == self.last_tick + len(additions) + 1, 'imu', 'missing continuous IMU sample')
                additions.append(row.copy())
                last_tick = tick
        _require(len(self.rows) + len(additions) <= self.max_rows, 'imu', 'episode IMU inventory bound exceeded')
        return additions, last_tick


# ---------------------------------------------------------------------------------------------
# 3.2 Commit reference (sent after publication_sink succeeds) and its re-validation hooks
# ---------------------------------------------------------------------------------------------

def make_commit_reference(reference, commit, *, episode_id, host_forwarded_monotonic_s):
    """``reference`` is the native frontend commit reference {path, sha256, commit_revision};
    ``commit`` the authenticated commit record (or a mapping with its source fields)."""
    return dict(schema=COMMIT_REF_SCHEMA, episode_id=episode_id, path=str(reference['path']),
                sha256=reference['sha256'], commit_revision=reference['commit_revision'],
                source_id=commit['source_id'], source_index=commit['source_index'],
                source_time_s=commit['source_time_s'], estimator_gauge_generation=commit['estimator_gauge_generation'],
                host_forwarded_monotonic_s=host_forwarded_monotonic_s)


def validate_commit_reference(ref, *, episode_id, epoch_monotonic_s, received_monotonic_s=None):
    _require(isinstance(ref, Mapping) and set(ref) == COMMIT_REF_FIELDS and ref['schema'] == COMMIT_REF_SCHEMA,
             'commit', 'commit reference fields differ from the contract')
    _require(ref['episode_id'] == episode_id, 'episode', 'commit reference from another episode')
    _require(type(ref['path']) is str and Path(ref['path']).is_absolute() and _digest(ref['sha256'])
             and _is_int(ref['commit_revision'], 1) and type(ref['source_id']) is str
             and _SOURCE_ID.match(ref['source_id']) is not None and _is_int(ref['source_index'])
             and _is_nonneg(ref['source_time_s']) and _is_int(ref['estimator_gauge_generation']), 'commit',
             'commit reference field types')
    forwarded = ref['host_forwarded_monotonic_s']
    _require(_is_real(forwarded) and epoch_monotonic_s + ref['source_time_s'] <= forwarded
             and (received_monotonic_s is None or forwarded <= received_monotonic_s), 'clock',
             'commit forwarded before its source or after its receipt')
    return ref


def _float32_exact(array):
    return bool(np.array_equal(array, array.astype(np.float32).astype(np.float64)))


def validate_commit_record(record, ref, *, episode_id, epoch_monotonic_s, calibration_sha256=None):
    """Record fields of a frontend pose commit (native_inertial_base.frontend_pose_record l.143-196
    and current_pose ``_frontend_commit``): producer identity, revision/slot, causal clocks, a proper
    float32 T_world_camera, finite float32 velocity and biases, finite non-zero gravity, IMU end."""
    c = record
    fields = set(c) if isinstance(c, Mapping) else set()
    early = isinstance(c, Mapping) and c.get('boundary') == FRONTEND_BOUNDARIES[1]
    allowed = ((FRONTEND_COMMIT_FIELDS | {'local_observation', 'phase_receipt'},) if early
               else (FRONTEND_COMMIT_FIELDS, FRONTEND_COMMIT_FIELDS | {'local_observation'}))
    _require(fields in allowed, 'commit', 'frontend commit fields differ from the contract')
    _require(c['schema'] == FRONTEND_COMMIT_SCHEMA and c['policy'] == FRONTEND_COMMIT_POLICY
             and c['boundary'] in FRONTEND_BOUNDARIES and c['episode_id'] == episode_id
             and _is_int(c['native_child_pid'], 1)
             and c['estimator_instance_id'] == '%s:native:%d' % (episode_id, c['native_child_pid'])
             and c['metric_initialized'] is True and c['finite_state_status'] is True
             and c['finite_state_scope'] == 'all_retained_poses_velocities_biases'
             and c['state_storage_dtype'] == 'float32', 'commit', 'frontend commit producer/metric/finite identity')
    _require(calibration_sha256 is None or c['calibration_sha256'] == calibration_sha256, 'commit',
             'frontend commit calibration changed')
    for key, minimum in (('estimator_gauge_generation', 0), ('commit_revision', 1), ('target_joint_revision', 1),
                         ('input_source_index', 0), ('source_index', 0), ('keyframe_slot', 0),
                         ('retained_keyframe_count', 1), ('imu_count', 1), ('inertial_ba_steps', 1)):
        _require(_is_int(c[key], minimum) and c[key] <= 2 ** 31 - 1, 'commit', 'frontend commit integer ' + key)
    _require(c['keyframe_slot'] == c['retained_keyframe_count'] - 1 and c['source_index'] <= c['input_source_index'],
             'commit', 'frontend commit slot/source order')
    for key in ('commit_revision', 'source_id', 'source_index', 'source_time_s', 'estimator_gauge_generation'):
        _require(type(c[key]) is type(ref[key]) and c[key] == ref[key], 'commit', 'commit reference differs: ' + key)
    for key in ('input_time_s', 'source_time_s', 'imu_end_s', 'cpu_completed_monotonic_s'):
        _require(_is_nonneg(c[key]), 'commit', 'frontend commit finite clock ' + key)
    _require(c['source_time_s'] <= c['input_time_s'] <= c['imu_end_s'], 'commit',
             'frontend commit source/input/IMU end order (the IMU prefix brackets the input)')
    _require(epoch_monotonic_s + c['input_time_s'] <= c['cpu_completed_monotonic_s'] <= ref['host_forwarded_monotonic_s'],
             'clock', 'frontend commit completed before its input or after it was forwarded')
    _require(all(_digest(c[k]) for k in ('imu_sha256', 'calibration_sha256', 'input_rgb_sha256', 'source_rgb_sha256'))
             and type(c['input_source_id']) is str and _SOURCE_ID.match(c['input_source_id']) is not None,
             'commit', 'frontend commit digests / input source id')
    pose = proper_se3(_real_matrix(c['T_world_camera'], (4, 4), 'pose', 'T_world_camera'), code='pose',
                      orth_tol=1e-4, row_tol=1e-5)
    _require(_float32_exact(pose), 'pose', 'T_world_camera is not float32 storage')
    vectors = {}
    for key in ('velocity_world_body_m_s', 'gyro_bias_body_rad_s', 'acc_bias_body_m_s2', 'gravity_world_m_s2'):
        value = c[key]
        _require(isinstance(value, list) and len(value) == 3 and all(_is_real(v) for v in value), 'commit',
                 'frontend commit finite 3-vector ' + key)
        vectors[key] = np.asarray(value, dtype=np.float64)
        if key != 'gravity_world_m_s2':
            _require(_float32_exact(vectors[key]), 'commit', key + ' is not float32 storage')
    _require(float(np.linalg.norm(vectors['gravity_world_m_s2'])) > 0, 'commit', 'frontend commit gravity is zero')
    return pose, vectors


@dataclasses.dataclass(frozen=True)
class CommitRecord:
    ref: Mapping
    record: Mapping
    local: object                        # the sidecar hook's result, None without local_observation
    T_world_camera: np.ndarray
    velocity_world_body_m_s: np.ndarray
    gyro_bias_body_rad_s: np.ndarray
    acc_bias_body_m_s2: np.ndarray
    gravity_world_m_s2: np.ndarray

    @property
    def commit_revision(self):
        return self.ref['commit_revision']

    @property
    def host_forwarded_monotonic_s(self):
        return self.ref['host_forwarded_monotonic_s']


def frontend_local_sidecar(depth_validity_policy='strict_positive_v1'):
    """The production sidecar hook: perception/current_pose ``_frontend_local`` (imported on first
    call, never at module import). Signature: hook(record, root, context) -> frozen local operand."""
    def hook(record, root, context):
        from raum.perception.current_pose import _frontend_local
        try:
            return _frontend_local(record, root, context, depth_validity_policy)
        except ValueError as error:
            raise ReactiveContractError('commit_sidecar', str(error)) from None
    return hook


class CommitValidator:
    """Child-side re-validation of each forwarded commit (3.2). Stateful: commit revisions strictly
    increase, the native pid and calibration stay fixed within the episode.

    ``sidecar_validator`` is required and explicit: ``frontend_local_sidecar(policy)`` in production;
    a commit carrying ``local_observation`` is never accepted without it. ``require_local`` refuses
    commits without the 67 x 50 sidecar (the s3 scale anchor needs it)."""

    def __init__(self, *, episode_id, epoch_monotonic_s, commit_root, sidecar_validator, calibration_sha256=None,
                 require_local=False, max_bytes=16384):
        _require(callable(sidecar_validator), 'commit', 'an explicit sidecar validator is required')
        root = Path(commit_root)
        _require(root.is_absolute(), 'commit', 'commit root must be absolute')
        self.episode_id, self.epoch = episode_id, float(epoch_monotonic_s)
        self.root, self.sidecar_validator = root, sidecar_validator
        self.calibration_sha256, self.require_local, self.max_bytes = calibration_sha256, require_local, max_bytes
        self.last_revision, self.native_pid, self.forwarded = 0, None, {}

    def validate(self, ref, *, received_monotonic_s):
        validate_commit_reference(ref, episode_id=self.episode_id, epoch_monotonic_s=self.epoch,
                                  received_monotonic_s=received_monotonic_s)
        _require(ref['commit_revision'] > self.last_revision, 'commit', 'commit revision not strictly increasing')
        root = self.root.resolve()
        path = Path(ref['path'])
        _require(root.is_dir() and not self.root.is_symlink(), 'commit', 'commit root must be an owned directory')
        _require(path.parent == root and not path.is_symlink() and path.name == '%08d.json' % ref['commit_revision'],
                 'commit', 'commit path outside the owned root or misnamed')
        try:
            size = path.stat().st_size
            _require(0 < size <= self.max_bytes, 'commit', 'commit file size bound')
            data = path.read_bytes()
        except OSError as error:
            raise ReactiveContractError('commit', 'commit unreadable: %s' % error) from None
        _require(hashlib.sha256(data).hexdigest() == ref['sha256'], 'sha256', 'commit SHA-256 mismatch')
        try:
            record = json.loads(data)
        except ValueError:
            raise ReactiveContractError('commit', 'commit is not JSON') from None
        _require(isinstance(record, dict) and canonical_json(record) == data, 'commit', 'commit is not canonical JSON')
        pose, vectors = validate_commit_record(record, ref, episode_id=self.episode_id, epoch_monotonic_s=self.epoch,
                                               calibration_sha256=self.calibration_sha256)
        _require(self.native_pid is None or record['native_child_pid'] == self.native_pid, 'commit',
                 'native estimator process changed within the episode')
        _require(self.calibration_sha256 is None or record['calibration_sha256'] == self.calibration_sha256, 'commit',
                 'commit calibration changed')
        local = None
        if 'local_observation' in record:
            local = self.sidecar_validator(record, root, MappingProxyType({'epoch_monotonic_s': self.epoch}))
            _require(local is not None, 'commit_sidecar', 'sidecar hook returned no operand')
        else:
            _require(not self.require_local, 'commit_sidecar', 'commit without the local depth sidecar')
        self.last_revision = ref['commit_revision']
        self.native_pid = record['native_child_pid']
        if self.calibration_sha256 is None:
            self.calibration_sha256 = record['calibration_sha256']
        self.forwarded[ref['commit_revision']] = ref['host_forwarded_monotonic_s']
        return CommitRecord(ref=_freeze(ref), record=_freeze(record), local=local, T_world_camera=_readonly(pose),
                            **{k: _readonly(v) for k, v in vectors.items()})


# ---------------------------------------------------------------------------------------------
# 3.3 Plan reference and plan_ended
# ---------------------------------------------------------------------------------------------

def plan_samples_anchor_cv(current_c2w_cv, timed_world):
    """K x 4 (x, y, z, tau): the executed camera positions of ``timed_world`` (routes.py samples,
    tau = seconds since command start) expressed in the anchor's OpenCV camera frame,
    inv(current) . p. ``current`` is the planner's anchor pose estimate the waypoints were computed
    from, in the same planner frame as the samples' c2w."""
    current = proper_se3(current_c2w_cv, code='plan', orth_tol=1e-4, row_tol=1e-9)
    _require(isinstance(timed_world, (list, tuple)) and len(timed_world) >= 1, 'plan', 'timed_world required')
    positions, stamps = [], []
    for sample in timed_world:
        c2w = proper_se3(sample['c2w'], code='plan', orth_tol=1e-4, row_tol=1e-9)
        positions.append(c2w[:3, 3])
        stamps.append(float(sample['t']))
    positions = np.asarray(positions)
    local = (positions - current[:3, 3]) @ current[:3, :3]
    return np.column_stack((local, np.asarray(stamps)))


def make_plan_reference(*, episode_id, plan_id, anchor_id, reference_time_s, motion_generation, started_s,
                        current_c2w_cv, timed_world, turn_end_s=None, end_s=None):
    """Plan reference sent on command_started of a registered plan. ``started_s`` is the episode time
    of command_started; ``end_s`` and ``turn_end_s`` are tau (seconds since command start), as in
    goal_actions' motion plans. ``end_s`` defaults to the last sample's tau."""
    samples = plan_samples_anchor_cv(current_c2w_cv, timed_world)
    ref = dict(schema=PLAN_REF_SCHEMA, episode_id=episode_id, plan_id=plan_id, anchor_id=anchor_id,
               reference_time_s=reference_time_s, motion_generation=motion_generation, started_s=started_s,
               end_s=float(samples[-1, 3]) if end_s is None else end_s,
               turn_end_s=None if turn_end_s is None else float(turn_end_s), samples_anchor_cv=samples.tolist())
    validate_plan_reference(ref, episode_id=episode_id)
    return ref


@dataclasses.dataclass(frozen=True)
class PlanReference:
    plan_id: str
    anchor_id: str
    reference_time_s: float
    motion_generation: int
    started_s: float
    end_s: float
    turn_end_s: object
    samples_anchor_cv: np.ndarray


def validate_plan_reference(ref, *, episode_id):
    _require(isinstance(ref, Mapping) and set(ref) == PLAN_REF_FIELDS and ref['schema'] == PLAN_REF_SCHEMA, 'plan',
             'plan reference fields differ from the contract')
    _require(ref['episode_id'] == episode_id, 'episode', 'plan reference from another episode')
    _require(_text(ref['plan_id']) and _text(ref['anchor_id']) and _is_nonneg(ref['reference_time_s'])
             and _is_int(ref['motion_generation']) and _is_real(ref['started_s'])
             and ref['started_s'] >= ref['reference_time_s'], 'plan', 'plan identity / start before its anchor')
    samples = ref['samples_anchor_cv']
    _require(isinstance(samples, list) and len(samples) >= 1, 'plan', 'plan samples required')
    array = _real_matrix(samples, (len(samples), 4), 'plan', 'samples_anchor_cv')
    tau = array[:, 3]
    _require(tau[0] >= 0 and bool(np.all(np.diff(tau) >= 0)), 'plan', 'plan sample tau must be >= 0 and non-decreasing')
    _require(_is_nonneg(ref['end_s']), 'plan', 'plan end_s')
    _require(ref['turn_end_s'] is None or (_is_nonneg(ref['turn_end_s']) and ref['turn_end_s'] <= tau[-1] + 1e-9),
             'plan', 'plan turn_end_s outside the command')
    return PlanReference(plan_id=ref['plan_id'], anchor_id=ref['anchor_id'], reference_time_s=ref['reference_time_s'],
                         motion_generation=ref['motion_generation'], started_s=ref['started_s'], end_s=ref['end_s'],
                         turn_end_s=ref['turn_end_s'], samples_anchor_cv=_readonly(array))


def make_plan_ended(*, episode_id, plan_id, end_s, cause):
    """``end_s`` is tau. cause 'hover_hold': a hover holds the plan at its pose there (the vehicle is at
    rest; nothing beyond end_s executes); any other cause ends the plan (section 9)."""
    record = dict(schema=PLAN_ENDED_SCHEMA, episode_id=episode_id, plan_id=plan_id, end_s=end_s, cause=cause)
    return validate_plan_ended(record, episode_id=episode_id)


def validate_plan_ended(record, *, episode_id):
    _require(isinstance(record, Mapping) and set(record) == PLAN_ENDED_FIELDS and record['schema'] == PLAN_ENDED_SCHEMA,
             'plan', 'plan_ended fields differ from the contract')
    _require(record['episode_id'] == episode_id, 'episode', 'plan_ended from another episode')
    _require(_text(record['plan_id']) and _is_nonneg(record['end_s']) and record['cause'] in PLAN_END_CAUSES,
             'plan', 'plan_ended identity / end / cause')
    return dict(record)


# ---------------------------------------------------------------------------------------------
# 3.4 Frame slot: pyramid, layout, header
# ---------------------------------------------------------------------------------------------

def level_shape(level, prepared_size=PREPARED_SIZE):
    """(rows, cols) of pyramid level ``level`` (ceil halving per level)."""
    w, h = prepared_size
    for _ in range(level):
        w, h = -(-w // 2), -(-h // 2)
    return h, w


def pyramid_intrinsics(intrinsics, level):
    """[fx, fy, cx, cy] of a level whose pixel k covers prepared pixels [2^l k, 2^l (k + 1)) (block centres)."""
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    f = float(2 ** level)
    return [fx / f, fy / f, (cx + .5) / f - .5, (cy + .5) / f - .5]


def _second_smallest_2x2(depth):
    known = np.isfinite(depth) & (depth > 0)
    d = np.where(known, depth, -np.inf).astype(np.float32)   # unknown sorts as nearest
    a, b, c, e = d[0::2, 0::2], d[0::2, 1::2], d[1::2, 0::2], d[1::2, 1::2]
    # Selection network: the second smallest of {a, b, c, e} = min(max(lo1, lo2), min(hi1, hi2)).
    second = np.minimum(np.maximum(np.minimum(a, b), np.minimum(c, e)), np.minimum(np.maximum(a, b), np.maximum(c, e)))
    return np.where(np.isfinite(second), second, np.float32(0)).astype(np.float32)


def min_2x2(array):
    """Min of each 2 x 2 block; odd edges take the min of the existing children."""
    h, w = array.shape
    hh, ww = -(-h // 2) * 2, -(-w // 2) * 2
    if (hh, ww) != (h, w):
        array = np.pad(array, ((0, hh - h), (0, ww - w)), constant_values=np.inf)
    return np.minimum(np.minimum(array[0::2, 0::2], array[0::2, 1::2]),
                      np.minimum(array[1::2, 0::2], array[1::2, 1::2])).astype(np.float32)


def pack_valid(depth_l1):
    return np.packbits(depth_l1 > 0, axis=1, bitorder='big')


def unpack_valid(packed, width):
    return np.unpackbits(packed, axis=1, count=width, bitorder='big').astype(bool)


def depth_pyramid(depth, *, scale=1.0):
    """Reference pyramid of the frame slot from prepared camera-z depth (rows x cols = 400 x 536).

    Unknown (0 / non-finite) stays 0. ``scale`` (s_lo) multiplies L1 before L2-L5 are derived, so
    the stored levels satisfy L(k+1) = min_2x2(L(k)) exactly; scaling commutes with both operators."""
    depth = np.asarray(depth)
    _require(depth.ndim == 2 and depth.shape[0] % 2 == 0 and depth.shape[1] % 2 == 0, 'array',
             'prepared depth must be 2-D with even sides')
    _require(_is_real(float(scale)) and float(scale) > 0, 'scale', 'pyramid scale must be finite and > 0')
    level = _second_smallest_2x2(np.asarray(depth, dtype=np.float32))
    if float(scale) != 1.0:
        level = (level * np.float32(scale)).astype(np.float32)
    out = {'depth_l1': level}
    for k in LEVELS[1:]:
        level = min_2x2(level)
        out['depth_l%d' % k] = level
    out['valid_l1'] = pack_valid(out['depth_l1'])
    return out


def frame_array_spec(prepared_size=PREPARED_SIZE):
    spec = {'depth_l%d' % k: ('<f4', level_shape(k, prepared_size)) for k in LEVELS}
    rows, cols = level_shape(1, prepared_size)
    spec['valid_l1'] = ('|u1', (rows, -(-cols // 8)))
    return spec


def _align(n, a=64):
    return (n + a - 1) // a * a


@dataclasses.dataclass(frozen=True)
class SlotLayout:
    prepared_size: tuple
    header_capacity: int
    arrays: tuple              # ((name, dtype, shape, offset, nbytes), ...) offsets from the slot start
    slot_size: int

    def entry(self, name):
        for item in self.arrays:
            if item[0] == name:
                return item
        raise KeyError(name)


def slot_layout(prepared_size=PREPARED_SIZE, header_capacity=HEADER_CAPACITY):
    """[seq_begin u64 | header_len u32 | pad u32 | header JSON (capacity) | arrays (64-aligned) | seq_end u64]."""
    offset, arrays = _align(16 + header_capacity), []
    for name, (dtype, shape) in frame_array_spec(tuple(prepared_size)).items():
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        arrays.append((name, dtype, tuple(shape), offset, nbytes))
        offset = _align(offset + nbytes)
    return SlotLayout(tuple(prepared_size), header_capacity, tuple(arrays), _align(offset + 8))


def camera_relative_pose(*, gravity_camera_unit, sigma_R_rad, pose_revision, imu_end_s, hold_s):
    """The pose group of a pre-metric frame (``camera_relative_v1``): the frame's own camera (identity, no
    translation, sigma_v = sigma_a = 0, no base commit) with the accelerometer gravity direction in OpenCV
    camera axes; ``sigma_R_rad`` is that direction's uncertainty."""
    return dict(kind=PREMETRIC_POSE_KIND, T_odo_camera=np.eye(4).tolist(), sigma_v_m_s=0., sigma_a_m_s2=0.,
                sigma_R_rad=float(sigma_R_rad), pose_revision=int(pose_revision), base_commit_revision=None,
                imu_end_s=float(imu_end_s), hold_s=float(hold_s),
                gravity_camera_unit=[float(v) for v in gravity_camera_unit])


def declared_factor_scale(method, *, raw_conservative_factor, lower_bound_sigmas, grid_convention, guard_status,
                          sigma_stat=0., sigma_s=0., shape_margin=0., commit_revision=None, commit_source_id=None,
                          commit_host_forwarded_monotonic_s=None, n_points=0, n_cells=0, n_occluded_rejected=0):
    """The scale group of an ``unscaled`` or ``raw_conservative_v1`` frame: depth = raw MoGe x the setup
    factor (value 1, lower = factor; sigma terms are diagnostics). Only ``unscaled`` may name a commit."""
    _require(method in DECLARED_FACTOR_SCALE_METHODS, 'scale', 'not a declared-factor scale method')
    return dict(value=1.0, lower=float(raw_conservative_factor), sigma_stat=float(sigma_stat), sigma_s=float(sigma_s),
                lower_bound_sigmas=float(lower_bound_sigmas), shape_margin=float(shape_margin), method=method,
                commit_revision=commit_revision, commit_source_id=commit_source_id,
                commit_host_forwarded_monotonic_s=commit_host_forwarded_monotonic_s, n_points=int(n_points),
                n_cells=int(n_cells), n_occluded_rejected=int(n_occluded_rejected), grid_convention=grid_convention,
                guard_status=guard_status)


def make_frame_header(*, identity, clocks, model, scale, pose, prepared_intrinsics, prepared_size=PREPARED_SIZE):
    """A frame header without its array inventory. ``identity['revision']`` and
    ``clocks['published_monotonic_s']`` may be omitted: ``ReactiveRing.publish`` assigns them. ``pose`` is the
    kinded group (``kind`` odo_v1 / camera_relative_v1 plus ``gravity_camera_unit``) or the first-pass group
    (odo_v1); ``camera_relative_pose`` and ``declared_factor_scale`` build the pre-metric groups."""
    intrinsics = [float(v) for v in prepared_intrinsics]
    geometry = dict(prepared_size=list(prepared_size), depth_units=DEPTH_UNITS, camera_axes=CAMERA_AXES,
                    pixel_convention=PIXEL_CONVENTION,
                    intrinsics=dict(L0=intrinsics, **{'L%d' % k: pyramid_intrinsics(intrinsics, k) for k in LEVELS}))
    return dict(schema=FRAME_SCHEMA, identity=dict(identity), clocks=dict(clocks), model=dict(model),
                geometry=geometry, scale=dict(scale), pose=_plain(pose))


def _array_inventory(layout, arrays):
    _require(isinstance(arrays, Mapping) and set(arrays) == {a[0] for a in layout.arrays}, 'array',
             'frame arrays differ from the slot inventory')
    out, blobs = {}, []
    for name, dtype, shape, offset, nbytes in layout.arrays:
        value = arrays[name]
        _require(isinstance(value, np.ndarray) and value.dtype == np.dtype(dtype) and value.shape == shape, 'array',
                 '%s must be %s %s' % (name, dtype, shape))
        blob = memoryview(np.ascontiguousarray(value)).cast('B')
        out[name] = dict(dtype=np.dtype(dtype).str, shape=list(shape), offset=offset, nbytes=nbytes,
                         sha256=hashlib.sha256(blob).hexdigest())
        blobs.append((offset, blob))
    return out, blobs


@dataclasses.dataclass(frozen=True)
class RawFrame:
    """One consistent copy of a slot: the seqlock revision, the parsed header and the slot body."""
    revision: int
    slot: int
    header: dict
    body: bytes                 # slot bytes [8, slot_size - 8)
    layout: SlotLayout

    def array(self, name):
        _, dtype, shape, offset, nbytes = self.layout.entry(name)
        return np.frombuffer(self.body, dtype=dtype, count=int(np.prod(shape)), offset=offset - 8).reshape(shape)

    def array_bytes(self, name):
        _, _, _, offset, nbytes = self.layout.entry(name)
        return memoryview(self.body)[offset - 8:offset - 8 + nbytes]


def _body_bytes(layout, header_blob, blobs):
    body = bytearray(layout.slot_size - 16)
    struct.pack_into('<I', body, 0, len(header_blob))
    body[8:8 + len(header_blob)] = header_blob
    for offset, blob in blobs:
        body[offset - 8:offset - 8 + len(blob)] = blob
    return bytes(body)


def _finalize_header(header, layout, arrays, *, revision, published_monotonic_s):
    _require(isinstance(header, Mapping) and set(header) == FRAME_FIELDS - {'arrays'}, 'schema',
             'frame header must carry exactly the section 3.4 groups')
    final = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in header.items()}
    identity, clocks = final['identity'], final['clocks']
    _require(identity.get('revision', revision) == revision, 'revision', 'header revision differs from the ring')
    identity['revision'] = revision
    if published_monotonic_s is not None:
        _require(clocks.get('published_monotonic_s', published_monotonic_s) == published_monotonic_s, 'clock',
                 'header publication time differs')
        clocks['published_monotonic_s'] = published_monotonic_s
    final['arrays'], blobs = _array_inventory(layout, arrays)
    blob = canonical_json(final)
    _require(len(blob) <= layout.header_capacity, 'schema', 'frame header exceeds 16 KB')
    return final, blob, blobs


def frame_from_parts(header, arrays, *, revision=None, published_monotonic_s=None, prepared_size=PREPARED_SIZE):
    """A RawFrame packed exactly as a ring slot would be, without a ring (replays and tests)."""
    layout = slot_layout(prepared_size)
    revision = header['identity'].get('revision') if revision is None else revision
    _require(_is_int(revision, 1), 'revision', 'frame revision must be an integer >= 1')
    final, blob, blobs = _finalize_header(header, layout, arrays, revision=revision,
                                          published_monotonic_s=published_monotonic_s)
    return RawFrame(revision=revision, slot=-1, header=json.loads(blob), body=_body_bytes(layout, blob, blobs),
                    layout=layout)


# ---------------------------------------------------------------------------------------------
# 3.4 Seqlock ring of frame slots (+ pose overlays) on /dev/shm files or in-memory buffers
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class RingHead:
    revision: int                     # 0 = nothing published
    slot: object
    published_monotonic_s: object
    measurement_time_s: object


@dataclasses.dataclass(frozen=True)
class PublishedFrame:
    revision: int
    slot: int
    header: dict


@dataclasses.dataclass(frozen=True)
class TableHead:
    revision: int                     # 0 = no table published
    published_monotonic_s: object
    head_revision: object             # the frame head the writer had published when it wrote this table


@dataclasses.dataclass(frozen=True)
class PublishedTable:
    revision: int
    slot: int
    published_monotonic_s: float
    head_revision: int
    n_rows: int


TABLE_HEAD_SIZE = 64                                   # [seq_begin | revision | published f64 | frame head | seq_end]
_TABLE_BODY_HEADER = struct.Struct('<QQIId')           # revision, frame head, n_rows, pad, published (body offset 0)
_TABLE_STATE_OFFSET = _TABLE_BODY_HEADER.size          # body offsets (the body starts after seq_begin)
_TABLE_ROWS_OFFSET = _TABLE_STATE_OFFSET + TABLE_STATE_DTYPE.itemsize


def table_version_size(rows=TABLE_ROWS):
    """Bytes of one seqlocked table version: [seq_begin | body header | state | rows | seq_end], 64-aligned."""
    return _align(8 + _TABLE_ROWS_OFFSET + rows * TABLE_ROW_DTYPE.itemsize + 8)


class ReactiveRing:
    """Single-writer seqlock ring. The writer (child T3) owns it; readers map it read-only.

    File layout: header page (4096 B: magic, sizes, head record, identity JSON), ``n_slots`` frame
    slots, ``n_slots`` pose overlays (4096 B each) and, in version 2, the anchor/state table region:
    [table head (64 B) | ``n_tables`` table versions]. Seqlock: the writer stores seq_begin, then the
    body, then seq_end; a reader loads seq_end, copies the body, loads seq_begin, and accepts the copy
    only when both equal (otherwise torn: retried). Frame slots and table versions use their revision as
    seq value; the head pointers are written after the slot or version, so a reader never sees a head whose
    slot is incomplete. Readers take ``backoff(attempt)``, called after each torn attempt (default
    ``default_backoff``: spin, yield, short sleeps); ``torn_retries`` counts torn attempts for receipts.
    ``n_tables=0`` creates the first-pass version 1 layout (no table)."""

    MAGIC = b'RRDRING1'
    VERSION = 2
    VERSIONS = (1, 2)                 # 1: first pass, no anchor/state table
    HEADER_PAGE = 4096
    HEAD_OFFSET = 64
    IDENTITY_OFFSET = 128
    OVERLAY_SIZE = 4096
    _TABLE_KEYS = ('n_tables', 'table_rows', 'table_version_size', 'table_schema', 'table_layout_sha256')

    def __init__(self, view, *, writable, owner=None):
        self._view, self.writable, self._owner = view, writable, owner
        _require(bytes(view[:8]) == self.MAGIC, 'ring', 'not a reactive frame ring')
        version, n_slots = struct.unpack_from('<II', view, 8)
        slot_size, overlay_size, header_capacity, identity_len = struct.unpack_from('<QQQQ', view, 16)
        _require(version in self.VERSIONS and 0 < identity_len <= self.HEADER_PAGE - self.IDENTITY_OFFSET, 'ring',
                 'ring version/identity')
        identity = json.loads(bytes(view[self.IDENTITY_OFFSET:self.IDENTITY_OFFSET + identity_len]))
        _require(isinstance(identity, dict) and identity.get('schema') == RING_SCHEMA
                 and identity.get('frame_schema') == FRAME_SCHEMA and identity.get('n_slots') == n_slots
                 and identity.get('slot_size') == slot_size and identity.get('overlay_size') == overlay_size
                 and identity.get('header_capacity') == header_capacity, 'ring', 'ring identity/size mismatch')
        if version == 2:
            _require(_is_int(identity.get('n_tables'), 1) and identity.get('table_rows') == TABLE_ROWS
                     and identity.get('table_version_size') == table_version_size()
                     and identity.get('table_schema') == TABLE_SCHEMA
                     and identity.get('table_layout_sha256') == TABLE_LAYOUT_SHA256, 'ring',
                     'anchor/state table layout differs from this contract')
        else:
            _require(not any(k in identity for k in self._TABLE_KEYS), 'ring', 'version 1 ring with table keys')
        self.version = version
        self.identity = _freeze(identity)
        self.n_slots, self.bank_frames = n_slots, identity['bank_frames']
        self.n_tables = identity['n_tables'] if version == 2 else 0
        self.layout = slot_layout(tuple(identity['prepared_size']), header_capacity)
        _require(self.layout.slot_size == slot_size and overlay_size == self.OVERLAY_SIZE, 'ring', 'ring slot layout')
        _require(len(view) >= self.required_size(n_slots, tuple(identity['prepared_size']), n_tables=self.n_tables),
                 'ring', 'ring buffer too small')
        self._table_base = self.HEADER_PAGE + n_slots * (slot_size + self.OVERLAY_SIZE)
        self._table_version_size = table_version_size()
        self.torn_retries = 0
        self._head_revision = self.read_head().revision if writable else None
        self._table_revision = self.read_table_head().revision if writable and self.n_tables else 0
        self._overlay_seq, self._overlay_pose = 0, {}

    @property
    def has_table(self):
        return self.n_tables > 0

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def required_size(cls, n_slots=RING_SLOTS, prepared_size=PREPARED_SIZE, n_tables=TABLE_VERSIONS):
        table = TABLE_HEAD_SIZE + n_tables * table_version_size() if n_tables else 0
        return cls.HEADER_PAGE + n_slots * (slot_layout(prepared_size).slot_size + cls.OVERLAY_SIZE) + table

    @classmethod
    def _initialize(cls, view, *, episode_id, stream_instance_id, n_slots, bank_frames, prepared_size,
                    created_monotonic_s, n_tables):
        _require(_text(episode_id) and _text(stream_instance_id), 'ring', 'episode and instance required')
        _require(_is_int(n_slots, 2) and _is_int(bank_frames, 1) and bank_frames < n_slots, 'ring',
                 'the ring needs spare slots beyond the bank')
        _require(_is_int(n_tables) and (n_tables == 0 or n_tables >= 2), 'ring',
                 'n_tables is 0 (no anchor/state table) or >= 2')
        layout = slot_layout(tuple(prepared_size))
        size = cls.required_size(n_slots, tuple(prepared_size), n_tables=n_tables)
        _require(len(view) >= size, 'ring', 'ring buffer too small')
        _require(bytes(view[:8]) != cls.MAGIC, 'ring', 'buffer already holds a ring; create a new one per instance')
        fields = dict(
            schema=RING_SCHEMA, frame_schema=FRAME_SCHEMA, episode_id=episode_id, stream_instance_id=stream_instance_id,
            n_slots=n_slots, bank_frames=bank_frames, prepared_size=list(prepared_size), header_capacity=HEADER_CAPACITY,
            slot_size=layout.slot_size, overlay_size=cls.OVERLAY_SIZE,
            created_monotonic_s=time.monotonic() if created_monotonic_s is None else created_monotonic_s)
        if n_tables:
            fields.update(n_tables=n_tables, table_rows=TABLE_ROWS, table_version_size=table_version_size(),
                          table_schema=TABLE_SCHEMA, table_layout_sha256=TABLE_LAYOUT_SHA256)
        identity = canonical_json(fields)
        _require(len(identity) <= cls.HEADER_PAGE - cls.IDENTITY_OFFSET, 'ring', 'ring identity too large')
        view[8:size] = bytes(size - 8)
        struct.pack_into('<II', view, 8, 2 if n_tables else 1, n_slots)
        struct.pack_into('<QQQQ', view, 16, layout.slot_size, cls.OVERLAY_SIZE, HEADER_CAPACITY, len(identity))
        view[cls.IDENTITY_OFFSET:cls.IDENTITY_OFFSET + len(identity)] = identity
        view[:8] = cls.MAGIC          # magic last: a reader that sees it sees the identity

    @classmethod
    def create(cls, buffer, *, episode_id, stream_instance_id, n_slots=RING_SLOTS, bank_frames=BANK_FRAMES,
               prepared_size=PREPARED_SIZE, created_monotonic_s=None, n_tables=TABLE_VERSIONS):
        """Writer on an in-memory writable buffer (bytearray / writable memoryview)."""
        view = memoryview(buffer).cast('B')
        _require(not view.readonly, 'ring', 'writer needs a writable buffer')
        cls._initialize(view, episode_id=episode_id, stream_instance_id=stream_instance_id, n_slots=n_slots,
                        bank_frames=bank_frames, prepared_size=prepared_size, created_monotonic_s=created_monotonic_s,
                        n_tables=n_tables)
        return cls(view, writable=True)

    @classmethod
    def attach(cls, buffer):
        """Read-only reader on a buffer (shared bytearray in tests, or any mapped buffer)."""
        return cls(memoryview(buffer).cast('B').toreadonly(), writable=False)

    @classmethod
    def create_file(cls, path, *, episode_id, stream_instance_id, n_slots=RING_SLOTS, bank_frames=BANK_FRAMES,
                    prepared_size=PREPARED_SIZE, created_monotonic_s=None, n_tables=TABLE_VERSIONS):
        """Writer on a new file (e.g. /dev/shm/raum-joint-state/<episode>/reactive/ring.bin). The file is
        filled under a temporary name and renamed into place, so readers never open a half-built ring."""
        path = Path(path)
        _require(path.is_absolute() and not path.exists(), 'ring', 'ring path must be absolute and new')
        size = cls.required_size(n_slots, tuple(prepared_size), n_tables=n_tables)
        tmp = path.with_name(path.name + '.%d.tmp' % os.getpid())
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, size)
            mapping = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
            view = memoryview(mapping)
            cls._initialize(view, episode_id=episode_id, stream_instance_id=stream_instance_id, n_slots=n_slots,
                            bank_frames=bank_frames, prepared_size=prepared_size,
                            created_monotonic_s=created_monotonic_s, n_tables=n_tables)
            os.replace(tmp, path)
        except BaseException:
            os.close(fd)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return cls(view, writable=True, owner=(mapping, fd))

    @classmethod
    def open_file(cls, path):
        """Read-only mapping of an existing ring file (the goal child and the host)."""
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            mapping = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
        except BaseException:
            os.close(fd)
            raise
        return cls(memoryview(mapping), writable=False, owner=(mapping, fd))

    def close(self):
        view, self._view = self._view, None
        if view is not None:
            view.release()
        if self._owner is not None:
            mapping, fd = self._owner
            self._owner = None
            mapping.close()
            os.close(fd)

    # -- addressing -----------------------------------------------------------------------------
    def slot_of(self, revision):
        return (revision - 1) % self.n_slots

    def _slot_offset(self, slot):
        return self.HEADER_PAGE + slot * self.layout.slot_size

    def _overlay_offset(self, slot):
        return self.HEADER_PAGE + self.n_slots * self.layout.slot_size + slot * self.OVERLAY_SIZE

    # -- head record [seq_begin | revision | slot | published f64 | measurement f64 | seq_end] ------
    def read_head(self, *, max_attempts=64, backoff=None):
        v, o = self._view, self.HEAD_OFFSET
        for attempt in range(max_attempts):
            end = struct.unpack_from('<Q', v, o + 40)[0]
            body = bytes(v[o + 8:o + 40])
            begin = struct.unpack_from('<Q', v, o)[0]
            if begin != end:
                self.torn_retries += 1
                (default_backoff if backoff is None else backoff)(attempt)
                continue
            revision, slot, published, measurement = struct.unpack('<QQdd', body)
            if end == 0:
                return RingHead(0, None, None, None)
            _require(revision == end and slot == self.slot_of(revision), 'ring', 'corrupt head record')
            return RingHead(revision, slot, published, measurement)
        raise TornRead('head record stayed torn for %d attempts' % max_attempts)

    def _write_head(self, revision, slot, published, measurement):
        v, o = self._view, self.HEAD_OFFSET
        struct.pack_into('<Q', v, o, revision)
        struct.pack_into('<QQdd', v, o + 8, revision, slot, published, measurement)
        struct.pack_into('<Q', v, o + 40, revision)

    # -- writer ---------------------------------------------------------------------------------
    def _writer(self):
        _require(self.writable and self._view is not None, 'ring', 'only the live writer may publish')

    def _publish_steps(self, header, arrays, published_monotonic_s):
        """Generator of the seqlock write phases (publish runs it to the end)."""
        self._writer()
        revision = self._head_revision + 1
        identity = header.get('identity') if isinstance(header, Mapping) else None
        _require(isinstance(identity, Mapping) and identity.get('episode_id') == self.identity['episode_id']
                 and identity.get('stream_instance_id') == self.identity['stream_instance_id'], 'instance',
                 'frame identity differs from the ring identity')
        published = time.monotonic() if published_monotonic_s is None else published_monotonic_s
        final, blob, blobs = _finalize_header(header, self.layout, arrays, revision=revision,
                                              published_monotonic_s=published)
        measurement = final['identity'].get('measurement_time_s')
        _require(_is_real(measurement), 'identity', 'measurement time required')
        slot, v = self.slot_of(revision), self._view
        o, size = self._slot_offset(slot), self.layout.slot_size
        struct.pack_into('<Q', v, o, revision)                       # seq_begin
        yield 'begin'
        struct.pack_into('<I', v, o + 8, len(blob))
        v[o + 16:o + 16 + len(blob)] = blob
        for offset, data in blobs:
            v[o + offset:o + offset + len(data)] = data
        yield 'body'
        struct.pack_into('<Q', v, o + size - 8, revision)            # seq_end
        yield 'end'
        self._write_head(revision, slot, float(published), float(measurement))   # head pointer last
        self._head_revision = revision
        pose_revision = final['pose'].get('pose_revision') if isinstance(final['pose'], Mapping) else None
        self._overlay_pose[slot] = (revision, pose_revision if _is_int(pose_revision) else 0)
        yield PublishedFrame(revision, slot, json.loads(blob))

    def publish(self, header, arrays, *, published_monotonic_s=None):
        """Write the next revision (head + 1) into its slot, then the head pointer."""
        result = None
        for result in self._publish_steps(header, arrays, published_monotonic_s):
            pass
        return result

    def write_pose_overlay(self, revision, pose, *, updated_monotonic_s=None):
        """Re-posed pose of a resident frame (newer commit re-seeded the chain). Depth stays immutable."""
        self._writer()
        _require(_is_int(revision, 1) and self._head_revision - self.n_slots < revision <= self._head_revision,
                 'overlay', 'revision not resident in the ring')
        slot = self.slot_of(revision)
        previous = self._overlay_pose.get(slot)
        _require(isinstance(pose, Mapping) and _is_int(pose.get('pose_revision'), 1), 'overlay', 'pose revision')
        _require(previous is not None and previous[0] == revision and pose['pose_revision'] > previous[1], 'overlay',
                 'pose revision must be newer than the published or last overlaid pose of this frame')
        payload = canonical_json(dict(schema=POSE_OVERLAY_SCHEMA, revision=revision, pose=_plain(pose),
                                      updated_monotonic_s=time.monotonic() if updated_monotonic_s is None
                                      else updated_monotonic_s))
        _require(len(payload) <= self.OVERLAY_SIZE - 24, 'overlay', 'overlay too large')
        self._overlay_seq += 1
        seq, v, o = self._overlay_seq, self._view, self._overlay_offset(slot)
        struct.pack_into('<Q', v, o, seq)
        struct.pack_into('<I', v, o + 8, len(payload))
        v[o + 16:o + 16 + len(payload)] = payload
        struct.pack_into('<Q', v, o + self.OVERLAY_SIZE - 8, seq)
        self._overlay_pose[slot] = (revision, pose['pose_revision'])

    # -- readers --------------------------------------------------------------------------------
    def slot_holds(self, revision):
        """True while no newer write has started in ``revision``'s slot (seq_begin is stored first)."""
        _require(self._view is not None and _is_int(revision, 1), 'ring', 'ring closed or bad revision')
        return struct.unpack_from('<Q', self._view, self._slot_offset(self.slot_of(revision)))[0] == revision

    def read_frame(self, revision, *, max_attempts=64, backoff=None):
        """A consistent private copy of ``revision``. Torn copies are retried; a newer occupant raises
        SlotRecycled; an unpublished revision raises RevisionUnavailable."""
        _require(self._view is not None, 'ring', 'ring closed')
        if not _is_int(revision, 1):
            raise RevisionUnavailable('revision must be an integer >= 1')
        slot = self.slot_of(revision)
        v, o, size = self._view, self._slot_offset(slot), self.layout.slot_size
        for attempt in range(max_attempts):
            end = struct.unpack_from('<Q', v, o + size - 8)[0]
            body = bytes(v[o + 8:o + size - 8])
            begin = struct.unpack_from('<Q', v, o)[0]
            if begin != end:
                self.torn_retries += 1
                (default_backoff if backoff is None else backoff)(attempt)
                continue
            if end > revision:
                raise SlotRecycled('revision %d was overwritten by revision %d' % (revision, end))
            if end < revision:
                raise RevisionUnavailable('revision %d is not published (slot holds %d)' % (revision, end))
            length = struct.unpack_from('<I', body, 0)[0]
            _require(0 < length <= self.layout.header_capacity, 'schema', 'slot header length')
            try:
                header = json.loads(body[8:8 + length])
            except ValueError:
                raise ReactiveContractError('schema', 'slot header is not JSON') from None
            return RawFrame(revision=revision, slot=slot, header=header, body=body, layout=self.layout)
        raise TornRead('slot %d stayed torn for %d attempts' % (slot, max_attempts))

    def read_overlay(self, revision, *, max_attempts=64, backoff=None):
        """The pose overlay of ``revision``: a dict, or None when the slot has none for this revision.
        An overlay of a newer occupant raises SlotRecycled."""
        slot = self.slot_of(revision)
        v, o = self._view, self._overlay_offset(slot)
        for attempt in range(max_attempts):
            end = struct.unpack_from('<Q', v, o + self.OVERLAY_SIZE - 8)[0]
            body = bytes(v[o + 8:o + self.OVERLAY_SIZE - 8])
            begin = struct.unpack_from('<Q', v, o)[0]
            if begin != end:
                self.torn_retries += 1
                (default_backoff if backoff is None else backoff)(attempt)
                continue
            if end == 0:
                return None
            length = struct.unpack_from('<I', body, 0)[0]
            _require(0 < length <= self.OVERLAY_SIZE - 24, 'overlay', 'overlay length')
            overlay = json.loads(body[8:8 + length])
            _require(isinstance(overlay, dict) and _is_int(overlay.get('revision'), 1), 'overlay', 'overlay schema')
            if overlay['revision'] > revision:
                raise SlotRecycled('overlay of revision %d belongs to revision %d' % (revision, overlay['revision']))
            return overlay if overlay['revision'] == revision else None
        raise TornRead('overlay %d stayed torn for %d attempts' % (slot, max_attempts))

    # -- anchor/state table (version 2; review C1) ------------------------------------------------
    def _require_table(self):
        _require(self._view is not None and self.n_tables > 0, 'ring',
                 'this ring has no anchor/state table (version 1 layout)')

    def _table_slot(self, revision):
        return (revision - 1) % self.n_tables

    def _table_offset(self, slot):
        return self._table_base + TABLE_HEAD_SIZE + slot * self._table_version_size

    def read_table_head(self, *, max_attempts=64, backoff=None):
        """The newest published table revision (0: none yet), its publication time and frame head."""
        self._require_table()
        v, o = self._view, self._table_base
        for attempt in range(max_attempts):
            end = struct.unpack_from('<Q', v, o + 32)[0]
            body = bytes(v[o + 8:o + 32])
            begin = struct.unpack_from('<Q', v, o)[0]
            if begin != end:
                self.torn_retries += 1
                (default_backoff if backoff is None else backoff)(attempt)
                continue
            if end == 0:
                return TableHead(0, None, None)
            revision, published, head = struct.unpack('<QdQ', body)
            _require(revision == end, 'ring', 'corrupt table head record')
            return TableHead(revision, published, head)
        raise TornRead('table head stayed torn for %d attempts' % max_attempts)

    def _write_table_head(self, revision, published, head):
        v, o = self._view, self._table_base
        struct.pack_into('<Q', v, o, revision)
        struct.pack_into('<QdQ', v, o + 8, revision, published, head)
        struct.pack_into('<Q', v, o + 32, revision)

    def _publish_table_steps(self, rows, state, published_monotonic_s):
        """Generator of the seqlock write phases (publish_table runs it to the end)."""
        self._writer()
        self._require_table()
        rows, state = table_rows_array(rows), table_state_array(state)
        _check_table_content(rows, state)
        published = time.monotonic() if published_monotonic_s is None else published_monotonic_s
        _require(_is_real(published), 'clock', 'table publication time must be finite')
        published = float(published)
        revision = self._table_revision + 1
        body = _table_body(revision, self._head_revision, published, rows, state, self._table_version_size)
        slot = self._table_slot(revision)
        v, o, size = self._view, self._table_offset(slot), self._table_version_size
        struct.pack_into('<Q', v, o, revision)                         # seq_begin
        yield 'begin'
        v[o + 8:o + size - 8] = body
        yield 'body'
        struct.pack_into('<Q', v, o + size - 8, revision)              # seq_end
        yield 'end'
        self._write_table_head(revision, published, self._head_revision)   # head record last
        self._table_revision = revision
        yield PublishedTable(revision, slot, published, self._head_revision, len(rows))

    def publish_table(self, rows, state, *, published_monotonic_s=None):
        """T3: publish the next anchor/state table version: ``rows`` of the last <= 64 packets (oldest first;
        row mappings with TABLE_ROW_FIELDS or a TABLE_ROW_DTYPE array) and ``state`` at the newest IMU row
        (TABLE_STATE_FIELDS mapping or a (1,) TABLE_STATE_DTYPE array). Content that fails the table checks
        is refused before anything is written; the revision then stays unchanged."""
        result = None
        for result in self._publish_table_steps(rows, state, published_monotonic_s):
            pass
        return result

    def table_slot_holds(self, revision):
        """True while no newer table write has started in ``revision``'s version slot."""
        self._require_table()
        _require(_is_int(revision, 1), 'ring', 'bad table revision')
        return struct.unpack_from('<Q', self._view, self._table_offset(self._table_slot(revision)))[0] == revision

    def read_table(self, revision, *, max_attempts=64, backoff=None):
        """A consistent private copy of table ``revision`` (RawTable). A newer occupant raises SlotRecycled
        (``layer_slot_recycled``); an unpublished revision raises RevisionUnavailable."""
        self._require_table()
        if not _is_int(revision, 1):
            raise RevisionUnavailable('table revision must be an integer >= 1')
        slot = self._table_slot(revision)
        v, o, size = self._view, self._table_offset(slot), self._table_version_size
        for attempt in range(max_attempts):
            end = struct.unpack_from('<Q', v, o + size - 8)[0]
            body = bytes(v[o + 8:o + size - 8])
            begin = struct.unpack_from('<Q', v, o)[0]
            if begin != end:
                self.torn_retries += 1
                (default_backoff if backoff is None else backoff)(attempt)
                continue
            if end > revision:
                raise SlotRecycled('table revision %d was overwritten by table revision %d' % (revision, end))
            if end < revision:
                raise RevisionUnavailable('table revision %d is not published (slot holds %d)' % (revision, end))
            return RawTable(revision=revision, slot=slot, body=body)
        raise TornRead('table slot %d stayed torn for %d attempts' % (slot, max_attempts))


# ---------------------------------------------------------------------------------------------
# Anchor/state table (rerun 1, review C1): records, checks, validation
# ---------------------------------------------------------------------------------------------

_KIND_CODES = {kind: code for code, kind in enumerate(POSE_KINDS)}


def _anchor_bytes(anchor_id):
    _require(_text(anchor_id), 'table', 'anchor id must be a non-empty string')
    data = anchor_id.encode('utf-8')
    _require(len(data) <= ANCHOR_ID_BYTES and b'\x00' not in data, 'table',
             'anchor id must be at most %d UTF-8 bytes without NUL' % ANCHOR_ID_BYTES)
    return data


def table_rows_array(rows):
    """Rows as a TABLE_ROW_DTYPE array. ``rows``: a list of row mappings (TABLE_ROW_FIELDS: anchor_id = the
    packet's controller_anchor_id, sequence, measurement_time_s, kind ('odo_v1' / 'camera_relative_v1'),
    T_odo_camera, pose_revision, base_commit_revision (None for camera_relative_v1), sigma_v_m_s, sigma_a_m_s2,
    sigma_R_rad, imu_end_s, hold_s), or such an array, used as is (T3 may keep a rolling array)."""
    if isinstance(rows, np.ndarray):
        _require(rows.dtype == TABLE_ROW_DTYPE and rows.ndim == 1, 'table', 'rows must be a 1-D TABLE_ROW_DTYPE array')
        return rows
    _require(isinstance(rows, (list, tuple)) and len(rows) <= TABLE_ROWS, 'table', 'at most %d table rows' % TABLE_ROWS)
    out = np.zeros(len(rows), TABLE_ROW_DTYPE)
    for i, row in enumerate(rows):
        _require(isinstance(row, Mapping) and set(row) == TABLE_ROW_FIELDS and row['kind'] in _KIND_CODES, 'table',
                 'table row fields / kind differ from the contract')
        base = row['base_commit_revision']
        _require((base is None or _is_int(base, 1)) and _is_int(row['sequence']) and _is_int(row['pose_revision'], 1),
                 'table', 'row sequence / pose revision / base commit')
        anchor = _anchor_bytes(row['anchor_id'])
        try:
            out[i] = (anchor, row['sequence'], row['measurement_time_s'],
                      _KIND_CODES[row['kind']], np.asarray(row['T_odo_camera'], dtype=np.float64), row['pose_revision'],
                      0 if base is None else base, row['sigma_v_m_s'], row['sigma_a_m_s2'], row['sigma_R_rad'],
                      row['imu_end_s'], row['hold_s'])
        except (TypeError, ValueError) as error:
            raise ReactiveContractError('table', 'table row %d is not numeric: %s' % (i, error)) from None
    return out


def table_state_array(state):
    """The state as a (1,) TABLE_STATE_DTYPE array. ``state``: a mapping (TABLE_STATE_FIELDS: time_s of the
    state, kind, T_odo_camera, velocity_odo_m_s (None for camera_relative_v1: unknown, never zero),
    gravity_camera_unit, pose_revision, base_commit_revision (None for camera_relative_v1), sigma_v_m_s,
    sigma_a_m_s2, sigma_R_rad, imu_end_s = the newest IMU row used) or such an array."""
    if isinstance(state, np.ndarray):
        _require(state.dtype == TABLE_STATE_DTYPE and state.shape == (1,), 'table',
                 'state must be a (1,) TABLE_STATE_DTYPE array')
        return state
    _require(isinstance(state, Mapping) and set(state) == TABLE_STATE_FIELDS and state['kind'] in _KIND_CODES, 'table',
             'table state fields / kind differ from the contract')
    base, velocity = state['base_commit_revision'], state['velocity_odo_m_s']
    _require((base is None or _is_int(base, 1)) and _is_int(state['pose_revision'], 1), 'table',
             'state pose revision / base commit')
    out = np.zeros(1, TABLE_STATE_DTYPE)
    try:
        out[0] = (state['time_s'], _KIND_CODES[state['kind']], np.asarray(state['T_odo_camera'], dtype=np.float64),
                  (math.nan,) * 3 if velocity is None else np.asarray(velocity, dtype=np.float64),
                  np.asarray(state['gravity_camera_unit'], dtype=np.float64), state['pose_revision'],
                  0 if base is None else base, state['sigma_v_m_s'], state['sigma_a_m_s2'], state['sigma_R_rad'],
                  state['imu_end_s'])
    except (TypeError, ValueError) as error:
        raise ReactiveContractError('table', 'table state is not numeric: %s' % error) from None
    return out


def _imu_rule(imu_end, t, hold):
    """Vectorised 4.1 availability rule: imu_end on the 100 Hz grid, (tick + 1) / 100 <= t, hold = t - imu_end
    and hold <= 0.02 s."""
    tick = np.round(imu_end * IMU_RATE_HZ)
    return bool(np.all(np.isfinite(imu_end) & (imu_end >= 0) & (np.abs(imu_end - tick / IMU_RATE_HZ) <= 1e-10)
                       & ((tick + 1) / IMU_RATE_HZ <= t + 1e-9) & (np.abs(hold - (t - imu_end)) <= 1e-9)
                       & (hold <= MAX_HOLD_S + 1e-9)))


def _rotations_proper(R):
    if not len(R):
        return True
    orth = np.abs(np.matmul(np.swapaxes(R, 1, 2), R) - np.eye(3)).max()
    return bool(orth <= 1e-6) and bool(np.all(np.abs(np.linalg.det(R) - 1.) <= 1e-6))


def _check_table_content(rows, state):
    """Vectorised content checks shared by the writer (refuse before writing) and every reader. Returns the
    decoded anchor ids."""
    _require(rows.dtype == TABLE_ROW_DTYPE and rows.ndim == 1 and len(rows) <= TABLE_ROWS, 'table',
             'table rows: dtype / count')
    kind, seq, t = rows['kind'], rows['sequence'], rows['measurement_time_s']
    T, base = rows['T_odo_camera'], rows['base_commit_revision']
    sv, sa, sr = rows['sigma_v_m_s'], rows['sigma_a_m_s2'], rows['sigma_R_rad']
    _require(bool(np.all(kind < len(POSE_KINDS))), 'table', 'row pose kind')
    _require(not len(rows) or (seq[0] >= 0 and bool(np.all(np.diff(seq) > 0))), 'table',
             'row sequences must strictly increase (one row per packet, oldest first)')
    _require(bool(np.all(np.isfinite(t) & (t >= 0))) and bool(np.all(np.diff(t) >= 0)), 'table',
             'row measurement times must be finite, >= 0 and non-decreasing')
    _require(bool(np.all(rows['pose_revision'] >= 1)), 'table', 'row pose revisions must be >= 1')
    _require(bool(np.all(np.isfinite(sv) & np.isfinite(sa) & np.isfinite(sr) & (sv >= 0) & (sa >= 0) & (sr >= 0))),
             'sigma', 'row sigma terms must be finite and >= 0')
    _require(bool(np.all(np.isfinite(T))) and bool(np.all(T[:, 3] == (0., 0., 0., 1.))), 'pose',
             'row T_odo_camera must be finite with the homogeneous row [0, 0, 0, 1]')
    metric = kind == 0
    _require(_rotations_proper(T[metric, :3, :3]) and bool(np.all(base[metric] >= 1)), 'pose',
             'odo_v1 rows need a proper SO(3) rotation and their base commit')
    relative = ~metric
    _require(bool(np.all(T[relative] == _EYE4)) and bool(np.all(base[relative] == 0))
             and bool(np.all(sv[relative] == 0)) and bool(np.all(sa[relative] == 0)), 'pose',
             'camera_relative_v1 rows: identity pose, no commit, no translation model')
    _require(_imu_rule(rows['imu_end_s'], t, rows['hold_s']), 'imu_availability',
             'row poses must obey the IMU availability rule (t - 0.01, hold <= 0.02 s)')
    try:
        ids = tuple(value.decode('utf-8') for value in rows['anchor_id'].tolist())
    except UnicodeDecodeError:
        raise ReactiveContractError('table', 'anchor ids must be UTF-8') from None
    _require(all(ids) and all('\x00' not in i for i in ids) and len(set(ids)) == len(ids), 'table',
             'anchor ids must be non-empty and unique')
    # State at the newest IMU row.
    _require(state.dtype == TABLE_STATE_DTYPE and state.shape == (1,), 'table', 'state: dtype / shape')
    s = state[0]
    s_kind = int(s['kind'])
    _require(s_kind < len(POSE_KINDS), 'table', 'state pose kind')
    sT, velocity, gravity = state['T_odo_camera'][0], state['velocity_odo_m_s'][0], state['gravity_camera_unit'][0]
    sigmas = np.array([s['sigma_v_m_s'], s['sigma_a_m_s2'], s['sigma_R_rad']])
    _require(bool(np.all(np.isfinite(sigmas) & (sigmas >= 0))), 'sigma', 'state sigma terms must be finite and >= 0')
    _require(int(s['pose_revision']) >= 1 and bool(np.all(np.isfinite(sT))) and bool(np.all(sT[3] == (0., 0., 0., 1.))),
             'pose', 'state pose revision / finite T_odo_camera')
    if s_kind == 0:
        _require(_rotations_proper(sT[None, :3, :3]) and bool(np.all(np.isfinite(velocity)))
                 and int(s['base_commit_revision']) >= 1, 'pose',
                 'odo_v1 state: proper SE(3), finite velocity, base commit')
    else:
        _require(bool(np.all(sT == _EYE4)) and bool(np.all(np.isnan(velocity))) and int(s['base_commit_revision']) == 0
                 and float(s['sigma_v_m_s']) == 0 and float(s['sigma_a_m_s2']) == 0, 'pose',
                 'camera_relative_v1 state: identity, velocity unknown (NaN), no commit, no translation model')
    _require(bool(np.all(np.isfinite(gravity))) and abs(float(np.linalg.norm(gravity)) - 1.) <= UNIT_TOL, 'pose',
             'state gravity_camera_unit must be a finite unit 3-vector')
    end, time_s = float(s['imu_end_s']), float(s['time_s'])
    _require(math.isfinite(end) and end >= 0 and abs(end - round(end * IMU_RATE_HZ) / IMU_RATE_HZ) <= 1e-10
             and math.isfinite(time_s) and -1e-9 <= time_s - end <= MAX_HOLD_S + 1e-9
             and (not len(rows) or end >= float(rows['imu_end_s'].max()) - 1e-12), 'imu_availability',
             'state: IMU end on the 100 Hz grid, the newest row of the table, time within 0.02 s of it')
    return ids


def _table_body(revision, head_revision, published, rows, state, version_size):
    body = bytearray(version_size - 16)
    _TABLE_BODY_HEADER.pack_into(body, 0, revision, head_revision, len(rows), 0, published)
    body[_TABLE_STATE_OFFSET:_TABLE_ROWS_OFFSET] = state.tobytes()
    data = rows.tobytes()
    body[_TABLE_ROWS_OFFSET:_TABLE_ROWS_OFFSET + len(data)] = data
    return body


@dataclasses.dataclass(frozen=True)
class RawTable:
    """One consistent copy of a table version: its seqlock revision, slot and body bytes."""
    revision: int
    slot: int
    body: bytes


def table_from_parts(rows, state, *, revision, published_monotonic_s, head_revision=0):
    """A RawTable packed exactly as a ring version would be, without a ring (self-checks, replays and tests)."""
    rows, state = table_rows_array(rows), table_state_array(state)
    _require(_is_int(revision, 1) and _is_int(head_revision) and _is_real(published_monotonic_s), 'table',
             'table revision / frame head / publication time')
    body = _table_body(revision, head_revision, float(published_monotonic_s), rows, state, table_version_size())
    return RawTable(revision=revision, slot=-1, body=bytes(body))


@dataclasses.dataclass(frozen=True)
class TableRow:
    """The chain pose of one packet (anchor) of a validated table. Arrays are read-only."""
    anchor_id: str
    sequence: int
    measurement_time_s: float
    pose_kind: str
    T_odo_camera: np.ndarray          # identity for camera_relative_v1 (no odo pose)
    pose_revision: int
    base_commit_revision: object      # None for camera_relative_v1
    sigma_v_m_s: float
    sigma_a_m_s2: float
    sigma_R_rad: float
    imu_end_s: float
    hold_s: float

    @property
    def metric(self):
        return self.pose_kind == 'odo_v1'

    def sigma_t(self, dt_s):
        """4.3: sigma_v |dt| + sigma_a dt^2 / 2 of a frame dt_s away from this anchor."""
        dt = abs(float(dt_s))
        return self.sigma_v_m_s * dt + 0.5 * self.sigma_a_m_s2 * dt * dt


@dataclasses.dataclass(frozen=True)
class TableState:
    """The chain state at the newest IMU row of a validated table (the body "now" of that table)."""
    time_s: float
    pose_kind: str
    T_odo_camera: np.ndarray
    velocity_odo_m_s: object          # read-only (3,), None for camera_relative_v1 (unknown)
    gravity_camera_unit: np.ndarray
    pose_revision: int
    base_commit_revision: object
    sigma_v_m_s: float
    sigma_a_m_s2: float
    sigma_R_rad: float
    imu_end_s: float

    @property
    def metric(self):
        return self.pose_kind == 'odo_v1'


@dataclasses.dataclass(frozen=True)
class AnchorStateTable:
    """A validated, immutable table version: rows of the last <= 64 packets (oldest first) and the state."""
    revision: int
    head_revision: int
    published_monotonic_s: float
    rows: np.ndarray                  # read-only TABLE_ROW_DTYPE
    state: TableState
    anchor_ids: tuple
    index: Mapping                    # anchor id -> row index
    consumption_monotonic_s: float

    def __len__(self):
        return len(self.rows)

    def row(self, index):
        r = self.rows[index]
        kind = POSE_KINDS[int(r['kind'])]
        base = int(r['base_commit_revision'])
        return TableRow(anchor_id=self.anchor_ids[index], sequence=int(r['sequence']),
                        measurement_time_s=float(r['measurement_time_s']), pose_kind=kind,
                        T_odo_camera=self.rows['T_odo_camera'][index], pose_revision=int(r['pose_revision']),
                        base_commit_revision=base if base else None, sigma_v_m_s=float(r['sigma_v_m_s']),
                        sigma_a_m_s2=float(r['sigma_a_m_s2']), sigma_R_rad=float(r['sigma_R_rad']),
                        imu_end_s=float(r['imu_end_s']), hold_s=float(r['hold_s']))

    def anchor(self, anchor_id, *, require_metric=True):
        """The row of ``anchor_id``. ``anchor_unavailable`` when it is outside this table (older than the last
        64 packets, or never posed) or, with ``require_metric``, when it is pre-metric (no odo pose)."""
        index = self.index.get(anchor_id)
        if index is None:
            raise ReactiveContractError('anchor_unavailable', 'anchor %r is not in table revision %d (%d rows)'
                                        % (anchor_id, self.revision, len(self.rows)))
        row = self.row(index)
        if require_metric and not row.metric:
            raise ReactiveContractError('anchor_unavailable', 'anchor %r is pre-metric (camera_relative_v1): no odo pose'
                                        % (anchor_id,))
        return row


def _table_state(state):
    s = state[0]
    kind = POSE_KINDS[int(s['kind'])]
    base = int(s['base_commit_revision'])
    return TableState(time_s=float(s['time_s']), pose_kind=kind, T_odo_camera=_readonly(state['T_odo_camera'][0]),
                      velocity_odo_m_s=None if kind == PREMETRIC_POSE_KIND else _readonly(state['velocity_odo_m_s'][0]),
                      gravity_camera_unit=_readonly(state['gravity_camera_unit'][0]), pose_revision=int(s['pose_revision']),
                      base_commit_revision=base if base else None, sigma_v_m_s=float(s['sigma_v_m_s']),
                      sigma_a_m_s2=float(s['sigma_a_m_s2']), sigma_R_rad=float(s['sigma_R_rad']),
                      imu_end_s=float(s['imu_end_s']))


def validate_table(raw, *, expectation, consumption_monotonic_s=None, commits=None):
    """A table version as an immutable ``AnchorStateTable``: revision equal to its seqlock sequence; the
    content checks (kinds, proper SE(3) odo poses, identity camera-relative poses, sigma, strictly increasing
    packets, unique anchors, the IMU availability rule, the state at the newest IMU row); causal clocks on the
    host monotonic clock (every row and the state measured before publication, published <= consumption);
    and, with ``commits``, every base commit forwarded no later than the table's publication."""
    _require(isinstance(raw, RawTable) and isinstance(raw.body, bytes), 'table', 'validate_table takes a RawTable')
    revision, head, n_rows, _pad, published = _TABLE_BODY_HEADER.unpack_from(raw.body, 0)
    _require(n_rows <= TABLE_ROWS and len(raw.body) >= _TABLE_ROWS_OFFSET + n_rows * TABLE_ROW_DTYPE.itemsize, 'table',
             'table row count')
    _require(_is_int(raw.revision, 1) and revision == raw.revision, 'revision',
             'table revision differs from its seqlock sequence')
    state = np.frombuffer(raw.body, TABLE_STATE_DTYPE, count=1, offset=_TABLE_STATE_OFFSET)
    rows = np.frombuffer(raw.body, TABLE_ROW_DTYPE, count=n_rows, offset=_TABLE_ROWS_OFFSET)
    ids = _check_table_content(rows, state)
    now = time.monotonic() if consumption_monotonic_s is None else consumption_monotonic_s
    epoch = expectation.epoch_monotonic_s
    s = state[0]
    _require(math.isfinite(published) and _is_real(now)
             and (not n_rows or epoch + float(rows['measurement_time_s'][-1]) <= published)
             and epoch + float(s['time_s']) <= published + 1e-9
             and epoch + float(s['imu_end_s']) + IMU_PERIOD_S <= published + 1e-9 and published <= now, 'clock',
             'table rows / state measured after the table was published, or published after consumption')
    if commits is not None:
        bases = set(rows['base_commit_revision'][rows['kind'] == 0].tolist())
        if int(s['kind']) == 0:
            bases.add(int(s['base_commit_revision']))
        for base in sorted(bases):
            _require(_forwarded(commits, base) <= published, 'scale_commit',
                     'table base commit %d was forwarded after the table was published' % base)
    return AnchorStateTable(revision=revision, head_revision=head, published_monotonic_s=published, rows=rows,
                            state=_table_state(state), anchor_ids=ids,
                            index=MappingProxyType({a: i for i, a in enumerate(ids)}), consumption_monotonic_s=now)


# ---------------------------------------------------------------------------------------------
# 3.7 validate_reactive_frame
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ReactiveFrame:
    """A validated, immutable frame: header groups, read-only arrays and the effective pose."""
    revision: int
    header: Mapping
    arrays: Mapping
    pose: Mapping
    pose_source: str            # 'header' or 'overlay'
    T_odo_camera: np.ndarray
    consumption_monotonic_s: float

    @property
    def measurement_time_s(self):
        return self.header['identity']['measurement_time_s']

    @property
    def published_monotonic_s(self):
        return self.header['clocks']['published_monotonic_s']

    @property
    def pose_revision(self):
        return self.pose['pose_revision']

    @property
    def scale_lower(self):
        return self.header['scale']['lower']

    @property
    def scale_method(self):
        return self.header['scale']['method']

    @property
    def free_capable(self):
        """FREE may be derived from this frame (s3, sim3_chain_v1, relative_chain_v1)."""
        return self.header['scale']['method'] in FREE_CAPABLE_SCALE_METHODS

    @property
    def occupancy_only(self):
        """The frame can report OCC, never FREE (4.4): occupancy_only, unscaled and raw_conservative_v1."""
        return self.header['scale']['method'] not in FREE_CAPABLE_SCALE_METHODS

    @property
    def pose_kind(self):
        """'odo_v1' (metric chain) or 'camera_relative_v1' (pre-metric) of the effective pose."""
        return pose_kind(self.pose)

    @property
    def premetric(self):
        """Pre-metric frame (camera_relative_v1 pose, raw_conservative_v1 scale): the takeoff query only."""
        return self.pose_kind == PREMETRIC_POSE_KIND

    @property
    def gravity_camera_unit(self):
        """Gravity direction in OpenCV camera axes (read-only), or None when the pose does not carry it."""
        value = self.pose.get('gravity_camera_unit')
        if value is None:
            return None
        out = np.asarray(value, dtype=np.float64)
        out.flags.writeable = False
        return out

    @property
    def shape_margin(self):
        return self.header['scale']['shape_margin']

    def intrinsics(self, level):
        return np.asarray(self.header['geometry']['intrinsics']['L%d' % level], dtype=np.float64)

    def depth(self, level):
        return self.arrays['depth_l%d' % level]

    @property
    def valid_l1(self):
        return unpack_valid(self.arrays['valid_l1'], self.arrays['depth_l1'].shape[1])


def _known_identity(model, expectation):
    return any(dict(model) == dict(m) for m in (expectation.model_identity, *expectation.fallback_model_identities))


def _forwarded(commits, revision):
    if commits is None:
        return None
    _require(revision in commits, 'scale_commit', 'commit %d was never forwarded to this consumer' % revision)
    value = commits[revision]
    value = value.get('host_forwarded_monotonic_s') if isinstance(value, Mapping) else value
    _require(_is_real(value), 'scale_commit', 'commit forwarding time unknown')
    return value


def pose_kind(pose):
    """The kind of a frame pose group: its ``kind`` ('odo_v1' / 'camera_relative_v1'), or 'odo_v1' for the
    first-pass group without one. Any other field set is a contract violation."""
    _require(isinstance(pose, Mapping), 'pose', 'pose group must be a mapping')
    fields = set(pose) - POSE_OPTIONAL_FIELDS
    if fields == POSE_FIELDS:
        return 'odo_v1'
    _require(fields == POSE_KIND_FIELDS and pose['kind'] in POSE_KINDS, 'pose',
             'pose fields / kind differ from the contract')
    return pose['kind']


def _check_pose(pose, *, measurement_time_s, commits, not_after_monotonic_s):
    kind = pose_kind(pose)
    matrix = proper_se3(_real_matrix(pose['T_odo_camera'], (4, 4), 'pose', 'T_odo_camera'), code='pose')
    _require(all(_is_nonneg(pose[k]) for k in ('sigma_v_m_s', 'sigma_a_m_s2', 'sigma_R_rad')), 'sigma',
             'pose sigma terms must be finite and >= 0')
    _require(_is_int(pose['pose_revision'], 1), 'pose', 'pose revision')
    if 'motion_time_s' in pose:
        _require(_is_nonneg(pose['motion_time_s']) and pose['motion_time_s'] <= measurement_time_s + 1e-6, 'pose',
                 'motion_time_s must be finite, >= 0 and at most the measurement time')
    if kind == 'odo_v1':
        _require(_is_int(pose['base_commit_revision'], 1), 'pose', 'an odo_v1 pose needs its base commit revision')
        _require(pose.get('gravity_camera_unit') is None or _unit3(pose['gravity_camera_unit']) is not None, 'pose',
                 'gravity_camera_unit must be None or a finite unit 3-vector')
    else:
        _require(np.array_equal(matrix, _EYE4), 'pose',
                 'a camera_relative_v1 pose is the frame\'s own camera: identity, no translation')
        _require(pose['base_commit_revision'] is None, 'pose', 'a camera_relative_v1 pose names no commit')
        _require(pose['sigma_v_m_s'] == 0 and pose['sigma_a_m_s2'] == 0, 'pose',
                 'a camera_relative_v1 pose has no translation model (sigma_v = sigma_a = 0)')
        _require(_unit3(pose['gravity_camera_unit']) is not None, 'pose',
                 'a camera_relative_v1 pose needs the accelerometer gravity direction (unit 3-vector)')
    end, hold = pose['imu_end_s'], pose['hold_s']
    _require(_is_nonneg(end) and _is_real(hold), 'imu_availability', 'IMU end / hold must be finite')
    tick = round(end * IMU_RATE_HZ)
    _require(abs(end - tick / IMU_RATE_HZ) <= 1e-10, 'imu_availability', 'IMU end off the 100 Hz grid')
    _require((tick + 1) / IMU_RATE_HZ <= measurement_time_s + 1e-9, 'imu_availability',
             'pose uses IMU rows beyond the availability rule (t - 0.01)')
    _require(abs(hold - (measurement_time_s - end)) <= 1e-9 and hold <= MAX_HOLD_S + 1e-9, 'imu_availability',
             'pose hold must equal t - imu_end and be <= 0.02 s')
    if pose['base_commit_revision'] is not None:
        forwarded = _forwarded(commits, pose['base_commit_revision'])
        _require(forwarded is None or forwarded <= not_after_monotonic_s, 'scale_commit',
                 'pose base commit forwarded after the pose was published')
    return matrix


def _check_arrays(raw, expectation):
    header, layout = raw.header, raw.layout
    _require(layout.prepared_size == tuple(expectation.prepared_size), 'geometry', 'slot layout prepared size')
    inventory = header['arrays']
    _require(isinstance(inventory, Mapping) and set(inventory) == {a[0] for a in layout.arrays}, 'array',
             'array inventory differs from the slot layout')
    arrays = {}
    for name, dtype, shape, offset, nbytes in layout.arrays:
        entry = inventory[name]
        _require(isinstance(entry, Mapping) and set(entry) == ARRAY_ENTRY_FIELDS
                 and entry['dtype'] == np.dtype(dtype).str and entry['shape'] == list(shape)
                 and entry['offset'] == offset and entry['nbytes'] == nbytes and _digest(entry['sha256']), 'array',
                 '%s inventory entry differs from the slot layout' % name)
        _require(hashlib.sha256(raw.array_bytes(name)).hexdigest() == entry['sha256'], 'sha256',
                 '%s SHA-256 mismatch' % name)
        arrays[name] = raw.array(name)
    for k in LEVELS:
        depth = arrays['depth_l%d' % k]
        _require(bool(np.isfinite(depth).all()) and bool((depth >= 0).all()), 'array',
                 'depth_l%d must be finite and >= 0 (0 = unknown)' % k)
    for k in LEVELS[1:]:
        _require(np.array_equal(arrays['depth_l%d' % k], min_2x2(arrays['depth_l%d' % (k - 1)])), 'array',
                 'depth_l%d is not the 2 x 2 min of depth_l%d' % (k, k - 1))
    _require(np.array_equal(arrays['valid_l1'], pack_valid(arrays['depth_l1'])), 'array',
             'valid_l1 differs from depth_l1 > 0 (depth 0 is unknown, never valid)')
    return arrays


def validate_frame_header(header, *, expectation, revision, consumption_monotonic_s, previous_revision=None,
                          commits=None):
    """Everything of 3.7 that the header alone decides (no arrays)."""
    _require(isinstance(header, Mapping) and set(header) == FRAME_FIELDS and header['schema'] == FRAME_SCHEMA,
             'schema', 'frame schema/groups differ from raum_reactive_depth_frame_v1')
    for group, fields in (('identity', IDENTITY_FIELDS), ('clocks', CLOCK_FIELDS), ('geometry', GEOMETRY_FIELDS),
                          ('scale', SCALE_FIELDS)):
        _require(isinstance(header[group], Mapping) and set(header[group]) == fields, 'schema',
                 '%s fields differ from the contract' % group)
    ident, clocks, geometry, scale = header['identity'], header['clocks'], header['geometry'], header['scale']
    _require(ident['episode_id'] == expectation.episode_id, 'episode', 'frame from another episode')
    _require(ident['stream_instance_id'] == expectation.stream_instance_id, 'instance', 'frame from another instance')
    _require(_is_int(ident['revision'], 1) and ident['revision'] == revision, 'revision',
             'header revision differs from the slot sequence')
    _require(previous_revision is None or revision > previous_revision, 'revision', 'revision is not monotonic')
    t = ident['measurement_time_s']
    _require(_is_int(ident['sequence']) and type(ident['source_id']) is str
             and _SOURCE_ID.match(ident['source_id']) is not None and _is_nonneg(t)
             and _text(ident['controller_anchor_id']) and _is_int(ident['motion_generation'])
             and _digest(ident['rgb_sha256']), 'identity', 'frame identity field types')
    # Causal clock chain on the single host monotonic clock.
    chain = [expectation.epoch_monotonic_s + t if _is_real(t) else None] + [clocks[k] for k in (
        'availability_monotonic_s', 'host_ack_monotonic_s', 'child_received_monotonic_s',
        'inference_started_monotonic_s', 'inference_completed_monotonic_s', 'published_monotonic_s')] + [
        consumption_monotonic_s]
    _require(all(_is_real(v) for v in chain), 'clock', 'frame clocks must be finite')
    _require(all(a <= b for a, b in zip(chain, chain[1:])), 'clock',
             'noncausal chain: epoch + t <= availability <= ack <= received <= inference start <= completed '
             '<= published <= consumption')
    _require(all(_is_nonneg(clocks[k]) for k in ('mailbox_wait_s', 'read_decode_s', 'gpu_inference_s'))
             and _is_int(clocks['dropped_since_previous']), 'clock', 'frame durations / drop count')
    _require(clocks['mailbox_wait_s'] + clocks['read_decode_s']
             <= clocks['inference_started_monotonic_s'] - clocks['child_received_monotonic_s'] + 1e-6, 'clock',
             'mailbox wait + read/decode exceed received -> inference start')
    # Model identity equals the setup receipt (or a ladder identity declared there).
    _require(isinstance(header['model'], Mapping) and set(header['model']) == set(MODEL_IDENTITY_FIELDS)
             and _known_identity(header['model'], expectation), 'model', 'model identity differs from the setup receipt')
    # Geometry: prepared size, positive and consistent per-level intrinsics, units and axes.
    _require(geometry['prepared_size'] == list(expectation.prepared_size) and geometry['depth_units'] == DEPTH_UNITS
             and geometry['camera_axes'] == CAMERA_AXES and geometry['pixel_convention'] == PIXEL_CONVENTION,
             'geometry', 'prepared size / depth units / camera axes / pixel convention')
    intr = geometry['intrinsics']
    _require(isinstance(intr, Mapping) and set(intr) == {'L%d' % k for k in (0,) + LEVELS}
             and all(isinstance(v, list) and len(v) == 4 and all(_is_real(x) and x > 0 for x in v) for v in intr.values()),
             'geometry', 'intrinsics per level must be four positive finite values')
    _require(np.allclose(intr['L0'], expectation.prepared_intrinsics, rtol=0, atol=1e-6), 'geometry',
             'prepared intrinsics differ from the episode calibration')
    _require(all(np.allclose(intr['L%d' % k], pyramid_intrinsics(intr['L0'], k), rtol=0, atol=1e-9) for k in LEVELS),
             'geometry', 'level intrinsics inconsistent with the block-centre pyramid')
    # Scale: method, setup declarations (C3), lower bound, statistics, and the commit forwarded before
    # inference completed.
    method = scale['method']
    _require(method in SCALE_METHODS and scale['grid_convention'] in GRID_CONVENTIONS
             and _text(scale['guard_status']), 'scale', 'scale method / grid convention / guard status')
    _require((pose_kind(header['pose']) == PREMETRIC_POSE_KIND) == (method == PREMETRIC_SCALE_METHOD), 'premetric',
             'a pre-metric frame needs both a camera_relative_v1 pose and raw_conservative_v1 scale')
    _require(_is_real(scale['value']) and scale['value'] > 0 and _is_real(scale['lower']) and scale['lower'] > 0
             and scale['lower'] <= scale['value'], 'scale', 'scale value/lower must be positive with lower <= value')
    _require(all(_is_nonneg(scale[k]) for k in ('sigma_stat', 'sigma_s', 'lower_bound_sigmas', 'shape_margin')),
             'sigma', 'scale sigma / shape margin must be finite and >= 0')
    _require(float(scale['lower_bound_sigmas']) == expectation.lower_bound_sigmas, 'scale',
             'lower_bound_sigmas k differs from the setup declaration')
    _require(expectation.grid_convention is None or scale['grid_convention'] == expectation.grid_convention, 'scale',
             'grid convention differs from the setup declaration')
    _require(all(_is_int(scale[k]) for k in ('n_points', 'n_cells', 'n_occluded_rejected')), 'scale', 'scale counts')
    commit_fields = ('commit_revision', 'commit_source_id', 'commit_host_forwarded_monotonic_s')
    if method in DECLARED_FACTOR_SCALE_METHODS:
        # depth = raw MoGe x the declared factor: value 1 (unaligned), lower = factor; no statistical relation.
        _require(scale['value'] == 1 and abs(scale['lower'] - expectation.raw_conservative_factor) <= 1e-12, 'scale',
                 '%s frames carry value 1 and lower = the declared raw conservative factor' % method)
        names_commit = any(scale[k] is not None for k in commit_fields)
        _require(method == 'unscaled' or not names_commit, 'scale', 'a raw_conservative_v1 frame names no commit')
        _require(method == 'unscaled' or scale['n_points'] == scale['n_cells'] == scale['n_occluded_rejected'] == 0,
                 'scale', 'a raw_conservative_v1 frame uses no BA points')
    else:
        expected_lower = scale['value'] * math.exp(-scale['lower_bound_sigmas'] * scale['sigma_s'])
        _require(abs(scale['lower'] - expected_lower) <= 1e-9 * scale['value'], 'scale',
                 'lower != value * exp(-k * sigma_s)')
        names_commit = True
    if names_commit:
        _require(_is_int(scale['commit_revision'], 1) and type(scale['commit_source_id']) is str
                 and _SOURCE_ID.match(scale['commit_source_id']) is not None, 'scale', 'scale commit identity')
        forwarded = scale['commit_host_forwarded_monotonic_s']
        _require(_is_real(forwarded) and expectation.epoch_monotonic_s <= forwarded
                 <= clocks['inference_completed_monotonic_s'], 'scale_commit',
                 'scale commit was not forwarded before inference completed')
        known = _forwarded(commits, scale['commit_revision'])
        _require(known is None or known == forwarded, 'scale_commit',
                 'scale commit forwarding time differs from the log')
    return _check_pose(header['pose'], measurement_time_s=t, commits=commits,
                       not_after_monotonic_s=clocks['published_monotonic_s'])


def validate_pose_overlay(overlay, header, *, consumption_monotonic_s, commits=None):
    _require(isinstance(overlay, Mapping) and set(overlay) == OVERLAY_FIELDS and overlay['schema'] == POSE_OVERLAY_SCHEMA,
             'overlay', 'pose overlay fields differ from the contract')
    _require(overlay['revision'] == header['identity']['revision'], 'overlay', 'overlay bound to another revision')
    updated = overlay['updated_monotonic_s']
    _require(_is_real(updated) and header['clocks']['published_monotonic_s'] <= updated <= consumption_monotonic_s,
             'clock', 'overlay written before its frame or after consumption')
    matrix = _check_pose(overlay['pose'], measurement_time_s=header['identity']['measurement_time_s'], commits=commits,
                         not_after_monotonic_s=updated)
    _require(pose_kind(overlay['pose']) == pose_kind(header['pose']), 'overlay',
             'an overlay keeps the frame\'s pose kind (a pre-metric frame is never re-posed into odo)')
    _require(overlay['pose']['pose_revision'] > header['pose']['pose_revision'], 'overlay',
             'overlay pose revision must be newer than the published pose')
    return matrix


def validate_reactive_frame(frame, *, expectation, consumption_monotonic_s=None, previous_revision=None, commits=None,
                            overlay=None):
    """3.7: schema, episode and instance; revision monotonic; causal clock chain; scale commit forwarded
    before inference completed; IMU availability; finite arrays with depth >= 0 (0 = unknown, never
    free), shapes and pyramid relations, positive intrinsics, proper SE(3), finite sigma >= 0; model
    identity equal to the setup receipt; scale k / grid / factor equal to the setup declarations; scale method
    and pose kind consistent (pre-metric = raw_conservative_v1 + camera_relative_v1); array SHA-256.
    ``commits`` maps commit revision to its forwarding time as the consumer knows it; None checks only the
    header's own claim (producer self-checks and tests: consumers pin through ``pin_bank``, which requires
    forwarding evidence). Returns an immutable ``ReactiveFrame``."""
    _require(isinstance(frame, RawFrame), 'schema', 'validate_reactive_frame takes a RawFrame')
    now = time.monotonic() if consumption_monotonic_s is None else consumption_monotonic_s
    header = frame.header
    matrix = validate_frame_header(header, expectation=expectation, revision=frame.revision,
                                   consumption_monotonic_s=now, previous_revision=previous_revision, commits=commits)
    arrays = _check_arrays(frame, expectation)
    pose, source = header['pose'], 'header'
    if overlay is not None:
        matrix = validate_pose_overlay(overlay, header, consumption_monotonic_s=now, commits=commits)
        pose, source = overlay['pose'], 'overlay'
    matrix = np.array(matrix, copy=True)
    matrix.flags.writeable = False
    return ReactiveFrame(revision=frame.revision, header=_freeze(header), arrays=MappingProxyType(arrays),
                         pose=_freeze(pose), pose_source=source, T_odo_camera=matrix, consumption_monotonic_s=now)


# ---------------------------------------------------------------------------------------------
# 3.5 Decision pin
# ---------------------------------------------------------------------------------------------

def forwarding_log(forwarded, *, tail=PIN_FORWARDED_TAIL):
    """The host's forwarding log as the pin carries it: [[commit_revision, host_forwarded_monotonic_s], ...]
    sorted by revision, the newest ``tail`` entries (None: all). ``forwarded`` maps revision to a time or to a
    commit reference (CommitValidator.forwarded / the client's log), or is an iterable of pairs."""
    if not isinstance(forwarded, Mapping):        # pairs: through a dict (C), repeats detected by the length
        try:
            pairs = list(forwarded)
            mapping = dict(pairs)
        except (TypeError, ValueError):
            raise ReactiveContractError('pin', 'forwarding log must be (commit revision, time) pairs') from None
        _require(len(mapping) == len(pairs), 'pin', 'forwarding log revisions repeat')
        forwarded = mapping
    try:                                          # keys sorted in C; only the shipped entries are validated
        keys = sorted(forwarded)
    except TypeError:
        raise ReactiveContractError('pin', 'forwarding log revisions must be integers') from None
    keys = keys if tail is None else keys[-tail:] if tail else []
    out = []
    for revision, value in ((k, forwarded[k]) for k in keys):
        value = value.get('host_forwarded_monotonic_s') if isinstance(value, Mapping) else value
        value = value.item() if isinstance(value, np.generic) else value
        _require(_is_int(revision, 1) and _is_real(value), 'pin',
                 'forwarding log entries are (commit revision >= 1, finite host forwarding time)')
        out.append([revision, float(value)])
    out.sort()
    _require(all(a[0] < b[0] for a, b in zip(out, out[1:])), 'pin', 'forwarding log revisions repeat')
    return out if tail is None else out[-tail:] if tail else []


def make_decision_pin(ring, *, forwarded=None, forwarded_tail=PIN_FORWARDED_TAIL):
    """Host side: ``reactive=dict(instance, head_revision, published_monotonic_s, table_revision,
    forwarded_commits)`` for the decision message (goal_actions.py:1276-1283). head_revision 0 means no frame:
    the layer is unavailable. ``table_revision`` is the anchor/state table revision read right after the head
    (0: none published yet; None: the ring has no table). ``forwarded`` is the host's forwarding log (commit
    revision -> host_forwarded_monotonic_s, review C2); it ships as ``forwarded_commits`` (its newest
    ``forwarded_tail`` entries) and is the consumer's evidence that every commit a pinned frame or table row
    names was forwarded before its use. Without it the pin carries None and ``pin_bank`` refuses unless the
    caller passes its own log."""
    head = ring.read_head()
    table = ring.read_table_head().revision if ring.has_table else None
    return dict(instance=ring.identity['stream_instance_id'], head_revision=head.revision,
                published_monotonic_s=head.published_monotonic_s, table_revision=table,
                forwarded_commits=None if forwarded is None else forwarding_log(forwarded, tail=forwarded_tail))


def validate_decision_pin(pin):
    """A decision pin (or a first-pass pin of three fields, which carries no table and no forwarding log)."""
    _require(isinstance(pin, Mapping) and set(pin) in (PIN_FIELDS, PIN_FIELDS_V1) and _text(pin['instance'])
             and _is_int(pin['head_revision']), 'pin', 'decision pin fields')
    _require((pin['head_revision'] == 0 and pin['published_monotonic_s'] is None)
             or (pin['head_revision'] >= 1 and _is_real(pin['published_monotonic_s'])), 'pin',
             'decision pin head/publication')
    if set(pin) == PIN_FIELDS:
        _require(pin['table_revision'] is None or _is_int(pin['table_revision']), 'pin', 'pin table revision')
        log = pin['forwarded_commits']
        _require(log is None or (isinstance(log, (list, tuple)) and len(log) <= PIN_FORWARDED_MAX and all(
            isinstance(e, (list, tuple)) and len(e) == 2 and _is_int(e[0], 1) and _is_real(e[1]) for e in log)
            and all(a[0] < b[0] for a, b in zip(log, log[1:]))), 'pin',
            'pin forwarding log: [[commit revision, forwarded time], ...] with increasing revisions')
    return pin


def _forwarding_evidence(pin, commits):
    """(evidence {revision: forwarded time}, source) from the pin's log and/or the caller's own log; both must
    agree where they overlap. Refused (``forwarding_evidence``) when neither exists."""
    log = pin.get('forwarded_commits') if isinstance(pin, Mapping) else None
    evidence, sources = {}, []
    if commits is not None:
        # The caller's own log (e.g. CommitValidator.forwarded): copied in C; values are validated where a frame,
        # overlay or table row looks them up (_forwarded), so a growing episode log costs no per-pin scan.
        _require(isinstance(commits, Mapping), 'forwarding_evidence',
                 'the consumer log must map commit revision to its forwarding time')
        evidence = dict(commits)
        sources.append('consumer')
    if log is not None:
        for revision, t in log:
            own = evidence.get(revision)
            own = own.get('host_forwarded_monotonic_s') if isinstance(own, Mapping) else own
            _require(own is None or own == t, 'scale_commit',
                     'commit %d: the pin and the consumer log disagree on its forwarding time' % revision)
            evidence[revision] = float(t)
        sources.insert(0, 'pin')
    _require(bool(sources), 'forwarding_evidence',
             'no forwarding log: the pin carries none and the caller passed none (a consumer cannot rely on the '
             'header\'s own claim that a commit was forwarded before use)')
    return evidence, '+'.join(sources)


@dataclasses.dataclass(frozen=True)
class PinnedBank:
    """The bank one decision uses: exactly the frames with revision <= the pinned head, split into ``frames``
    (odo_v1, newest last; what certification places in odo) and ``premetric_frames`` (camera_relative_v1:
    the takeoff query only), plus the pinned anchor/state table and the forwarding evidence used."""
    instance: str
    head_revision: int
    published_monotonic_s: object
    frames: tuple
    pin_started_monotonic_s: float
    pin_completed_monotonic_s: float
    torn_retries: int
    reused_frames: int = 0
    expectation: object = None
    premetric_frames: tuple = ()
    table: object = None              # AnchorStateTable, or None (no table in the ring / pin, or none published)
    table_revision: object = None     # as pinned: None (no table), 0 (none published) or the revision
    reused_table: bool = False
    forwarded: Mapping = None         # commit revision -> host_forwarded_monotonic_s used for the checks
    forwarding_evidence: str = None   # 'pin', 'consumer' or 'pin+consumer'

    @property
    def available(self):
        """At least one odo_v1 frame (pre-metric frames never make the layer available for translations)."""
        return bool(self.frames)

    @property
    def commit_sequence(self):
        """The pinned revision (the JIT final check's commit_sequence)."""
        return self.head_revision

    @property
    def newest(self):
        return self.frames[-1] if self.frames else None

    @property
    def all_frames(self):
        """Every pinned frame of either kind, oldest first."""
        return tuple(sorted(self.frames + self.premetric_frames, key=lambda f: f.revision))

    @property
    def newest_any(self):
        """The newest pinned frame of either kind (the takeoff query's newest view)."""
        frames = self.all_frames
        return frames[-1] if frames else None

    @property
    def copy_s(self):
        return self.pin_completed_monotonic_s - self.pin_started_monotonic_s

    def snapshot(self):
        """Immutable identity of what the decision saw: (instance, head, ((revision, pose_revision), ...) of
        every pinned frame, table revision)."""
        return (self.instance, self.head_revision, tuple((f.revision, f.pose_revision) for f in self.all_frames),
                self.table_revision)


def _overlay_within_pin(overlay, commits):
    """The pin is frozen at the host's decision: an overlay that names a base commit outside the pin's forwarding
    evidence was written after the pin was made (the host forwarded that commit later; F1: 10 decisions refused
    with scale_commit). Such an overlay is not part of this decision's state: the frame keeps the pose it had at
    the pin (its earlier overlay or its published header pose; an older, valid causal pose). None = ignore it."""
    if overlay is None or commits is None or not isinstance(overlay.get('pose'), Mapping):
        return overlay
    base = overlay['pose'].get('base_commit_revision')
    if base is not None and base not in commits:
        return None
    return overlay


def _reuse_frame(ring, old, *, consumption_monotonic_s, commits):
    """A frame of the previous decision's bank: its private copy is immutable and was validated; the slot
    must still hold it (else the decision is refused exactly as for a fresh copy) and its newest pose
    overlay is re-read and validated."""
    if not ring.slot_holds(old.revision):
        raise SlotRecycled('revision %d was overwritten before this decision pinned it' % old.revision)
    raw_overlay = ring.read_overlay(old.revision)
    overlay = _overlay_within_pin(raw_overlay, commits)
    now = time.monotonic() if consumption_monotonic_s is None else consumption_monotonic_s
    if overlay is None and raw_overlay is not None:
        return dataclasses.replace(old, consumption_monotonic_s=now)     # newer than this pin: keep the pinned pose
    if overlay is None or not isinstance(overlay.get('pose'), Mapping):
        _require(overlay is None and old.pose_source == 'header', 'overlay', 'pose overlay disappeared')
        return dataclasses.replace(old, consumption_monotonic_s=now)
    revision = overlay['pose'].get('pose_revision')
    _require(_is_int(revision) and revision >= old.pose_revision, 'overlay', 'pose overlay revision regressed')
    if revision == old.pose_revision and old.pose_source == 'overlay':
        return dataclasses.replace(old, consumption_monotonic_s=now)
    matrix = _readonly(validate_pose_overlay(overlay, old.header, consumption_monotonic_s=now, commits=commits))
    return dataclasses.replace(old, pose=_freeze(overlay['pose']), pose_source='overlay', T_odo_camera=matrix,
                               consumption_monotonic_s=now)


def pin_bank(ring, pin, *, expectation, bank_frames=None, consumption_monotonic_s=None, commits=None,
             previous_head_revision=None, previous_bank=None):
    """Goal child: copy exactly the pinned bank (up to ``bank_frames`` slots, default the ring's declared
    bank of 32, with revision <= head, each with its newest pose overlay), validating every frame. Never
    takes a newer slot. A pinned slot recycled before its copy completes raises SlotRecycled
    (``layer_slot_recycled``): the decision is refused and counted by the caller.

    ``previous_bank`` (the previous decision's bank of the same instance and expectation) lets frames it
    already holds be reused by exact revision identity: their slot is still checked for recycling and their
    pose overlay re-read, but their immutable arrays are not copied and hashed again. The same holds for the
    pinned anchor/state table revision (reused when unchanged, still refused when its slot was recycled).

    Forwarding evidence is mandatory (C2): the pin's ``forwarded_commits`` and/or ``commits`` (the caller's own
    log, e.g. T4's intake log); every commit a frame, overlay or table row names must be in it and forwarded no
    later than its use, else ``scale_commit``; with neither, ``forwarding_evidence``."""
    validate_decision_pin(pin)
    started = time.monotonic()
    evidence, evidence_source = _forwarding_evidence(pin, commits)
    commits = evidence
    torn0 = ring.torn_retries
    _require(ring.identity['episode_id'] == expectation.episode_id, 'episode', 'ring from another episode')
    _require(ring.identity['stream_instance_id'] == pin['instance'] == expectation.stream_instance_id, 'instance',
             'pin, ring and setup receipt name different stream instances')
    head = pin['head_revision']
    _require(previous_head_revision is None or head >= previous_head_revision, 'revision', 'pinned head regressed')
    bank_frames = ring.bank_frames if bank_frames is None else bank_frames
    _require(_is_int(bank_frames, 1) and bank_frames <= ring.bank_frames, 'pin', 'bank size beyond the ring bank')
    reuse = {}
    if previous_bank is not None:
        _require(isinstance(previous_bank, PinnedBank) and previous_bank.instance == pin['instance']
                 and previous_bank.expectation == expectation, 'instance',
                 'previous bank belongs to another instance or expectation')
        _require(previous_bank.head_revision <= head, 'revision', 'pinned head regressed')
        reuse = {f.revision: f for f in previous_bank.all_frames}
    frames, reused = [], 0
    if head:
        _require(ring.read_head().revision >= head, 'pin', 'pinned head is newer than the ring head')
        previous = None
        for revision in range(max(1, head - bank_frames + 1), head + 1):   # oldest first: they recycle first
            if revision in reuse:
                frame = _reuse_frame(ring, reuse[revision], consumption_monotonic_s=consumption_monotonic_s,
                                     commits=commits)
                reused += 1
            else:
                raw = ring.read_frame(revision)
                overlay = _overlay_within_pin(ring.read_overlay(revision), commits)
                now = time.monotonic() if consumption_monotonic_s is None else consumption_monotonic_s
                frame = validate_reactive_frame(raw, expectation=expectation, consumption_monotonic_s=now,
                                                previous_revision=None if previous is None else previous.revision,
                                                commits=commits, overlay=overlay)
            if previous is not None:
                _require(frame.revision > previous.revision and frame.measurement_time_s > previous.measurement_time_s
                         and frame.header['identity']['sequence'] > previous.header['identity']['sequence'], 'revision',
                         'bank frames out of revision/measurement/sequence order')
            frames.append(frame)
            previous = frame
        _require(frames[-1].published_monotonic_s == pin['published_monotonic_s'], 'pin',
                 'pinned head publication time differs from its slot')
    table_revision, table, reused_table = pin.get('table_revision'), None, False
    if table_revision:
        _require(ring.has_table and ring.read_table_head().revision >= table_revision, 'pin',
                 'pinned table revision is newer than the ring\'s table head (or the ring has no table)')
        old = previous_bank.table if previous_bank is not None else None
        if old is not None and old.revision == table_revision:
            if not ring.table_slot_holds(table_revision):
                raise SlotRecycled('table revision %d was overwritten before this decision pinned it' % table_revision)
            table, reused_table = old, True
        else:
            now = time.monotonic() if consumption_monotonic_s is None else consumption_monotonic_s
            table = validate_table(ring.read_table(table_revision), expectation=expectation,
                                   consumption_monotonic_s=now, commits=commits)
    return PinnedBank(instance=pin['instance'], head_revision=head, published_monotonic_s=pin['published_monotonic_s'],
                      frames=tuple(f for f in frames if not f.premetric), pin_started_monotonic_s=started,
                      pin_completed_monotonic_s=time.monotonic(), torn_retries=ring.torn_retries - torn0,
                      reused_frames=reused, expectation=expectation,
                      premetric_frames=tuple(f for f in frames if f.premetric), table=table,
                      table_revision=table_revision, reused_table=reused_table,
                      forwarded=MappingProxyType(evidence), forwarding_evidence=evidence_source)


# ---------------------------------------------------------------------------------------------
# 3.6 Verdict slot (seqlock)
# ---------------------------------------------------------------------------------------------

def make_verdict(*, episode_id, stream_instance_id, plan_id, revision, computed_monotonic_s, verdict, reason=None,
                 s_obs_m=None, s_now_m=None, envelope_m=None, t_r_s=None, frames_used=0, newest_age_s=None):
    record = dict(schema=VERDICT_SCHEMA, episode_id=episode_id, stream_instance_id=stream_instance_id, plan_id=plan_id,
                  revision=revision, computed_monotonic_s=computed_monotonic_s, verdict=verdict, reason=reason,
                  s_obs_m=s_obs_m, s_now_m=s_now_m, envelope_m=envelope_m, t_r_s=t_r_s, frames_used=frames_used,
                  newest_age_s=newest_age_s)
    return validate_verdict(record)


def validate_verdict(record, *, episode_id=None, stream_instance_id=None):
    _require(isinstance(record, Mapping) and set(record) == VERDICT_FIELDS and record['schema'] == VERDICT_SCHEMA,
             'verdict', 'verdict fields differ from the contract')
    _require(episode_id is None or record['episode_id'] == episode_id, 'episode', 'verdict from another episode')
    _require(stream_instance_id is None or record['stream_instance_id'] == stream_instance_id, 'instance',
             'verdict from another instance')
    _require(_text(record['episode_id']) and _text(record['stream_instance_id'])
             and (record['plan_id'] is None or _text(record['plan_id'])) and _is_int(record['revision'])
             and _is_real(record['computed_monotonic_s']) and _is_int(record['frames_used']), 'verdict',
             'verdict identity / revision / time / frames used')
    _require(record['verdict'] in VERDICTS, 'verdict', 'unknown verdict')
    _require((record['verdict'] == 'ok') == (record['reason'] is None)
             and (record['reason'] is None or record['reason'] in VERDICT_REASONS), 'verdict',
             'ok carries no reason; brake/shorten/no_judgement carry one of occ/stream_stale/pose/scale')
    for key in ('s_obs_m', 's_now_m', 'envelope_m', 't_r_s', 'newest_age_s'):
        _require(record[key] is None or _is_nonneg(record[key]), 'verdict', key + ' must be None or finite >= 0')
    _require(record['reason'] != 'occ' or record['s_obs_m'] is not None, 'verdict', 'an OCC verdict needs s_obs_m')
    return dict(record)


def verdict_effective_age_s(verdict, now_monotonic_s):
    """Age at use of the newest frame the verdict saw: newest_age_s + (now - computed_monotonic_s) (review C4).
    None when the verdict carries no newest_age_s (no frame) or was computed after ``now``."""
    if verdict is None or verdict.get('newest_age_s') is None:
        return None
    since = now_monotonic_s - verdict['computed_monotonic_s']
    return None if since < 0 else verdict['newest_age_s'] + since


def verdict_status(verdict, *, plan_id, stream_instance_id, now_monotonic_s, max_age_s):
    """'current', or why the verdict cannot be used: 'missing', 'mismatched_instance', 'mismatched_plan',
    'stale'. Current only while newest_age_s + (now - computed_monotonic_s) <= max_age_s (A1), so the
    effective frame age never exceeds A1 (C4); a verdict without newest_age_s is stale. The host treats any
    non-current verdict of a translating plan as a brake (6.6)."""
    if verdict is None:
        return 'missing'
    if verdict['stream_instance_id'] != stream_instance_id:
        return 'mismatched_instance'
    if verdict['plan_id'] != plan_id:
        return 'mismatched_plan'
    age = verdict_effective_age_s(verdict, now_monotonic_s)
    if age is None or not age <= max_age_s:
        return 'stale'
    return 'current'


class VerdictSlot:
    """Single seqlocked verdict record: [magic | seq_begin u64 | len u32 | pad | JSON | seq_end u64]."""

    MAGIC = b'RRDVERD1'
    SIZE = 4096

    def __init__(self, view, *, writable, owner=None):
        _require(len(view) >= self.SIZE and bytes(view[:8]) == self.MAGIC, 'verdict', 'not a verdict slot')
        self._view, self.writable, self._owner = view, writable, owner
        self._seq = struct.unpack_from('<Q', view, 8)[0] if writable else None
        self.torn_retries = 0

    @classmethod
    def _initialize(cls, view):
        _require(len(view) >= cls.SIZE and not view.readonly and bytes(view[:8]) != cls.MAGIC, 'verdict',
                 'verdict buffer must be writable, new and >= 4096 bytes')
        view[8:cls.SIZE] = bytes(cls.SIZE - 8)
        view[:8] = cls.MAGIC

    @classmethod
    def create(cls, buffer):
        view = memoryview(buffer).cast('B')
        cls._initialize(view)
        return cls(view, writable=True)

    @classmethod
    def attach(cls, buffer):
        return cls(memoryview(buffer).cast('B').toreadonly(), writable=False)

    @classmethod
    def create_file(cls, path):
        path = Path(path)
        _require(path.is_absolute() and not path.exists(), 'verdict', 'verdict path must be absolute and new')
        tmp = path.with_name(path.name + '.%d.tmp' % os.getpid())
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, cls.SIZE)
            mapping = mmap.mmap(fd, cls.SIZE, access=mmap.ACCESS_WRITE)
            view = memoryview(mapping)
            cls._initialize(view)
            os.replace(tmp, path)
        except BaseException:
            os.close(fd)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return cls(view, writable=True, owner=(mapping, fd))

    @classmethod
    def open_file(cls, path):
        fd = os.open(path, os.O_RDONLY)
        try:
            mapping = mmap.mmap(fd, os.fstat(fd).st_size, access=mmap.ACCESS_READ)
        except BaseException:
            os.close(fd)
            raise
        return cls(memoryview(mapping), writable=False, owner=(mapping, fd))

    def close(self):
        view, self._view = self._view, None
        if view is not None:
            view.release()
        if self._owner is not None:
            mapping, fd = self._owner
            self._owner = None
            mapping.close()
            os.close(fd)

    def _write_steps(self, record):
        _require(self.writable and self._view is not None, 'verdict', 'only the live writer may write')
        payload = canonical_json(validate_verdict(record))
        _require(len(payload) <= self.SIZE - 32, 'verdict', 'verdict too large')
        self._seq += 1
        v, seq = self._view, self._seq
        struct.pack_into('<Q', v, 8, seq)
        yield 'begin'
        struct.pack_into('<I', v, 16, len(payload))
        v[24:24 + len(payload)] = payload
        yield 'body'
        struct.pack_into('<Q', v, self.SIZE - 8, seq)
        yield seq

    def write(self, record):
        seq = None
        for seq in self._write_steps(record):
            pass
        return seq

    def read(self, *, max_attempts=64, backoff=None):
        """The newest verdict (validated dict) or None if none was written yet."""
        v = self._view
        for attempt in range(max_attempts):
            end = struct.unpack_from('<Q', v, self.SIZE - 8)[0]
            body = bytes(v[16:self.SIZE - 8])
            begin = struct.unpack_from('<Q', v, 8)[0]
            if begin != end:
                self.torn_retries += 1
                (default_backoff if backoff is None else backoff)(attempt)
                continue
            if end == 0:
                return None
            length = struct.unpack_from('<I', body, 0)[0]
            _require(0 < length <= self.SIZE - 32, 'verdict', 'verdict length')
            return validate_verdict(json.loads(body[8:8 + length]))
        raise TornRead('verdict stayed torn for %d attempts' % max_attempts)
