"""Selected method failures and boundaries; no archived-test/experiment imports."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from raum.agent import build
from raum.native import worker_entry
from raum.perception.direct_client import DirectCurrentPoseClient
from raum.perception.worker_client import NativeWorkerError
from raum.planning.evidence import validate_se3
from raum.planning.regions import partition_free_cells
from raum.policy.room_priority import RoomPriorityScheduler
from raum.visualization import decode_current_pose


def test_factory_cannot_request_gt_inputs():
    assert build.activebench_factory_inputs == {'schema': 'activebench_factory_inputs_v1', 'requires': []}
    with pytest.raises(ValueError, match='minimal causal'):
        build({'input_mode': 'all_gt'})


def test_direct_native_client_rejects_foreign_thread():
    client = DirectCurrentPoseClient.__new__(DirectCurrentPoseClient)
    client._direct_owner = threading.get_ident()
    errors = []
    def foreign():
        try:
            client._owner()
        except NativeWorkerError as error:
            errors.append(str(error))
    thread = threading.Thread(target=foreign)
    thread.start(); thread.join(timeout=1.)
    assert not thread.is_alive() and errors == ['direct native calls require the original perception owner']


def test_full_roll_is_preserved_and_reflection_rejected():
    angle = .47
    pose = np.eye(4)
    pose[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    pose[:3, 3] = [1.2, -2., 3.]
    assert np.array_equal(validate_se3(pose), pose)
    reflected = pose.copy(); reflected[:3, 0] *= -1
    with pytest.raises(ValueError):
        validate_se3(reflected)


def event(revision=1):
    return dict(current_region_id='A', revision_id=revision, source_ids=['s%da' % revision, 's%db' % revision],
        source_time_s=float(revision), charged_time_s=float(revision), finite=True,
        metric_qualified=True, gauge_valid=True, geometry_valid=True, stable_identity=True,
        topology_unknown=False, reliable_anchor_ids=['a%d' % i for i in range(16)],
        reliable_cells=['c%d' % i for i in range(100)], frontier_positive=False, unknown_boundary=False)


def candidate(name='local', kind='static', region='A', gain=.005):
    return dict(row_id=name, position_id=name, heading_id='h0', priority_class=kind,
        region_id=region, gain=gain, full_execution_s=1., eligible=True, feasible=True)


def test_missing_evidence_cannot_saturate_room():
    scheduler = RoomPriorityScheduler()
    for revision in range(1, 6):
        result = scheduler.update(event(revision), [])
    assert result['current_static_status'] == 'active'
    assert result['current_static_reason'] == 'candidate_missing'
    assert result['selected'] is None


def test_global_utility_cannot_overrule_active_local_priority():
    scheduler = RoomPriorityScheduler()
    rows = [candidate(), candidate('global', 'discovery', 'B', 999.)]
    for revision in range(1, 6):
        result = scheduler.update(event(revision), rows)
        assert result['selected']['row_id'] == 'local'
        assert result['current_static_status'] == 'active'


def test_asymmetric_navigation_graph_is_rejected():
    a, b = (0, 0, 0), (1, 0, 0)
    with pytest.raises(ValueError):
        partition_free_cells({a, b}, graph={a: [(b, 1.)], b: []})


def write_json(path, value):
    raw = json.dumps(value, allow_nan=False).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def publication(tmp_path):
    angle = .35
    pose = np.eye(4)
    pose[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    native = dict(episode_id='episode', revision=3, finite_state_status=True, metric_initialized=True,
        estimator_world_gauge='native_estimated_world_no_GT_orientation')
    native_path = tmp_path/'native.json'; native_sha = write_json(native_path, native)
    payload = dict(schema='activebench_current_pose_composite_v1', host_revision=7,
        episode_id='episode', received_context={'epoch_monotonic_s': 100.},
        native_manifest_path=str(native_path), native_manifest_sha256=native_sha,
        calibration={'intrinsics_px': [415., 415., 319.5, 239.5]},
        pose_context=dict(kind='imu_prediction', native_current_pose_kind='retained_stale',
            time_s=2.1, T_world_camera=pose.tolist()))
    path = tmp_path/'composite.json'; digest = write_json(path, payload)
    value = dict(state_ref=dict(revision=7, payload_ref=str(path), source_watermark_s=2.1), payload_sha256=digest)
    return value, payload, native, pose


def test_explicit_observer_codec_keeps_full_pose_and_unaligned_gauge(tmp_path, publication):
    value, _, _, pose = publication
    decoded = decode_current_pose(value, episode_root=tmp_path, epoch_monotonic_s=100., episode_id='episode')
    estimate = decoded['estimate']
    assert np.array_equal(estimate['matrix'], pose)
    assert estimate['frame'] == 'map_est_native'
    assert estimate['kind'] == 'imu_prediction' and estimate['native_base_kind'] == 'retained_stale'
    assert decoded['revision'] == 7 and estimate['native_revision'] == 3
    assert 'separate unaligned gauge' in decoded['status']


def test_codec_rejects_hash_cross_episode_and_gt_gauge(tmp_path, publication):
    value, payload, native, _ = publication
    with pytest.raises(ValueError, match='cross-episode'):
        decode_current_pose(value, episode_root=tmp_path, episode_id='wrong')
    with pytest.raises(ValueError, match='epoch'):
        decode_current_pose(value, episode_root=tmp_path, epoch_monotonic_s=101.)
    broken = copy.deepcopy(value); broken['payload_sha256'] = '0'*64
    with pytest.raises(ValueError, match='SHA256'):
        decode_current_pose(broken, episode_root=tmp_path)
    native['estimator_world_gauge'] = 'scene_gt_zup'
    payload['native_manifest_sha256'] = write_json(Path(payload['native_manifest_path']), native)
    value['payload_sha256'] = write_json(Path(value['state_ref']['payload_ref']), payload)
    with pytest.raises(ValueError, match='unknown estimator gauge'):
        decode_current_pose(value, episode_root=tmp_path)


def terminal_module():
    spec = importlib.util.spec_from_file_location('_raum_native_contract_' + str(threading.get_ident()), worker_entry())
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# The same factory sequence, in a fresh interpreter with this process's sys.path
# and (monkeypatched) environment. CUDA initialization is process-global and
# irreversible, so in a shared pytest process an earlier CUDA test (e.g.
# test_loop_speed_planning's CUDA adapter checks) would otherwise be reported
# as this factory path initializing CUDA.
FRESH_FACTORY_PROBE = '''
import importlib.util, json, sys
sys.path[:] = json.loads(sys.argv[1])
from pathlib import Path
from raum.native import worker_entry
spec = importlib.util.spec_from_file_location('_raum_native_contract_fresh', worker_entry())
entry = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = entry
spec.loader.exec_module(entry)
entry.verify_manifest()
seed, held = entry.inertial.load_factories()
composed = entry.inertial.worker_class(seed, held, held.scale.load_cached())
row = dict(seed=str(Path(seed.__file__).resolve()),
    ast_verified=held.scale.corrected_ast()[1]['AST_inverse_identity_verified'],
    inertial_worker=any(cls.__name__ == 'InertialWorker' for cls in composed.__mro__),
    variant=entry.factory_origins()['variant'])
import torch
row['cuda_initialized'] = torch.cuda.is_initialized()
print('FRESH_FACTORY_PROBE ' + json.dumps(row))
'''


def fresh_factory_probe():
    result = subprocess.run([sys.executable, '-c', FRESH_FACTORY_PROBE, json.dumps(sys.path)],
        cwd=worker_entry().parents[4], env=dict(os.environ), capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-4000:]
    rows = [line for line in result.stdout.splitlines() if line.startswith('FRESH_FACTORY_PROBE ')]
    assert len(rows) == 1, result.stdout[-4000:]
    return json.loads(rows[0].split(' ', 1)[1])


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason='Qualified native bundle requires CPython3.12')
def test_native_manifest_and_relocated_seed_tamper_rejected(tmp_path):
    entry = terminal_module()
    original = entry.MANIFEST_PATH.read_text()
    corrupt = tmp_path/'manifest.json'; corrupt.write_text(original + ' ')
    entry.MANIFEST_PATH = corrupt
    with pytest.raises(ValueError, match='provenance manifest'):
        entry.verify_manifest()
    trusted = json.loads(original)
    relocated_seed = 'native/native_seed_receipt_worker.py'
    trusted['held_sources'][relocated_seed] = '0'*64
    corrupt.write_text(json.dumps(trusted))
    entry.MANIFEST_SHA256 = hashlib.sha256(corrupt.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='identity mismatch'):
        entry.verify_manifest()


def test_monorepo_guard_rejects_loaded_sibling_source(monkeypatch, tmp_path):
    from raum.native import loaded_source_origins, MONOREPO_VARIANT
    monkeypatch.setitem(sys.modules, 'geom.wrong_origin_contract',
                        SimpleNamespace(__file__=str(tmp_path/'sibling.py')))
    with pytest.raises(ValueError, match='non-monorepo estimator source loaded'):
        loaded_source_origins(variant=MONOREPO_VARIANT)
    # Explicit historical variants retain their original selectable source roots.
    result = loaded_source_origins(variant='historical_contract')
    assert not result['modules']['geom.wrong_origin_contract']['within_vendor_root']


def test_moge_manifest_and_source_tamper_rejected(tmp_path):
    root = worker_entry().parents[4]/'native'
    spec = importlib.util.spec_from_file_location('_moge_provenance_contract', root/'source_provenance.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = root/'thirdparty/MoGe'
    commit = '74fbce054ebed49800de42d0ad0e83495065719a'
    assert module.verify_moge_source(source, commit) == commit
    copied = tmp_path/'MoGe'
    shutil.copytree(source, copied)
    changed = copied/'moge/model/v3.py'
    changed.write_bytes(changed.read_bytes() + b'\n# source tamper\n')
    with pytest.raises(RuntimeError, match='source identity mismatch'):
        module.verify_moge_source(copied, commit)
    manifest = copied/'source_manifest.json'
    manifest.write_bytes(manifest.read_bytes() + b' ')
    with pytest.raises(RuntimeError, match='unknown vendored MoGe source manifest'):
        module.verify_moge_source(copied, commit)


def test_frontend_imu_prefixes_preserve_native_bracket_and_full_hash():
    from raum.perception.current_pose import _frontend_prefixes
    rows = np.zeros((4, 7), dtype='<f8'); rows[:, 0] = [0., .01, .02, .03]
    sources = [dict(source_index=i, time=t) for i, t in enumerate([.01, .015, .02, .025])]
    for actual, expected in ((rows, [2, 3, 3, 4]), (rows[:0], [0, 0, 0, 0])):
        context = dict(received_imu_sha256=hashlib.sha256(actual.tobytes()).hexdigest())
        value = _frontend_prefixes(context, sources, actual)
        assert value['imu_start_s'] == (0. if len(actual) else None)
        for checkpoint, source, count in zip(value['checkpoints'], sources, expected):
            assert checkpoint == dict(source_index=source['source_index'], imu_count=count,
                imu_end_s=float(actual[count-1, 0]) if count else None,
                imu_sha256=hashlib.sha256(actual[:count].tobytes()).hexdigest())
        with pytest.raises(ValueError, match='full IMU prefix changed'):
            _frontend_prefixes(dict(received_imu_sha256='0'*64), sources, actual)


def test_failed_direct_frontend_registration_latches_and_forbids_ingest(tmp_path):
    for native_error in (True, False):
        client = DirectCurrentPoseClient.__new__(DirectCurrentPoseClient)
        client._direct_owner = threading.get_ident()
        client.initialized, client._closed, client._pending = True, False, None
        client._direct_failure, client._sequence = None, 1
        client.episode_id, client.joint_state_root = 'episode', str(tmp_path/'native/joint_state')
        def register(*, policy, sink):
            assert policy == 'frontend_pose_commit_v1' and callable(sink)
            if native_error:
                raise RuntimeError('native registration failed')
            return {}  # A real native ACK with missing identity must fail closed.
        client._native_worker = SimpleNamespace(register_frontend_pose_sink=register)
        error = RuntimeError if native_error else ValueError
        with pytest.raises(error):
            client.register_frontend_pose_sink(policy='frontend_pose_commit_v1', sink=lambda ref: None)
        failure = client._direct_failure
        assert failure and ('native registration failed' if native_error else 'identity mismatch') in failure
        with pytest.raises(NativeWorkerError, match='no continuation or restart'):
            client._request('ingest_joint', {})
        assert client._direct_failure == failure
