"""Host policy propagation and immutable visibility; CPU files, no native run."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from raum.perception import current_pose as cp
from raum.perception import checkpoint as checkpoint_module
from raum.policy import current_pose as policy_module
from test_received_inventory import _source, _context, _rows


def input_store(tmp_path, policy='per_publication'):
    store = cp.CompositePoseStore(tmp_path/'store', 'ep', None,
        dict(frequency_hz=100), os.getpid(), create=True, persistence_policy=policy)
    sources = [_source(tmp_path, 0)]
    rows = _rows(.1)
    return store, sources, rows, _context(sources, rows)


def publish_input(tmp_path, monkeypatch, policy='per_publication'):
    store, sources, rows, context = input_store(tmp_path, policy)
    proof = store.register_validated_input(context, sources, rows)
    # Private construction fixtures establish persistence only. The public
    # publish_native entry still rejects this unauthenticated synthetic state.
    snapshot = SimpleNamespace(revision=1, manifest_path=str(tmp_path/'native.json'),
        manifest_sha256='a'*64, geometry_signature='b'*64,
        metadata=dict(input_watermark_s=.1, completed_monotonic_s=101.,
            current_pose_c2w_cv=None, current_pose_time_s=None, current_pose_kind='unavailable',
            tracking_watermark_s=.1, imu_watermark_s=.1))
    ticks = iter([102., 103., 104.])
    monkeypatch.setattr(cp, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    def publish(check=None):
        return store._publish(snapshot, proof, None, False, sources[0]['anchor'],
            None, None, None, check)
    return store, proof, snapshot, publish


@pytest.mark.parametrize('bad', [None, True, 0, 'unknown', [], {}])
def test_invalid_host_policy_refused_before_output_creation(tmp_path, bad):
    with pytest.raises(ValueError, match='host persistence policy'):
        cp.CompositePoseStore(tmp_path/'missing', 'ep', None, {}, 1,
            create=True, persistence_policy=bad)
    assert not (tmp_path/'missing').exists()


def test_default_and_end_of_run_keep_identical_canonical_bytes_and_hashes(tmp_path, monkeypatch):
    real_sync = cp.os.fsync
    syncs = []
    def sync(fd):
        syncs.append(Path('/proc/self/fd/%d' % fd).resolve())
        real_sync(fd)
    monkeypatch.setattr(cp.os, 'fsync', sync)
    results = []
    for policy in ('per_publication', 'end_of_run'):
        syncs.clear()
        store, proof, _, publish = publish_input(tmp_path, monkeypatch, policy)
        publication, pin = publish()
        inventory = Path(proof.inventory_path).read_bytes()
        body = Path(pin.manifest_path).read_bytes()
        assert proof.inventory_sha256 == hashlib.sha256(inventory).hexdigest()
        assert publication['payload_sha256'] == hashlib.sha256(body).hexdigest()
        assert cp.is_validated_composite(pin)
        assert 'persistence_policy' not in json.loads(body)
        assert len(syncs) == (4 if policy == 'per_publication' else 0)
        # An independent reader sees the exact flushed/renamed artifacts even
        # though the end_of_run policy has issued no durability barrier yet.
        child = subprocess.run([sys.executable, '-c',
            'import hashlib,json,pathlib,sys;print(json.dumps([hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in sys.argv[1:]]))',
            proof.inventory_path, pin.manifest_path], capture_output=True, text=True, check=True)
        assert json.loads(child.stdout) == [proof.inventory_sha256, publication['payload_sha256']]
        results.append((inventory, body, publication))
        # Only this fixture's exclusive paths are retired between paired cases.
        Path(proof.inventory_path).unlink()
        Path(pin.manifest_path).unlink()
    assert results[0] == results[1]


@pytest.mark.parametrize('policy', ['per_publication', 'end_of_run'])
@pytest.mark.parametrize('damage', ['input', 'composite'])
def test_policy_never_weakens_readback_authentication(tmp_path, monkeypatch, policy, damage):
    real_read = Path.read_bytes
    target = 'input-' if damage == 'input' else 'composite-'
    def changed(path):
        return b'tampered' if path.name.startswith(target) else real_read(path)
    if damage == 'input':
        store, sources, rows, context = input_store(tmp_path, policy)
        monkeypatch.setattr(Path, 'read_bytes', changed)
        with pytest.raises(ValueError, match='immutable input inventory changed'):
            store.register_validated_input(context, sources, rows)
        assert not store._proofs
    else:
        store, _, _, publish = publish_input(tmp_path, monkeypatch, policy)
        before = set(cp._ATTEST)
        monkeypatch.setattr(Path, 'read_bytes', changed)
        with pytest.raises(ValueError, match='readback mismatch'):
            publish()
        assert set(cp._ATTEST) == before


@pytest.mark.parametrize('policy', ['per_publication', 'end_of_run'])
def test_cancellation_and_public_native_guard_remain_required(tmp_path, monkeypatch, policy):
    store, proof, snapshot, publish = publish_input(tmp_path, monkeypatch, policy)
    with pytest.raises(ValueError, match='authentic native snapshot'):
        store.publish_native(snapshot, {}, proof)
    before = set(cp._ATTEST)
    calls = []
    def cancel():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('cancelled before immutable rename')
    with pytest.raises(RuntimeError, match='cancelled before immutable rename'):
        publish(check=cancel)
    assert not list(store.root.glob('composite-*'))
    assert set(cp._ATTEST) == before


@pytest.mark.parametrize('policy', ['per_publication', 'end_of_run'])
def test_episode_deadline_not_extended_by_persistence_policy(tmp_path, monkeypatch, policy):
    _, _, _, publish = publish_input(tmp_path, monkeypatch, policy)
    ticks = iter([102., 401.])
    monkeypatch.setattr(cp, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    before = set(cp._ATTEST)
    with pytest.raises(ValueError, match='host completion chronology'):
        publish()
    assert set(cp._ATTEST) == before


def test_default_store_still_fsyncs_without_an_explicit_policy(tmp_path, monkeypatch):
    store = cp.CompositePoseStore(tmp_path/'store', 'ep', None, {}, 1, create=True)
    sources = [_source(tmp_path, 0)]
    rows = _rows(.1)
    calls = []
    real_sync = cp.os.fsync
    monkeypatch.setattr(cp.os, 'fsync', lambda fd: calls.append(fd) or real_sync(fd))
    store.register_validated_input(_context(sources, rows), sources, rows)
    assert store.persistence_policy == 'per_publication' and len(calls) == 2


@pytest.mark.parametrize('failure', [False, True])
def test_end_of_run_requires_real_checkpoint_for_crash_durability(tmp_path, monkeypatch, failure):
    # Exercise the real checkpoint over an actual flushed inventory. Its native
    # authentication reports no native publications, so this is no flight claim.
    output = tmp_path/'episode'
    store, sources, rows, context = input_store(output, 'end_of_run')
    store.register_validated_input(context, sources, rows)
    original = {p:p.read_bytes() for p in output.rglob('*') if p.is_file()}
    calls = []
    real_sync = checkpoint_module.os.fsync
    def sync(fd):
        path = Path('/proc/self/fd/%d' % fd).resolve()
        calls.append(path)
        if failure and path.is_file() and path.is_relative_to(output):
            raise OSError('deferred checkpoint fsync failed')
        return real_sync(fd)
    monkeypatch.setattr(checkpoint_module.os, 'fsync', sync)
    result = checkpoint_module.checkpoint(output, remaining_owners={})
    assert result['complete'] is (not failure)
    assert result['receipt_durable'] is (not failure)
    assert any(path.is_relative_to(output) for path in calls)
    assert {p:p.read_bytes() for p in original} == original
    if failure:
        assert 'deferred checkpoint fsync failed' in result['error']


def stub_native_parent(monkeypatch, *, initialized=True, acknowledged='end_of_run'):
    closed = []
    def parent(self, config, record):
        self.config, self.record = config, record
        self.store = object()
        self.client = SimpleNamespace(native_pid=os.getpid(), initialized=initialized,
            persistence_policy=acknowledged, close=lambda: closed.append(True))
    monkeypatch.setattr(policy_module.RoomSensorConsumer, '__init__', parent)
    return closed


def consumer_config(tmp_path, policy='end_of_run'):
    value = dict(output_dir=str(tmp_path), episode_id='ep', initial_calibration={})
    if policy is not None:
        value['persistence_policy'] = policy
    return value


def test_current_consumer_propagates_checked_policy_and_truthful_setup_receipt(tmp_path, monkeypatch):
    closed = stub_native_parent(monkeypatch)
    events = []
    consumer = policy_module.CurrentPoseConsumer(consumer_config(tmp_path), events.append)
    assert consumer.composite_store.persistence_policy == 'end_of_run'
    assert not closed and len(events) == 1
    row = events[0]
    assert row['requested_policy'] == row['native_acknowledged_policy'] == row['host_effective_policy'] == 'end_of_run'
    assert row['crash_durability'] == 'requires successful post-reap full checkpoint'
    assert 'durable' not in row['publication_visibility']


@pytest.mark.parametrize('policy', [None, 'per_publication'])
def test_historical_default_adds_no_setup_record(tmp_path, monkeypatch, policy):
    stub_native_parent(monkeypatch, acknowledged='per_publication')
    events = []
    consumer = policy_module.CurrentPoseConsumer(consumer_config(tmp_path, policy), events.append)
    assert consumer.composite_store.persistence_policy == 'per_publication' and events == []


@pytest.mark.parametrize('initialized,acknowledged', [(False,'end_of_run'), (True,'per_publication')])
def test_buffering_requires_successful_matching_native_ack(tmp_path, monkeypatch, initialized, acknowledged):
    closed = stub_native_parent(monkeypatch, initialized=initialized, acknowledged=acknowledged)
    with pytest.raises(ValueError, match='native persistence acknowledgement'):
        policy_module.CurrentPoseConsumer(consumer_config(tmp_path), lambda row: None)
    assert closed == [True] and not (tmp_path/'current_pose').exists()
