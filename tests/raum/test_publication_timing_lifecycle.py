"""CPU lifecycle contracts for the optional, post-owner timing sidecar."""
import copy
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from raum.policy import unified
from raum.policy.current_pose import RaumCurrentPoseAgent


def agent(tmp_path, recorder=None):
    value = unified.RaumUnifiedAgent.__new__(unified.RaumUnifiedAgent)
    value.ledger = tmp_path / 'joint-events.jsonl'
    value.ledger.write_bytes(b'{"event":"owner_stopped"}\n')
    value._log_lock = threading.Lock()
    value.config = {'episode_id': 'cpu-episode'}
    value.planner = None
    if recorder is not None:
        value._publication_timing = recorder
    return value


def test_default_off_keeps_original_receipt_and_creates_no_sidecar(tmp_path):
    value = agent(tmp_path)
    receipt = value.finalize_diagnostics(deadline_monotonic_s=time.monotonic() + 10)
    assert receipt['clean'] and receipt['file_fsync'] and receipt['directory_fsync']
    assert 'publication_timing' not in receipt
    assert not (tmp_path / 'publication-timing.json').exists()


def test_real_export_occurs_after_journal_barrier_and_is_cached(tmp_path, monkeypatch):
    from raum.perception.publication_timing import BoundedPublicationTiming
    recorder = BoundedPublicationTiming(8)
    with recorder.bind(operation='cpu').span('readback'):
        pass
    value = agent(tmp_path, recorder)
    calls = []
    real_fsync = os.fsync
    def sync(fd):
        calls.append(os.readlink(f'/proc/self/fd/{fd}'))
        return real_fsync(fd)
    monkeypatch.setattr(os, 'fsync', sync)
    deadline = time.monotonic() + 10
    receipt = value.finalize_diagnostics(deadline_monotonic_s=deadline)
    sidecar = receipt['publication_timing']
    assert receipt['clean'] and sidecar['status'] == 'completed' and sidecar['complete']
    assert calls[0] == str(value.ledger) and calls[1] == str(tmp_path)
    assert str(tmp_path / 'publication-timing.json') in calls[2:]
    data = Path(sidecar['path']).read_bytes()
    assert sidecar['sha256'] == hashlib.sha256(data).hexdigest()
    assert json.loads(data)['header']['deadline_monotonic_s'] == deadline
    before = len(calls)
    receipt['publication_timing']['sha256'] = 'caller mutation'
    again = value.finalize_diagnostics(deadline_monotonic_s=deadline)
    assert again['publication_timing']['sha256'] != 'caller mutation' and len(calls) == before


class Exporter:
    max_events = 5
    def __init__(self, action):
        self.action = action
        self.calls = 0
    def export(self, path, **header):
        self.calls += 1
        return self.action(path, header)


def test_export_failure_is_sticky_and_preserves_nested_receipt(tmp_path):
    def fail(path, header):
        error = OSError('injected directory fsync failure')
        error.receipt = {'path': str(path), 'phase': 'directory_fsync', 'complete': False}
        raise error
    recorder = Exporter(fail)
    value = agent(tmp_path, recorder)
    with pytest.raises(OSError) as caught:
        value.finalize_diagnostics(deadline_monotonic_s=time.monotonic() + 10)
    receipt = caught.value.receipt
    assert receipt['status'] == 'failed' and receipt['clean'] is False
    assert receipt['publication_timing']['failure_receipt']['phase'] == 'directory_fsync'
    with pytest.raises(RuntimeError, match='previously failed'):
        value.finalize_diagnostics(deadline_monotonic_s=time.monotonic() + 10)
    assert recorder.calls == 1


def test_incomplete_export_cannot_make_cleanup_clean(tmp_path):
    value = agent(tmp_path, Exporter(lambda path, header: {'path': str(path), 'complete': False}))
    with pytest.raises(RuntimeError, match='incomplete') as caught:
        value.finalize_diagnostics(deadline_monotonic_s=time.monotonic() + 10)
    assert caught.value.receipt['clean'] is False


def test_real_exclusive_sidecar_rejects_preexisting_output(tmp_path):
    from raum.perception.publication_timing import BoundedPublicationTiming, PublicationTimingExportError
    recorder = BoundedPublicationTiming(8)
    value = agent(tmp_path, recorder)
    original = b'preserve previous failed attempt\n'
    path = tmp_path / 'publication-timing.json'
    path.write_bytes(original)
    with pytest.raises(PublicationTimingExportError) as caught:
        value.finalize_diagnostics(deadline_monotonic_s=time.monotonic() + 10)
    receipt = caught.value.receipt
    assert receipt['clean'] is False and path.read_bytes() == original
    assert receipt['publication_timing']['failure_receipt']['error'].startswith('FileExistsError:')


def test_live_owner_blocks_export(tmp_path):
    entered, release = threading.Event(), threading.Event()
    owner = threading.Thread(target=lambda: (entered.set(), release.wait(5)))
    owner.start()
    assert entered.wait(1)
    recorder = Exporter(lambda path, header: pytest.fail('export ran while owner was live'))
    value = agent(tmp_path, recorder)
    value.thread = owner
    try:
        with pytest.raises(RuntimeError, match='stopped owners') as caught:
            value.finalize_diagnostics(deadline_monotonic_s=time.monotonic() + 10)
        assert caught.value.receipt['clean'] is False and recorder.calls == 0
    finally:
        release.set()
        owner.join(2)


def test_final_clock_rejects_export_that_returns_after_original_deadline(tmp_path, monkeypatch):
    clock = [100.]
    monkeypatch.setattr(unified, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    def late(path, header):
        assert header['deadline_monotonic_s'] == 110.
        clock[0] = 111.
        return {'path': str(path), 'complete': True}
    value = agent(tmp_path, Exporter(late))
    with pytest.raises(TimeoutError) as caught:
        value.finalize_diagnostics(deadline_monotonic_s=110.)
    receipt = caught.value.receipt
    assert not receipt['clean'] and not receipt['within_deadline']
    assert receipt['original_deadline_monotonic_s'] == 110.


@pytest.mark.parametrize('capacity', [True, -1, 200001, 1.5, '2', None])
def test_bad_option_is_rejected_before_native_configuration(monkeypatch, capacity):
    monkeypatch.setattr(RaumCurrentPoseAgent, '__init__',
                        lambda *args, **kwargs: pytest.fail('invalid option reached base'))
    with pytest.raises(ValueError, match='publication_timing_max_events'):
        unified.RaumUnifiedAgent(publication_timing_max_events=capacity)


@pytest.mark.parametrize('capacity', [0, 8])
def test_option_never_reaches_native_or_serialized_config(monkeypatch, capacity):
    observed = {}
    def base(self, **options):
        observed.update(copy.deepcopy(options))
        self.config = {'episode_id': 'ep'}
    monkeypatch.setattr(RaumCurrentPoseAgent, '__init__', base)
    value = unified.RaumUnifiedAgent(publication_timing_max_events=capacity)
    assert 'publication_timing_max_events' not in observed
    assert 'publication_timing_max_events' not in value.config
    assert (value._publication_timing is None) == (capacity == 0)
    if capacity:
        assert value._publication_timing.max_events == capacity


def test_configure_consumer_binds_only_native_writer_store(tmp_path, monkeypatch):
    from raum.perception.publication_timing import BoundedPublicationTiming
    value = unified.RaumUnifiedAgent.__new__(unified.RaumUnifiedAgent)
    value.config = {'episode_id': 'ep', 'depth_validity_policy': 'strict_positive_v1'}
    value._unified_prepared = True
    value.planner = value.maps = object()
    value.planner_owner = threading.get_ident() + 1
    value._publication_timing = BoundedPublicationTiming(8)
    records = []
    value._record = records.append
    consumer = SimpleNamespace(
        composite_store=SimpleNamespace(root=tmp_path, timing=None),
        client=SimpleNamespace(native_pid=os.getpid(), joint_state_root=tmp_path, transport='cpu_fixture'))
    reader_store = object()
    monkeypatch.setattr(unified, 'JointStateStore', lambda *args, **kwargs: reader_store)
    value._configure_consumer(consumer)
    assert value.planner_store is reader_store
    with consumer.composite_store.timing.span('cpu_binding'):
        pass
    event = value._publication_timing.snapshot()['events'][0]
    assert event['episode_id'] == 'ep' and event['native_pid'] == os.getpid()
    assert event['owner'] == 'unified_native'
    assert records[-1]['event'] == 'unified_method_owners'
