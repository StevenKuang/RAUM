"""Actual tiny immutable files and synthetic operands; no native/GPU processes."""
import hashlib
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import raum.perception.current_pose as cp
import raum.perception.publication_timing as pt
from test_received_inventory import _source, _context, _rows


def make_input(tmp_path, timing=None):
    store = cp.CompositePoseStore(tmp_path/'store', 'ep', None, dict(frequency_hz=100), os.getpid(), create=True, timing=timing)
    sources = [_source(tmp_path, 0)]
    rows = _rows(.1)
    return store, sources, rows, _context(sources, rows)


def make_publication(tmp_path, monkeypatch, timing=None):
    store, sources, rows, context = make_input(tmp_path, timing)
    proof = store.register_validated_input(context, sources, rows)
    # Unit-only synthetic native metadata. Public publish_native independently
    # rejects this unauthenticated snapshot; private construction is tested here.
    snapshot = SimpleNamespace(revision=1, manifest_path=str(tmp_path/'native.json'), manifest_sha256='a'*64,
        geometry_signature='b'*64, metadata=dict(input_watermark_s=.1, completed_monotonic_s=101.,
            current_pose_c2w_cv=None, current_pose_time_s=None, current_pose_kind='unavailable',
            tracking_watermark_s=.1, imu_watermark_s=.1))
    clock = iter([102., 103., 104.])
    # Only the original publication module clock is controlled; diagnostic clocks
    # remain real and independent, so deterministic original call count is tested.
    monkeypatch.setattr(cp, 'time', SimpleNamespace(monotonic=lambda: next(clock)))
    def publish(check=None, frontend=None):
        return store._publish(snapshot, proof, None, False, sources[0]['anchor'], None, None, None, check, frontend=frontend)
    return store, proof, snapshot, publish


@pytest.mark.parametrize('limit',[0,True,-1,200001,1.5])
def test_invalid_recorder_bound(limit):
    with pytest.raises(ValueError):pt.BoundedPublicationTiming(limit)


def test_actual_identity_bounds_errors_and_snapshot_detachment():
    recorder=pt.BoundedPublicationTiming(2);trace=recorder.bind(operation='test',sequence=3)
    with trace.span('ok'):pass
    with pytest.raises(ValueError,match='original'):
        with trace.span('failed'):raise ValueError('original')
    with trace.span('dropped'):pass
    data=recorder.snapshot()
    assert len(data['events'])==2 and data['dropped_events']==1 and data['error_events']==1 and not data['complete']
    event=data['events'][0]
    assert event['pid']==os.getpid() and event['thread_id']==threading.get_ident()
    assert event['begin_monotonic_s']<=event['end_monotonic_s'] and event['sequence']==3
    data['events'][0]['stage']='changed'
    assert recorder.snapshot()['events'][0]['stage']=='ok'


@pytest.mark.parametrize('metadata',[{'array':np.zeros(1)},{'nested':{}},{'nan':float('nan')},{'text':'x'*4097},{'pid':0}])
def test_only_bounded_scalars_and_actual_identity(metadata):
    with pytest.raises((ValueError,TypeError)):pt.BoundedPublicationTiming(1).bind(**metadata)


def test_error_event_does_not_mean_incomplete_collection():
    recorder=pt.BoundedPublicationTiming(1)
    with pytest.raises(cp.FrontendPoseAbstained):
        with recorder.bind().span('normal_abstention'):raise cp.FrontendPoseAbstained('expired')
    assert recorder.snapshot()['complete'] and recorder.snapshot()['error_events']==1


def test_exclusive_durable_export_and_post_export_seal(tmp_path):
    recorder=pt.BoundedPublicationTiming(3);trace=recorder.bind(role='owner')
    with trace.span('work'):pass
    out=tmp_path/'timing.json';receipt=recorder.export(out,source_sha256='a'*64)
    assert receipt['complete'] and receipt['sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    assert json.loads(out.read_bytes())['events'][0]['stage']=='work'
    with pytest.raises(RuntimeError,match='sealed'):
        with trace.span('too_late'):pass
    second=pt.BoundedPublicationTiming(1)
    with pytest.raises(pt.PublicationTimingExportError) as error:second.export(out)
    assert isinstance(error.value.__cause__,FileExistsError) and not error.value.receipt['complete']


def test_active_export_refused_and_original_span_survives(tmp_path):
    recorder=pt.BoundedPublicationTiming(1)
    with recorder.bind().span('active'):
        with pytest.raises(pt.PublicationTimingExportError,match='inactive'):recorder.export(tmp_path/'active.json')
    assert not (tmp_path/'active.json').exists() and recorder.snapshot()['complete']


def test_late_export_preserves_truthful_durable_file(tmp_path,monkeypatch):
    values=iter([10.,12.,12.1]);monkeypatch.setattr(pt,'time',SimpleNamespace(monotonic=lambda:next(values)))
    recorder=pt.BoundedPublicationTiming(1)
    with pytest.raises(pt.PublicationTimingExportError) as error:recorder.export(tmp_path/'late.json',deadline_monotonic_s=11.)
    assert (tmp_path/'late.json').exists() and error.value.receipt['sha256']
    assert not error.value.receipt['complete'] and 'exceeded' in str(error.value)


def test_export_fsync_failure_preserves_partial_file(tmp_path,monkeypatch):
    def fail(_):raise OSError('fixture fsync')
    monkeypatch.setattr(pt.os,'fsync',fail)
    with pytest.raises(pt.PublicationTimingExportError,match='fixture fsync') as error:
        pt.BoundedPublicationTiming(1).export(tmp_path/'partial.json')
    assert (tmp_path/'partial.json').exists() and not error.value.receipt['complete']


def test_register_immutable_inventory_identical_and_stages(tmp_path):
    recorder=pt.BoundedPublicationTiming(100)
    store,sources,rows,context=make_input(tmp_path,recorder.bind(episode='ep'))
    proof=store.register_validated_input(context,sources,rows)
    expected=cp._canonical(dict(received_context=context,sources=sources))
    assert Path(proof.inventory_path).read_bytes()==expected
    assert proof.inventory_sha256==hashlib.sha256(expected).hexdigest()
    stages=[e['stage'] for e in recorder.snapshot()['events']]
    assert stages==['validation','canonical','open','write','flush','file_fsync','rename','directory_open','directory_fsync','directory_close','readback','proof_completion']
    # Reusing identical durable input does not introduce extra fsyncs.
    store.register_validated_input(context,sources,rows)
    assert [e['stage'] for e in recorder.snapshot()['events']][len(stages):]==['validation','canonical','readback','proof_completion']


def test_input_readback_failure_never_mints_proof(tmp_path,monkeypatch):
    recorder=pt.BoundedPublicationTiming(30);store,sources,rows,context=make_input(tmp_path,recorder.bind())
    original=Path.read_bytes
    def tamper(path):return b'changed' if path.name.startswith('input-') else original(path)
    monkeypatch.setattr(Path,'read_bytes',tamper)
    with pytest.raises(ValueError,match='immutable input inventory changed'):store.register_validated_input(context,sources,rows)
    assert not store._proofs and store._last_sequence==-1
    assert recorder.snapshot()['events'][-1]['stage']=='readback' and recorder.snapshot()['events'][-1]['status']=='error'


def test_validation_failure_is_recorded_without_io(tmp_path):
    recorder=pt.BoundedPublicationTiming(10);store,sources,rows,context=make_input(tmp_path,recorder.bind())
    context['received_rgb_inventory_sha256']='0'*64
    with pytest.raises(ValueError,match='inventory mismatch'):store.register_validated_input(context,sources,rows)
    assert not list(store.root.iterdir()) and recorder.snapshot()['events'][0]['status']=='error'


def test_publication_readback_precedes_pin_and_original_clocks(tmp_path,monkeypatch):
    recorder=pt.BoundedPublicationTiming(50)
    store,proof,snapshot,publish=make_publication(tmp_path,monkeypatch,recorder.bind())
    publication,pin=publish()
    assert cp.is_validated_composite(pin) and publication['state_ref']['completed_monotonic_s']==103.
    assert publication['state_ref']['published_monotonic_s']==104.
    body=json.loads(Path(pin.manifest_path).read_bytes())
    assert body['composition_before_persistence_monotonic_s']==102.
    stages=[e['stage'] for e in recorder.snapshot()['events'] if e['operation']=='publish']
    assert stages==['validation','canonical','open','write','flush','file_fsync','cancellation_check','rename','directory_open','directory_fsync','directory_close','readback','cancellation_check','publication_completion']


@pytest.mark.parametrize('fault',['file_fsync','directory_fsync','rename','readback','cancel_before_rename','cancel_after_readback','deadline'])
def test_failed_publication_never_mints_pin(tmp_path,monkeypatch,fault):
    recorder=pt.BoundedPublicationTiming(60);store,proof,snapshot,publish=make_publication(tmp_path,monkeypatch,recorder.bind())
    before=set(cp._ATTEST)
    if fault in ('file_fsync','directory_fsync'):
        count=[0];original=cp.os.fsync
        def fail(fd):
            count[0]+=1
            if count[0]==(1 if fault=='file_fsync' else 2):raise OSError('fixture durability')
            return original(fd)
        monkeypatch.setattr(cp.os,'fsync',fail)
    if fault=='rename':monkeypatch.setattr(cp.os,'rename',lambda *_:(_ for _ in ()).throw(OSError('fixture rename')))
    if fault=='readback':
        original=Path.read_bytes
        monkeypatch.setattr(Path,'read_bytes',lambda path:b'bad' if path.name.startswith('composite-') else original(path))
    calls=[0]
    def check():
        calls[0]+=1
        if (fault=='cancel_before_rename' and calls[0]==2) or (fault=='cancel_after_readback' and calls[0]==3):raise RuntimeError('fixture cancelled')
    if fault=='deadline':
        # Keep composition in deadline but original completed clock beyond it.
        values=iter([102.,401.]);monkeypatch.setattr(cp,'time',SimpleNamespace(monotonic=lambda:next(values)))
    with pytest.raises((ValueError,OSError,RuntimeError)):publish(check=check)
    assert set(cp._ATTEST)==before
    assert any(e['status']=='error' for e in recorder.snapshot()['events'])


def test_off_has_original_clock_count_and_no_diagnostic_clock(tmp_path,monkeypatch):
    monkeypatch.setattr(pt,'time',SimpleNamespace(monotonic=lambda:pytest.fail('diagnostic clock while disabled')))
    store,proof,snapshot,publish=make_publication(tmp_path,monkeypatch)
    publication,pin=publish()
    assert publication['state_ref']['completed_monotonic_s']==103. and cp.is_validated_composite(pin)


def test_on_off_identical_bytes_and_real_io_order(tmp_path,monkeypatch):
    operations=[];runs=[]
    original_open=Path.open;original_fsync=os.fsync;original_rename=os.rename
    original_os_open=os.open;original_close=os.close
    class Stream:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):self.stream.__enter__();return self
        def __exit__(self,*args):operations.append('file_close');return self.stream.__exit__(*args)
        def write(self,data):operations.append('write');return self.stream.write(data)
        def flush(self):operations.append('flush');return self.stream.flush()
        def fileno(self):return self.stream.fileno()
    def opened(path,*args,**kwargs):
        stream=original_open(path,*args,**kwargs)
        if args and args[0]=='xb' and path.name.startswith('.'):
            operations.append('file_open');return Stream(stream)
        return stream
    def fsync(fd):operations.append('fsync');return original_fsync(fd)
    def rename(*args):operations.append('rename');return original_rename(*args)
    def directory_open(*args,**kw):operations.append('directory_open');return original_os_open(*args,**kw)
    def close(fd):operations.append('directory_close');return original_close(fd)
    monkeypatch.setattr(Path,'open',opened);monkeypatch.setattr(os,'fsync',fsync)
    monkeypatch.setattr(os,'rename',rename);monkeypatch.setattr(os,'open',directory_open);monkeypatch.setattr(os,'close',close)
    for timing in (None,pt.BoundedPublicationTiming(80).bind()):
        operations.clear()
        store,proof,snapshot,publish=make_publication(tmp_path,monkeypatch,timing)
        publication,pin=publish()
        runs.append((Path(proof.inventory_path).read_bytes(),Path(pin.manifest_path).read_bytes(),publication,list(operations)))
        # Only these two exact unit-fixture outputs are replaced for the paired run.
        Path(proof.inventory_path).unlink();Path(pin.manifest_path).unlink()
    assert runs[0]==runs[1]
    assert runs[0][3]==['file_open','write','flush','fsync','file_close','rename','directory_open','fsync','directory_close']*2


@pytest.mark.parametrize('fault',['open','write','flush','directory_open','directory_close'])
def test_actual_io_failures_never_mint_publication(tmp_path,monkeypatch,fault):
    recorder=pt.BoundedPublicationTiming(60);store,proof,snapshot,publish=make_publication(tmp_path,monkeypatch,recorder.bind())
    before=set(cp._ATTEST)
    original_open=Path.open
    class BrokenStream:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):self.stream.__enter__();return self
        def __exit__(self,*args):return self.stream.__exit__(*args)
        def write(self,data):
            if fault=='write':raise OSError('fixture write')
            return self.stream.write(data)
        def flush(self):
            if fault=='flush':raise OSError('fixture flush')
            return self.stream.flush()
        def fileno(self):return self.stream.fileno()
    def opened(path,*args,**kwargs):
        if args and args[0]=='xb' and path.name.startswith('.composite-'):
            if fault=='open':raise OSError('fixture open')
            return BrokenStream(original_open(path,*args,**kwargs))
        return original_open(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',opened)
    if fault=='directory_open':monkeypatch.setattr(cp.os,'open',lambda *_:(_ for _ in ()).throw(OSError('fixture directory_open')))
    if fault=='directory_close':
        original_close=cp.os.close
        def close(fd):original_close(fd);raise OSError('fixture directory_close')
        monkeypatch.setattr(cp.os,'close',close)
    with pytest.raises(OSError,match='fixture'):publish()
    assert set(cp._ATTEST)==before
    assert any(e['stage']==fault and e['status']=='error' for e in recorder.snapshot()['events'])


def test_public_native_authentication_still_rejects_synthetic_snapshot(tmp_path,monkeypatch):
    recorder=pt.BoundedPublicationTiming(60);store,proof,snapshot,publish=make_publication(tmp_path,monkeypatch,recorder.bind())
    with pytest.raises(ValueError,match='authentic native snapshot'):store.publish_native(snapshot,{},proof)
    assert not list(store.root.glob('composite-*'))
