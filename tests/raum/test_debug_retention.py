"""CPU contracts for optional complete diagnostic history and bounded admission."""
import threading
import time

import numpy as np
import pytest

from raum.kf_renderability import KfViewWriter, write_kf_view
from raum.map_display import _parse
from raum.query_display import QueryDisplayWriter
from test_kf_renderability import fixture_view, wait_for
from test_query_display import fixture_query


@pytest.mark.parametrize('kind', ['query', 'kf'])
def test_debug_fifo_never_overwrites_accepted_packets_and_drains_on_close(tmp_path, monkeypatch, kind):
    entered, release = threading.Event(), threading.Event()
    if kind == 'query':
        args = fixture_query(tmp_path, selected=False)
        writer = QueryDisplayWriter(tmp_path/'method', episode_id='episode-a',
                                    epoch_monotonic_s=10., retain_all=True)
        original = writer._write
        def blocked(packet):
            entered.set()
            assert release.wait(3.)
            return original(packet)
        monkeypatch.setattr(writer, '_write', blocked)
        submit = lambda index: writer.capture(*args)
        pattern = 'query-*.json'
        root = writer.root
    else:
        import raum.kf_renderability as module
        args = fixture_view(tmp_path)
        original = module.write_kf_view
        def blocked(*values, **options):
            entered.set()
            assert release.wait(3.)
            return original(*values, **options)
        monkeypatch.setattr(module, 'write_kf_view', blocked)
        writer = KfViewWriter(tmp_path/'method', episode_id='episode',
                              epoch_monotonic_s=100., retain_all=True)
        submit = lambda index: writer.capture(*args, completed_monotonic_s=120.+index)
        pattern = 'view-*.json'
        root = tmp_path/'method/kf_renderability'
    try:
        assert submit(0) and entered.wait(2.)
        for index in range(1, 5):
            assert submit(index)
        assert len(writer.queue) == 4 and writer.dropped == 0
        receipt = writer.close(time.monotonic())
        assert not receipt['clean_exit'] and not receipt['retention_complete']
        assert receipt['pending_count'] == 4 and receipt['writer_alive']
        release.set()
        receipt = writer.close(time.monotonic()+3.)
        assert receipt['clean_exit'] and receipt['retention_complete']
        assert receipt['accepted'] == receipt['published'] == 5
        assert receipt['dropped'] == receipt['queue_overflows'] == receipt['errors'] == 0
        manifests = [_parse(path.read_bytes()) for path in sorted(root.glob(pattern))]
        assert [row['capture_sequence'] for row in manifests] == [1, 2, 3, 4, 5]
        assert len(list(root.glob('*.npz'))) == 5
        if kind == 'kf':
            assert [row['completed_monotonic_s'] for row in manifests] == list(range(120, 125))
    finally:
        release.set()
        writer.close(time.monotonic()+3.)


@pytest.mark.parametrize('kind', ['query', 'kf'])
def test_full_debug_fifo_reports_gap_instead_of_replacing_history(tmp_path, monkeypatch, kind):
    entered, release = threading.Event(), threading.Event()
    if kind == 'query':
        import raum.query_display as module
        args = fixture_query(tmp_path, selected=False)
        monkeypatch.setattr(module, 'DEBUG_QUEUE_CAPACITY', 2)
        writer = QueryDisplayWriter(tmp_path/'method', episode_id='episode-a',
                                    epoch_monotonic_s=10., retain_all=True)
        original = writer._write
        def blocked(packet):
            entered.set()
            assert release.wait(3.)
            return original(packet)
        monkeypatch.setattr(writer, '_write', blocked)
        submit = lambda: writer.capture(*args)
    else:
        import raum.kf_renderability as module
        args = fixture_view(tmp_path)
        monkeypatch.setattr(module, 'DEBUG_QUEUE_CAPACITY', 2)
        original = module.write_kf_view
        def blocked(*values, **options):
            entered.set()
            assert release.wait(3.)
            return original(*values, **options)
        monkeypatch.setattr(module, 'write_kf_view', blocked)
        writer = KfViewWriter(tmp_path/'method', episode_id='episode',
                              epoch_monotonic_s=100., retain_all=True)
        submit = lambda: writer.capture(*args, completed_monotonic_s=120.)
    try:
        assert submit() and entered.wait(2.)
        assert submit() and submit()
        with pytest.raises(RuntimeError, match='FIFO full'):
            submit()
        assert len(writer.queue) == 2 and writer.accepted == 3
        release.set()
        receipt = writer.close(time.monotonic()+3.)
        assert receipt['clean_exit'] and receipt['published'] == 3
        assert receipt['queue_overflows'] == receipt['errors'] == receipt['dropped'] == 1
        assert not receipt['retention_complete'] and 'capture rejected' in receipt['error']
    finally:
        release.set()
        writer.close(time.monotonic()+3.)


@pytest.mark.parametrize('retain_all', [False, True])
def test_direct_kf_retention_is_explicit_and_default_remains_bounded(tmp_path, retain_all):
    args = fixture_view(tmp_path)
    for index in range(5):
        write_kf_view(tmp_path/'method', *args, epoch_monotonic_s=100.,
                      completed_monotonic_s=120.+index, retain_all=retain_all)
    root = tmp_path/'method/kf_renderability'
    assert len(list(root.glob('view-*.json'))) == (5 if retain_all else 2)
    assert len(list(root.glob('view-*.npz'))) == (5 if retain_all else 2)


def test_normal_query_retention_remains_two_catalogs(tmp_path):
    args = fixture_query(tmp_path, selected=False)
    writer = QueryDisplayWriter(tmp_path/'method', episode_id='episode-a', epoch_monotonic_s=10.)
    try:
        for index in range(5):
            assert writer.capture(*args)
            wait_for(lambda: writer.published == index+1)
        receipt = writer.close()
        assert receipt['clean_exit'] and not receipt['retain_all']
        assert len(list(writer.root.glob('query-*.json'))) == 2
        assert len(list(writer.root.glob('query-*.npz'))) == 2
    finally:
        writer.close()


@pytest.mark.parametrize('value', [None, 0, 1, 'yes'])
@pytest.mark.parametrize('kind', ['query', 'kf', 'direct_kf'])
def test_retention_flag_requires_plain_boolean_before_writing(tmp_path, value, kind):
    with pytest.raises(ValueError, match='boolean'):
        if kind == 'query':
            QueryDisplayWriter(tmp_path/'method', episode_id='episode-a',
                               epoch_monotonic_s=10., retain_all=value)
        elif kind == 'kf':
            KfViewWriter(tmp_path/'method', episode_id='episode',
                         epoch_monotonic_s=100., retain_all=value)
        else:
            write_kf_view(tmp_path/'method', None, None, None, None, None,
                          epoch_monotonic_s=100., completed_monotonic_s=120., retain_all=value)
    assert not (tmp_path/'method').exists()


@pytest.mark.parametrize('kind', ['query', 'evaluation', 'kf'])
def test_capture_validation_failure_cannot_report_complete_debug_history(tmp_path, kind):
    if kind == 'kf':
        writer = KfViewWriter(tmp_path/'method', episode_id='episode',
                              epoch_monotonic_s=100., retain_all=True)
        call = lambda: writer.capture(None, None, None, None, None, completed_monotonic_s=120.)
    else:
        args = fixture_query(tmp_path, selected=False)
        writer = QueryDisplayWriter(tmp_path/'method', episode_id='episode-a',
                                    epoch_monotonic_s=10., retain_all=True)
        if kind == 'query':
            args[3]['q_known'] = np.ones(5, dtype=bool)  # map has six points
            call = lambda: writer.capture(*args)
        else:
            call = lambda: writer.capture_evaluation(args[0], args[1], np.empty((0, 4)), [], args[4])
    try:
        with pytest.raises(ValueError):
            call()
        receipt = writer.close()
        assert receipt['clean_exit'] and not receipt['retention_complete']
        assert receipt['capture_errors'] == receipt['errors'] == 1
        assert receipt['accepted'] == receipt['published'] == 0
    finally:
        writer.close()


def test_empty_completed_evaluation_is_a_skip_without_false_capture_error(tmp_path):
    writer = QueryDisplayWriter(tmp_path/'method', episode_id='episode-a',
                                epoch_monotonic_s=10., retain_all=True)
    try:
        assert not writer.capture_evaluation(None, None, np.empty((0, 4, 4)), [], {})
        receipt = writer.close()
        assert receipt['capture_errors'] == receipt['errors'] == 0
        assert receipt['retention_complete']
    finally:
        writer.close()


@pytest.mark.parametrize('kind', ['query', 'kf'])
def test_failed_debug_write_is_preserved_in_completion_receipt(tmp_path, monkeypatch, kind):
    def fail(*args, **kwargs):
        raise OSError('retention disk fixture failure')
    if kind == 'query':
        args = fixture_query(tmp_path, selected=False)
        writer = QueryDisplayWriter(tmp_path/'method', episode_id='episode-a',
                                    epoch_monotonic_s=10., retain_all=True)
        monkeypatch.setattr(writer, '_write', fail)
        call = lambda: writer.capture(*args)
    else:
        import raum.kf_renderability as module
        args = fixture_view(tmp_path)
        monkeypatch.setattr(module, 'write_kf_view', fail)
        writer = KfViewWriter(tmp_path/'method', episode_id='episode',
                              epoch_monotonic_s=100., retain_all=True)
        call = lambda: writer.capture(*args, completed_monotonic_s=120.)
    try:
        assert call()
        receipt = writer.close()
        assert receipt['clean_exit'] and not receipt['retention_complete']
        assert receipt['accepted'] == receipt['errors'] == 1 and receipt['published'] == 0
        assert receipt['capture_errors'] == 0
        assert 'retention disk fixture failure' in receipt['error']
    finally:
        writer.close()
