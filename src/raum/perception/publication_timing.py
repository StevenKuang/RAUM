"""Bounded scalar-only publication diagnostics, independent of ActiveBench."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

SCHEMA = 'raum.publication_timing.v1'
_RESERVED = {'stage', 'begin_monotonic_s', 'end_monotonic_s', 'pid', 'thread_id',
             'status', 'exception_type', 'exception'}


def _metadata(values):
    if len(values) > 64:
        raise ValueError('publication timing metadata exceeds 64 fields')
    result = {}
    for key, value in values.items():
        if not isinstance(key, str) or len(key) > 128:
            raise TypeError('publication timing keys must be bounded strings')
        if key in _RESERVED:
            raise ValueError('reserved publication timing field: ' + key)
        if value is not None and type(value) not in (str, int, float, bool):
            raise TypeError('publication timing accepts scalar metadata only')
        if type(value) is float and not math.isfinite(value):
            raise ValueError('publication timing metadata must be finite')
        if type(value) is str and len(value) > 4096:
            raise ValueError('publication timing string exceeds 4096 characters')
        result[key] = value
    return result


class PublicationTimingExportError(RuntimeError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


class BoundedPublicationTiming:
    def __init__(self, max_events):
        if type(max_events) is not int or not 1 <= max_events <= 200000:
            raise ValueError('max_events must be an integer in [1, 200000]')
        self.max_events = max_events
        self._events = []
        self._dropped = self._errors = self._active = 0
        self._sealed = False
        self._lock = threading.Lock()

    def bind(self, **identity):
        return _BoundTrace(self, _metadata(identity))

    def _begin(self):
        with self._lock:
            if self._sealed:
                raise RuntimeError('publication timing was sealed for export')
            self._active += 1

    def _finish(self, event):
        with self._lock:
            self._active -= 1
            self._errors += event['status'] == 'error'
            if len(self._events) < self.max_events:
                self._events.append(event)
            else:
                self._dropped += 1

    def _snapshot(self):
        return dict(schema=SCHEMA, events=[dict(e) for e in self._events],
                    max_events=self.max_events, dropped_events=self._dropped,
                    error_events=self._errors, active_spans=self._active,
                    complete=self._dropped == 0 and self._active == 0)

    def snapshot(self):
        with self._lock:
            return self._snapshot()

    def export(self, path, **header):
        """Exclusive durable export; caller must first stop all producer owners."""
        header = _metadata(header)
        started = time.monotonic()
        deadline = header.get('deadline_monotonic_s')
        if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
            raise ValueError('export deadline must be finite')
        path = Path(path)
        receipt = dict(path=str(path), complete=False, export_started_monotonic_s=started)
        try:
            if deadline is not None and started >= deadline:
                raise TimeoutError('publication timing export started after cleanup deadline')
            with self._lock:
                if self._active or self._sealed:
                    raise RuntimeError('publication timing export requires inactive unsealed recorder')
                self._sealed = True
                data = self._snapshot()
            data.update(header=header, export_started_monotonic_s=started)
            payload = (json.dumps(data, sort_keys=True, allow_nan=False) + '\n').encode()
            with path.open('xb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            directory = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            finished = time.monotonic()
            receipt.update(sha256=hashlib.sha256(payload).hexdigest(), event_count=len(data['events']),
                           dropped_events=data['dropped_events'], error_events=data['error_events'],
                           export_finished_monotonic_s=finished, export_duration_s=finished-started)
            if deadline is not None and finished > deadline:
                raise TimeoutError('publication timing export exceeded cleanup deadline')
            receipt['complete'] = data['complete']
            return receipt
        except BaseException as error:
            receipt.update(error=type(error).__name__ + ': ' + str(error),
                           failed_monotonic_s=time.monotonic())
            raise PublicationTimingExportError(receipt['error'], receipt) from error


class _BoundTrace:
    def __init__(self, collector, identity):
        self._collector, self._identity = collector, identity

    def bind(self, **identity):
        return _BoundTrace(self._collector, _metadata({**self._identity, **identity}))

    @contextmanager
    def span(self, stage, **metadata):
        if type(stage) is not str or not stage or len(stage) > 128:
            raise ValueError('publication timing stage must be a bounded nonempty string')
        event = {**self._identity, **_metadata(metadata)}
        _metadata(event)
        self._collector._begin()
        event.update(stage=stage, pid=os.getpid(), thread_id=threading.get_ident(),
                     begin_monotonic_s=time.monotonic())
        try:
            yield
        except BaseException as error:
            event.update(status='error', exception_type=type(error).__name__, exception=str(error)[:4096])
            raise
        else:
            event['status'] = 'ok'
        finally:
            event['end_monotonic_s'] = time.monotonic()
            self._collector._finish(event)
