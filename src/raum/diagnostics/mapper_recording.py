"""Thin transaction-boundary session over the data-only mapper archive.

Backend hooks must hold the real GS lock across begin/native operation/end.
This module neither executes mapper operations nor certifies their science.
"""
import json
import threading
import time

import torch

from .mapper_transactions import Writer, capture_rng_state

SCHEMA = 'raum_mapper_recording_event_v1'
KINDS = {'packet', 'rescale', 'reset'}


class MapperRecording:
    def __init__(self, directory, *, config, constructor, initial_state):
        self.writer = Writer(directory)
        self.failed = False
        self.finished = False
        self.pending = None
        self.next_token = 0
        if (type(config) is not dict or type(constructor) is not dict
                or set(constructor) != {'image_size', 'skip_render_eval', 'use_gui', 'online_surface_only', 'gsmapping'}
                or any(type(constructor[name]) is not bool for name in
                       ('skip_render_eval', 'use_gui', 'online_surface_only', 'gsmapping'))):
            self._refuse('Config must be a dict; constructor must contain the five declared fields and real Boolean flags')
        self._write('initial', config=config, constructor=constructor, initial_state=initial_state)

    def _active(self):
        if self.failed or self.finished:
            raise RuntimeError('Mapper recording is failed or finished')

    def _refuse(self, reason):
        self.abort(reason)
        raise ValueError(reason)

    def _write(self, event, **fields):
        self._active()
        try:
            # is_initialized does not initialize CUDA or query device inventory.
            cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
            rng = capture_rng_state(cuda_states=cuda)
            self.writer.append(dict(schema=SCHEMA, event=event,
                monotonic_s=time.monotonic(), **fields), rng)
        except BaseException as error:
            self.abort(type(error).__name__+': '+str(error))
            raise

    def begin(self, kind, payload, state):
        self._active()
        if type(kind) is not str or kind not in KINDS:
            self._refuse('Unsupported mapper operation kind')
        if self.pending is not None:
            self._refuse('Another mapper operation is still pending')
        token = self.next_token
        self._write('begin', token=token, kind=kind, payload=payload, state=state)
        self.pending = (token, kind, threading.get_ident())
        self.next_token += 1
        return token

    def end(self, token, state):
        self._active()
        if (self.pending is None or type(token) is not int or token != self.pending[0]
                or threading.get_ident() != self.pending[2]):
            self._refuse('Mapper end must match the pending operation on its source thread')
        self._write('end', token=token, kind=self.pending[1], state=state)
        self.pending = None

    def abort(self, reason):
        if self.finished:
            raise RuntimeError('Cannot abort an already completed recording')
        self.failed = True
        try:
            with (self.writer.directory/'failed.json').open('x') as stream:
                json.dump(dict(schema=SCHEMA, failed=True, reason=str(reason),
                    pending_token=None if self.pending is None else self.pending[0],
                    monotonic_s=time.monotonic()), stream, allow_nan=False)
                stream.write('\n')
        except Exception:
            # Failure evidence is best-effort; never mask the original exception
            # or overwrite a prior failure receipt.
            pass

    def finish(self, final_state=None):
        self._active()
        if self.pending is not None:
            self._refuse('Cannot finish with an unpaired mapper operation')
        try:
            self._write('cutoff', final_state=final_state)
            self.writer.finish()
        except BaseException as error:
            self.abort(type(error).__name__+': '+str(error))
            raise
        self.finished = True


def close_mapper_recording(worker, close_callable, request):
    """Seal only after the complete original close succeeds; own no cleanup."""
    slam = getattr(worker, 'slam', None)
    gs = getattr(slam, 'gs', None)
    recorder = getattr(gs, 'mapper_recorder', None)
    if recorder is None:
        return close_callable(request)
    try:
        result = close_callable(request)
        if (type(result) is not dict or result.get('closed') is not True
                or result.get('final_optimization') is not False
                or getattr(worker, 'failed', False) is True
                or getattr(slam, '_gs_error', None) is not None
                or getattr(slam, '_surface_thread', None) is not None):
            raise RuntimeError('Mapper archive cannot seal after an unsuccessful/incomplete close')
        state = gs.mapper_recording_state()
        # Prepare the ordinary return value before publishing archive completion.
        sealed = dict(result, mapper_transactions=dict(archive=str(recorder.writer.directory),
                      complete=True, operation_count=recorder.next_token))
        recorder.finish(final_state=state)
    except BaseException as error:
        try:
            recorder.abort(type(error).__name__+': '+str(error))
        except Exception:
            pass  # Preserve the original close/validation/archive exception.
        raise
    return sealed
