"""Terminal-only observation of the unchanged native JSON server and close chain.

No estimator imports or online state credit. A successful ACK is a phase marker,
never proof of process exit; the owning client's original deadline/reap gate wins.
"""
import json
import os
import sys
import threading
import time


def valid_close_result(result):
    return (type(result) is dict and result.get('closed') is True
            and result.get('final_optimization') is False)


class TerminalLifecycle:
    def __init__(self, diagnostics=None):
        self.diagnostics = sys.stderr if diagnostics is None else diagnostics
        self.failure = None
        self.failure_count = 0
        self.close_attempts = 0
        self.close_succeeded = False
        self.close_result = None
        self.finally_attempted = False
        self.explicit_close_ack_flushed = False
        self.current_op = None
        self.current_id = None
        self.marker_count = 0

    def fail(self, phase, error):
        self.failure_count += 1
        if self.failure is None:
            self.failure = dict(phase=phase, error=str(error)[:384])

    def mark(self, phase, **fields):
        # No payload/history, joins, descriptor inspection, or estimator calls.
        if self.marker_count >= 32:
            self.fail('diagnostics', 'terminal marker limit exceeded')
            return
        self.marker_count += 1
        record = dict(schema='raum_terminal_lifecycle_v1', phase=phase,
                      monotonic_s=time.monotonic(), pid=os.getpid(),
                      close_attempts=self.close_attempts, **fields)
        try:
            self.diagnostics.write(json.dumps(record, allow_nan=False) + '\n')
            self.diagnostics.flush()
        except Exception as exc:
            # A lost marker cannot turn into an invented successful receipt.
            self.fail('diagnostics', exc)

    def inventory(self):
        record = {}
        try:
            record['live_threads'] = len(threading.enumerate())
        except Exception:
            record['live_threads'] = None
        try:
            with os.scandir('/proc/self/fd') as entries:
                count = 0
                for _ in entries:
                    count += 1
                    if count >= 4096:
                        break
            record.update(observed_fd_count=count, fd_count_capped=count >= 4096)
        except OSError:
            record.update(observed_fd_count=None, fd_count_capped=None)
        return record


def worker_class(original):
    """Subclass the COMPLETE held composition; assignments stay on that worker."""
    class TerminalWorker(original):
        def __init__(self, *args, terminal_lifecycle=None, **kwargs):
            self._terminal = terminal_lifecycle or TerminalLifecycle()
            super().__init__(*args, **kwargs)

        def _terminal_close(self, request, *, fallback=False):
            state = self._terminal
            if state.close_succeeded:
                return state.close_result
            if state.close_attempts and not fallback:
                raise RuntimeError('terminal close already failed; only finally cleanup may retry')
            state.close_attempts += 1
            state.mark('close_entry', fallback=fallback, **state.inventory())
            try:
                result = super().close(request)
                if not valid_close_result(result):
                    raise ValueError('invalid original terminal close result')
            except BaseException as exc:
                state.fail('close_chain', exc)
                state.mark('close_return', success=False, **state.inventory())
                raise
            # Includes cache sidecars and Scale's finally receipt, not just native.
            state.close_result = result
            state.close_succeeded = True
            state.mark('close_return', success=True, **state.inventory())
            return result

        def close(self, request):
            return self._terminal_close(request)

        def terminal_finally(self):
            state = self._terminal
            if state.finally_attempted:
                return
            state.finally_attempted = True
            if not state.close_succeeded:
                self._terminal_close({}, fallback=True)
    return TerminalWorker


class ObservedInput:
    def __init__(self, stream, state):
        self.stream, self.state = stream, state

    def __iter__(self):
        for line in self.stream:
            self.state.current_op = self.state.current_id = None
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError('native request must be an object')
                self.state.current_op = request.get('op')
                self.state.current_id = request.get('id')
            except (ValueError, TypeError) as exc:
                self.state.fail('protocol_input', exc)
            yield line
        if not self.state.explicit_close_ack_flushed:
            self.state.fail('protocol_eof', 'EOF before successful explicit close ACK')


class ObservedOutput:
    def __init__(self, stream, state):
        self.stream, self.state = stream, state
        self.pending_close_ack = False

    def write(self, data):
        state = self.state
        self.pending_close_ack = False
        try:
            response = json.loads(data)
            if not isinstance(response, dict) or response.get('ok') is not True:
                state.fail('operation_response', response.get('error', 'invalid native response')
                           if isinstance(response, dict) else 'non-object native response')
            elif state.current_op == 'close':
                if (response.get('id') != state.current_id or not state.close_succeeded
                        or not valid_close_result(response.get('result'))):
                    state.fail('close_response', 'invalid explicit close ACK')
                else:
                    self.pending_close_ack = True
            result = self.stream.write(data)
            if result is not None and result != len(data):
                raise OSError('short native protocol write')
            return result
        except Exception as exc:
            state.fail('protocol_write', exc)
            raise

    def flush(self):
        try:
            self.stream.flush()
        except Exception as exc:
            self.state.fail('protocol_flush', exc)
            raise
        if self.pending_close_ack:
            self.pending_close_ack = False
            self.state.explicit_close_ack_flushed = True
            self.state.mark('close_ack_flushed', **self.state.inventory())


def run_terminal(worker, serve, input_stream, protocol, proof_stream):
    """Run unchanged serve; own and ordinarily close the duplicate protocol FD."""
    state = worker._terminal
    try:
        serve(worker, ObservedInput(proof_stream(input_stream, worker), state),
              ObservedOutput(protocol, state))
    except Exception as exc:
        state.fail('serve', exc)
    finally:
        if not state.explicit_close_ack_flushed:
            state.fail('explicit_close', 'successful explicit close ACK was not flushed')
        try:
            worker.terminal_finally()
        except Exception as exc:
            state.fail('finally_cleanup', exc)
        try:
            protocol.flush()
            protocol.close()
        except Exception as exc:
            state.fail('protocol_close', exc)
        state.mark('finally_completed', close_succeeded=state.close_succeeded,
                   explicit_close_ack_flushed=state.explicit_close_ack_flushed,
                   failure=state.failure, failure_count=state.failure_count,
                   **state.inventory())
    return 0 if state.failure is None and state.explicit_close_ack_flushed else 1
