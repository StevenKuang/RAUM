"""Same-process transport for the guarded, frontend-only current-pose worker.

Durable immutable publications and all joint validators remain unchanged. Native
calls belong to one perception thread; only the external host can terminate a
blocked method process. This client never creates a native subprocess.
"""
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import time

from raum.policy.current_pose import CurrentPoseClient
from raum.perception.joint_client import JointEpisodeCutoff
from raum.perception.worker_client import NativeWorkerError


def guarded_worker(path):
    """Use precisely the held terminal factory, including its source guards."""
    path = Path(path).resolve()
    if path.name != 'native_terminal_worker.py':
        raise ValueError('direct transport requires the guarded terminal entry')
    root = str(path.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location('_activebench_direct_terminal', path)
    terminal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(terminal)
    if terminal.LIFECYCLE_POLICY != 'successful_terminal_close_v1':
        raise ValueError('unsupported native terminal lifecycle')
    terminal.verify_inertial()
    seed, held = terminal.inertial.load_factories()
    cached = held.scale.load_cached()
    composed = terminal.inertial.worker_class(seed, held, cached)
    worker = terminal.worker_class(composed)()
    if callable(getattr(terminal, 'factory_origins', None)):
        # A rebuilt CPython ABI has an explicit guarded adapter, rather than
        # pretending its proxy is the original factory module.
        origins = terminal.factory_origins()
        if not isinstance(origins, dict) or origins.get('variant') not in (
                'activebench_native_abi312_v1', 'raum_native_abi312_relocated_v1',
                'raum_native_abi312_monorepo_v1', 'raum_native_abi312_multiarch_v1'):
            raise ValueError('unsupported guarded factory-origin contract')
    else:
        origins = {name: str(Path(module.__file__).resolve()) for name, module in
                   (('terminal', terminal), ('inertial', terminal.inertial), ('seed', seed), ('receipt', held))}
    return worker, seed.InputProofStream, origins


class DirectCurrentPoseClient(CurrentPoseClient):
    transport = 'direct_call'

    def __init__(self, *args, **options):
        options.setdefault('python_exe', sys.executable)
        requested_python = Path(options['python_exe']).absolute()
        actual_python = Path(sys.executable).absolute()
        if (requested_python.resolve() != actual_python.resolve() or
                requested_python.parent.resolve() != actual_python.parent.resolve()):
            raise ValueError('direct native interpreter must be this method process executable')
        self._direct_owner = threading.get_ident()
        self._direct_failure = None
        self._native_worker = None
        self._episode_deadline = None
        self._origin_first_ingest_recorded = False
        try:
            super().__init__(*args, **options)
        except BaseException as exc:
            self._direct_failure = self._direct_failure or f'{type(exc).__name__}: {exc}'
            # Joint's legacy constructor handles children only. Keep native
            # composition ownership even when init validation rejects a result.
            if self._native_worker is not None:
                try:
                    self.close(deadline_monotonic_s=time.monotonic() + 4.)
                except Exception:
                    pass  # Preserve the original setup exception.
            else:
                for name in ('_stderr', '_log'):
                    stream = getattr(self, name, None)
                    if stream is not None:
                        stream.close()
            raise

    @property
    def native_pid(self):
        return os.getpid()

    def _owner(self):
        if threading.get_ident() != self._direct_owner:
            raise NativeWorkerError('direct native calls require the original perception owner')

    def _start_worker(self):
        self._owner()
        self._native_worker, self._proof_stream, origins = guarded_worker(self.worker_path)
        self._factory_origins = origins
        self._record(dict(event='direct_native_owner', transport=self.transport,
            native_owner_pid=self.native_pid, native_child_created=False,
            native_child_pid_field_meaning='same-process estimator owner PID; no child',
            native_owner_thread=self._direct_owner, executable=sys.executable,
            factory_origins=origins, worker_sha256=hashlib.sha256(self.worker_path.read_bytes()).hexdigest(),
            publication_transport=('buffered_immutable_files_checkpoint_after_reap'
                if getattr(self, 'persistence_policy', 'per_publication') == 'end_of_run'
                else 'durable_immutable_components_unchanged'),
            init_proof='canonical request representation; not received pipe bytes'))

    def _record_source_origins(self, phase):
        from raum.native import loaded_source_origins
        receipt = loaded_source_origins(variant=self._factory_origins.get('variant'))
        self._record(dict(event='direct_loaded_source_origins', phase=phase,
                          observed_monotonic_s=time.monotonic(), **receipt))

    def _expired(self, op, deadline, request, result=None):
        now = time.monotonic()
        references = result.get('publications', []) if isinstance(result, dict) else []
        receipt = dict(schema='raum_joint_episode_cutoff_v1', transport=self.transport,
            episode_deadline_monotonic_s=self._episode_deadline,
            operation_deadline_monotonic_s=deadline, observed_monotonic_s=now,
            pending_request=[request['id'], op], last_completed_revision=self._joint_last_revision,
            completed_track_count=self._joint_processed_count, late_state_credit=False,
            custom_drain=False, native_final_counters_available=False,
            native_call_returned=result is not None, late_discarded_publication_refs=references)
        self._record(dict(event='direct_native_deadline_censored', **receipt))
        if op == 'ingest_joint' and self._episode_deadline is not None and now >= self._episode_deadline:
            raise JointEpisodeCutoff(receipt)
        # Do not enter Joint's subprocess-timeout reconciliation path. There is
        # no independently killable child, and a returned result earns no credit.
        raise TimeoutError('direct native operation exceeded its original deadline')

    def register_frontend_pose_sink(self, *, policy, sink, frontend_phase_policy='final_only_v1', early_admission=None):
        self._owner()
        if (self.transport != 'direct_call' or not getattr(self, 'initialized', False)
                or policy != 'frontend_pose_commit_v1' or not callable(sink) or self._closed
                or self._pending is not None or self._direct_failure is not None or self._sequence != 1
                or getattr(self, '_frontend_pose_registration', None) is not None):
            raise ValueError('frontend pose registration requires one initialized direct owner before first ingest')
        if (frontend_phase_policy not in ('final_only_v1','first_vi_phase_probe_v1','first_vi_phase_v1')
                or (early_admission is not None if frontend_phase_policy == 'final_only_v1' else not callable(early_admission))):
            raise ValueError('invalid frontend phase registration')
        def forward(reference):
            self._owner()
            if self._closed or self._direct_failure is not None or self._pending is None or self._pending[1] != 'ingest_joint':
                raise RuntimeError('frontend pose sink requires its active direct ingest')
            return sink(reference)
        def admitted():
            self._owner()
            if self._closed or self._direct_failure is not None or self._pending is None or self._pending[1] != 'ingest_joint':
                raise RuntimeError('frontend phase admission requires its active direct ingest')
            return early_admission()
        try:
            extra = ({} if frontend_phase_policy == 'final_only_v1' else
                dict(frontend_phase_policy=frontend_phase_policy, early_admission=admitted))
            ack = self._native_worker.register_frontend_pose_sink(policy=policy, sink=forward, **extra)
            root = (Path(self.joint_state_root).parent / 'frontend_pose_commits').resolve()
            expected = dict(schema='activebench_frontend_pose_registration_v1', policy=policy,
                episode_id=self.episode_id, native_pid=self.native_pid,
                estimator_instance_id=self.episode_id+':native:'+str(self.native_pid), commit_root=str(root))
            persistence_policy = getattr(self, 'persistence_policy', 'per_publication')
            if type(persistence_policy) is not str or persistence_policy not in ('per_publication', 'end_of_run'):
                raise ValueError('invalid frontend persistence policy')
            if persistence_policy != 'per_publication': expected['persistence_policy'] = persistence_policy
            if extra: expected['frontend_phase_policy'] = frontend_phase_policy
            if (type(ack) is not dict or set(ack) != set(expected) or not all(type(ack[k]) is type(v) and ack[k] == v for k,v in expected.items()) or not root.is_dir()):
                raise ValueError('frontend pose registration identity mismatch')
            self._frontend_pose_registration = json.loads(json.dumps(ack, allow_nan=False))
            self._record(dict(event='frontend_pose_sink_registered', **ack))
            return dict(ack)
        except BaseException as error:
            self._direct_failure = self._direct_failure or f'{type(error).__name__}: {error}'
            raise

    def _request(self, op, payload, timeout=None, deadline=None):
        self._owner()
        if self._closed:
            raise NativeWorkerError('direct native client is closed')
        if op not in ('init', 'ingest_joint', 'close'):
            raise NativeWorkerError('unsupported direct native operation: ' + str(op))
        if self._direct_failure is not None and op != 'close':
            raise NativeWorkerError('direct native client failed; no continuation or restart: ' + self._direct_failure)
        if self._pending is not None:
            raise NativeWorkerError('direct native request already active')
        started = time.monotonic()
        wait = self.timeout_s if timeout is None else float(timeout)
        if not math.isfinite(wait) or wait < 0 or deadline is not None and not math.isfinite(deadline):
            raise ValueError('direct native timeout/deadline must be finite')
        effective_deadline = min(started + wait, deadline) if deadline is not None else started + wait
        self._sequence += 1
        # The exact legacy request fields and IDs, detached using the same JSON
        # representation accepted by the original server. This is no JSON pipe.
        serialized = json.dumps(dict(id=self._sequence, op=op, **payload), allow_nan=False)
        request = json.loads(serialized)
        self._pending = (self._sequence, op, started)
        self._record(dict(event='request', id=self._sequence, op=op, transport=self.transport,
            request_bytes=len(serialized), snapshot_time_s=payload.get('snapshot_time_s'),
            rgb_count=len(payload.get('frames', [])), imu_count=len(payload.get('imu_samples', [])),
            owner_thread=self._direct_owner, deadline_monotonic_s=effective_deadline))
        try:
            if time.monotonic() >= effective_deadline:
                self._expired(op, effective_deadline, request)
            if op == 'init':
                # Reuse the exact observer required by SeedReceiptWorker; its
                # receipt's legacy raw-line label is disambiguated in rpc.jsonl.
                list(self._proof_stream(io.StringIO(serialized + '\n'), self._native_worker))
                self._record(dict(event='direct_init_request_provenance', transport=self.transport,
                    request_id=self._sequence, representation='canonical serialized full request',
                    received_from_pipe=False, request_sha256=hashlib.sha256((serialized + '\n').encode()).hexdigest()))
            service_started = time.monotonic()
            result = getattr(self._native_worker, op)(request)
            service_ended = time.monotonic()
            # Detach results as the original server/client boundary does.
            result = json.loads(json.dumps(result, allow_nan=False))
            self._record(dict(event='reply', id=self._sequence, op=op, ok=True, transport=self.transport,
                rpc_wall_s=time.monotonic()-started, service_wall_s=service_ended-service_started,
                owner_thread=self._direct_owner, service_completed_monotonic_s=service_ended))
            if op == 'init':
                self._record_source_origins('initialized')
                self._record(dict(event='direct_native_setup_globals', cwd=os.getcwd(),
                    multiprocessing_start_method=multiprocessing.get_start_method(allow_none=True),
                    native_rng_authority='final setup seed/prewarm continuation preserved',
                    native_owner_pid=self.native_pid, native_owner_thread=self._direct_owner))
            if time.monotonic() >= effective_deadline:
                self._expired(op, effective_deadline, request, result)
            return result
        except JointEpisodeCutoff:
            raise  # Expected censorship, with normal owner cleanup still required.
        except BaseException as exc:
            self._direct_failure = self._direct_failure or f'{type(exc).__name__}: {exc}'
            self._record(dict(event='direct_native_failure', id=self._sequence, op=op,
                error=self._direct_failure, continuation_allowed=False))
            raise
        finally:
            self._pending = None

    def ingest_joint(self, *args, episode_deadline_monotonic_s=None, **options):
        self._owner()
        self._episode_deadline = episode_deadline_monotonic_s
        result = super().ingest_joint(*args, episode_deadline_monotonic_s=episode_deadline_monotonic_s, **options)
        if not self._origin_first_ingest_recorded:
            self._record_source_origins('first_successful_ingest_joint')
            self._origin_first_ingest_recorded = True
        return result

    def close(self, *, deadline_monotonic_s=None):
        self._owner()
        previous = getattr(self, 'native_cleanup_receipt', None)
        if self._closed:
            if previous is not None and previous['clean_exit']:
                return previous
            error = NativeWorkerError((previous or {}).get('cleanup_error', 'direct close previously failed'))
            error.receipt = previous
            raise error
        started = time.monotonic()
        deadline = started + 4. if deadline_monotonic_s is None else float(deadline_monotonic_s)
        if not math.isfinite(deadline):
            raise ValueError('direct cleanup deadline must be finite')
        before = (self._joint_last_revision, self._joint_processed_count, self._snapshot_time)
        receipt = dict(schema='raum_joint_direct_cleanup_v1', transport=self.transport,
            worker_pid=self.native_pid, native_child_created=False, owner_thread_ident=self._direct_owner,
            started_monotonic_s=started, deadline_monotonic_s=deadline,
            late_state_credit=False, late_publication_credit=False, input_drain=False,
            close_direct_completed=False, terminal_finally_completed=False, forced_signals=[],
            cleanup_error=self._direct_failure, process_exit_observed=False,
            blocked_call_policy='outer host may terminate whole method process; Python thread cannot cancel CUDA')
        try:
            result = self._request('close', {}, timeout=max(0., deadline-time.monotonic()), deadline=deadline)
            if not isinstance(result, dict) or result.get('closed') is not True or result.get('final_optimization') is not False:
                raise NativeWorkerError('invalid original direct native close result')
            receipt['close_direct_completed'] = True
        except BaseException as exc:
            receipt['cleanup_error'] = receipt['cleanup_error'] or f'{type(exc).__name__}: {exc}'
        finally:
            try:
                # Identical original terminal-finally chain, on this owner only.
                # Skip starting more work once the shared cleanup bound expires.
                if time.monotonic() >= deadline:
                    raise TimeoutError('direct cleanup deadline exhausted before terminal finally')
                self._native_worker.terminal_finally()
                receipt['terminal_finally_completed'] = True
                terminal = getattr(self._native_worker, '_terminal', None)
                if terminal is not None and terminal.failure is not None:
                    raise NativeWorkerError('original terminal lifecycle failed: ' + str(terminal.failure))
            except BaseException as exc:
                receipt['cleanup_error'] = receipt['cleanup_error'] or f'{type(exc).__name__}: {exc}'
            self._closed = True
            receipt['completed_monotonic_s'] = time.monotonic()
            receipt['online_counters_unchanged'] = before == (self._joint_last_revision, self._joint_processed_count, self._snapshot_time)
            if receipt['completed_monotonic_s'] > deadline or not receipt['online_counters_unchanged']:
                receipt['cleanup_error'] = receipt['cleanup_error'] or 'direct cleanup exceeded deadline or changed online counters'
            receipt['clean_exit'] = (receipt['cleanup_error'] is None and receipt['close_direct_completed']
                                     and receipt['terminal_finally_completed'])
            self.native_cleanup_receipt = receipt
            self._record(dict(event='direct_native_cleanup', **receipt))
            self._stderr.close()
            self._log.close()
        if not receipt['clean_exit']:
            error = NativeWorkerError(receipt['cleanup_error'])
            error.receipt = receipt
            raise error
        return receipt
