"""Bounded actual pre-BA correspondence observations, without classifier or recomputation."""
from collections import Counter
import json
import os
from pathlib import Path
import time
import torch


class FlowObservations:
    def __init__(self, directory, max_records=1024, max_bytes=1073741824):
        if type(max_records) is not int or not 1 <= max_records <= 1024 or type(max_bytes) is not int or not 1 <= max_bytes <= 1073741824:
            raise ValueError('Invalid bounded flow archive limits')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.max_records, self.max_bytes = max_records, max_bytes
        self.count = self.bytes = 0
        self.observe_calls = self.tracking_calls = self.frontend_rnn_calls = 0
        self.skips = Counter()
        self.seen = set()
        self.failed = self.finished = False
        self.byte_cap_reached = False
        self.timings = []

    def skip(self, reason):
        self.skips[str(reason)] += 1

    def abort(self, reason):
        self.failed = True
        try:
            with (self.directory/'failed.json').open('x') as stream:
                json.dump(dict(error=str(reason), count=self.count), stream)
        except OSError:
            pass

    def observe(self, identity, operands):
        if self.failed or self.finished:
            raise RuntimeError('Flow archive is failed or closed')
        started = time.monotonic()
        self.observe_calls += 1
        try:
            if (not isinstance(identity, dict) or not identity.get('episode_id')
                    or not identity.get('estimator_instance_id') or identity.get('metric_initialized') is not True
                    or type(identity.get('estimator_gauge_generation')) is not int
                    or identity['estimator_gauge_generation'] < 0 or not identity.get('sources')
                    or not identity.get('current_input', {}).get('source_id')):
                raise ValueError('Missing actual source/gauge identity')
            key = (identity['estimator_instance_id'], identity['estimator_gauge_generation'], identity['newest_source_id'])
            if key in self.seen:
                self.skip('already_observed_newest_source'); return False
            if self.count >= self.max_records:
                self.skip('record_cap'); return False
            if self.byte_cap_reached:
                self.skip('byte_cap'); return False
            if not isinstance(operands, dict) or not operands or any(type(v) is not torch.Tensor for v in operands.values()):
                raise ValueError('Actual flow operands must be tensors')
            copies = {k:v.detach().to(device='cpu', copy=True).contiguous() for k,v in operands.items()}
            copied = time.monotonic()
            if any(not torch.isfinite(v).all() for v in copies.values()):
                raise ValueError('Nonfinite actual correspondence operand')
            shape = copies['coords1'].shape
            if (len(shape)!=5 or shape[0]!=1 or not 1 <= shape[1] <= 4 or shape[-1]!=2
                    or any(copies[k].shape!=shape for k in ('target','delta','raw_weight'))
                    or copies['valid'].shape not in (shape[:-1], (*shape[:-1],1))):
                raise ValueError('Invalid actual feature-grid operand shapes')
            record = dict(schema='native_flow_preba_observation_v1', sequence=self.count,
                identity=identity, operands=copies, copy_started_monotonic_s=started,
                copy_completed_monotonic_s=copied,
                semantics='Actual RNN target/raw weight versus pre-BA rigid coords; valid is geometric, not occlusion visibility')
            # Bound the actual serialized archive bytes before publishing a record.
            pending = self.directory/('record-%05d.pending' % self.count)
            with pending.open('xb') as stream:
                torch.save(record, stream); stream.flush(); os.fsync(stream.fileno())
            size = pending.stat().st_size
            if self.bytes+size > self.max_bytes:
                pending.unlink(); self.byte_cap_reached = True
                self.skip('byte_cap'); return False
            target = pending.with_suffix('.pt')
            target.hardlink_to(pending); pending.unlink()
            self.bytes += size; self.count += 1; self.seen.add(key)
            self.timings.append(dict(sequence=self.count-1, cpu_copy_s=copied-started,
                write_s=time.monotonic()-copied, bytes=size))
            return True
        except BaseException as exc:
            self.abort(type(exc).__name__+': '+str(exc)); raise

    def finish(self):
        if self.failed or self.finished:
            raise RuntimeError('Cannot complete failed/closed flow archive')
        partial = not self.count or any(self.skips[k] for k in ('record_cap','byte_cap','missing_source_registry'))
        receipt = dict(schema='native_flow_preba_archive_v1', complete=True, partial=partial,
            records=self.count, bytes=self.bytes, max_records=self.max_records, max_bytes=self.max_bytes,
            qualified_capture_claim=False, population='metric frontend active RNN observations; premetric skips explicitly counted; inactive BA factors excluded',
            observe_calls=self.observe_calls, tracking_calls=self.tracking_calls,
            frontend_rnn_calls=self.frontend_rnn_calls,
            skipped=dict(self.skips), timings=self.timings)
        published = False
        try:
            pending = self.directory/'complete.pending'
            with pending.open('x') as stream:
                json.dump(receipt,stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
            (self.directory/'complete.json').hardlink_to(pending)
            published = True
            fd=os.open(self.directory,os.O_RDONLY|os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
            pending.unlink()
        except BaseException as exc:
            if published:
                (self.directory/'complete.json').unlink()
            self.abort(type(exc).__name__+': '+str(exc)); raise
        self.finished = True
        return receipt


def record_tracking(graph, coords1, valid, target, delta, raw_weight, *, ii=None, jj=None, flags=None):
    """Observe active RNN operands (tracking or regular), never inactive BA factors."""
    video = graph.video
    recorder = video._flow_observer
    recorder.frontend_rnn_calls += 1
    if flags is None or flags.get('tracking') is True:
        recorder.tracking_calls += 1
    if not video.IMU_initialized or video.solver_stats['inertial_ba_steps'] <= 0:
        recorder.skip('nonmetric_generation'); return
    resolver = getattr(video, '_flow_identity_provider', None)
    if resolver is None:
        recorder.abort('missing_source_registry_after_metric_initialization')
        raise ValueError('Missing actual flow source registry after metric initialization')
    if ii is None or jj is None:
        # Explicit compatibility for callers observing the tracking-only prefix.
        if flags is not None and flags.get('tracking') is False:
            recorder.abort('regular_RNN_observation_requires_actual_active_edge_indices')
            raise ValueError('Regular frontend observations require explicit active ii/jj')
        mask = graph.ii == graph.ii.max()
        ii, jj = graph.ii[mask], graph.jj[mask]
    if len(ii) != coords1.shape[1] or len(jj) != coords1.shape[1]:
        recorder.abort('active_edge_operand_shape_mismatch')
        raise ValueError('Active RNN edge indices and actual operands differ')
    pairs = list(zip(ii.detach().cpu().tolist(), jj.detach().cpu().tolist()))
    identity = resolver(pairs)
    if identity is None:
        recorder.abort('missing_source_registry_after_metric_initialization')
        raise ValueError('Missing actual flow source identity after metric initialization')
    selected = [k for k,e in enumerate(identity['edges'])
                if e['source']['source_id'] == identity['newest_source_id']
                and e['target']['time_s'] < e['source']['time_s']][:4]
    if not selected:
        recorder.skip('no_backward_edges'); return
    slots = sorted({slot for k in selected for slot in pairs[k]})
    index = torch.tensor(selected,device=ii.device,dtype=torch.long)
    slot_index = torch.tensor(slots,device=video.poses.device,dtype=torch.long)
    identity = dict(identity, edges=[identity['edges'][k] for k in selected], operand_slots=slots,
        update_flags=dict(flags or {}), raw_weight_semantics='Original RNN confidence before disable_vision or uncertainty weighting; not effective BA weights')
    operands = dict(coords1=coords1[:,index], valid=valid[:,index], target=target[:,index],
        delta=delta[:,index], raw_weight=raw_weight[:,index], source_poses=video.poses[slot_index],
        source_disps=video.disps[slot_index], intrinsics=video.intrinsics[slot_index])
    if video.dynamics is not None:
        dynamics_index=slot_index.to(video.dynamics.observed.device)
        operands.update(uncertainty=video.dynamics.uncertainties[dynamics_index],
                        observed=video.dynamics.observed[dynamics_index])
    recorder.observe(identity, operands)


def close_flow_observations(worker, recorder, close_callable, request):
    try:
        result = close_callable(request)
        if (type(result) is not dict or result.get('closed') is not True
                or result.get('final_optimization') is not False or getattr(worker,'failed',False)):
            raise RuntimeError('Flow recording cannot seal after unsuccessful native close')
        receipt=recorder.finish()
        return dict(result, flow_observations=dict(archive=str(recorder.directory), **receipt))
    except BaseException as exc:
        recorder.abort(type(exc).__name__+': '+str(exc)); raise
