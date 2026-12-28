"""Host side of the two-layer reactive safety.

``ReactiveHost`` owns the method process's ``reactive.client.ReactiveClient`` for the GoalAction agent:

- ``spawn`` in prepare_planning (MoGe-2 child load and warm-ups, charged to setup);
- ``begin`` from begin_episode (epoch, deadline, calibration, the native frontend commit root, embodiment);
- ``offer`` from enqueue_sensor (O(1), never raises);
- ``commit`` after a frontend pose commit was forwarded (the authenticated commit record);
- ``plan_started`` / ``plan_ended`` on command feedback of registered timed plans;
- ``verdict`` at plan() entry (T4's verdict on the executing plan; anything but a current verdict while the plan
  translates is no permission);
- ``decision_payload`` for the planner child (the decision pin, the ring path and the consumer expectation, plus the
  executing plan's admitted samples for the take-over exemption);
- ``close`` in close_planning.

Modes (``local_safety_source``): ``frame_bank_v1`` (the layer admits rows and its verdict brakes) and
``frame_bank_shadow_v1`` (computed and recorded, the first-pass ledger still decides; F1). Depth for safety is the
per-frame MoGe-2 stream only; DROID/BA depth is the scale anchor. No GT enters: the child reads the
sensor packets and the frontend commits the method already owns.
"""
from __future__ import annotations

import copy
import dataclasses
import sys
import time
from pathlib import Path

MODES = ('frame_bank_v1', 'frame_bank_shadow_v1', 'body_sweep_v1')   # body_sweep_v1: the stream feeds the evidence grid
SETTINGS_SCHEMA = 'raum_reactive_host_settings_v1'
STREAM_OPTION_KEYS = frozenset(('num_tokens', 'device', 'archive_frames', 'a1_s', 'verdict_options', 'scale_recipe',
                                'memory', 'premetric_frames', 'setup_timeout_s', 'max_rate_hz', 'layer_overrides'))


class ReactiveHost:
    def __init__(self, *, mode, options, episode_id, output_dir, record):
        if mode not in MODES:
            raise ValueError('reactive host mode must be one of %s' % (MODES,))
        options = dict(options or {})
        unknown = set(options) - STREAM_OPTION_KEYS
        if unknown:
            raise ValueError('unknown reactive_stream options: %s' % sorted(unknown))
        from raum.reactive import stream_process as SP
        from raum.reactive.client import ReactiveClient
        self.mode, self._sink = mode, record
        self.acting = mode == 'frame_bank_v1'
        self.a1_s = float(options.get('a1_s', .25))
        self.memory = bool(options.get('memory', True))
        verdict_options = dict(options.get('verdict_options') or {})
        verdict_options.setdefault('memory', self.memory)
        # layer_overrides (planning strategy, 2026-11-07): explicit LayerParams fields for both the admission banks
        # (planner process, DecisionBanks) and the verdict monitor, so one declared layer certifies and monitors;
        # recorded as 'explicit' in every receipt's setup_source.
        self.layer_overrides = dict(options.get('layer_overrides') or {})
        from raum.reactive import layer as _layer
        fields = {f.name for f in dataclasses.fields(_layer.LayerParams)} - {'setup_source'}
        unknown_overrides = set(self.layer_overrides) - fields
        if unknown_overrides:
            raise ValueError('unknown layer_overrides: %s' % sorted(unknown_overrides))
        for key, value in self.layer_overrides.items():
            verdict_options.setdefault(key, value)
        self.settings = dict(
            depth_backend='moge2_v1', num_tokens=int(options.get('num_tokens', 1600)), precision='bf16',
            device=str(options.get('device', 'cuda:0')), warmup=3,
            pose_provider=SP.ODOMETRY_POSE, scale_provider=SP.TRACKER_SCALE,
            scale_options=dict(recipe=str(options.get('scale_recipe', 'rerun1c_v1'))),
            verdict_provider='frame_bank_monitor_v1', verdict_options=verdict_options,
            premetric_frames=bool(options.get('premetric_frames', True)), anchor_state_table=True,
            archive_frames=bool(options.get('archive_frames', True)), a1_s=self.a1_s,
            min_inference_interval_s=(.95 / float(options['max_rate_hz'])) if options.get('max_rate_hz') else 0.)
        self.setup_timeout_s = float(options.get('setup_timeout_s', 300.))
        # Preserve the venv entry path: sys.executable as launched, never symlink-resolved.
        python = sys.executable
        self.client = ReactiveClient(episode_id=episode_id, receipt_dir=(Path(output_dir) / 'reactive_stream').absolute(),
                                     record=self.record, python=python)
        self.episode_id = episode_id
        self.ring_path = None
        self._expectation = None
        self._plans = {}            # request_id -> plan reference fields sent (for plan_ended)
        self.counts = dict(offers=0, offers_refused=0, offer_errors=0, commits=0, commits_refused=0, plans=0,
                           plan_ends=0, verdict_reads=0, verdict_not_current=0, pins=0, pins_unavailable=0,
                           record_errors=0)

    def record(self, row):
        """The agent's journal, never raising into a producer path: the journal stamps its own monotonic_s (a
        record's own time is kept as source_monotonic_s; F1 attempt 2 failed on the duplicate key), and a sealed or
        failing journal is counted, not propagated."""
        try:
            row = dict(row)
            if 'monotonic_s' in row:
                row['source_monotonic_s'] = row.pop('monotonic_s')
            self._sink(row)
        except Exception:
            self.counts['record_errors'] += 1

    # -- lifecycle -------------------------------------------------------------------------------
    def spawn(self):
        started = time.monotonic()
        event = self.client.spawn(self.settings, timeout_s=self.setup_timeout_s)
        self.record(dict(event='reactive_host_spawned', mode=self.mode, settings_schema=SETTINGS_SCHEMA,
                         settings=copy.deepcopy(self.settings), spawn_wall_s=time.monotonic() - started))
        return event

    def begin(self, *, context, config, commit_root, embodiment):
        calibration = copy.deepcopy(config['initial_calibration'])
        event = self.client.begin_episode(
            epoch_monotonic_s=float(context['epoch_monotonic_s']),
            deadline_monotonic_s=float(context['deadline_monotonic_s']),
            calibration_ids=set(context['calibrations']), camera_intrinsics=copy.deepcopy(config['camera_intrinsics']),
            initial_calibration=calibration,
            max_duration_s=float(context['deadline_monotonic_s']) - float(context['epoch_monotonic_s']) + 5.,
            commit_root=str(commit_root), rgb_timing_policy=config.get('rgb_timing_policy'),
            depth_validity_policy=config.get('depth_validity_policy') or 'strict_positive_v1',
            embodiment=None if embodiment is None else dict(embodiment))
        self.ring_path = str(event['ring_path'])
        self._embodiment = None if embodiment is None else dict(embodiment)
        setup = event['setup_identity']
        self._expectation = dict(setup_identity=copy.deepcopy(setup), episode_id=self.episode_id,
                                 epoch_monotonic_s=float(context['epoch_monotonic_s']),
                                 prepared_intrinsics=[float(v) for v in event['prepared_intrinsics']])
        self.record(dict(event='reactive_host_episode', mode=self.mode, ring_path=self.ring_path,
                         commit_root=str(commit_root), stream_instance_id=event.get('stream_instance_id')))
        return event

    def close(self, deadline_monotonic_s):
        try:
            receipt = self.client.close(deadline_monotonic_s, raise_on_dirty=False)
        except Exception as error:      # close must not mask the episode's own result
            receipt = dict(error=repr(error))
        self.record(dict(event='reactive_host_closed', mode=self.mode, counts=dict(self.counts),
                         client=self.client.stats() if hasattr(self.client, 'stats') else None,
                         close=receipt if isinstance(receipt, dict) else str(receipt)))
        return receipt

    def cancel(self, reason):
        try:
            self.client.cancel(reason)
        except Exception:
            pass

    # -- producers -------------------------------------------------------------------------------
    def offer(self, packet):
        """O(1); never raises into enqueue_sensor (a failure is counted and the stream degrades to no
        verdict / no bank, which refuses translations)."""
        try:
            ok = self.client.offer(packet)
            self.counts['offers' if ok else 'offers_refused'] += 1
            record = self.client.stats_due()
            if record is not None:
                self.record(record)
            return ok
        except Exception:
            self.counts['offer_errors'] += 1
            return False

    def commit(self, reference, commit_record):
        ok = self.client.commit(reference, commit_record)
        self.counts['commits' if ok else 'commits_refused'] += 1
        return ok

    def plan_started(self, request_id, plan, started_s):
        fields = plan.get('reactive_ref')
        if fields is None:
            self.record(dict(event='reactive_plan_not_forwarded', request_id=request_id, reason='no_anchor_fields'))
            return False
        ok = self.client.plan_started(plan_id=str(request_id), anchor_id=fields['anchor_id'],
                                      reference_time_s=float(fields['reference_time_s']),
                                      motion_generation=int(fields['motion_generation']), started_s=float(started_s),
                                      current_c2w_cv=fields['current_c2w_cv'], timed_world=plan['world'],
                                      turn_end_s=plan.get('turn_end_s'))
        if ok:
            self._plans[str(request_id)] = True
            self.counts['plans'] += 1
        return ok

    def plan_open(self, request_id):
        """Whether ``request_id`` was forwarded as started and has not been ended yet."""
        return str(request_id) in self._plans

    def plan_ended(self, request_id, *, end_s, cause):
        if self._plans.pop(str(request_id), None) is None:
            return False
        ok = self.client.plan_ended(plan_id=str(request_id), end_s=float(max(0., end_s)), cause=cause)
        self.counts['plan_ends'] += int(bool(ok))
        return ok

    # -- consumers -------------------------------------------------------------------------------
    def verdict(self, request_id, *, now_monotonic_s=None):
        """(status, verdict dict or None) for the executing plan ``request_id``."""
        status, verdict = self.client.verdict_status(plan_id=str(request_id), max_age_s=self.a1_s,
                                                     now_monotonic_s=now_monotonic_s)
        self.counts['verdict_reads'] += 1
        if status != 'current':
            self.counts['verdict_not_current'] += 1
        return status, verdict

    def decision_payload(self, executing=None):
        """What the planner child needs to pin the bank of this decision (None before the episode)."""
        pin = self.client.decision_pin() if self.ring_path is not None else None
        if pin is None:
            self.counts['pins_unavailable'] += 1
            return None
        self.counts['pins'] += 1
        return dict(mode=self.mode, pin=pin, ring_path=self.ring_path, expectation=copy.deepcopy(self._expectation),
                    memory=self.memory, embodiment=copy.deepcopy(getattr(self, '_embodiment', None)),
                    executing=executing, layer_overrides=dict(self.layer_overrides))
