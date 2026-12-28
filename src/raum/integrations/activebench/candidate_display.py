"""Read-only candidate preview lifecycle, independent of Gaussian map revision."""
from collections import deque
from pathlib import Path

import numpy as np

from activebench.ros_observer import JsonlTail


class CandidateOverlay:
    """Retain real evaluated candidates briefly, never renew action authority."""
    def __init__(self, episode_dir):
        self.tail = JsonlTail(Path(episode_dir)/'method/joint-events.jsonl')
        self.identity = None
        self.request = self.phase = None
        self.closed = deque(maxlen=128)
        self.preview_key = self.preview_at = None
        self.round_time = None
        self.round_reason = None

    def _close(self, request):
        if request is not None and request not in self.closed:
            self.closed.append(request)

    def _event(self, row):
        event, request = row.get('event'), row.get('request_id')
        if event in ('room_catalog_begin', 'goal_admission_begin'):
            if request != self.request:
                self._close(self.request)
                self.request, self.phase = request, 'planning'
                self.round_time = row.get('began_monotonic_s', row.get('monotonic_s'))
                self.round_reason = None
        elif event in ('room_catalog_end', 'goal_admission_end') and request == self.request:
            self.phase = 'evaluated' if row.get('success') is True else 'catalog_failed'
            if self.phase == 'catalog_failed':
                error = row.get('error') or {}
                self.round_reason = '%s: %s' % (error.get('type', 'catalog failed'), str(error.get('message', ''))[:512])
                self._close(request)
        elif event == 'action_feedback':
            feedback = row.get('feedback') or {}
            if feedback.get('event') in ('command_completed', 'command_expired', 'command_rejected'):
                self._close(feedback.get('request_id'))

    def poll(self, query, snapshot, runtime, now):
        epoch = runtime.get('epoch_monotonic_s')
        diagnostic = {} if snapshot is None else snapshot.get('diagnostics', {})
        identity = (epoch, runtime.get('episode_id'), diagnostic.get('estimator_instance_id'),
                    diagnostic.get('estimator_gauge_generation'))
        if self.identity is not None and epoch == self.identity[0] and identity[2] is None:
            identity = (epoch, identity[1] or self.identity[1], *self.identity[2:])
        if self.identity is not None and (epoch != self.identity[0] or (
                self.identity[2] is not None and identity[2] is not None and identity[2:] != self.identity[2:])):
            self.request = self.phase = self.preview_key = self.preview_at = None
            self.round_reason = None
            self.closed.clear()
        self.identity = identity
        for row in self.tail.poll():
            if epoch is not None and row.get('monotonic_s', epoch) < epoch:
                continue
            self._event(row)
        result = dict(state=self.phase or 'no_room_catalog', request_id=self.request,
            candidate_rows=[], selected_row=None, reason=self.round_reason or 'no completed room candidates',
            age_s=None, source_time_s=None, native_revision=None)
        terminal = runtime.get('last_runtime_terminal') or {}
        if terminal.get('type') in ('action_rejected', 'command_rejected', 'command_expired', 'command_completed'):
            request = terminal.get('request_id')
            execution = runtime.get('execution_state') or {}
            if request is None and terminal.get('command_id') == execution.get('command_id'):
                request = execution.get('request_id')
            self._close(request)
        if runtime.get('clock_state') in ('stopped', 'deadline_reached'):
            result.update(state='episode_ended', reason='acquisition stopped or deadline reached')
            return result
        if self.tail.backlog_bytes:
            result['reason'] = 'catching up with planning events'
            return result
        if query is None or not query.get('candidates_available') or snapshot is None:
            if query is not None:
                result['reason'] = query.get('candidates_reason', result['reason'])
            return result
        request = query.get('request_id')
        if request in self.closed:
            result.update(state='catalog_failed' if self.phase == 'catalog_failed' else 'cleared',
                reason=self.round_reason or 'request completed, rejected or superseded')
            return result
        if self.request is not None and request != self.request:
            result['reason'] = 'waiting for current catalog publication'
            return result
        planning = runtime.get('planning_state') or {}
        if (planning.get('request_id') not in (None, request)
                and planning.get('submitted_monotonic_s', 0) > query['capture_started_monotonic_s']):
            self._close(request)
            result.update(state='cleared', reason='a newer decision has started')
            return result
        if (query['episode_id'] != snapshot['episode_id'] or query['epoch_monotonic_s'] != epoch
                or query.get('estimator_instance_id') != diagnostic.get('estimator_instance_id')
                or query.get('estimator_gauge_generation') != diagnostic.get('estimator_gauge_generation')):
            result.update(state='unavailable', reason='candidate episode or estimator gauge differs')
            return result
        key = (identity, request, query['capture_sequence'])
        if self.preview_key != key:
            self.preview_key, self.preview_at = key, now
        selected = query['selected_row']
        execution = runtime.get('execution_state') or {}
        executing = execution.get('request_id') == request and execution.get('state') == 'executing'
        authority = query.get('authority_deadline_monotonic_s')
        expired = authority is not None and now >= authority
        preview = now-self.preview_at < 1.5
        rows = query['candidate_rows']
        if not preview:
            rows = [row for row in rows if row['row_id'] == selected] if executing else []
        # Same native gauge, different gravity basis: preserve the original
        # native-world target. This is display conversion, not action rebasing.
        transform = np.asarray(diagnostic['gravity_transform']) @ np.linalg.inv(query['gravity_transform'])
        displayed = [dict(row, target_pose_c2w_cv=(transform @ np.asarray(row['target_pose_c2w_cv'])).tolist())
                     for row in rows]
        state = 'executing_target' if executing else 'evaluated_preview' if preview else 'cleared'
        admission = 'admitted' if query.get('catalog_committed') is True and query.get('qualification_admitted') is True else 'not admitted'
        result.update(state=state, request_id=request, candidate_rows=displayed,
            evaluated_count=len(query['candidate_rows']),
            selected_row=selected if displayed else None, source_time_s=query['source_time_s'],
            native_revision=query['native_revision'], age_s=max(0., now-query['capture_started_monotonic_s']),
            reason='%s; %s; %s' % ('last evaluated preview' if preview else 'unselected candidates cleared',
                admission, 'planning authority expired' if expired else 'original planning time retained'),
            preview=preview, executing=executing, source_gravity_transform=query['gravity_transform'],
            display_gravity_transform=diagnostic['gravity_transform'])
        return result
