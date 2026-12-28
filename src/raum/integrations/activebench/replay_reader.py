"""CPU-only readers for retained, cursor-eligible recorded Gaussian history.

The replay ledger supplies a host publication. No reader here tails the live
ledger or a final ``latest.json`` pointer. Deleted display bundles remain missing.
"""
from io import BytesIO
from pathlib import Path

from activebench.visualization.playback import _RecordedRows
from raum.candidate_display import CandidateOverlay

from raum.kf_renderability import KfViewReader
from raum.map_diagnostics import NativeMapReader
from raum.map_display import _parse, _sha, _time
from raum.query_display import (
    MAX_JSON, QueryDisplayReader, _read_regular, _reference,
)
from raum.visualization import GaussianDisplayReader


def _now(clock):
    value = clock.now_monotonic_s
    return _time(value() if callable(value) else value)


def _kf_receipts(root):
    """Index actual publication receipts; completion alone is not availability."""
    try:
        blob = _read_regular(_reference(root, str(root / 'method/joint-events.jsonl')),
                             128 * 1024 * 1024)
    except FileNotFoundError:
        return {}
    receipts = {}
    for line in blob.splitlines():
        # An interrupted trailing line cannot establish a publication receipt.
        try:
            row = _parse(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(row, dict) or row.get('event') != 'kf_renderability_display_published':
            continue
        path = _reference(root, row['manifest_path'])
        stamp = _time(row['monotonic_s'])
        key = (str(path), row['manifest_sha256'])
        receipts[key] = min(stamp, receipts.get(key, stamp))
    return receipts


MAX_CANDIDATE_EVENT_BYTES = 128 * 1024 * 1024
MAX_CANDIDATE_EVENT_ROWS = 1_000_000
MAX_CANDIDATE_EVENT_LINE = 1024 * 1024


def _candidate_history(root, clock):
    """Freeze bounded, timestamped planning lifecycle rows, never file mtime."""
    stats = dict(malformed=0, oversized=0, missing_timestamp=0, unknown=0)
    try:
        blob = _read_regular(_reference(root, str(root / 'method/joint-events.jsonl')),
                             MAX_CANDIDATE_EVENT_BYTES)
    except FileNotFoundError:
        return [], stats
    records = []
    stream = BytesIO(blob)
    rows = 0
    discarding = False
    while True:
        line = stream.readline(MAX_CANDIDATE_EVENT_LINE + 1)
        if not line:
            break
        if discarding:
            discarding = not line.endswith(b'\n')
            continue
        rows += 1
        if rows > MAX_CANDIDATE_EVENT_ROWS:
            raise ValueError('recorded candidate events exceed row bound')
        if len(line) > MAX_CANDIDATE_EVENT_LINE:
            stats['oversized'] += 1
            discarding = not line.endswith(b'\n')
            continue
        if not line.endswith(b'\n'):
            stats['malformed'] += 1
            continue
        try:
            row = _parse(line)
            if not isinstance(row, dict):
                raise ValueError('candidate lifecycle row must be an object')
            if row.get('event') not in ('room_catalog_begin', 'room_catalog_end', 'action_feedback'):
                stats['unknown'] += 1
                continue
            try:
                stamp = _time(row.get('monotonic_s'))
            except (ValueError, OverflowError):
                stats['missing_timestamp'] += 1
                continue
            if stamp < clock.epoch:
                continue
            if row.get('request_id') is not None and not isinstance(row['request_id'], str):
                raise ValueError('invalid candidate lifecycle request identity')
            if row.get('event') == 'room_catalog_end' and not isinstance(row.get('error') or {}, dict):
                raise ValueError('invalid candidate lifecycle error')
            if row.get('event') == 'action_feedback':
                feedback = row.get('feedback') or {}
                if not isinstance(feedback, dict) or (feedback.get('request_id') is not None
                        and not isinstance(feedback['request_id'], str)):
                    raise ValueError('invalid candidate terminal feedback')
            records.append((stamp, row))
        except (ValueError, TypeError, RecursionError, OverflowError):
            stats['malformed'] += 1
    records.sort(key=lambda item: item[0])
    return records, stats


class _RecordedCandidateOverlay(CandidateOverlay):
    def poll(self, query, snapshot, runtime, now):
        result = super().poll(query, snapshot, runtime, now)
        if query is not None and self.preview_key == (
                self.identity, query.get('request_id'), query.get('capture_sequence')):
            # Live previews start on first observer consumption. Offline seeks
            # must retain the original publication start, even after a reset.
            self.preview_at = query['payload_ready_monotonic_s']
            result = super().poll(query, snapshot, runtime, now)
        return result


class TimedBundleProvider:
    """Select surviving manifests, then retain the original authenticated decoder.

    Query manifests do not have a writer receipt containing their manifest hash.
    Their indexed SHA freezes the bytes seen on opening the recorded episode;
    the original decoder additionally verifies payload and native-source hashes.
    KF manifests have an independent publication receipt and use that SHA.
    """
    def __init__(self, episode_dir, clock, *, kind):
        if kind not in ('query', 'measurements', 'kf'):
            raise ValueError('unsupported replay bundle kind')
        self.root = Path(episode_dir).resolve()
        self.clock, self.kind = clock, kind
        self.reader = KfViewReader(self.root) if kind == 'kf' else QueryDisplayReader(self.root)
        self._rows = []
        self._key = self._cached = None
        self.status = dict(state='missing', error=None,
                           reason='recorded retained bundle history unavailable at replay cursor')
        receipts = _kf_receipts(self.root) if kind == 'kf' else {}
        pattern = 'view-*.json' if kind == 'kf' else 'query-*.json'
        self.index_errors = []
        for path in sorted(self.reader.latest.parent.glob(pattern)):
            try:
                blob = _read_regular(_reference(self.root, str(path)), MAX_JSON)
                manifest = _parse(blob)
                digest = _sha(blob)
                if kind == 'kf':
                    matching = [(stamp, sha) for (name, sha), stamp in receipts.items()
                                if name == str(path)]
                    if not matching:
                        continue  # No receipt can prove this bundle was available.
                    ready, published_sha = min(matching)
                    # Keep the independent receipt hash, even if indexed bytes
                    # were changed: the original decoder must reject that SHA.
                    digest = published_sha
                    if ready < _time(manifest['completed_monotonic_s']):
                        raise ValueError('KF publication predates completion')
                else:
                    ready = _time(manifest['payload_ready_monotonic_s'])
                    if kind == 'query' and manifest.get('query_view_kind') == 'evaluated_unselected':
                        continue
                    if kind == 'measurements' and not manifest.get('available'):
                        continue
                pointer = dict(schema=manifest['schema'], episode_id=manifest['episode_id'],
                    capture_sequence=manifest['capture_sequence'], manifest_path=str(path),
                    manifest_sha256=digest)
                self._rows.append((ready, manifest['capture_sequence'],
                                   _time(manifest['epoch_monotonic_s']), pointer))
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.index_errors.append('%s: %s' % (path.name, error))
        self._rows.sort(key=lambda row: (row[0], row[1]))

    def poll(self):
        now = _now(self.clock)
        eligible = [row for row in self._rows if row[0] <= now and row[2] == self.clock.epoch]
        if not eligible:
            self._key = self._cached = None
            self.status = dict(state='missing', error=None,
                reason='recorded retained bundle history unavailable at replay cursor')
            return None
        ready, sequence, epoch, pointer = eligible[-1]
        key = (pointer['manifest_path'], pointer['manifest_sha256'])
        if key == self._key:
            return self._cached
        self._key = self._cached = None
        try:
            decoded = self.reader._decode(pointer)
            # Commit the same monotonic/identity guards as the original poll().
            self.reader._episode, self.reader._epoch = decoded['episode_id'], epoch
            self.reader._sequence = sequence
            if self.kind == 'kf':
                self.reader._revision = decoded['native_revision']
            else:
                self.reader._native = decoded['native_revision']
                self.reader._identities[decoded['native_revision']] = (
                    decoded['native_manifest_sha256'], decoded['geometry_signature'])
                while len(self.reader._identities) > 8:
                    del self.reader._identities[min(self.reader._identities)]
            # Verify decoded timing too; the index must not override source bytes.
            if self.kind != 'kf' and decoded['payload_ready_monotonic_s'] > now:
                raise ValueError('query bundle is from the future')
            self._cached, self._key = decoded, key
            self.status = dict(state='ready', error=None, available_monotonic_s=ready)
            return decoded
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.status = dict(state='error', error=str(error))
            raise


class ReplayGaussianReader(GaussianDisplayReader):
    """Display authenticated native history on one externally controlled clock."""
    def __init__(self, episode_dir, clock):
        self.episode = Path(episode_dir).resolve()
        self.clock = clock
        self._clock_generation = None
        self._candidate_records, self.candidate_input_stats = _candidate_history(self.episode, clock)
        self._reset()

    def _reset(self):
        self.native = NativeMapReader(self.episode)
        self.query = TimedBundleProvider(self.episode, self.clock, kind='query')
        self.measurements = TimedBundleProvider(self.episode, self.clock, kind='measurements')
        self.kf_views = TimedBundleProvider(self.episode, self.clock, kind='kf')
        self._renderability_cache = None
        self.candidates = _RecordedCandidateOverlay(self.episode)
        self.candidates.tail = _RecordedRows(self._candidate_records, self.candidate_input_stats, self.clock)
        self._clock_generation = self.clock.generation

    def _sync_generation(self):
        if self.clock.generation != self._clock_generation:
            self._reset()

    def poll(self):
        raise ValueError('recorded replay requires a cursor-pinned host publication')

    def poll_publication(self, publication, *, epoch_monotonic_s=None, episode_id=None):
        self._sync_generation()
        epoch = self.clock.epoch if epoch_monotonic_s is None else epoch_monotonic_s
        if epoch != self.clock.epoch:
            raise ValueError('replay publication epoch differs from clock')
        if publication is not None:
            reference = publication['state_ref']
            available = _time(publication.get('host_available_monotonic_s', reference['published_monotonic_s']))
            if publication.get('eligible_online') is False or available > _now(self.clock):
                publication = None
        result = self._attach_query(self.native.read_publication(publication,
            epoch_monotonic_s=epoch, episode_id=episode_id))
        if result is not None:
            if self.query.status['state'] == 'missing':
                result['query_status']['reason'] = self.query.status['reason']
            if self.kf_views.status['state'] == 'missing':
                result['kf_view_status']['reason'] = self.kf_views.status['reason']
        return result

    def poll_candidates(self, runtime_status, monotonic_s):
        self._sync_generation()
        now = _now(self.clock)
        runtime = dict(runtime_status)
        duration = runtime.get('episode_duration_s', getattr(self.clock, 'duration_s', None))
        if duration is not None and self.clock.cursor_s >= _time(duration):
            runtime['clock_state'] = 'deadline_reached'
        error = None
        try:
            query = self.query.poll()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            query, error = None, str(exc)
        result = self.candidates.poll(query, self.native._snapshot, runtime, now)
        if error is not None:
            result.update(state='unavailable', reason='candidate display unavailable: '+error)
        elif query is None and result['state'] != 'episode_ended':
            result.update(state='unavailable',
                reason='recorded replay candidate history unavailable at replay cursor')
        return result
