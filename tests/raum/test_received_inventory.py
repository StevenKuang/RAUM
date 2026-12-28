import hashlib
import json

import numpy as np
import pytest

from activebench.realtime_protocol import PlanningAnchor, SensorPacket
import raum.perception.current_pose as cp

EPOCH = 100.


def _source(tmp_path, i):
    t = .1 * (i + 1)
    rgb = tmp_path / f'rgb{i}.png'
    rgb.write_bytes(b'rgb%d' % i)
    anchor = PlanningAnchor('anchor-%d' % i, t, 0).to_dict()
    packet = SensorPacket(i, t, EPOCH + t + .01, 'cal', str(rgb), '', 'anchor-%d' % i, 0).to_dict()
    return dict(source_id='stream:%06d' % i, time=t, source_index=i, sequence=i, anchor=anchor, rgb_path=str(rgb),
                rgb_sha256=hashlib.sha256(rgb.read_bytes()).hexdigest(), source_packet=packet,
                validated_monotonic_s=EPOCH + t + .02)


def _context(sources, rows):
    last = sources[-1]
    return dict(episode_id='ep', epoch_monotonic_s=EPOCH, deadline_monotonic_s=EPOCH + 300.,
                consumed_packet=last['source_packet'], validated_monotonic_s=last['validated_monotonic_s'],
                **cp.canonical_input_hashes(sources, rows))


def _rows(until):
    rows = np.zeros((int(round(until * 100)), 7))
    rows[:, 0] = (np.arange(len(rows)) + 1) / 100.
    return rows


def test_incremental_sealing_writes_the_full_canonical_inventory(tmp_path):
    store = cp.CompositePoseStore(tmp_path / 'store', 'ep', None, dict(frequency_hz=100), 1, create=True)
    sources = [_source(tmp_path, i) for i in range(12)]
    for count in (1, 2, 3, 7, 12):
        current = sources[:count]
        # IMU stops short of the newest exposures, so their prefix checkpoints
        # are provisional and must be recomputed once later rows arrive.
        rows = _rows(current[-1]['time'] - .05)
        context = _context(current, rows)
        proof = store.register_validated_input(context, current, rows, frontend_pose_prefixes=True)
        expected = cp._canonical(dict(received_context=context, sources=current,
                                      frontend_imu_prefixes=cp._frontend_prefixes(context, current, rows)))
        written = open(proof.inventory_path, 'rb').read()
        assert written == expected and proof.inventory_sha256 == hashlib.sha256(expected).hexdigest()
        assert cp._canonical(proof.frontend_imu_prefixes) == cp._canonical(cp._frontend_prefixes(context, current, rows))
        assert [s['source_id'] for s in proof.sources] == [s['source_id'] for s in current]


def test_changed_sealed_witness_or_inventory_hash_is_rejected(tmp_path):
    store = cp.CompositePoseStore(tmp_path / 'store', 'ep', None, dict(frequency_hz=100), 1, create=True)
    sources = [_source(tmp_path, i) for i in range(4)]
    rows = _rows(.3)
    store.register_validated_input(_context(sources[:3], rows), sources[:3], rows)
    changed = json.loads(json.dumps(sources))
    changed[1]['validated_monotonic_s'] += 1e-3
    rows = _rows(.4)
    with pytest.raises(ValueError, match='source witness changed'):
        store.register_validated_input(_context(changed, rows), changed, rows)
    context = _context(sources, rows)
    context['received_rgb_inventory_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='received RGB inventory mismatch'):
        store.register_validated_input(context, sources, rows)
    proof = store.register_validated_input(_context(sources, rows), sources, rows)
    assert len(proof.sources) == 4


def test_running_input_hasher_matches_full_hashes(tmp_path):
    hasher = cp.ReceivedInputHasher()
    sources = [_source(tmp_path, i) for i in range(6)]
    for count in (1, 1, 4, 6):
        rows = _rows(sources[count - 1]['time'])
        assert hasher(sources[:count], rows) == cp.canonical_input_hashes(sources[:count], rows)
