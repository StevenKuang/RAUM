"""Block tables and deltas of changed-block Gaussian surfaces."""
import hashlib
import json

import pytest

from raum.planning.surface_delta import block_table, surface_delta


def manifest(revision, blocks):
    entries = [dict(source_index=s, count=c, identity='%d:%d' % (s, r), path='surfaces/blocks/x') for s, c, r in blocks]
    return json.dumps(dict(schema='gaussian_surface_blocks_v1', storage='shared_memory_v1', revision=revision,
                           gaussian_count=sum(c for _, c, _ in blocks), blocks=entries)).encode()


def test_rows_follow_source_order_and_deltas_classify_blocks():
    first = block_table(manifest(4, [(0, 10, 1), (3, 5, 4), (7, 2, 2)]))
    assert first.rows() == {0: (0, 10), 3: (10, 15), 7: (15, 17)} and first.count == 17
    second = block_table(manifest(5, [(0, 10, 1), (3, 6, 5), (9, 4, 5)]))
    delta = surface_delta(first, second)
    assert delta.unchanged == {0} and delta.changed == {3} and delta.added == {9} and delta.removed == {7}
    assert delta.touched == {3, 7, 9}
    assert surface_delta(None, first).added == {0, 3, 7}


def test_tampered_or_inconsistent_manifests_are_rejected():
    blob = manifest(1, [(0, 3, 1)])
    with pytest.raises(ValueError, match='SHA256'):
        block_table(blob, hashlib.sha256(b'other').hexdigest())
    bad = json.loads(blob)
    bad['gaussian_count'] = 4
    with pytest.raises(ValueError, match='count mismatch'):
        block_table(json.dumps(bad).encode())
    with pytest.raises(ValueError, match='invalid'):
        block_table(manifest(1, [(3, 1, 1), (2, 1, 1)]))
