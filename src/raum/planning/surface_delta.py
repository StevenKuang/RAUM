"""What changed in the Gaussian map between two published revisions.

The native writer (gaussian_surface_blocks_v1) stores the surface as one block per birth
source; a block keeps its identity while its rows are bitwise unchanged and gets a new one
when any row changes. Surface rows are the blocks concatenated in source order, so a block is
also a contiguous row range of the surface arrays. A planning map that keeps per-block state
can therefore update only the changed, added and removed blocks.
"""
from dataclasses import dataclass
import hashlib
import json

SCHEMA = 'gaussian_surface_blocks_v1'


@dataclass(frozen=True)
class BlockTable:
    """Blocks of one surface revision, in row order: (source index, identity, start, stop)."""
    revision: int
    blocks: tuple

    def rows(self):
        return {source: (start, stop) for source, _, start, stop in self.blocks}

    def identities(self):
        return {source: identity for source, identity, _, _ in self.blocks}

    @property
    def count(self):
        return self.blocks[-1][3] if self.blocks else 0


def block_table(manifest_bytes, sha256=None):
    """BlockTable from a block manifest's bytes (checked against sha256 when given)."""
    if sha256 is not None and hashlib.sha256(manifest_bytes).hexdigest() != sha256:
        raise ValueError('Gaussian surface manifest SHA256 mismatch')
    manifest = json.loads(manifest_bytes)
    if manifest.get('schema') != SCHEMA or not isinstance(manifest.get('blocks'), list):
        raise ValueError('not a Gaussian surface block manifest')
    blocks, start, previous = [], 0, -1
    for entry in manifest['blocks']:
        source, count = entry.get('source_index'), entry.get('count')
        identity = entry.get('identity', entry.get('sha256'))
        if type(source) is not int or source <= previous or type(count) is not int or count <= 0 or type(identity) is not str:
            raise ValueError('invalid Gaussian surface block entry')
        blocks.append((source, identity, start, start + count))
        start, previous = start + count, source
    if start != manifest.get('gaussian_count'):
        raise ValueError('Gaussian surface block count mismatch')
    return BlockTable(int(manifest['revision']), tuple(blocks))


def snapshot_block_table(store, snapshot):
    """BlockTable of a snapshot's surface, or None for a flat (non-block) surface."""
    descriptor = snapshot.metadata.get('gaussian_surface')
    if descriptor is None or descriptor['metadata'].get('surface_format') != SCHEMA:
        return None
    path = descriptor['path']
    if store.content_audit_policy == 'shared_memory_v1':
        path = store._shared_path(path)
    return block_table(store._read(str(path), 1 << 24), descriptor['sha256'])


@dataclass(frozen=True)
class SurfaceDelta:
    """Sources whose block is new, rewritten, gone, or bitwise unchanged since `previous`."""
    added: frozenset
    changed: frozenset
    removed: frozenset
    unchanged: frozenset

    @property
    def touched(self):
        return self.added | self.changed | self.removed


def surface_delta(previous, current):
    """SurfaceDelta from BlockTable `previous` (None: everything added) to `current`."""
    now = current.identities()
    before = {} if previous is None else previous.identities()
    same = frozenset(source for source, identity in now.items() if before.get(source) == identity)
    return SurfaceDelta(added=frozenset(now.keys() - before.keys()),
                        changed=frozenset(source for source in now.keys() & before.keys() if source not in same),
                        removed=frozenset(before.keys() - now.keys()), unchanged=same)
