"""Reader for changed-block Gaussian surfaces (gaussian_surface_blocks_v1).

The native writer (native/native_surface_blocks.py) groups the
surface by birth source and content-addresses each block. This reader
authenticates the manifest and every block it decodes, reuses already
authenticated decoded blocks by SHA within a byte bound, and returns the same
array mapping as a flat surface artifact (rows ordered by birth source).
"""
from collections import OrderedDict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np


SCHEMA = 'gaussian_surface_blocks_v1'
BLOCK_FIELDS = ('centers', 'scales', 'rotations', 'opacities', 'colors', 'birth_source_indices')


class SurfaceBlockCache:
    """Decoded, authenticated blocks by SHA256; least recently used eviction."""
    def __init__(self, max_bytes):
        self.max_bytes = int(max_bytes)
        self._blocks = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = 0

    def get(self, sha):
        value = self._blocks.get(sha)
        if value is not None:
            self._blocks.move_to_end(sha)
            self.hits += 1
        return value

    def put(self, sha, arrays):
        size = sum(a.nbytes for a in arrays.values())
        if size > self.max_bytes:
            return
        self._blocks[sha] = arrays
        self.bytes += size
        while self.bytes > self.max_bytes:
            _, old = self._blocks.popitem(last=False)
            self.bytes -= sum(a.nbytes for a in old.values())


def _decode(blob, max_bytes, fields):
    with zipfile.ZipFile(BytesIO(blob)) as archive:
        if sum(item.file_size for item in archive.infolist()) > max_bytes:
            raise ValueError('Gaussian surface block exceeds decoded bound')
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    if set(values) != set(fields):
        raise ValueError('undeclared Gaussian surface block fields')
    for value in values.values():
        value.setflags(write=False)
    return values


def load_block_surface(manifest_path, manifest_sha256, *, read, root, max_bytes, cache, audit_full, counts=None):
    """Return (values, manifest). ``read(path, limit)`` returns owned file bytes."""
    blob = read(manifest_path, 1 << 24)
    if hashlib.sha256(blob).hexdigest() != manifest_sha256:
        raise ValueError('Gaussian surface manifest SHA256 mismatch')
    manifest = json.loads(blob)
    if manifest.get('schema') != SCHEMA or not isinstance(manifest.get('blocks'), list):
        raise ValueError('invalid Gaussian surface block manifest')
    if manifest.get('declared_bytes', max_bytes + 1) > max_bytes:
        raise ValueError('Gaussian surface exceeds byte bound')
    root = Path(root).resolve()
    if manifest.get('storage') == 'shared_memory_v1':
        return _load_shared_surface(manifest, root, max_bytes, cache, counts)

    def block(entry, fields):
        sha, path = entry.get('sha256'), entry.get('path')
        if type(sha) is not str or len(sha) != 64 or type(path) is not str:
            raise ValueError('invalid Gaussian surface block reference')
        if not Path(path).resolve(strict=True).is_relative_to(root) or Path(path).name != sha + '.npz':
            raise ValueError('Gaussian surface block outside owned root')
        cached = None if audit_full else cache.get(sha)
        if cached is not None:
            return cached, True
        data = read(path, max_bytes)
        if counts is not None:
            counts['surface_hashed_bytes'] = counts.get('surface_hashed_bytes', 0) + len(data)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError('Gaussian surface block SHA256 mismatch')
        values = _decode(data, max_bytes, fields)
        cache.misses += 1
        cache.put(sha, values)
        return values, False

    parts, previous_source, hits = [], -1, 0
    for entry in manifest['blocks']:
        values, hit = block(entry, BLOCK_FIELDS)
        hits += hit
        birth = values['birth_source_indices']
        source = entry.get('source_index')
        if (type(source) is not int or source <= previous_source or len(birth) != entry.get('count')
                or not len(birth) or np.any(birth != source)):
            raise ValueError('Gaussian surface block order/source mismatch')
        previous_source = source
        parts.append(values)
    poses, _ = block(manifest.get('source_poses') or {}, ('source_poses_w2c',))
    values = {name: np.concatenate([part[name] for part in parts]) for name in BLOCK_FIELDS}
    values['source_poses_w2c'] = poses['source_poses_w2c']
    if len(values['centers']) != manifest.get('gaussian_count'):
        raise ValueError('Gaussian surface block count mismatch')
    if counts is not None:
        counts.update(surface_format=SCHEMA, surface_block_count=len(parts), surface_block_hits=hits)
    return values, manifest


def _load_shared_surface(manifest, root, max_bytes, cache, counts):
    """shared_memory_v1 blocks: write-once raw npy directories (relative paths) mapped
    without hashing; decoded blocks are reused by their (source, revision) identity."""
    def block(entry, fields):
        identity, relative = entry.get('identity'), entry.get('path')
        if type(identity) is not str or type(relative) is not str or Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('invalid shared-memory surface block reference')
        cached = cache.get(identity)
        if cached is not None:
            return cached, True
        directory = (root / relative).resolve(strict=True)
        if not directory.is_relative_to(root) or not directory.is_dir():
            raise ValueError('shared-memory surface block outside owned root')
        from raum.perception.joint_state import shared_npy
        values = {name: shared_npy((directory / (name + '.npy')).read_bytes()) for name in fields}
        if sum(value.nbytes for value in values.values()) > max_bytes:
            raise ValueError('Gaussian surface block exceeds decoded bound')
        cache.misses += 1
        cache.put(identity, values)
        return values, False

    parts, previous_source, hits = [], -1, 0
    for entry in manifest['blocks']:
        values, hit = block(entry, BLOCK_FIELDS)
        hits += hit
        birth = values['birth_source_indices']
        source = entry.get('source_index')
        if (type(source) is not int or source <= previous_source or len(birth) != entry.get('count')
                or not len(birth) or np.any(birth != source)):
            raise ValueError('Gaussian surface block order/source mismatch')
        previous_source = source
        parts.append(values)
    poses, _ = block(manifest.get('source_poses') or {}, ('source_poses_w2c',))
    def joined(name):  # one copy into immutable bytes (the snapshot handoff requires bytes backings)
        first = parts[0][name]
        data = b''.join(memoryview(np.ascontiguousarray(part[name])).cast('B') for part in parts)
        return np.frombuffer(data, dtype=first.dtype).reshape((-1,) + first.shape[1:])
    values = {name: joined(name) for name in BLOCK_FIELDS}
    values['source_poses_w2c'] = poses['source_poses_w2c']
    if len(values['centers']) != manifest.get('gaussian_count'):
        raise ValueError('Gaussian surface block count mismatch')
    if counts is not None:
        counts.update(surface_format=SCHEMA, surface_storage='shared_memory_v1', surface_block_count=len(parts),
                      surface_block_hits=hits)
    return values, manifest
