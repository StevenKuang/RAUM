"""Changed-block Gaussian surface publication (Mapping.local_updates).

The surface is grouped by birth source (stable order within a source). Each
publication rewrites only blocks whose arrays differ byte-for-byte from the
previous publication; blocks are content-addressed npz files under
``surfaces/blocks``. A small JSON manifest lists the blocks in order and the
source pose table. The reader lives in raum.perception.surface_blocks.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil

import numpy as np


SCHEMA = 'gaussian_surface_blocks_v1'
BLOCK_FIELDS = ('centers', 'scales', 'rotations', 'opacities', 'colors', 'birth_source_indices')


def _npz_bytes(arrays):
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def _write_once(path, blob, fsync):
    if path.exists():
        return 0
    temporary = path.with_name(path.name + '.%d.tmp' % os.getpid())
    with temporary.open('xb') as stream:
        stream.write(blob)
        stream.flush()
        if fsync:
            os.fsync(stream.fileno())
    os.replace(temporary, path)
    return len(blob)


def surface_fingerprints(values, birth):
    """Per birth source: (source ids, row counts, wrap-around sums of 64-bit row hashes).

    Each row hash mixes the exact 32-bit words of its activated parameters, so a source's
    fingerprint changes with any change of its rows' values or count (row order within a
    source is not significant). Computed where the tensors live (device or host).
    """
    import torch
    birth = birth.to(values[0].device)
    n = len(birth)
    words = torch.cat([v.reshape(n, -1).to(torch.float32).contiguous().view(torch.int32) for v in values], 1)
    words = words.to(torch.int64) & 0xFFFFFFFF
    row = torch.full((n,), 0x2545F4914F6CDD1D, dtype=torch.int64, device=birth.device)
    for column in range(words.shape[1]):
        row = (row ^ words[:, column]) * 0x5851F42D4C957F2D
        row = row ^ ((row >> 29) & 0x7FFFFFFFF)
    sources, inverse = torch.unique(birth, return_inverse=True)
    sums = torch.zeros(len(sources), dtype=torch.int64, device=birth.device).scatter_add_(0, inverse, row)
    counts = torch.bincount(inverse, minlength=len(sources))
    return sources.cpu().tolist(), counts.cpu().tolist(), sums.cpu().tolist()


def _write_raw(directory, arrays):
    """Write-once raw npy files (shared_memory_v1): no archive, CRC or hash."""
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in arrays.items():
        with (directory / (name + '.npy')).open('xb') as stream:
            np.save(stream, np.ascontiguousarray(value), allow_pickle=False)


class SurfaceBlockWriter:
    """Owned by the native publisher; remembers the previously published blocks.

    shared_memory=True (shared_memory_v1): a changed block is a directory of raw npy
    fields named by source and revision (its identity), paths are relative to the
    publication root, and nothing is hashed except the small JSON manifest.
    """
    RETAINED_REVISIONS = 32

    def __init__(self, root, *, fsync=False, shared_memory=False):
        self.root = Path(root)
        self.directory = Path(root) / 'surfaces'
        self.blocks = self.directory / 'blocks'
        self.blocks.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self.shared_memory = bool(shared_memory)
        self._previous = {}  # source index -> (arrays, sha256 or identity, file name)
        # shared_memory_v1 keeps RAM bounded: a block directory no longer referenced by any of
        # the last RETAINED_REVISIONS surface manifests is removed (readers use recent ones).
        self._recent = []  # (revision, referenced block paths) of recent manifests
        self.removed_block_dirs = 0

    def _write_shared(self, revision, arrays):
        birth = np.asarray(arrays['birth_source_indices'])
        order = np.argsort(birth, kind='stable')
        sources, starts = np.unique(birth[order], return_index=True)
        stops = list(starts[1:]) + [len(order)]
        blocks, current = [], {}
        changed = written = declared = 0
        for source, start, stop in zip(sources.tolist(), starts.tolist(), [int(x) for x in stops]):
            rows = order[start:stop]
            block = {name: np.ascontiguousarray(np.asarray(arrays[name])[rows]) for name in BLOCK_FIELDS}
            previous = self._previous.get(source)
            if previous is not None and all(
                    previous[0][name].dtype == block[name].dtype and previous[0][name].shape == block[name].shape
                    and np.array_equal(previous[0][name], block[name]) for name in BLOCK_FIELDS):
                block, identity, relative = previous
            else:
                identity = '%d:%d' % (source, revision)
                relative = str(Path('surfaces') / 'blocks' / ('source_%08d_r%08d' % (source, revision)))
                _write_raw(self.root / relative, block)
                written += sum(value.nbytes for value in block.values())
                changed += 1
            declared += sum(value.nbytes for value in block.values())
            current[source] = (block, identity, relative)
            blocks.append(dict(source_index=source, count=stop - start, identity=identity, path=relative))
        poses = np.asarray(arrays['source_poses_w2c'])
        pose_relative = str(Path('surfaces') / 'blocks' / ('poses_r%08d' % revision))
        _write_raw(self.root / pose_relative, dict(source_poses_w2c=poses))
        written += poses.nbytes
        self._previous = current
        referenced = {entry['path'] for entry in blocks} | {pose_relative}
        self._recent.append((int(revision), referenced))
        if len(self._recent) > self.RETAINED_REVISIONS:
            _, expired = self._recent.pop(0)
            live = set().union(*(paths for _, paths in self._recent))
            for path in expired - live:
                shutil.rmtree(self.root / path, ignore_errors=True)
                self.removed_block_dirs += 1
        manifest = dict(schema=SCHEMA, storage='shared_memory_v1', revision=int(revision),
            gaussian_count=int(len(birth)), blocks=blocks,
            source_poses=dict(identity='poses:%d' % revision, path=pose_relative),
            declared_bytes=int(declared + poses.nbytes))
        blob = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
        relative = Path('surfaces') / ('%08d.json' % revision)
        _write_once(self.root / relative, blob, False)
        stats = dict(block_count=len(blocks), changed_block_count=changed, written_bytes=written,
                     declared_bytes=manifest['declared_bytes'], removed_block_dirs=self.removed_block_dirs)
        return dict(path=str(relative), sha256=hashlib.sha256(blob).hexdigest(), stats=stats)

    def write_device(self, revision, snapshot):
        """Incremental shared_memory_v1 publication from a device snapshot (gs_backend
        surface_snapshot(device_copy=True)): only sources whose fingerprint differs from this
        writer's previous publication are copied to the host and written; the rest reuse
        their previous block."""
        import torch
        fields, fingerprints = snapshot['device'], snapshot['fingerprints']
        previous = getattr(self, '_fingerprints', {})
        changed = sorted(source for source, value in fingerprints.items()
                         if previous.get(source) != value or source not in self._previous)
        gathered = {}
        if changed:
            birth = fields['birth_source_indices']
            rows = torch.nonzero(torch.isin(birth, torch.as_tensor(changed, dtype=birth.dtype, device=birth.device))).flatten()
            rows = rows[torch.argsort(birth[rows], stable=True)]
            host = {name: fields[name][rows].cpu().numpy() for name in BLOCK_FIELDS}
            sources, starts = np.unique(host['birth_source_indices'], return_index=True)
            stops = list(starts[1:]) + [len(rows)]
            for source, start, stop in zip(sources.tolist(), starts.tolist(), stops):
                gathered[source] = {name: np.ascontiguousarray(host[name][start:stop]) for name in BLOCK_FIELDS}
        blocks, current = [], {}
        written = declared = 0
        for source in sorted(fingerprints):
            count = int(fingerprints[source][0])
            if source in gathered:
                block = gathered[source]
                identity = '%d:%d' % (source, revision)
                relative = str(Path('surfaces') / 'blocks' / ('source_%08d_r%08d' % (source, revision)))
                _write_raw(self.root / relative, block)
                size = sum(value.nbytes for value in block.values())
                written += size
            else:
                _, identity, relative, size = self._previous[source]
            declared += size
            current[source] = (None, identity, relative, size)
            blocks.append(dict(source_index=source, count=count, identity=identity, path=relative))
        poses = np.asarray(snapshot['source_poses_w2c'])
        pose_relative = str(Path('surfaces') / 'blocks' / ('poses_r%08d' % revision))
        _write_raw(self.root / pose_relative, dict(source_poses_w2c=poses))
        written += poses.nbytes
        self._previous, self._fingerprints = current, dict(fingerprints)
        referenced = {entry['path'] for entry in blocks} | {pose_relative}
        self._recent.append((int(revision), referenced))
        if len(self._recent) > self.RETAINED_REVISIONS:
            _, expired = self._recent.pop(0)
            live = set().union(*(paths for _, paths in self._recent))
            for path in expired - live:
                shutil.rmtree(self.root / path, ignore_errors=True)
                self.removed_block_dirs += 1
        total = sum(int(value[0]) for value in fingerprints.values())
        manifest = dict(schema=SCHEMA, storage='shared_memory_v1', revision=int(revision), gaussian_count=total,
            blocks=blocks, source_poses=dict(identity='poses:%d' % revision, path=pose_relative),
            declared_bytes=int(declared + poses.nbytes), incremental='device_fingerprint_v1')
        blob = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
        relative = Path('surfaces') / ('%08d.json' % revision)
        _write_once(self.root / relative, blob, False)
        stats = dict(block_count=len(blocks), changed_block_count=len(gathered), written_bytes=written,
                     declared_bytes=manifest['declared_bytes'], removed_block_dirs=self.removed_block_dirs)
        return dict(path=str(relative), sha256=hashlib.sha256(blob).hexdigest(), stats=stats)

    def write(self, revision, arrays):
        if self.shared_memory:
            return self._write_shared(revision, arrays)
        birth = np.asarray(arrays['birth_source_indices'])
        order = np.argsort(birth, kind='stable')
        sources, starts = np.unique(birth[order], return_index=True)
        stops = list(starts[1:]) + [len(order)]
        blocks, current = [], {}
        changed = written = 0
        for source, start, stop in zip(sources.tolist(), starts.tolist(), [int(x) for x in stops]):
            rows = order[start:stop]
            block = {name: np.ascontiguousarray(np.asarray(arrays[name])[rows]) for name in BLOCK_FIELDS}
            previous = self._previous.get(source)
            if previous is not None and all(
                    previous[0][name].dtype == block[name].dtype and previous[0][name].shape == block[name].shape
                    and np.array_equal(previous[0][name], block[name]) for name in BLOCK_FIELDS):
                block, sha, name = previous
            else:
                blob = _npz_bytes(block)
                sha = hashlib.sha256(blob).hexdigest()
                name = sha + '.npz'
                written += _write_once(self.blocks / name, blob, self.fsync)
                changed += 1
            current[source] = (block, sha, name)
            blocks.append(dict(source_index=source, count=stop - start, sha256=sha, path=str(self.blocks / name)))
        poses = _npz_bytes(dict(source_poses_w2c=np.asarray(arrays['source_poses_w2c'])))
        pose_sha = hashlib.sha256(poses).hexdigest()
        written += _write_once(self.blocks / (pose_sha + '.npz'), poses, self.fsync)
        self._previous = current
        manifest = dict(schema=SCHEMA, revision=int(revision), gaussian_count=int(len(birth)),
            blocks=blocks, source_poses=dict(sha256=pose_sha, path=str(self.blocks / (pose_sha + '.npz'))),
            declared_bytes=int(sum((self.blocks / Path(b['path']).name).stat().st_size for b in blocks)
                               + len(poses)))
        blob = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
        path = self.directory / ('%08d.json' % revision)
        _write_once(path, blob, self.fsync)
        stats = dict(block_count=len(blocks), changed_block_count=changed, written_bytes=written,
                     declared_bytes=manifest['declared_bytes'])
        return dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest(), stats=stats)


def read_surface(manifest_path, manifest_sha256, root=None):
    """Authenticated full arrays of one published block surface (terminal export).

    A shared_memory_v1 manifest (relative paths under ``root``) is read without
    per-block hashing; its manifest bytes are still checked."""
    path = Path(manifest_path) if root is None else Path(root) / manifest_path
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != manifest_sha256:
        raise ValueError('completed Gaussian export manifest changed')
    manifest = json.loads(blob)
    if manifest.get('schema') != SCHEMA:
        raise ValueError('unsupported Gaussian surface manifest')
    if manifest.get('storage') == 'shared_memory_v1':
        def raw(entry, fields):
            directory = Path(root) / entry['path']
            return {name: np.load(directory / (name + '.npy'), allow_pickle=False) for name in fields}
        parts = [raw(entry, BLOCK_FIELDS) for entry in manifest['blocks']]
        arrays = {name: np.concatenate([part[name] for part in parts]) for name in BLOCK_FIELDS}
        arrays['source_poses_w2c'] = raw(manifest['source_poses'], ('source_poses_w2c',))['source_poses_w2c']
        if len(arrays['centers']) != manifest['gaussian_count']:
            raise ValueError('completed Gaussian export count mismatch')
        return arrays

    def load(entry):
        data = Path(entry['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('completed Gaussian export block changed')
        with np.load(io.BytesIO(data), allow_pickle=False) as stored:
            return {name: stored[name] for name in stored.files}

    parts = [load(entry) for entry in manifest['blocks']]
    arrays = {name: np.concatenate([part[name] for part in parts]) for name in BLOCK_FIELDS}
    arrays['source_poses_w2c'] = load(manifest['source_poses'])['source_poses_w2c']
    if len(arrays['centers']) != manifest['gaussian_count']:
        raise ValueError('completed Gaussian export count mismatch')
    return arrays
