"""Authenticate and synchronize an immutable run after its writers are reaped.

This is a terminal persistence operation, not acquisition validation. Publication
bytes, absolute references and original timestamps are never rewritten.
"""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid
import zipfile


def _need(value, message):
    if not value:
        raise ValueError(message)


def _json(blob):
    def pairs(items):
        result = {}
        for key, value in items:
            _need(key not in result, 'duplicate JSON field')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    value = json.loads(blob, object_pairs_hook=pairs, parse_constant=invalid)
    json.dumps(value, allow_nan=False)  # Also reject exponent overflow.
    return value


def _file_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_nlink)


def _sensor_link_role(root, path):
    """Recognize only the current canonical stream and ROS compatibility names."""
    relative = path.relative_to(root).as_posix()
    if re.fullmatch(r'stream/(frame_[0-9]+\.png|depth_[0-9]+\.npy)', relative):
        return 'canonical'
    if re.fullmatch(r'(?:(?:method|runtime_worker)/)?ros-sensors-(?:host|worker)/[0-9a-f]{64}\.(?:png|npy)', relative):
        return 'cache'
    return None


def _tree(root, *, identities=False):
    """Reject unsafe files; admit only complete internal sensor link groups."""
    _need(root.is_dir() and not root.is_symlink() and root.resolve() == root,
          'checkpoint requires a real, canonical output directory')
    files, directories, pins, groups = [], [root], {}, {}
    for base, names, leaves in os.walk(root, followlinks=False):
        base = Path(base)
        for name in names:
            path = base / name
            _need(stat.S_ISDIR(path.lstat().st_mode), 'unsafe checkpoint directory: ' + str(path))
            directories.append(path)
        for name in leaves:
            path = base / name
            info = path.lstat()
            _need(stat.S_ISREG(info.st_mode),
                  'unsafe checkpoint file: ' + str(path))
            files.append(path)
            pins[path] = _file_identity(info)
            groups.setdefault((info.st_dev, info.st_ino), []).append(path)
    for members in groups.values():
        count = len(members)
        _need(all(pins[path][-1] == count for path in members),
              'unsafe checkpoint file: external or incomplete hardlink group: ' + str(members[0]))
        if count > 1:
            roles = [_sensor_link_role(root, path) for path in members]
            _need(roles.count('canonical') == 1 and roles.count('cache') == count - 1
                  and len({path.suffix for path in members}) == 1,
                  'unsafe checkpoint file: hardlinks are not one canonical sensor and its ROS caches: ' + str(members[0]))
    result = (sorted(files), sorted(directories, key=lambda p: (-len(p.parts), str(p))))
    return (*result, pins) if identities else result


def _authenticate(root):
    """The independent producer journal anchors every committed manifest."""
    from raum.perception.joint_state import JointStateStore, STRICT_POLICY
    journals = list(root.rglob('postmetric-host-timing.jsonl'))
    _need(len(journals) <= 1, 'multiple producer journals under one checkpoint output')
    if not journals:
        _need(not list(root.glob('**/joint_state/manifests/*.json')),
              'committed native manifests have no producer journal')
        return dict(committed_publications=0, journal_present=False,
                    authentication='no_committed_native_publications',
                    terminal_export=dict(present=False, verified=False))
    journal = journals[0]
    joint = journal.parent / 'joint_state'
    manifests = set((joint / 'manifests').glob('*.json'))
    _need(set(root.glob('**/joint_state/manifests/*.json')) == manifests,
          'native manifests outside the single journal-owned inventory')
    export_path = journal.parent / 'online_gaussians/export.json'
    export = _json(_bounded_bytes(export_path, 16*1024**2)) if export_path.exists() else None
    source = None if export is None else export.get('source')
    if export is not None:
        _need(export.get('final_optimization') is False, 'terminal export performed final optimization')
        _need(isinstance(source, dict) and isinstance(source.get('publication'), dict)
              and set(source['publication']) == {'revision','manifest_path','manifest_sha256'}
              and type(source['publication']['revision']) is int,
              'terminal export has no strict native publication reference')
    export_pin = None
    # Journal is read independently, not reconstructed from the manifests.
    digest = hashlib.sha256()
    store, expected, episode, shared = None, 1, None, False
    with journal.open('rb') as stream:
        while line := stream.readline(16 * 1024**2 + 1):
            _need(len(line) <= 16 * 1024**2 and line.endswith(b'\n'),
                  'incomplete or oversized producer journal line')
            digest.update(line)
            row = _json(line)
            revision, anchor = row['revision'], row['manifest_sha256']
            _need(type(revision) is int and revision == expected, 'producer revision sequence mismatch')
            _need(type(anchor) is str and re.fullmatch('[0-9a-f]{64}', anchor), 'invalid journal manifest SHA')
            path = joint / 'manifests' / ('%08d.json' % revision)
            _need(path in manifests, 'journal references a missing committed manifest')
            if store is None:
                first = _json(_bounded_bytes(path, 16*1024**2))
                episode = first['episode_id']
                enabled = first['online_gaussian_mapping']
                _need(type(enabled) is bool, 'invalid initial Gaussian mapping flag')
                # shared_memory_v1 archives every manifest and component but only the final
                # surface: surfaces stay lazy and only the terminal export's is materialized.
                shared = first.get('content_audit_policy') == 'shared_memory_v1'
                store = JointStateStore(joint, episode,
                    depth_validity_policy=first.get('depth_validity_policy', STRICT_POLICY),
                    gaussian_surface=enabled, content_audit_policy='shared_memory_v1' if shared else 'full',
                    defer_surface=shared)
            snapshot = store.load(str(path), expected_sha256=anchor)
            _need(snapshot.revision == revision, 'journal/native revision mismatch')
            if 'episode_id' in row:
                _need(row['episode_id'] == episode, 'journal/native episode mismatch')
            for name, field in (('input_time_s', 'input_watermark_s'),
                                ('input_source_index', 'input_source_index')):
                if name in row and field in snapshot.metadata:
                    _need(row[name] == snapshot.metadata[field], 'journal/native source mismatch')
            manifests.remove(path)
            if source is not None and source['publication']['revision'] == revision:
                # A shared-memory publication was exported from its RAM path, archived here.
                _need(source['publication'] == dict(revision=revision, manifest_path=str(path),
                      manifest_sha256=anchor) or shared and source['publication']['manifest_sha256'] == anchor
                      and Path(source['publication']['manifest_path']).name == path.name,
                      'terminal export publication differs from journal anchor')
                export_pin = snapshot
            expected += 1
    _need(not manifests, 'committed native manifest is absent from producer journal')
    terminal = dict(present=False, verified=False)
    if export is not None:
        _need(export_pin is not None, 'terminal export source publication is absent from journal')
        terminal = _authenticate_export(export_path, export, export_pin)
    return dict(committed_publications=expected-1, journal_present=True,
                journal_path=str(journal), journal_sha256=digest.hexdigest(),
                episode_id=episode, authentication='journal_SHA_and_full_Store' if not shared else
                    'journal_SHA_and_shared_memory_archive_final_surface',
                content_audit_policy='shared_memory_v1' if shared else 'full', terminal_export=terminal)


def _bounded_bytes(path, limit):
    with path.open('rb') as stream:
        blob = stream.read(limit+1)
    _need(len(blob) <= limit, 'checkpoint reference exceeds byte bound')
    return blob


def _authenticate_export(path, report, snapshot):
    """Compressed terminal copy equals authenticated online operands, not ZIP bytes."""
    import numpy as np
    from raum.perception.joint_state import _thaw
    _need(report.get('final_optimization') is False, 'terminal export performed final optimization')
    source = report['source']
    values = snapshot.gaussian_surface
    _need(values is not None and source.get('descriptor') == _thaw(snapshot.metadata['gaussian_surface']),
          'terminal export surface descriptor differs from native publication')
    _need(report.get('native_gaussian_export_available') is True
          and report.get('online_gaussian_mapping') is True
          and report.get('finite_gaussians') is True
          and type(report.get('gaussian_count')) is int
          and report['gaussian_count'] == len(values['centers']), 'invalid terminal export status/count')
    for name, native_name in (('source_time_s','input_watermark_s'),
                              ('estimator_instance_id','estimator_instance_id'),
                              ('estimator_gauge_generation','estimator_gauge_generation')):
        if name in source:
            _need(source[name] == snapshot.metadata[native_name], 'terminal export source identity mismatch')
    payload = path.parent / 'gaussians.npz'
    _need(report.get('gaussians_path') == str(payload), 'terminal export payload path mismatch')
    expected = dict(values, quats_wxyz=values['rotations'])
    # Bound ZIP expansion and NPY headers before decoding any member. No object
    # arrays, unexpected aliases, trailing bytes or shape-driven huge allocation.
    with zipfile.ZipFile(payload) as archive:
        members = archive.infolist()
        _need(len(members) == len(expected)
              and {m.filename for m in members} == {k+'.npy' for k in expected},
              'undeclared terminal export array fields')
        for item in members:
            array = expected[item.filename[:-4]]
            _need(item.file_size <= array.nbytes+65536, 'oversized terminal export member')
            blob = archive.read(item)
            stream = BytesIO(blob)
            version = np.lib.format.read_magic(stream)
            _need(version in ((1,0),(2,0)), 'unsupported terminal export NPY version')
            reader = (np.lib.format.read_array_header_1_0 if version == (1,0)
                      else np.lib.format.read_array_header_2_0)
            shape, fortran, dtype = reader(stream)
            _need(shape == array.shape and dtype == array.dtype
                  and len(blob)-stream.tell() == array.nbytes, 'terminal export array header mismatch')
            actual = np.frombuffer(blob, dtype=dtype, offset=stream.tell()).reshape(shape,
                order='F' if fortran else 'C')
            _need(np.isfinite(actual).all() and np.array_equal(actual,array),
                  'terminal export array differs from authenticated source: '+item.filename)
    return dict(present=True, verified=True, source_revision=snapshot.revision,
                source_manifest_sha256=snapshot.manifest_sha256,
                gaussian_count=len(values['centers']), final_optimization=False,
                semantics='exact dtype/shape/array values; quats_wxyz equals rotations; compressed ZIP bytes may differ')


def _sync_file(path, root, *, expected=None):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        opened = Path('/proc/self/fd/%d' % stream.fileno()).resolve()
        _need(opened == path and opened.is_relative_to(root)
              and stat.S_ISREG(before.st_mode)
              and (_file_identity(before) == expected if expected is not None else before.st_nlink == 1),
              'checkpoint file changed or escaped owned output')
        digest, size = hashlib.sha256(), 0
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
            size += len(chunk)
        os.fsync(stream.fileno())
        after = os.fstat(stream.fileno())
        _need(_file_identity(before) == _file_identity(after)
              and _file_identity(path.lstat()) == _file_identity(before)
              and size == before.st_size, 'checkpoint file changed while syncing')
    return size, digest.hexdigest()


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _receipt(path, receipt, *, sync):
    """Never overwrite an older receipt. Remove a failed success commit."""
    temporary = path.with_name('.' + path.name + '-' + uuid.uuid4().hex + '.partial')
    linked = False
    try:
        with temporary.open('xb') as stream:
            stream.write((json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode())
            stream.flush()
            if sync:
                os.fsync(stream.fileno())
        os.link(temporary, path)
        linked = True
        temporary.unlink()
        if sync:
            _sync_directory(path.parent)
    except BaseException:
        if linked:
            path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint(output, *, remaining_owners=None, receipt_path=None):
    """Return complete/error receipt; this never makes a failed flight valid.

    The launcher calls after stop(host, output). Explicit remaining_owners={}
    also permits a completed CPU fixture with no launcher tag; an existing run
    tag is always scanned again. No native execution or GPU import occurs here.
    A new external <output-name>-checkpoint.json is committed on success. An
    explicit fresh sibling JSON permits a diagnostic without overwriting an
    earlier failure. Error receipts never claim durable completion.
    """
    from raum.launch import owned_snapshot
    root = Path(output).absolute()
    path = (root.parent / (root.name + '-checkpoint.json') if receipt_path is None
            else Path(receipt_path).absolute())
    _need(path.parent == root.parent and path.suffix == '.json'
          and path.name.startswith(root.name + '-checkpoint'),
          'checkpoint receipt must be a fresh checkpoint JSON sibling of the owned output')
    if path.exists() or path.is_symlink():
        raise FileExistsError('checkpoint receipt already exists: ' + str(path))
    started = time.monotonic()
    result = dict(schema='raum_publication_checkpoint_v1', output=str(root),
        complete=False, started_monotonic_s=started, files=0, bytes=0, directories=0,
        acquisition_validity='not_assessed; original acquisition outcome is unchanged',
        scope='all ordinary files and directories under owned output, including producer journal anchors',
        receipt_path=str(path), receipt_durable=False)
    try:
        scanned = owned_snapshot(root)
        _need(remaining_owners is not None or (root/'submitted.json').is_file(),
              'owner proof missing; explicit completed-fixture owner snapshot required')
        result['remaining_owners'] = {str(k):str(v) for k,v in {**(remaining_owners or {}), **scanned}.items()}
        _need(not result['remaining_owners'], 'live owned processes remain')
        files, directories, pins = _tree(root, identities=True)
        unique = {(pin[0], pin[1]): pin for pin in pins.values()}
        result.update(hardlink_policy='complete_internal_sensor_groups_v1',
            unique_files=len(unique), unique_bytes=sum(pin[2] for pin in unique.values()),
            shared_sensor_inodes=sum(pin[-1] > 1 for pin in unique.values()))
        result['native_publication_authentication'] = _authenticate(root)
        inventory = hashlib.sha256()
        for file in files:
            size, digest = _sync_file(file, root, expected=pins[file])
            inventory.update((json.dumps([str(file.relative_to(root)), size, digest],
                                         separators=(',', ':')) + '\n').encode())
            result['files'] += 1
            result['bytes'] += size
        for directory in directories:
            _sync_directory(directory)
            result['directories'] += 1
        _need(_tree(root, identities=True) == (files,directories,pins),
              'checkpoint tree changed while syncing')
        _need(not owned_snapshot(root), 'owned process appeared during checkpoint')
        result.update(complete=True, inventory_sha256=inventory.hexdigest(),
            inventory_semantics='SHA256 of sorted JSON lines [relative_path, byte_size, content_SHA256]',
            completed_monotonic_s=time.monotonic(), elapsed_s=time.monotonic()-started,
            elapsed_scope='ownership, full authentication, tree hashing and file/directory fsync; excludes external receipt commit',
            receipt_durable=True)
        _receipt(path, result, sync=True)
    except Exception as error:
        result.update(complete=False, receipt_durable=False,
            error_type=type(error).__name__, error=str(error),
            completed_monotonic_s=time.monotonic(), elapsed_s=time.monotonic()-started)
        try:
            _receipt(path, result, sync=False)
        except Exception as receipt_error:
            result['receipt_write_error'] = '%s: %s' % (type(receipt_error).__name__, receipt_error)
    return result
