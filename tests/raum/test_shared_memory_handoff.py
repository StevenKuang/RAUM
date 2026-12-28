"""shared_memory_v1: write-once RAM publications read by memory map, archived once at the end."""
import json
from pathlib import Path

import numpy as np
import pytest

from raum.perception.joint_state import JointStateStore
from raum.perception.surface_blocks import SurfaceBlockCache, load_block_surface
from test_component_publication import frame, metadata, publisher
from test_surface_blocks import read, surface, writer_module


def shared_writer(root):
    return publisher.ComponentPublisher(root, 'episode', content_audit_policy='shared_memory_v1',
                                        depth_validity_policy=publisher.SOLVER_BOUNDS_POLICY)


def store(root):
    return JointStateStore(root, 'episode', depth_validity_policy=publisher.SOLVER_BOUNDS_POLICY,
                           content_audit_policy='shared_memory_v1')


def test_components_are_raw_relative_identity_descriptors_read_by_memory_map(tmp_path):
    owner = shared_writer(tmp_path)
    first = owner.publish(metadata([frame()]), [frame()])
    moved = frame()
    moved['arrays']['depth'] = np.full((1, 2), 2., np.float32)
    second = owner.publish(metadata([moved, frame(1)]), [moved, frame(1)])
    manifest = json.loads(Path(second['manifest_path']).read_text())
    depth = manifest['keyframes'][0]['components']['depth']
    assert set(depth) == {'revision', 'identity', 'path', 'dtype', 'shape'} and depth['identity'] == '0:depth:2'
    assert not Path(depth['path']).is_absolute() and (tmp_path / depth['path']).suffix == '.npy'
    unchanged = manifest['keyframes'][0]['components']['static_weight']
    assert unchanged['identity'] == '0:static_weight:1'  # reused, not rewritten
    reader = store(tmp_path)
    reader.load(first['manifest_path'], first['manifest_sha256'])
    snapshot = reader.load(second['manifest_path'], second['manifest_sha256'])
    loaded = snapshot.component('rgb-0', 'depth')
    assert np.array_equal(loaded, moved['arrays']['depth']) and not loaded.flags.writeable
    assert np.array_equal(snapshot.component('rgb-1', 'prepared_rgb'), frame(1)['arrays']['prepared_rgb'])
    from raum.perception.handoff import _bytes
    assert _bytes(snapshot) > 0  # immutable bytes-backed, accepted by the in-process snapshot handoff


def test_shared_surface_blocks_round_trip_reuse_and_expire(tmp_path):
    writer = writer_module().SurfaceBlockWriter(tmp_path, shared_memory=True)
    writer.RETAINED_REVISIONS = 2
    arrays = surface()
    published = [writer.write(1, arrays)]
    changed = {k: v.copy() for k, v in arrays.items()}
    for revision in range(2, 6):  # source 1 moves every revision
        changed['centers'][changed['birth_source_indices'] == 1] += 1.
        published.append(writer.write(revision, changed))
    assert published[-1]['stats']['changed_block_count'] == 1
    manifest = json.loads((tmp_path / published[-1]['path']).read_text())
    assert manifest['storage'] == 'shared_memory_v1' and all(not Path(b['path']).is_absolute() for b in manifest['blocks'])
    expired = tmp_path / 'surfaces' / 'blocks' / 'source_00000001_r00000002'
    assert not expired.exists() and (tmp_path / 'surfaces' / 'blocks' / 'source_00000001_r00000005').is_dir()
    assert (tmp_path / 'surfaces' / 'blocks' / 'source_00000000_r00000001').is_dir()  # still referenced
    cache, counts = SurfaceBlockCache(1 << 26), {}
    values, _ = load_block_surface(str(tmp_path / published[-1]['path']), published[-1]['sha256'], read=read,
                                   root=tmp_path, max_bytes=1 << 26, cache=cache, audit_full=False, counts=counts)
    order = np.argsort(changed['birth_source_indices'], kind='stable')
    assert np.array_equal(values['centers'], changed['centers'][order])
    assert counts['surface_storage'] == 'shared_memory_v1' and counts['surface_block_count'] == 3
    _, again = load_block_surface(str(tmp_path / published[-1]['path']), published[-1]['sha256'], read=read,
                                  root=tmp_path, max_bytes=1 << 26, cache=cache, audit_full=False, counts=counts)
    assert counts['surface_block_hits'] == 3  # every block decoded once, then reused


def test_archive_keeps_manifests_components_and_only_the_final_surface(tmp_path):
    live, archive = tmp_path / 'shm' / 'joint_state', tmp_path / 'disk' / 'joint_state'
    owner = shared_writer(live)
    receipt = owner.publish(metadata([frame()]), [frame()])
    writer = writer_module().SurfaceBlockWriter(live, shared_memory=True)
    arrays = surface()
    writer.write(1, arrays)
    changed = {k: v.copy() for k, v in arrays.items()}
    changed['centers'] += 1.
    final = writer.write(2, changed)
    result = publisher.archive_shared_memory(live, archive, final['path'])
    assert (live / 'ARCHIVED').exists() and result['final_surface_manifest'] == final['path']
    assert sorted(p.name for p in (archive / 'surfaces').glob('*.json')) == ['00000001.json', '00000002.json']
    kept = sorted(p.name for p in (archive / 'surfaces' / 'blocks').iterdir())
    assert all(name.endswith('r00000002') for name in kept) and len(kept) == 4
    archived = Path(str(receipt['manifest_path']).replace(str(live), str(archive)))
    snapshot = store(archive).load(str(archived), receipt['manifest_sha256'])
    assert np.array_equal(snapshot.component('rgb-0', 'depth'), frame()['arrays']['depth'])


def test_shared_paths_cannot_escape_the_root(tmp_path):
    owner = shared_writer(tmp_path / 'root')
    receipt = owner.publish(metadata([frame()]), [frame()])
    reader = store(tmp_path / 'root')
    with pytest.raises(ValueError, match='relative'):
        reader._shared_path(str(tmp_path / 'outside.npy'))
    with pytest.raises(ValueError, match='relative'):
        reader._shared_path('../outside.npy')
    reader.load(receipt['manifest_path'], receipt['manifest_sha256'])


def device_snapshot(arrays, module):
    import torch
    fields = {name: torch.as_tensor(np.asarray(arrays[name])) for name in
              ('centers', 'scales', 'rotations', 'opacities', 'colors', 'birth_source_indices')}
    values = [fields[name] for name in ('centers', 'scales', 'rotations', 'opacities', 'colors')]
    sources, counts, sums = module.surface_fingerprints(values, fields['birth_source_indices'])
    return dict(device=fields, fingerprints=dict(zip(sources, zip(counts, sums))),
                source_poses_w2c=np.asarray(arrays['source_poses_w2c']))


def loaded(root, published):
    cache = SurfaceBlockCache(1 << 26)
    values, _ = load_block_surface(str(root / published['path']), published['sha256'], read=read, root=root,
                                   max_bytes=1 << 26, cache=cache, audit_full=False)
    return values


def test_device_fingerprint_publication_matches_full_and_copies_only_changed_sources(tmp_path):
    module = writer_module()
    incremental = module.SurfaceBlockWriter(tmp_path / 'inc', shared_memory=True)
    full = module.SurfaceBlockWriter(tmp_path / 'full', shared_memory=True)
    arrays = surface()
    first = incremental.write_device(1, device_snapshot(arrays, module))
    full.write(1, arrays)
    assert first['stats']['changed_block_count'] == 3
    # Two mapping rounds between publications: source 1 moves, then source 2 moves.
    mapped = {k: v.copy() for k, v in arrays.items()}
    mapped['centers'][mapped['birth_source_indices'] == 1] += 1.
    mapped['opacities'][mapped['birth_source_indices'] == 2] *= .5
    second = incremental.write_device(2, device_snapshot(mapped, module))
    reference = full.write(2, mapped)
    assert second['stats']['changed_block_count'] == 2  # both rounds' changes, source 0 reused
    a, b = loaded(tmp_path / 'inc', second), loaded(tmp_path / 'full', reference)
    assert all(np.array_equal(a[name], b[name]) for name in b)
    # A pruned row changes only its source's count.
    keep = np.ones(len(mapped['centers']), bool)
    keep[np.flatnonzero(mapped['birth_source_indices'] == 0)[0]] = False
    pruned = {k: (v[keep] if k != 'source_poses_w2c' else v) for k, v in mapped.items()}
    third = incremental.write_device(3, device_snapshot(pruned, module))
    assert third['stats']['changed_block_count'] == 1
    values = loaded(tmp_path / 'inc', third)
    expected = loaded(tmp_path / 'full', full.write(3, pruned))
    assert len(values['centers']) == keep.sum()
    assert all(np.array_equal(values[name], expected[name]) for name in expected)


def test_archive_keeps_the_surface_of_the_newest_joint_manifest(tmp_path):
    # A joint publication can name a surface newer than the terminal export.
    live, archive = tmp_path / 'shm' / 'joint_state', tmp_path / 'disk' / 'joint_state'
    owner = shared_writer(live)
    owner.publish(metadata([frame()]), [frame()])
    writer = writer_module().SurfaceBlockWriter(live, shared_memory=True)
    arrays = surface()
    exported = writer.write(1, arrays)
    changed = {k: v.copy() for k, v in arrays.items()}
    changed['centers'] += 1.
    newer = writer.write(2, changed)
    (live / 'manifests' / '99999999.json').write_text(json.dumps(dict(gaussian_surface=dict(path=newer['path']))))
    result = publisher.archive_shared_memory(live, archive, exported['path'])
    assert result['latest_manifest_surface'] == newer['path']
    kept = sorted(p.name for p in (archive / 'surfaces' / 'blocks').iterdir())
    assert any(name.endswith('r00000001') for name in kept) and any(name.endswith('r00000002') for name in kept)
    assert np.array_equal(loaded(archive, newer)['centers'], loaded(live, newer)['centers'])


def test_release_frees_only_this_runs_episode(tmp_path, monkeypatch):
    from raum import launch
    from raum.perception import joint_client
    root = tmp_path / 'shm'
    for episode in ('mine', 'other'):
        (root / episode / 'joint_state' / 'manifests').mkdir(parents=True)
        (root / episode / 'joint_state' / 'ARCHIVED').write_text('archived')
    monkeypatch.setattr(joint_client, 'SHARED_MEMORY_ROOT', root)
    output = tmp_path / 'run'
    (output / 'episode').mkdir(parents=True)
    (output / 'episode' / 'runtime-events.jsonl').write_text(json.dumps(dict(type='ready', episode_id='mine')) + '\n')
    launch.release_shared_memory(output)
    assert not (root / 'mine').exists() and (root / 'other' / 'joint_state' / 'manifests').is_dir()


def test_release_merges_an_unarchived_root_over_a_partial_archive(tmp_path, monkeypatch):
    # A close cut at its deadline leaves manifests copied but components missing and no ARCHIVED.
    from raum import launch
    from raum.perception import joint_client
    root = tmp_path / 'shm'
    live = root / 'mine' / 'joint_state'
    (live / 'manifests').mkdir(parents=True)
    (live / 'manifests' / '00000001.json').write_text('{}')
    (live / 'components' / 'source_00000000').mkdir(parents=True)
    (live / 'components' / 'source_00000000' / 'depth').write_text('d')
    (live / 'components' / 'source_00000001.partial').write_text('torn')
    monkeypatch.setattr(joint_client, 'SHARED_MEMORY_ROOT', root)
    output = tmp_path / 'run'
    archive = output / 'episode' / 'method' / 'native_client' / 'native' / 'joint_state'
    (archive / 'manifests').mkdir(parents=True)
    (archive / 'manifests' / '00000001.json').write_text('{}')
    (output / 'episode' / 'runtime-events.jsonl').write_text(json.dumps(dict(type='ready', episode_id='mine')) + '\n')
    launch.release_shared_memory(output)
    assert (archive / 'components' / 'source_00000000' / 'depth').read_text() == 'd'
    assert not (archive / 'components' / 'source_00000001.partial').exists()
    assert (archive / 'UNARCHIVED_RUN_COPY').is_file() and not (root / 'mine').exists()
