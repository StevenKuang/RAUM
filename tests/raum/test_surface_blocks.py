"""Changed-block Gaussian surface publication: writer/reader round trip."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from raum.perception.surface_blocks import SurfaceBlockCache, load_block_surface


ROOT = Path(__file__).resolve().parents[2]


def writer_module():
    spec = importlib.util.spec_from_file_location(
        '_surface_blocks_writer', ROOT / 'native/native_surface_blocks.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def surface(seed=0):
    rng = np.random.default_rng(seed)
    birth = np.array([2, 0, 1, 0, 2, 1, 1], np.int64)  # deliberately unsorted
    n = len(birth)
    rotations = rng.normal(size=(n, 4)).astype(np.float32)
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    return dict(centers=rng.normal(size=(n, 3)).astype(np.float32),
        scales=rng.uniform(.01, .1, (n, 3)).astype(np.float32), rotations=rotations,
        opacities=rng.uniform(0, 1, (n, 1)).astype(np.float32),
        colors=rng.uniform(0, 1, (n, 3)).astype(np.float32), birth_source_indices=birth,
        source_poses_w2c=np.tile(np.array([0, 0, 0, 0, 0, 0, 1], np.float32), (3, 1)))


def read(path, limit):
    data = Path(path).read_bytes()
    assert len(data) <= limit
    return data


def load(published, root, cache, **extra):
    return load_block_surface(published['path'], published['sha256'], read=read, root=root,
                              max_bytes=1 << 26, cache=cache, audit_full=False, **extra)


def test_only_changed_birth_source_blocks_are_rewritten(tmp_path):
    writer = writer_module().SurfaceBlockWriter(tmp_path)
    arrays = surface()
    first = writer.write(1, arrays)
    assert first['stats']['block_count'] == 3 and first['stats']['changed_block_count'] == 3
    changed = {k: v.copy() for k, v in arrays.items()}
    changed['centers'][changed['birth_source_indices'] == 1] += 1.  # one source moves
    second = writer.write(2, changed)
    assert second['stats']['changed_block_count'] == 1 and second['stats']['written_bytes'] > 0
    third = writer.write(3, changed)
    assert third['stats']['changed_block_count'] == 0 and third['stats']['written_bytes'] == 0

    cache = SurfaceBlockCache(1 << 26)
    counts = {}
    values, manifest = load(second, tmp_path, cache, counts=counts)
    order = np.argsort(changed['birth_source_indices'], kind='stable')
    for name in ('centers', 'scales', 'rotations', 'opacities', 'colors', 'birth_source_indices'):
        assert np.array_equal(values[name], changed[name][order])
    assert np.array_equal(values['source_poses_w2c'], changed['source_poses_w2c'])
    assert manifest['gaussian_count'] == 7 and counts['surface_block_count'] == 3
    _, _ = load(third, tmp_path, cache, counts=(again := {}))
    assert again['surface_block_hits'] == 3  # unchanged blocks are not read again


def test_tampered_block_or_manifest_is_rejected(tmp_path):
    writer = writer_module().SurfaceBlockWriter(tmp_path)
    published = writer.write(1, surface())
    with pytest.raises(ValueError, match='manifest SHA256'):
        load_block_surface(published['path'], '0' * 64, read=read, root=tmp_path, max_bytes=1 << 26,
                           cache=SurfaceBlockCache(1 << 26), audit_full=False)
    block = next((tmp_path / 'surfaces/blocks').glob('*.npz'))
    block.write_bytes(block.read_bytes() + b'x')
    with pytest.raises(ValueError, match='block SHA256'):
        load(published, tmp_path, SurfaceBlockCache(1 << 26))


def test_native_terminal_reader_matches_consumer(tmp_path):
    module = writer_module()
    writer = module.SurfaceBlockWriter(tmp_path)
    published = writer.write(1, surface())
    native = module.read_surface(published['path'], published['sha256'])
    values, _ = load(published, tmp_path, SurfaceBlockCache(1 << 26))
    assert set(native) == set(values)
    assert all(np.array_equal(native[name], values[name]) for name in values)
