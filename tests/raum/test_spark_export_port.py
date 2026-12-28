"""Saved-output compatibility tests; no native map or browser qualification."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from raum import export
from activebench import web_export as reference

ROOT = Path(__file__).resolve().parents[2]


def arrays(degree=0, raw_dc=False):
    result = dict(centers=np.arange(6, dtype=np.float32).reshape(2, 3),
        scales=np.array([[0., .1, .2], [.3, .4, .5]]),
        quats_wxyz=np.array([[2., 0., 0., 0.], [1., 1., 0., 0.]]),
        opacities=np.array([0., 1.]), colors=np.array([[.2, .4, .6], [.8, .3, .1]]))
    if degree:
        result['sh_degree'] = np.array(degree)
        result['sh_rest'] = np.arange(2*((degree+1)**2-1)*3, dtype=np.float32).reshape(2, -1, 3) / 37
    if raw_dc:
        result['sh0'] = np.array([[[4., -3., 2.]], [[-2., 4., 5.]]], dtype=np.float32)
    return result


def test_converter_ast_is_exact_extraction():
    # the platform's file: in this checkout, or in the ActiveBench checkout env.sh names (RAUM's own repository)
    platform = ROOT if (ROOT / 'src/activebench').is_dir() else Path(os.environ.get('ACTIVEBENCH_ROOT', ROOT))
    expected = ast.parse((platform / export.CONVERTER_SOURCE['path']).read_text())
    actual = ast.parse(Path(export.__file__).read_text())
    for name in export.CONVERTER_SOURCE['nodes']:
        def locate(tree):
            return next(n for n in tree.body if getattr(n, 'name', None) == name or
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        assert ast.dump(locate(actual), include_attributes=False) == ast.dump(locate(expected), include_attributes=False)


@pytest.mark.parametrize('degree,raw_dc,infer', [(0, False, False), (0, True, False), (3, True, False), (3, False, True)])
def test_ply_bytes_and_source_preservation(tmp_path, degree, raw_dc, infer):
    data = arrays(degree, raw_dc)
    if infer:
        del data['sh_degree']
    source = tmp_path/'gaussians.npz'
    np.savez(source, **data)
    original = source.read_bytes()
    native_receipt = tmp_path/'export.json'
    native_receipt.write_text(json.dumps({'gauge_generation': 7, 'coordinate_frame': 'estimated_unaligned'}))
    original_receipt = native_receipt.read_bytes()
    old, new = tmp_path/'reference.ply', tmp_path/'ported.ply'
    assert reference.splats_npz_to_ply(source, old) == export.splats_npz_to_ply(source, new)
    assert old.read_bytes() == new.read_bytes()
    checked = tmp_path/'checked.ply'
    receipt = export.export_saved_gaussians(source, checked)
    assert checked.read_bytes() == old.read_bytes()
    assert receipt['source_sha256'] == hashlib.sha256(original).hexdigest()
    assert receipt['output_sha256'] == hashlib.sha256(old.read_bytes()).hexdigest()
    assert receipt['sh_degree'] == degree
    assert receipt['original_export_json']['gauge_generation'] == 7
    assert receipt['qualification'] == 'not_assessed'
    assert not receipt['catalog_registration']
    assert source.read_bytes() == original
    assert native_receipt.read_bytes() == original_receipt
    with pytest.raises(FileExistsError):
        export.export_saved_gaussians(source, checked)
    assert checked.read_bytes() == old.read_bytes()


@pytest.mark.parametrize('damage', ['empty', 'nan', 'mismatch', 'quat', 'rest', 'degree', 'missing_rest', 'sh0', 'opacity'])
def test_invalid_source_rejected_without_success_files(tmp_path, damage):
    data = arrays(3, True)
    if damage == 'empty': data['centers'] = np.empty((0, 3))
    if damage == 'nan': data['centers'][0, 0] = np.nan
    if damage == 'mismatch': data['scales'] = np.ones((1, 3))
    if damage == 'quat': data['quats_wxyz'][0] = 0
    if damage == 'rest': data['sh_rest'] = np.ones((2, 14, 3))
    if damage == 'degree': data['sh_degree'] = np.array(2.5)
    if damage == 'missing_rest': del data['sh_rest']
    if damage == 'sh0': data['sh0'] = np.ones((2, 2, 3))
    if damage == 'opacity': data['opacities'] = np.ones((1,))
    source, output = tmp_path/'gaussians.npz', tmp_path/'model.ply'
    np.savez(source, **data)
    before = source.read_bytes()
    with pytest.raises(ValueError):
        export.export_saved_gaussians(source, output)
    assert source.read_bytes() == before
    assert not output.exists() and not output.with_suffix('.ply.json').exists()


def test_corrupt_npz_and_existing_sidecar_are_not_replaced(tmp_path):
    source, output = tmp_path/'gaussians.npz', tmp_path/'model.ply'
    source.write_bytes(b'not an npz')
    with pytest.raises(ValueError):
        export.export_saved_gaussians(source, output)
    assert not output.exists()
    np.savez(source, **arrays())
    meta = output.with_suffix('.ply.json')
    meta.write_bytes(b'preserved')
    with pytest.raises(FileExistsError):
        export.export_saved_gaussians(source, output)
    assert meta.read_bytes() == b'preserved' and not output.exists()


def test_fresh_process_export_without_platform_or_torch(tmp_path):
    source, output = tmp_path/'gaussians.npz', tmp_path/'model.ply'
    np.savez(source, **arrays(3, True))
    code = '''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('activebench', 'torch'):
            raise AssertionError('forbidden runtime dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from raum.export import main
main(['--input', sys.argv[1], '--output', sys.argv[2]])
assert not any(n.split('.')[0] in ('activebench', 'torch') for n in sys.modules)
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT/'src'))
    result = subprocess.run([sys.executable, '-c', code, str(source), str(output)], env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert output.exists() and json.loads(result.stdout)['sh_degree'] == 3
