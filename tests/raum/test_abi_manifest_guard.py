"""Execute actual ABI guard functions without importing CUDA/native dependencies."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'src/raum/native/abi312_v1/native_terminal_worker.py'


def guard():
    tree = ast.parse(ENTRY.read_text())
    selected = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in ('sha', 'require', 'verify_manifest')) or (
        isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and
            target.id == 'MANIFEST_SHA256' for target in node.targets))]
    assert len(selected) == 4
    scope = dict(Path=Path, hashlib=hashlib, json=json,
        sys=SimpleNamespace(version_info=(3, 12)), REPO_ROOT=ROOT,
        MANIFEST_PATH=ENTRY.with_name('manifest.json'))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ENTRY), 'exec'), scope)
    return scope


def test_real_manifest_pin_matches_actual_current_bytes():
    scope = guard()
    assert scope['sha'](scope['MANIFEST_PATH']) == scope['MANIFEST_SHA256']


def fixture_guard(tmp_path, *, schema='raum_native_abi312_monorepo_v1'):
    scope = guard()
    manifest = dict(schema=schema)
    for section in ('held_sources', 'local_sources', 'modules'):
        path = tmp_path / (section + '.fixture')
        path.write_bytes(section.encode())
        # Exercise absolute module paths and repository-relative source paths.
        name = str(path) if section == 'modules' else path.name
        manifest[section] = {name: scope['sha'](path)}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    scope.update(REPO_ROOT=tmp_path, MANIFEST_PATH=path, MANIFEST_SHA256=scope['sha'](path))
    return scope, manifest


def test_actual_guard_accepts_all_sections_with_genuine_digests(tmp_path):
    scope, manifest = fixture_guard(tmp_path)
    assert scope['verify_manifest']() == manifest


@pytest.mark.parametrize('section', ['held_sources', 'local_sources', 'modules'])
def test_actual_guard_rejects_changed_source_or_module_bytes(tmp_path, section):
    scope, _ = fixture_guard(tmp_path)
    (tmp_path / (section + '.fixture')).write_bytes(b'changed')
    with pytest.raises(ValueError, match='ABI312 identity mismatch'):
        scope['verify_manifest']()


def test_actual_guard_rejects_changed_manifest_bytes(tmp_path):
    scope, _ = fixture_guard(tmp_path)
    with scope['MANIFEST_PATH'].open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='unknown ABI312 provenance manifest'):
        scope['verify_manifest']()


def test_actual_guard_rejects_unknown_schema_with_authentic_digest(tmp_path):
    scope, _ = fixture_guard(tmp_path, schema='unknown')
    with pytest.raises(ValueError, match='unknown ABI312 schema'):
        scope['verify_manifest']()


@pytest.mark.parametrize('version', [(3, 10), (3, 11), (3, 13)])
def test_actual_guard_rejects_wrong_cpython_before_manifest_access(tmp_path, version):
    scope = guard()
    scope['sys'] = SimpleNamespace(version_info=version)
    scope['MANIFEST_PATH'] = tmp_path / 'not-created'
    with pytest.raises(ValueError, match='requires CPython 3.12'):
        scope['verify_manifest']()


def assignments(path, names, **scope):
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.Assign) and
        any(isinstance(target, ast.Name) and target.id in names for target in node.targets)]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def test_actual_inertial_producer_pins_match_current_sources():
    fork = ROOT / 'native'
    scope = assignments(fork / 'native_inertial_worker.py', {'NATIVE_SOURCES'}, ROOT=fork)
    assert {path.name for path in scope['NATIVE_SOURCES']} == {'native_worker.py','native_joint_state.py'}
    for path, digest in scope['NATIVE_SOURCES'].items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize('entry', [ENTRY, ROOT/'native/native_terminal_worker.py'])
def test_both_actual_terminal_inertial_pins_match_current_source(entry):
    scope = assignments(entry, {'INERTIAL_SHA256'})
    actual = ROOT/'native/native_inertial_worker.py'
    assert hashlib.sha256(actual.read_bytes()).hexdigest() == scope['INERTIAL_SHA256']


def test_real_manifest_current_source_sections_and_terminal_pin_close_chain():
    scope = guard()
    manifest = json.loads(scope['MANIFEST_PATH'].read_text())
    assert scope['sha'](scope['MANIFEST_PATH']) == scope['MANIFEST_SHA256']
    # Real local source closure only; full actual binary/module hashing is the
    # separate bootstrap gate, never fabricated or replaced by fixture hashes.
    for section in ('held_sources','local_sources'):
        for path, digest in manifest[section].items():
            actual = Path(path) if Path(path).is_absolute() else ROOT/path
            assert scope['sha'](actual) == digest, path
