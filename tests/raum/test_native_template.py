"""The native record this tree ships is a template: it pins the sources and qualifies no build.

RAUM refuses to run on compiled modules it has no record for (src/raum/native). A record names the
binaries of one build by absolute path and sha256, so it is made on the machine that built them:
scripts/freeze_raum_abi.py, run inside the built image, derives the record of that build from the template in
src/raum/native/abi312_v1 (tests/raum/test_abi312_multiarch.py runs the tool on a synthetic image).

The template itself must not qualify anything. These tests execute its real guard: every source pin matches this
tree, the manifest is the one the guarded adapter pins, and verification still fails, because the record names no
binary. A checkout that carries the qualified record of a build in that directory is not a template; the tests
do not apply to it.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / 'src/raum/native/abi312_v1'
ENTRY = NATIVE / 'native_terminal_worker.py'
MANIFEST = json.loads((NATIVE / 'manifest.json').read_text())


def guard():
    """The adapter's own sha / require / verify_manifest, executed without its imports."""
    tree = ast.parse(ENTRY.read_text())
    selected = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in ('sha', 'require', 'verify_manifest')) or (
        isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'MANIFEST_SHA256'
                                             for target in node.targets))]
    assert len(selected) == 4
    scope = dict(Path=Path, hashlib=hashlib, json=json, sys=SimpleNamespace(version_info=(3, 12)), REPO_ROOT=ROOT,
                 MANIFEST_PATH=NATIVE / 'manifest.json')
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ENTRY), 'exec'), scope)
    return scope


def test_every_source_pin_of_the_template_is_this_trees_file():
    pins = {**MANIFEST['held_sources'], **MANIFEST['local_sources'], **MANIFEST['build_inputs']}
    assert not set(MANIFEST['build_inputs']) & set(MANIFEST['local_sources'])
    assert all(p.startswith('native/') for p in MANIFEST['build_inputs'])
    assert len(MANIFEST['held_sources']) == 13 and len(pins) > 2000
    for path, digest in pins.items():
        assert not Path(path).is_absolute()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def test_the_template_names_no_binary_and_its_guard_refuses():
    scope = guard()
    assert scope['sha'](scope['MANIFEST_PATH']) == scope['MANIFEST_SHA256']
    modules = MANIFEST['modules']
    assert len(modules) == 1
    (path, note), = modules.items()
    assert 'scripts/freeze_raum_abi.py' in path and not Path(path).exists()
    assert len(note) != 64                      # no sha256 of any binary
    # every source matches, and verification still fails at the one module entry: nothing is qualified
    with pytest.raises(FileNotFoundError, match='freeze_raum_abi'):
        scope['verify_manifest']()


def test_the_cached_adapter_of_the_template_pins_no_binary():
    tree = ast.parse((NATIVE / 'cached_worker.py').read_text())
    pins = {target.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Name) and target.id in ('MODULE_SHA256', 'MANIFEST_SHA256')}
    assert set(pins) == {'MODULE_SHA256', 'MANIFEST_SHA256'}
    for value in pins.values():
        # a sha256 of a file is 64 hexadecimal digits: this value can equal none, so the adapter's own check
        # (sha(module) != MODULE_SHA256 -> refuse) fails for every module
        assert 'freeze_raum_abi' in value and len(value) != 64


def test_the_freeze_tool_accepts_the_template():
    """The tool's own cross-check of the template (pins of the two adapters against the manifest and the tree)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('freeze_raum_abi', ROOT / 'scripts/freeze_raum_abi.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    legacy = tool.load_legacy(ROOT)
    assert legacy['manifest_sha256'] == guard()['MANIFEST_SHA256']
    held = tool.pinned_sources(ROOT, legacy['manifest']['held_sources'], 'held')
    local = tool.pinned_sources(ROOT, {path: digest for path, digest in legacy['manifest']['local_sources'].items()
                                       if path != tool.LEGACY_DIR + '/' + tool.CACHED}, 'local')
    build = tool.pinned_sources(ROOT, legacy['manifest']['build_inputs'], 'native build')
    assert len(held) == 13 and len(build) > 2000
    assert 'native/estimator/mono_priors.py' in local and 'native/reconstruct.py' in local
    assert not any(path.endswith(('.md', '.yaml')) for path in local)
