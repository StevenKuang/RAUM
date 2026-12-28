"""Container multi-arch ABI variant: generator, generated guards and the direct-client allow-list.

CPU only. The image is synthesized in tmp dirs (ELF objects with real-format CUDA fatbins,
pip RECORDs, wheels, build receipts in the image-build format); the adapter templates are the
real abi312_v1 files of this checkout, so template drift is caught here.
"""
import base64
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import struct
import sys
from types import SimpleNamespace
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / 'src/raum/native/abi312_v1'


def _generator():
    spec = importlib.util.spec_from_file_location('_freeze_raum_abi_contract', ROOT / 'scripts/freeze_raum_abi.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


G = _generator()
ROLES = {role.name: role for role in G.ROLES}
ARCH_LIST = '9.0;12.0+PTX'
SCATTER = dict(sass=[50, 60, 70, 75, 80, 86, 90], ptx=[50])  # cu128 torch_scatter wheel layout
WHEELS = {
    'raum_native_kernels-0.1.0-cp312-cp312-linux_x86_64.whl': (
        'raum-native-kernels', '0.1.0', ['raum_backends', 'lietorch_backends', 'raum_dynamics']),
    'raum_gaussian_kernels-0.1.0-cp312-cp312-linux_x86_64.whl': (
        'raum-gaussian-kernels', '0.1.0', ['simple_knn._C', 'diff_gaussian_rasterization._C']),
    'diff_gaussian_rasterization_2d-0.0.0-cp312-cp312-linux_x86_64.whl': (
        'diff_gaussian_rasterization_2d', '0.0.0', ['diff_gaussian_rasterization_2d._C']),
    'diff_gauss-1.0.10.0-cp312-cp312-linux_x86_64.whl': ('diff_gauss', '1.0.10.0', ['diff_gauss._C']),
}
BINARY_DISTS = [('sophuspy', '1.2.0', ['sophuspy']), ('pyglm', '2.8.3', ['pyglm.glm']),
                ('tensorrt_cu12_bindings', '10.13.3.9', ['tensorrt_bindings.tensorrt']),
                ('torch_scatter', '2.1.2+pt28cu128', [name for name in ROLES if name.startswith('torch_scatter.')])]
STUB_INERTIAL = '''"""Synthetic held inertial entry (contract tests only)."""


def load_factories():
    raise RuntimeError('synthetic held factories are not loadable')


def worker_class(seed, held, cached):
    raise RuntimeError('synthetic held factories are not loadable')
'''
STUB_LIFECYCLE = '''def run_terminal(*args):
    raise RuntimeError('synthetic lifecycle')


def worker_class(composed):
    return composed
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


def elf(sections):
    """Minimal ELF64 LE object with the given (name, bytes) sections and a section-name table."""
    sections = list(sections) + [('.shstrtab', None)]
    names, offsets = b'\0', []
    for name, _ in sections:
        offsets.append(len(names))
        names += name.encode() + b'\0'
    data, places = bytearray(64), []
    for _, blob in sections:
        blob = names if blob is None else blob
        data += bytes(-len(data) % 8)
        places.append((len(data), len(blob)))
        data += blob
    data += bytes(-len(data) % 8)
    table = len(data)
    data += bytes(64)
    for (offset, size), name in zip(places, offsets):
        data += struct.pack('<IIQQQQIIQQ', name, 1, 0, 0, offset, size, 0, 0, 8, 0)
    data[:16] = b'\x7fELF\x02\x01\x01' + bytes(9)
    data[16:64] = struct.pack('<HHIQQQIHHHHHH', 3, 62, 1, 0, 0, table, 0, 64, 0, 0, 64,
                              len(sections) + 1, len(sections))
    return bytes(data)


def fatbin(containers, salt=b''):
    """CUDA fatbin section: one container per list of (kind 1=PTX / 2=cubin, sm) entries."""
    section = b''
    for entries in containers:
        body = b''
        for kind, arch in entries:
            payload = salt + bytes([kind, arch % 256]) * 3
            padded = len(payload) + (-len(payload)) % 8
            body += struct.pack('<HHIIIIIIIIIQQQ', kind, 0x0101, 64, padded, 0, len(payload), 0, 0, arch, 64,
                                0, 0, 0, 0) + payload.ljust(padded, b'\0')
        section += struct.pack('<IHHQ', 0xBA55ED50, 1, 16, len(body)) + body + bytes(8)
    return section


def cuda_module(name, sass, ptx):
    tu = [(2, arch) for arch in sass] + [(1, arch) for arch in ptx]
    return elf([('.text', name.encode()), ('.nv_fatbin', fatbin([tu, tu], name.encode()))])


def cpu_module(name):
    return elf([('.text', name.encode())])


def b64(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()


def install(site, name, version, files):
    for relative, data in files.items():
        write(site / relative, data)
    info = '%s-%s.dist-info' % (name.replace('-', '_'), version)
    write(site / info / 'METADATA', 'Metadata-Version: 2.1\nName: %s\nVersion: %s\n' % (name, version))
    rows = ['%s,sha256=%s,%d' % (relative, b64(data), len(data)) for relative, data in files.items()]
    write(site / info / 'RECORD', '\n'.join(rows + [info + '/METADATA,,', info + '/RECORD,,']) + '\n')


def package_files(names, modules):
    files = {}
    for name in names:
        relative = ROLES[name].relative
        files[relative] = modules[name]
        if '/' in relative:
            files[relative.split('/')[0] + '/__init__.py'] = b''
    return files


def legacy_pin(repo, manifest):
    """Write a synthetic abi312_v1 manifest and pin it in the copied real terminal template."""
    root = repo / G.LEGACY_DIR
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    write(root / 'manifest.json', raw)
    terminal = root / 'native_terminal_worker.py'
    text = terminal.read_text()
    pins = G.literal_assignments(terminal, {'MANIFEST_SHA256', 'INERTIAL_SHA256'})
    text = text.replace(pins['MANIFEST_SHA256'], sha(raw)).replace(
        pins['INERTIAL_SHA256'], manifest['held_sources'][G.INERTIAL_REL])
    terminal.write_text(text)
    return sha(raw)


def build_repo(repo):
    estimator = repo / 'native'
    held = {G.INERTIAL_REL: write(estimator / 'native_inertial_worker.py', STUB_INERTIAL),
            'native/native_terminal_lifecycle.py': write(estimator / 'native_terminal_lifecycle.py',
                                                                          STUB_LIFECYCLE),
            'native/estimator/geom/ba.py': write(estimator / 'estimator/geom/ba.py', '# held synthetic BA\n')}
    local = {'native/estimator/depth_video.py': write(estimator / 'estimator/depth_video.py', '# python source\n'),
             'native/src/viba.cpp': write(estimator / 'src/viba.cpp', '// native source\n'),
             'native/setup.py': write(estimator / 'setup.py', '# native setup\n'),
             'src/raum/diagnostics/flow_observations.py': write(
                 repo / 'src/raum/diagnostics/flow_observations.py', '# diagnostics\n')}
    r3con = [write(repo / 'third_party/r3con/native/cp312' / tree / 'setup.py', '# %s\n' % tree)
             for tree in ('360-dn-diff-gaussian-rasterization', 'diff-gaussian-rasterization_2d')]
    write(repo / G.R3CON_SOURCE_MAP, json.dumps(dict(schema='synthetic', source_map=[
        dict(destination=str(path.relative_to(repo)), sha256=sha(path.read_bytes())) for path in r3con])))
    root = repo / G.LEGACY_DIR
    for name in ('native_terminal_worker.py', 'cached_worker.py'):
        write(root / name, (LEGACY / name).read_bytes())
    local[G.LEGACY_DIR + '/cached_worker.py'] = root / 'cached_worker.py'
    local[G.LEGACY_DIR + '/source_mapping.json'] = write(root / 'source_mapping.json', '{"schema": "synthetic"}\n')
    manifest = dict(schema=G.LEGACY_VARIANT, python_source_variant='native_synthetic_v1',
                    held_sources={k: sha(v.read_bytes()) for k, v in held.items()},
                    local_sources={k: sha(v.read_bytes()) for k, v in local.items()},
                    modules={'/workstation/venv/site-packages/raum_backends' + G.EXT_SUFFIX: '0' * 64},
                    binary_provenance=dict(rebuilt_in_this_change=False))
    return manifest, legacy_pin(repo, manifest)


def build_world(tmp_path, arch_list=ARCH_LIST, scatter=SCATTER):
    repo, site, native = tmp_path / 'repo', tmp_path / 'venv/site-packages', tmp_path / 'raum-native'
    legacy_manifest, legacy_sha = build_repo(repo)
    sass, ptx = G.parse_arch_list(arch_list)
    modules = {}
    for role in G.ROLES:
        if role.device == 'cuda':
            modules[role.name] = cuda_module(role.name, sass, ptx)
        elif role.name.startswith('torch_scatter.') and role.name.endswith('_cuda') and 'version' not in role.name:
            modules[role.name] = cuda_module(role.name, scatter['sass'], scatter['ptx'])
        else:
            modules[role.name] = cpu_module(role.name)
    for wheel, (dist, version, names) in WHEELS.items():
        files = package_files(names, modules)
        install(site, dist, version, files)
        with zipfile.ZipFile(write(native / 'wheels' / wheel, b''), 'w') as archive:
            for relative, data in files.items():
                archive.writestr(relative, data)
    for dist, version, names in BINARY_DISTS:
        install(site, dist, version, package_files(names, modules))
    install(site, 'torch', '2.8.0+cu128', {'torch/__init__.py': b'',
                                          'torch/version.py': b"__version__ = '2.8.0+cu128'\ncuda = '12.8'\n"})
    for name in (G.CACHE_ROLE, G.IMU_ROLE):
        write(native / ROLES[name].relative, modules[name])
    cache, imu = native / ROLES[G.CACHE_ROLE].relative, native / ROLES[G.IMU_ROLE].relative
    world = SimpleNamespace(repo=repo, site=site, native=native, modules=modules, legacy_sha=legacy_sha,
                            legacy_manifest=legacy_manifest, arch_list=arch_list)
    world.cache_manifest = dict(G.CACHE_PREPARATION, default_cache_limits=dict(
        max_entries=8, max_bytes=67108864, force_hash_collision=False), module_path=str(cache.resolve()),
        module_sha256=sha(modules[G.CACHE_ROLE]), abi_variant='cpython312_multiarch_v1')
    world.imu_manifest = dict(G.IMU_PREPARATION, module_path=str(imu.resolve()), module_sha256=sha(modules[G.IMU_ROLE]),
                              abi_variant='cpython312_multiarch_v1')
    seal(world)
    return world


def seal(world, mutate=None):
    """Write preparation manifests, the image-build receipt and SHA256SUMS from the current files."""
    native = world.native
    write(native / 'cache/manifest.json', json.dumps(world.cache_manifest, indent=2))
    write(native / 'imu/manifest.json', json.dumps(world.imu_manifest, indent=2))
    table = {}
    for role in G.ROLES:
        if role.origin != 'local':
            continue
        path = ((world.site if role.location == 'site' else native) / role.relative).resolve()
        archs = G.cuda_archs(path.read_bytes()) or dict(sass=[], ptx=[])
        table[role.name] = dict(path=str(path), sha256=sha(path.read_bytes()), bytes=path.stat().st_size,
                                elf=sorted('sm_%d' % a for a in archs['sass']),  # string order, as cuobjdump
                                ptx=sorted('sm_%d' % a for a in archs['ptx']), device_code=bool(archs['sass']))
    sass, ptx = G.parse_arch_list(world.arch_list)
    receipt = dict(schema=G.RECEIPT_SCHEMA, ok=True, problems=[], abi_variant='cpython312_multiarch_v1',
                   modules=table, wheels={p.name: sha(p.read_bytes()) for p in sorted((native / 'wheels').glob('*.whl'))},
                   toolchain=dict(nvcc=['Cuda compilation tools, release 12.8, V12.8.93', 'Build cuda_12.8'],
                                  python=platform.python_version(), torch='2.8.0+cu128', torch_cuda='12.8',
                                  TORCH_CUDA_ARCH_LIST=world.arch_list, MAX_JOBS='16', CUDA_HOME='/usr/local/cuda'),
                   required=dict(sass=['sm_90', 'sm_120'], ptx=['sm_%d' % a for a in ptx]), imu_march='x86-64-v3',
                   source_gate=dict(schema=G.SOURCE_GATE_SCHEMA, ok=True, problems=[],
                                    native=dict(pin_source_sha256=world.legacy_sha, scope=['setup.py', 'src']),
                                    r3con=dict(pin_source_sha256=sha((world.repo / G.R3CON_SOURCE_MAP).read_bytes()),
                                               scope=['native/cp312/360-dn-diff-gaussian-rasterization',
                                                      'native/cp312/diff-gaussian-rasterization_2d'])),
                   reference_build=dict(note='synthetic'), deviations=['synthetic'])
    if mutate is not None:
        mutate(receipt)
    receipts = native / 'receipts'
    write(receipts / G.RECEIPT_NAME, json.dumps(receipt, indent=1, sort_keys=True))
    write(receipts / 'cuda-archs.txt', 'synthetic\n')
    write_sums(native)


def write_sums(native):
    sums = native / 'receipts' / G.SUMS_NAME
    if sums.exists():
        sums.unlink()
    files = sorted(p for p in native.resolve().rglob('*') if p.is_file())
    write(sums, ''.join('%s  %s\n' % (sha(p.read_bytes()), p) for p in files))


def freeze(world, *extra):
    return G.main(['--repo-root', str(world.repo), '--native-root', str(world.native),
                   '--site-packages', str(world.site), '--expect-python', sys.executable, *extra])


def refused(world, match, *extra):
    with pytest.raises(SystemExit, match=match):
        freeze(world, *extra)
    assert not (world.repo / G.VARIANT_DIR / 'manifest.json').exists()


def tree_digest(path):
    return {str(p.relative_to(path)): sha(p.read_bytes()) for p in sorted(path.rglob('*')) if p.is_file()}


@pytest.fixture
def isolated_imports(monkeypatch):
    """Import a generated worker against synthetic held modules; restore the real ones afterwards."""
    names = ('native_inertial_worker', 'native_terminal_lifecycle')
    saved = {name: sys.modules.pop(name, None) for name in names}
    monkeypatch.setattr(sys, 'path', list(sys.path))
    yield
    for name in names:
        sys.modules.pop(name, None)
        if saved[name] is not None:
            sys.modules[name] = saved[name]


def import_worker(path):
    spec = importlib.util.spec_from_file_location('_abi312_multiarch_contract', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- generator -> generated guard

def test_cached_record_belongs_to_the_image_and_matches_the_templates(tmp_path, monkeypatch):
    world = build_world(tmp_path)
    monkeypatch.setenv("RAUM_IMAGE_ID", "a" * 64)
    freeze(world)
    G.check_record(world.repo)
    monkeypatch.setenv("RAUM_IMAGE_ID", "b" * 64)
    with pytest.raises(G.FreezeError, match="different image"):
        G.check_record(world.repo)
    monkeypatch.setenv("RAUM_IMAGE_ID", "a" * 64)
    cached = world.repo / G.VARIANT_DIR / "cached_worker.py"
    cached.write_text(cached.read_text() + "\n# changed")
    with pytest.raises(G.FreezeError, match="adapter"):
        G.check_record(world.repo)


def test_generated_variant_is_accepted_by_its_real_terminal_guard(tmp_path, isolated_imports):
    world = build_world(tmp_path)
    legacy_before = tree_digest(world.repo / G.LEGACY_DIR)
    summary = freeze(world)
    assert tree_digest(world.repo / G.LEGACY_DIR) == legacy_before  # abi312_v1 untouched
    output = world.repo / G.VARIANT_DIR
    assert summary['variant'] == G.VARIANT and summary['target_archs'] == ['sm_90', 'sm_120']
    worker = import_worker(output / 'native_terminal_worker.py')
    manifest = worker.verify_manifest()
    worker.verify_inertial()
    assert worker.MANIFEST_SHA256 == sha((output / 'manifest.json').read_bytes())
    assert worker.INERTIAL_SHA256 == sha((world.repo / G.INERTIAL_REL).read_bytes())
    assert worker.factory_origins()['variant'] == G.VARIANT == manifest['schema']
    assert manifest['python_source_variant'] == 'native_synthetic_v1'
    assert manifest['held_sources'] == world.legacy_manifest['held_sources']
    local = dict(world.legacy_manifest['local_sources'])
    del local[G.LEGACY_DIR + '/cached_worker.py']
    local[G.VARIANT_DIR + '/cached_worker.py'] = sha((output / 'cached_worker.py').read_bytes())
    local[G.LEGACY_DIR + '/manifest.json'] = world.legacy_sha
    assert manifest['local_sources'] == local
    paths = {str(((world.site if r.location == 'site' else world.native) / r.relative).resolve()): sha(world.modules[r.name])
             for r in G.ROLES}
    assert manifest['modules'] == paths and len(paths) == 20
    provenance = manifest['binary_provenance']
    assert provenance['rebuilt_in_this_change'] is True
    assert provenance['declared_archs'] == dict(sass=['sm_90', 'sm_120'], ptx=['sm_120'])
    assert provenance['modules']['raum_backends']['target_support'] == {'sm_90': 'sass', 'sm_120': 'sass'}
    assert provenance['modules']['raum_backends']['wheels'] == ['raum_native_kernels-0.1.0-cp312-cp312-linux_x86_64.whl']
    assert provenance['modules']['diff_gauss._C']['distributions'] == [
        dict(name='diff_gauss', version='1.0.10.0', record_verified=True)]
    assert provenance['modules']['torch_scatter._scatter_cuda']['target_support'] == {'sm_90': 'sass',
                                                                                      'sm_120': 'ptx_jit'}
    assert provenance['native_sources']['native']['policy'] == 'same_abi312_v1_manifest'
    assert provenance['preparation_manifests']['cache']['sha256'] == sha((world.native / 'cache/manifest.json').read_bytes())
    assert manifest['generator']['site_packages_override'] is True
    cached = G.literal_assignments(output / 'cached_worker.py', {'MODULE_SHA256', 'MANIFEST_SHA256', 'LIMITS'})
    assert cached['MODULE_SHA256'] == sha(world.modules[G.CACHE_ROLE])
    assert cached['MANIFEST_SHA256'] == sha((world.native / 'cache/manifest.json').read_bytes())
    template = G.literal_assignments(LEGACY / 'cached_worker.py', {'MODULE_SHA256', 'MANIFEST_SHA256', 'LIMITS'})
    assert cached['LIMITS'] == template['LIMITS']
    for name in ('cached_worker.py', 'native_terminal_worker.py'):
        text = (output / name).read_text()
        assert not {template['MODULE_SHA256'], template['MANIFEST_SHA256']} & set(G.HEX64.findall(text))


def test_generated_guard_rejects_tampered_module_source_and_manifest(tmp_path, isolated_imports):
    world = build_world(tmp_path)
    freeze(world)
    output = world.repo / G.VARIANT_DIR
    worker = import_worker(output / 'native_terminal_worker.py')
    for path in [world.site / ROLES['diff_gauss._C'].relative, world.native / ROLES[G.IMU_ROLE].relative,
                 world.repo / 'native/estimator/depth_video.py', output / 'cached_worker.py',
                 world.repo / G.LEGACY_DIR / 'manifest.json', world.repo / 'native/estimator/geom/ba.py']:
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        with pytest.raises(ValueError, match='ABI312 identity mismatch'):
            worker.verify_manifest()
        path.write_bytes(original)
    worker.verify_manifest()
    manifest = output / 'manifest.json'
    manifest.write_bytes(manifest.read_bytes() + b' ')
    with pytest.raises(ValueError, match='unknown ABI312 provenance manifest'):
        worker.verify_manifest()


def test_regeneration_requires_replace_and_keeps_previous_files(tmp_path):
    world = build_world(tmp_path)
    freeze(world)
    output = world.repo / G.VARIANT_DIR
    before = tree_digest(output)
    with pytest.raises(SystemExit, match='generated files exist'):
        freeze(world)
    assert tree_digest(output) == before
    freeze(world, '--replace')
    assert G.generated_guard(output / 'native_terminal_worker.py')['verify_manifest']()['schema'] == G.VARIANT


# ---------------------------------------------------------------- refusals before writing

def _remove(relative):
    return lambda w: (w.native / relative).unlink()


def _edit_receipt(change):
    def apply(world):
        path = world.native / 'receipts' / G.RECEIPT_NAME
        receipt = json.loads(path.read_text())
        change(receipt)
        path.write_text(json.dumps(receipt))
    return apply


def _drop_elf(receipt):
    receipt['modules']['raum_dynamics']['elf'] = ['sm_120']


def _append(path_of):
    return lambda w: path_of(w).write_bytes(path_of(w).read_bytes() + b'\0')


def _reseal(mutate):
    return lambda w: seal(w, mutate)


def _prep(label, key, value):
    def apply(world):
        getattr(world, label + '_manifest')[key] = value
        seal(world)
    return apply


def _foreign_wheel(world):
    wheel = world.native / 'wheels' / 'diff_gauss-1.0.10.0-cp312-cp312-linux_x86_64.whl'
    wheel.unlink()
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr(ROLES['diff_gauss._C'].relative, cuda_module('other build', *G.parse_arch_list(ARCH_LIST)))
        archive.writestr('diff_gauss/__init__.py', b'')
    seal(world)


def _wrong_record(world):
    record = next(world.site.glob('torch_scatter-*.dist-info')) / 'RECORD'
    record.write_text(record.read_text().replace('torch_scatter/_scatter_cuda.so,sha256=',
                                                 'torch_scatter/_scatter_cuda.so,sha256=A'))


def _shadow(world):
    shutil.copy(world.site / ROLES['raum_backends'].relative, world.repo / 'native')


def _repin_python_only(world):
    write(world.repo / 'native/estimator/depth_video.py', '# python source, revised\n')
    manifest = json.loads(json.dumps(world.legacy_manifest))
    manifest['local_sources']['native/estimator/depth_video.py'] = sha(b'# python source, revised\n')
    legacy_pin(world.repo, manifest)


REFUSALS = {
    'missing site module': (_remove('../venv/site-packages/' + ROLES['raum_dynamics'].relative),
                            'required module missing: raum_dynamics'),
    'missing cache module': (_remove(ROLES[G.CACHE_ROLE].relative), 'required module missing: raum_backends_native'),
    'missing build receipt': (_remove('receipts/' + G.RECEIPT_NAME), 'build receipt missing'),
    'missing SHA256SUMS': (_remove('receipts/' + G.SUMS_NAME), 'SHA256SUMS missing'),
    'missing cache manifest': (lambda w: (_remove('cache/manifest.json')(w), write_sums(w.native)),
                               'cache preparation manifest missing'),
    'receipt with problems': (_reseal(lambda r: r.update(ok=False, problems=['x'])), 'reports problems'),
    'receipt module sha': (_reseal(lambda r: r['modules']['lietorch_backends'].update(sha256='0' * 64)),
                           'lietorch_backends differs from its build receipt'),
    'receipt archs': (_reseal(_drop_elf), 'raum_dynamics CUDA architectures differ from its build receipt'),
    'receipt lacks module': (_reseal(lambda r: r['modules'].pop('sophuspy')), 'build receipt lacks module sophuspy'),
    'receipt torch': (_reseal(lambda r: r['toolchain'].update(torch='2.7.1+cu126')), 'build receipt torch'),
    'receipt nvcc major': (_reseal(lambda r: r['toolchain'].update(nvcc=['release 13.0, V13.0.48'])), 'nvcc release'),
    'receipt not requiring sm_90': (_reseal(lambda r: r['required'].update(sass=['sm_120'])),
                                    'did not require SASS for target sm_90'),
    'receipt arch list mismatch': (_reseal(lambda r: r['toolchain'].update(TORCH_CUDA_ARCH_LIST='9.0;12.0')),
                                   'differs from TORCH_CUDA_ARCH_LIST|not in TORCH_CUDA_ARCH_LIST'),
    'receipt edited after sums': (_edit_receipt(lambda r: r.update(imu_march='native')), 'differs from SHA256SUMS'),
    'module rebuilt after receipt': (_append(lambda w: w.native / ROLES[G.CACHE_ROLE].relative),
                                     'differs from its build receipt'),
    'site module not from wheel': (_foreign_wheel, 'diff_gauss._C is not byte-identical to a member of a built wheel'),
    'extra native file': (lambda w: write(w.native / 'cache/build/stale.so', b'x'), 'differs from SHA256SUMS'),
    'failed source gate': (_reseal(lambda r: r['source_gate'].update(ok=False)), 'native source gate'),
    'other gated manifest': (_reseal(lambda r: r['source_gate']['native'].update(pin_source_sha256='1' * 64)),
                             'gated against abi312_v1 manifest'),
    'r3con checkout source': (lambda w: write(w.repo / 'third_party/r3con/native/cp312/diff-gaussian-rasterization_2d'
                                                     '/setup.py', '# edited\n'), 'R3CON rasterizer sources differ'),
    'cache preparation schema': (_prep('cache', 'schema', 'other'), 'cache preparation manifest schema'),
    'cache preparation limits': (_prep('cache', 'default_cache_limits', dict(max_entries=9)), 'limits'),
    'imu preparation module': (_prep('imu', 'module_sha256', '2' * 64), 'imu preparation manifest module identity'),
    'imu preparation policy': (_prep('imu', 'rgb_timing_policy', 'uniform_10hz_v1'), 'rgb_timing_policy'),
    'pip RECORD hash': (_wrong_record, 'torch_scatter._scatter_cuda differs from its pip RECORD hash'),
    'shadowed import': (_shadow, 'raum_backends does not resolve to the pinned file'),
    'held source': (lambda w: write(w.repo / 'native/estimator/geom/ba.py', '# changed\n'),
                    'held sources differ from the qualified abi312_v1 pins'),
    'local source': (lambda w: write(w.repo / 'src/raum/diagnostics/flow_observations.py', '# changed\n'),
                     'local sources differ from the qualified abi312_v1 pins'),
    'legacy manifest': (lambda w: (w.repo / G.LEGACY_DIR / 'manifest.json').write_text('{}'),
                        'abi312_v1 manifest differs from its terminal pin'),
    'python-only repin without gated copy': (_repin_python_only, 'gated against abi312_v1 manifest'),
}


@pytest.mark.parametrize('case', sorted(REFUSALS))
def test_generator_refuses_missing_or_inconsistent_identity(tmp_path, case):
    world = build_world(tmp_path)
    change, match = REFUSALS[case]
    change(world)
    refused(world, match)


def test_generator_refuses_wrong_interpreter(tmp_path):
    world = build_world(tmp_path)
    with pytest.raises(SystemExit, match='run with /opt/venvs/active-recon-ros312/bin/python'):
        G.main(['--repo-root', str(world.repo), '--native-root', str(world.native),
                '--site-packages', str(world.site)])


def test_sm120_only_build_is_refused_for_h200(tmp_path):
    world = build_world(tmp_path, arch_list='12.0')
    refused(world, 'required architectures are not in TORCH_CUDA_ARCH_LIST')
    seal(world, lambda r: r['required'].update(sass=['sm_120'], ptx=[]))
    refused(world, 'did not require SASS for target sm_90')
    # Only an explicit single-GPU target accepts a single-architecture build.
    freeze(world, '--target-archs', '120')


def test_distribution_without_code_for_a_target_is_refused(tmp_path):
    world = build_world(tmp_path, scatter=dict(sass=[50, 60, 70, 75, 80, 86], ptx=[]))
    refused(world, 'torch_scatter._scatter_cuda has no SASS or PTX usable on sm_90')


def test_modules_shared_by_wheels_of_one_build_lib_are_accepted(tmp_path):
    """The qualified workstation raum_gaussian_kernels wheel also carries the raum_native_kernels modules."""
    world = build_world(tmp_path)
    shared = ['raum_backends', 'lietorch_backends', 'raum_dynamics']
    wheel = world.native / 'wheels' / 'raum_gaussian_kernels-0.1.0-cp312-cp312-linux_x86_64.whl'
    with zipfile.ZipFile(wheel, 'a') as archive:
        for name in shared:
            archive.writestr(ROLES[name].relative, world.modules[name])
    record = world.site / 'raum_gaussian_kernels-0.1.0.dist-info/RECORD'
    record.write_text(record.read_text() + ''.join('%s,sha256=%s,%d\n' % (ROLES[name].relative, b64(world.modules[name]),
                                                                         len(world.modules[name])) for name in shared))
    seal(world)
    freeze(world)
    detail = json.loads((world.repo / G.VARIANT_DIR / 'manifest.json').read_text())['binary_provenance']['modules']
    assert detail['raum_backends']['wheels'] == sorted([wheel.name, 'raum_native_kernels-0.1.0-cp312-cp312-linux_x86_64.whl'])
    assert [row['name'] for row in detail['raum_dynamics']['distributions']] == ['raum-gaussian-kernels', 'raum-native-kernels']


def test_python_only_repin_accepted_with_gated_manifest_copy(tmp_path):
    world = build_world(tmp_path)
    gated = (world.repo / G.LEGACY_DIR / 'manifest.json').read_bytes()
    write(world.native / 'receipts' / G.PINS_COPY, gated)
    seal(world)
    _repin_python_only(world)
    freeze(world)
    manifest = json.loads((world.repo / G.VARIANT_DIR / 'manifest.json').read_text())
    assert manifest['binary_provenance']['native_sources']['native'] == dict(
        policy='native_scope_unchanged_since_build', gated_manifest_sha256=sha(gated), files=2)
    # A native build input change since the build is never accepted this way.
    shutil.rmtree(world.repo / G.VARIANT_DIR)
    write(world.repo / 'native/src/viba.cpp', '// native source, revised\n')
    manifest = json.loads((world.repo / G.LEGACY_DIR / 'manifest.json').read_text())
    manifest['local_sources']['native/src/viba.cpp'] = sha(b'// native source, revised\n')
    legacy_pin(world.repo, manifest)
    refused(world, 'Estimator native build inputs changed since the image build')


# ---------------------------------------------------------------- templates, parsers, roles

def test_real_abi312_v1_templates_differ_only_in_identity_lines():
    legacy = G.load_legacy(ROOT)  # also re-verifies the real abi312_v1 pin chain
    pins = legacy['terminal_pins']
    cached = G.derive_cached(legacy, 'a' * 64, 'b' * 64)
    terminal = G.derive_terminal(legacy, pins['INERTIAL_SHA256'], 'c' * 64)

    def changed(old, new):
        return sorted(line for line in difflib.ndiff(old.splitlines(), new.splitlines()) if line[:1] in '+-')
    old_cached = legacy['cached_pins']
    assert changed((LEGACY / 'cached_worker.py').read_text(), cached) == sorted([
        '- ' + G.CACHED_DOC[0].rstrip('\n'), *('+ ' + line for line in G.CACHED_DOC[1].rstrip('\n').splitlines()),
        "- MODULE_SHA256 = '%s'" % old_cached['MODULE_SHA256'], "+ MODULE_SHA256 = '%s'" % ('a' * 64),
        "- MANIFEST_SHA256 = '%s'" % old_cached['MANIFEST_SHA256'], "+ MANIFEST_SHA256 = '%s'" % ('b' * 64)])
    lines = changed((LEGACY / 'native_terminal_worker.py').read_text(), terminal)
    assert len(lines) == 8 and all(G.LEGACY_VARIANT in line or G.VARIANT in line or 'SHA256' in line or '# ' in line
                                   for line in lines)
    assert "+ MANIFEST_SHA256 = '%s'" % ('c' * 64) in lines and G.LEGACY_VARIANT not in terminal


def test_fatbin_parser_reads_sass_and_ptx_across_containers():
    data = elf([('.text', b'x'), ('.nv_fatbin', fatbin([[(2, 90), (2, 120)], [(1, 120), (2, 90)]]))])
    assert G.cuda_archs(data) == dict(sass=[90, 120], ptx=[120])
    assert G.cuda_archs(elf([('.text', b'x')])) is None
    with pytest.raises(G.FreezeError, match='ELF64'):
        G.cuda_archs(b'not an elf object')
    broken = fatbin([[(2, 90)]])
    with pytest.raises(G.FreezeError, match='fatbin'):
        G.cuda_archs(elf([('.nv_fatbin', broken[:-12])]))
    with pytest.raises(G.FreezeError, match='entry kind'):
        G.cuda_archs(elf([('.nv_fatbin', fatbin([[(4, 90)]]))]))


def test_architectures_of_installed_image_module():
    spec = importlib.util.find_spec("raum_dynamics")
    if not spec or not spec.origin:
        pytest.skip("Run inside the RAUM image to check its installed CUDA extension")
    assert G.cuda_archs(Path(spec.origin).read_bytes()) == dict(sass=[90, 120], ptx=[120])


def test_arch_list_and_target_compatibility():
    assert G.parse_arch_list('9.0;12.0+PTX') == ([90, 120], [120])
    assert G.parse_arch_list('8.6 9.0') == ([86, 90], [])
    for value in ('Hopper', '9.0a', '', None):
        with pytest.raises(G.FreezeError):
            G.parse_arch_list(value)
    assert G.runs_on(SCATTER, 90) == 'sass' and G.runs_on(SCATTER, 120) == 'ptx_jit'
    assert G.runs_on(dict(sass=[120], ptx=[]), 90) is None
    assert G.runs_on(dict(sass=[86], ptx=[]), 89) == 'sass'


# ---------------------------------------------------------------- direct client allow-list

def stub_terminal(tmp_path, variant):
    path = write(tmp_path / variant / 'native_terminal_worker.py', '''
LIFECYCLE_POLICY = 'successful_terminal_close_v1'


class _Seed:
    InputProofStream = object


class _Scale:
    def load_cached(self):
        return 'cached'


class _Held:
    scale = _Scale()


class _Inertial:
    def load_factories(self):
        return _Seed(), _Held()

    def worker_class(self, seed, held, cached):
        return object


inertial = _Inertial()


def verify_inertial():
    return None


def worker_class(composed):
    return composed


def factory_origins():
    return dict(variant=%r)
''' % variant)
    return path


@pytest.mark.parametrize('variant', ['activebench_native_abi312_v1', 'raum_native_abi312_relocated_v1',
                                     'raum_native_abi312_monorepo_v1', 'raum_native_abi312_multiarch_v1'])
def test_direct_client_accepts_known_guarded_variants(tmp_path, monkeypatch, variant):
    from raum.perception.direct_client import guarded_worker
    monkeypatch.setattr(sys, 'path', list(sys.path))
    _, proof, origins = guarded_worker(stub_terminal(tmp_path, variant))
    assert origins == dict(variant=variant) and proof is object


@pytest.mark.parametrize('variant', ['raum_native_abi312_multiarch_v2', 'abi312_multiarch_v1', None])
def test_direct_client_rejects_unknown_variants(tmp_path, monkeypatch, variant):
    from raum.perception.direct_client import guarded_worker
    monkeypatch.setattr(sys, 'path', list(sys.path))
    with pytest.raises(ValueError, match='unsupported guarded factory-origin contract'):
        guarded_worker(stub_terminal(tmp_path, str(variant)))


def test_direct_client_still_requires_the_guarded_terminal_entry(tmp_path):
    from raum.perception.direct_client import guarded_worker
    other = write(tmp_path / 'cached_worker.py', '')
    with pytest.raises(ValueError, match='guarded terminal entry'):
        guarded_worker(other)


def test_multiarch_variant_keeps_the_monorepo_source_origin_guard(monkeypatch, tmp_path):
    from raum.native import loaded_source_origins
    monkeypatch.setitem(sys.modules, 'geom.wrong_origin_multiarch_contract',
                        SimpleNamespace(__file__=str(tmp_path / 'sibling.py')))
    with pytest.raises(ValueError, match='non-monorepo estimator source loaded'):
        loaded_source_origins(variant=G.VARIANT)
