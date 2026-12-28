"""Gate the native build outputs and write their manifests and receipts (image build stage).

  <venv>/bin/python -I native_receipts.py --native-root /opt/raum-native \
      --arch-list "9.0;12.0+PTX" --require-sass sm_90,sm_120 \
      --require-ptx sm_120 --imu-march x86-64-v3

Gates (non-zero exit on failure):
  * exactly the 8 CUDA extension modules of the abi312_v1 manifest exist (7 in the venv, the
    assembly cache in /opt/raum-native/cache/build), each a CPython 3.12 module carrying SASS
    for every --require-sass arch and PTX for every --require-ptx arch (cuobjdump);
  * the IMU and sophuspy modules carry no device code and the IMU has no AVX-512 (zmm) instruction;
  * the cache/IMU modules sit at <native-root>/{cache,imu}/build/ with manifest.json two levels up.
Writes <native-root>/cache/manifest.json, <native-root>/imu/manifest.json (the schemas and guard
keys abi312 cached_worker.py reads, plus the truthful new build identity) and
<native-root>/receipts/{native-build.json,cuda-archs.txt}.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import sysconfig
from pathlib import Path

CUDA_MODULES = ['raum_backends', 'lietorch_backends', 'raum_dynamics', 'simple_knn._C',
                'diff_gaussian_rasterization._C', 'diff_gaussian_rasterization_2d._C', 'diff_gauss._C']
CACHE = 'raum_backends_native_profile'
IMU = 'imu_integrator_cpp'
SUFFIX = sysconfig.get_config_var('EXT_SUFFIX')  # .cpython-312-x86_64-linux-gnu.so


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(cmd, check=True):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and p.returncode:
        raise RuntimeError('%s failed: %s' % (cmd, p.stderr[-2000:]))
    return p


def first_line(cmd):
    try:
        return run(cmd).stdout.strip().splitlines()[0]
    except Exception as exc:  # noqa: BLE001
        return 'unavailable: %s' % exc


def archs(cuobjdump, path):
    elf = run([cuobjdump, '--list-elf', str(path)], check=False)
    ptx = run([cuobjdump, '--list-ptx', str(path)], check=False)
    grab = lambda p: sorted(set(re.findall(r'sm_\d+', p.stdout)))
    return dict(elf=grab(elf), ptx=grab(ptx),
                device_code=bool(elf.returncode == 0 and grab(elf) or ptx.returncode == 0 and grab(ptx)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--source-receipt', type=Path, required=True)
    parser.add_argument('--arch-list', required=True)
    parser.add_argument('--require-sass', required=True)
    parser.add_argument('--require-ptx', default='')
    parser.add_argument('--imu-march', required=True)
    parser.add_argument('--imu-cmake', type=Path, required=True, help='the CMakeLists.txt actually built')
    parser.add_argument('--cuobjdump', default='/usr/local/cuda/bin/cuobjdump')
    parser.add_argument('--nvcc', default='/usr/local/cuda/bin/nvcc')
    args = parser.parse_args(argv)
    root = args.native_root
    receipts = root / 'receipts'
    receipts.mkdir(parents=True, exist_ok=True)
    gate = json.loads(args.source_receipt.read_text())
    if (gate.get('schema') != 'raum_native_source_gate_v1' or gate.get('ok') is not True
            or gate.get('problems') != [] or not gate.get('native', {}).get('build_inputs_sha256')):
        parser.error('A successful source check for this build is required')
    problems = []
    sass = [a for a in args.require_sass.split(',') if a]
    ptx_req = [a for a in args.require_ptx.split(',') if a]

    modules = {}
    for name in CUDA_MODULES:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            problems.append('extension not importable: ' + name)
            continue
        modules[name] = Path(spec.origin).resolve()
    modules[CACHE] = root / 'cache' / 'build' / (CACHE + SUFFIX)
    modules[IMU] = root / 'imu' / 'build' / (IMU + SUFFIX)
    spec = importlib.util.find_spec('sophuspy')
    modules['sophuspy'] = Path(spec.origin).resolve() if spec and spec.origin else None

    table, lines = {}, []
    for name, path in modules.items():
        if path is None or not path.is_file():
            problems.append('missing module file: %s (%s)' % (name, path))
            continue
        if not path.name.endswith(SUFFIX):
            problems.append('not a CPython 3.12 extension: %s' % path)
        a = archs(args.cuobjdump, path)
        entry = dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size, **a)
        cuda = name not in (IMU, 'sophuspy')
        if cuda:
            for arch in sass:
                if arch not in a['elf']:
                    problems.append('%s: missing SASS %s (elf=%s)' % (name, arch, a['elf']))
            for arch in ptx_req:
                if arch not in a['ptx']:
                    problems.append('%s: missing PTX %s (ptx=%s)' % (name, arch, a['ptx']))
        elif a['device_code']:
            problems.append('%s: CPU module unexpectedly carries device code' % name)
        if name == IMU:
            dis = run(['objdump', '-d', '--no-show-raw-insn', str(path)]).stdout
            entry['zmm_instructions'] = len(re.findall(r'%zmm\d+', dis))
            entry['ymm_instructions'] = len(re.findall(r'%ymm\d+', dis))
            entry['fma_instructions'] = len(re.findall(r'\bvfn?m(add|sub)\d', dis))
            if entry['zmm_instructions']:
                problems.append('IMU module uses AVX-512 registers (not portable to x86-64-v3)')
        table[name] = entry
        lines.append('%s: elf=[%s] ptx=[%s] sha256=%s' % (path, ' '.join(a['elf']), ' '.join(a['ptx']), entry['sha256']))
    (receipts / 'cuda-archs.txt').write_text('\n'.join(lines) + '\n')

    tool = dict(
        nvcc=run([args.nvcc, '--version']).stdout.strip().splitlines()[-2:],
        nvcc_host_gcc=first_line(['gcc', '--version']), ninja_cxx=first_line(['c++', '--version']),
        cxx_sysconfig=sysconfig.get_config_var('CXX'),
        cxx_sysconfig_version=first_line([sysconfig.get_config_var('CXX').split()[0], '--version']),
        imu_cxx=os.environ.get('IMU_CXX', ''), imu_cxx_version=first_line([os.environ.get('IMU_CXX', 'c++'), '--version']),
        cmake=first_line(['cmake', '--version']), ninja=first_line(['ninja', '--version']),
        python=sys.version.split()[0], torch=__import__('torch').__version__,
        torch_cuda=__import__('torch').version.cuda, pybind11=__import__('pybind11').__version__,
        TORCH_CUDA_ARCH_LIST=args.arch_list, MAX_JOBS=os.environ.get('MAX_JOBS'),
        CUDA_HOME=os.environ.get('CUDA_HOME'), PATH=os.environ.get('PATH'))

    # These are the two small loader contracts. All toolchain and source
    # metadata belongs in the build receipt, not in each module directory.
    abi_variant = 'cpython312_multiarch_v1'
    if CACHE in table:
        cache = dict(schema='raum_assembly_schur_cache_preparation_v1',
                     module=CACHE, module_path=table[CACHE]['path'], module_sha256=table[CACHE]['sha256'],
                     reserve_source_restoration=True, abi_variant=abi_variant,
                     default_cache_limits=dict(max_entries=8, max_bytes=67108864, force_hash_collision=False))
        (root / 'cache' / 'manifest.json').write_text(json.dumps(cache, indent=2, sort_keys=True) + '\n')
    if IMU in table:
        imu = dict(schema='raum_actual_exposure_imu_preparation_v1',
                   rgb_timing_policy='actual_exposure_bracketed_v1', correction='single_pair_clipped_endpoint_v1',
                   module_name=IMU, module_path=table[IMU]['path'], module_sha256=table[IMU]['sha256'],
                   abi_variant=abi_variant)
        (root / 'imu' / 'manifest.json').write_text(json.dumps(imu, indent=2, sort_keys=True) + '\n')

    wheels = {p.name: sha(p) for p in sorted((root / 'wheels').glob('*.whl'))}
    build = dict(schema='raum_native_build_receipt_v1', ok=not problems, problems=problems,
                 abi_variant=abi_variant, modules=table, wheels=wheels, toolchain=tool,
                 required=dict(sass=sass, ptx=ptx_req), imu_march=args.imu_march,
                 source_gate=gate, imu_cmake_sha256=sha(args.imu_cmake))
    (receipts / 'native-build.json').write_text(json.dumps(build, indent=1, sort_keys=True) + '\n')
    # receipts/SHA256SUMS (every file of the native root) is written last, at the end of the image build.
    print(json.dumps(dict(ok=build['ok'], problems=problems,
                          modules={k: dict(elf=v['elf'], ptx=v['ptx'], sha256=v['sha256']) for k, v in table.items()}),
                     indent=1, sort_keys=True))
    return 0 if build['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
