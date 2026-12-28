"""Check that every shared object of the method venv and the native outputs resolves its libraries.

  python3 -I ldd_gate.py /opt/venvs/active-recon-ros312 /opt/raum-native [--receipt out.json]

A dependency that ldd reports as "not found" is accepted only when a file of that name is
shipped inside the scanned trees (torch/lib, nvidia/*/lib, *.libs/: loaded by an earlier import
or the parent's RPATH) or is an NVIDIA driver library that the container runtime mounts from the
host (libcuda.so.1, libnvidia-ml.so.1). Anything else is a missing system package.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DRIVER = {'libcuda.so.1', 'libnvidia-ml.so.1', 'libnvcuvid.so.1', 'libnvidia-encode.so.1'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args(argv)
    files = sorted({p for root in args.roots for p in root.rglob('*')
                    if p.is_file() and not p.is_symlink() and re.search(r'\.so(\.|$)', p.name)})
    shipped = {p.name for root in args.roots for p in root.rglob('*') if re.search(r'\.so(\.|$)', p.name)}
    system, accepted, missing = {}, {}, {}
    for f in files:
        out = subprocess.run(['ldd', str(f)], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.match(r'\s*(\S+) => (not found|(\S+))', line)
            if not m:
                continue
            name, target = m.group(1), m.group(3)
            if target is None:
                if name in shipped:
                    accepted.setdefault(name, 'shipped in the scanned trees')
                elif name in DRIVER:
                    accepted.setdefault(name, 'NVIDIA driver (host-mounted at runtime)')
                else:
                    missing.setdefault(name, []).append(str(f))
            elif not any(str(Path(target)).startswith(str(r)) for r in args.roots):
                system.setdefault(target, 0)
                system[target] += 1
    result = dict(schema='raum_ldd_gate_v1', ok=not missing, scanned=len(files),
                  missing={k: v[:5] for k, v in sorted(missing.items())}, accepted_not_found=accepted,
                  system_libraries=sorted(system))
    text = json.dumps(result, indent=1, sort_keys=True) + '\n'
    if args.receipt:
        args.receipt.write_text(text)
    print(json.dumps({k: result[k] for k in ('ok', 'scanned', 'missing')}, indent=1, sort_keys=True))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
