#!/usr/bin/env python3
"""Emit source inventory for review; never refresh a trusted guard automatically."""
import argparse
import hashlib
import json
from pathlib import Path


def inventory(root):
    root = Path(root).resolve()
    result = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if (path.is_symlink() or not path.is_file() or
                any(part in {'build', '__pycache__', 'pretrained_models', '.git'} for part in relative.parts) or
                path.suffix in {'.so', '.pyc'}):
            continue
        result[str(relative)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'bytes': path.stat().st_size}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New inventory receipt (existing files rejected)')
    options = parser.parse_args()
    value = {'schema': 'raum_source_inventory_v1', 'files': inventory(Path(__file__).parent)}
    with options.output.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


if __name__ == '__main__':
    main()
