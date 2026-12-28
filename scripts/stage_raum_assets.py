"""Install or verify the model files declared in docker/methods/raum/weights.json.

Download only missing files. Verify a download while streaming and publish it
atomically. Existing files are checked in place and never overwritten.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'docker' / 'methods' / 'raum' / 'weights.json'
PLATFORM = Path(os.environ.get("ACTIVEBENCH_ROOT", ROOT.parent / "ActiveBench"))
DEFAULT_DEST = Path(os.environ.get("ACTIVEBENCH_DATA_DIR", PLATFORM / "data")) / "methods/raum"
CHUNK = 8 << 20


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def copy_verified(src, dst, expected_sha, expected_bytes):
    if not src or not src.startswith("https://"):
        raise SystemExit("A public HTTPS source is required")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".staging-") as scratch:
        tmp = Path(scratch) / "asset"
        request = urllib.request.Request(src, headers={"User-Agent": "RAUM"})
        digest, written = hashlib.sha256(), 0
        with urllib.request.urlopen(request, timeout=120) as fin, tmp.open("xb") as fout:
            for block in iter(lambda: fin.read(CHUNK), b""):
                written += len(block)
                if written > expected_bytes:
                    raise SystemExit(f"{src} exceeds the declared size")
                digest.update(block)
                fout.write(block)
        if written != expected_bytes or digest.hexdigest() != expected_sha:
            raise SystemExit(f"{src}: {written} bytes, sha256 {digest.hexdigest()}, expected "
                             f"{expected_bytes} bytes and {expected_sha}")
        os.link(tmp, dst)


def verify_assets(dest, entries):
    """Compare actual bytes and link targets directly to the release catalog."""
    dest = Path(dest).resolve()
    bad = []
    for entry in entries:
        if entry["kind"] == "generated_per_gpu":
            continue
        path = dest / entry["target"]
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(dest)
                or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]):
            bad.append(entry["target"])
        for name, target in entry.get("links", {}).items():
            link = dest / name
            if (not link.is_symlink() or not link.parent.resolve().is_relative_to(dest)
                    or os.readlink(link) != target or link.resolve() != path.resolve()):
                bad.append(name)
    return bad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dest', type=Path, default=DEFAULT_DEST)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true", help="Download missing files")
    mode.add_argument("--verify-only", action="store_true", help="Check all staged model files")
    args = parser.parse_args(argv)
    dest = args.dest
    entries = [e for e in json.loads(WEIGHTS.read_text()) if e["kind"] != "generated_per_gpu"]
    if args.verify_only:
        bad = verify_assets(dest, entries)
        print(json.dumps(dict(ok=not bad, bad=bad, files=len(entries))))
        return 1 if bad else 0
    files, links, total = 0, 0, 0
    for entry in entries:
        rel = Path(entry['target'])
        if rel.is_absolute() or '..' in rel.parts:
            raise SystemExit('target must be relative inside the tree: %s' % rel)
        dst = dest / rel
        if not dst.parent.resolve().is_relative_to(dest.resolve()):
            raise SystemExit('staging directory escapes destination: %s' % rel)
        t0 = time.monotonic()
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or not dst.is_file():
                raise SystemExit('%s exists and is not a regular file; refusing to replace it' % dst)
            if dst.stat().st_size != entry['bytes'] or sha256(dst) != entry['sha256']:
                raise SystemExit('%s exists with a different identity; refusing to overwrite it' % dst)
            action = 'kept'
        else:
            print('fetching %s (%.1f MB)' % (entry['id'], entry['bytes'] / 1e6), flush=True)
            copy_verified(entry['public_url'], dst, entry['sha256'], entry['bytes'])
            action = 'downloaded'
        seconds = round(time.monotonic() - t0, 2)
        files += 1
        total += entry["bytes"]
        print('%s: %s (%d bytes, %.2f s)' % (entry['id'], action, entry['bytes'], seconds), flush=True)
        for link_rel, target in (entry.get('links') or {}).items():
            link = dest / link_rel
            if not link.parent.resolve().is_relative_to(dest.resolve()):
                raise SystemExit('link directory escapes destination: %s' % link_rel)
            if (link.parent / target).resolve() != dst.resolve():
                raise SystemExit('link %s -> %s does not reach %s' % (link_rel, target, rel))
            if link.is_symlink():
                if os.readlink(link) != target:
                    raise SystemExit('%s exists with another target; refusing to replace it' % link)
            elif link.exists():
                raise SystemExit('%s exists and is not a link; refusing to replace it' % link)
            else:
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(target)
            links += 1
    print(json.dumps(dict(dest=str(dest), files=files, links=links, total_bytes=total)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
