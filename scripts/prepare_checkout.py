#!/usr/bin/env python3
"""Assemble the current sources in a private, disposable container mount.

Only code, configuration and packaged scene directories are considered. No
Git history, model cache, build output, personal settings or results are needed.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

RAUM = Path(__file__).resolve().parents[1]
# The two projects share a Python namespace and a few top-level filenames.
# Copy only runtime directories. Never walk the data, work or run roots.
PLATFORM_DIRS = ("src/activebench", "src/campaign_editor", "configs", "scenes", "scripts", "docker")
METHOD_DIRS = ("src/raum", "src/activebenchcontrib", "configs", "scripts", "native",
               "third_party/r3con", "docker/methods/raum")
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", "build", "dist", "pretrained_models"}
VENDOR_METADATA = {".appveyor.yml", ".clang-format", ".gitignore", ".gitkeep", ".gitmodules", ".travis.yml"}
ABI = Path("src/raum/native/abi312_multiarch_v1")
GENERATED = ("manifest.json", "cached_worker.py", "native_terminal_worker.py")


def revision(root):
    """Report Git context when available. The files on disk are authoritative."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() == root:
            return dict(commit=git("rev-parse", "HEAD"), modified=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        pass
    return dict(commit=None, modified=None)


def copy_source(root, relative, dest, omit):
    if relative.as_posix() in omit:
        return
    source = root / relative
    if not source.exists():
        return
    if source.is_symlink() or not source.resolve().is_relative_to(root):
        raise ValueError(f"Expected a local source directory at {source}")
    for path in source.iterdir():
        if (path.name in SKIP or path.name.endswith((".egg-info", ".pyc", ".pyo", ".so", ".o", ".whl"))
                or (path.name.startswith(".") and path.name not in VENDOR_METADATA)
                or (relative == ABI and path.name in GENERATED)):
            continue
        if path.is_symlink():
            raise ValueError(f"Source link in {relative}: {path.name}. Use a regular source file.")
        if path.is_dir():
            copy_source(root, relative / path.name, dest, omit)
        elif path.is_file():
            if (relative / path.name).as_posix() in omit:
                continue
            target = dest / relative / path.name
            if target.exists():
                raise ValueError(f"Duplicate runtime path {target.relative_to(dest)}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            shutil.copymode(path, target)


def prepare(platform, method, destination, record=None):
    platform, method = platform.resolve(), method.resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new directory. {destination} already exists.")
    destination = destination.resolve()
    if any(destination.is_relative_to(root) for root in (platform, method)):
        raise ValueError("Use a directory outside both source trees")
    if not (platform / "src/activebench/__init__.py").is_file() or not (method / "src/raum/__init__.py").is_file():
        raise ValueError("Expected the ActiveBench and RAUM repository roots")
    destination.mkdir(parents=True)
    omit = set()
    if record is not None:
        # Compiled extensions live in the image. Keep the Python wrappers
        # and licenses, but leave the build trees out of each run's checks.
        index = json.loads((method / "src/raum/native/abi312_v1/manifest.json").read_text())
        omit.update(name for name in index["build_inputs"]
                    if not name.endswith(".py") and not Path(name).name.startswith(("LICENSE", "COPYING")))
        omit.update(("third_party/r3con/native/cp312", "third_party/r3con/envs/360-dn-diff-gaussian-rasterization"))
    for root, dirs in ((platform, PLATFORM_DIRS), (method, METHOD_DIRS)):
        for directory in dirs:
            copy_source(root, Path(directory), destination, omit)
    for name in ("README.md", "env.sh", "pyproject.toml", "LICENSE", "THIRD_PARTY.md"):
        if (platform / name).is_file():
            shutil.copy2(platform / name, destination / name)
    for name in ("LICENSE", "THIRD_PARTY.md"):
        if (method / name).is_file():
            shutil.copy2(method / name, destination / ("RAUM_" + name))
    if record is not None:
        for name in GENERATED:
            path = record / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing native record {path}. Run docker/raum.sh setup.")
            shutil.copy2(path, destination / ABI / name)
        sys.path.insert(0, str(RAUM / "scripts"))
        try:
            import freeze_raum_abi
            freeze_raum_abi.check_record(destination)
        except (ValueError, KeyError, TypeError, RuntimeError) as error:
            raise ValueError(f"{error}. Run docker/raum.sh setup to refresh the installation.") from error
        finally:
            sys.path.pop(0)
    return dict(ActiveBench=revision(platform), RAUM=revision(method))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activebench", type=Path, default=RAUM.parent / "ActiveBench")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    try:
        info = prepare(args.activebench, RAUM, args.dest, args.record)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
