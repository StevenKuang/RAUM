"""Method-owned backend/environment resolution; explicit legacy overrides retained."""

import os

from pathlib import Path

def external_repo(name: str) -> str:
    # The maintained backends are source-controlled forks in this repository.
    # Explicit overrides still support declared historical reproductions.
    local = {'raum-native': Path('native'), 'R3CON': Path('third_party') / 'r3con'}
    default = (Path(__file__).resolve().parents[3] / local[name]
               if name in local else Path.home() / 'Projects' / name)
    override = os.environ.get(name.upper() + '_REPO')
    if override is None:
        override = os.environ.get(name.upper().replace('-', '_') + '_REPO')
    return str(Path(override if override is not None else default).expanduser())

def conda_envs_dir() -> Path:
    return Path(os.environ.get("ACTIVEBENCH_ENVS_DIR", str(Path.home() / "miniconda3/envs"))).expanduser()

def conda_python(name: str) -> str:
    return str(conda_envs_dir() / name / "bin/python")
