"""The recipe and the native configuration that the tests build agents from.

A checkout that carries a working recipe of its own (configs/working.yaml, with configs/working_native.yaml) is
tested on it; otherwise the tests use the released recipe of the paper's flights. Paths are relative to the
checkout's root, as the launcher takes them.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_OWN = (ROOT / 'configs/working.yaml').is_file()
WORKING_RECIPE = 'configs/working.yaml' if _OWN else 'configs/raum.yaml'
WORKING_NATIVE_CONFIG = 'configs/working_native.yaml' if _OWN else 'configs/raum_native.yaml'
