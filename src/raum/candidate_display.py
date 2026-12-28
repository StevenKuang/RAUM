"""Compatibility import for the optional ActiveBench viewer integration."""
import importlib as _importlib
import sys as _sys

_module = _importlib.import_module('raum.integrations.activebench.candidate_display')

_sys.modules[__name__] = _module
