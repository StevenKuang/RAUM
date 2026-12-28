"""Compatibility import for the optional ActiveBench viewer integration."""
import importlib as _importlib
import sys as _sys

_module = _importlib.import_module('raum.integrations.activebench.replay')

if __name__ == "__main__":
    _module.main()
else:
    _sys.modules[__name__] = _module
