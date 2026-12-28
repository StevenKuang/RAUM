"""Research method for reconstruction-driven raum decisions."""

from .contracts import (
    ReconstructionSummary,
    RaumCandidate,
    RaumDecision,
    RaumPolicy,
)

__all__ = [
    "ReconstructionSummary",
    "RaumCandidate",
    "RaumDecision",
    "RaumPolicy",
]

__version__ = "0.0.0a0"


def _name_os_threads():
    """Diagnostic (RAUM_OS_THREAD_NAMES=1): copy Python thread names to the OS
    thread name so per-thread CPU sampling from /proc can attribute load."""
    import ctypes
    import threading
    libc = ctypes.CDLL(None)
    original = threading.Thread._bootstrap_inner

    def bootstrap(self):
        try:
            libc.prctl(15, self.name[:15].encode(), 0, 0, 0)  # PR_SET_NAME
        except Exception:
            pass
        return original(self)
    threading.Thread._bootstrap_inner = bootstrap


import os as _os
if _os.environ.get('RAUM_OS_THREAD_NAMES') == '1':
    _name_os_threads()
