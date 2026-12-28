"""RAUM's registration with ActiveBench (``activebench.method_packages``).

RAUM (RGB-IMU Active UAV Mapping) is the package ``raum``; its registry name is ``raum``. This module
is all that ActiveBench sees of it: the platform imports ``activebenchcontrib.*`` and calls ``register``. It is
import-light on purpose, because the simulator's process imports it too: ``raum`` is imported only inside
the functions below, in the method's own interpreter.

The directory ``activebenchcontrib`` is a namespace package and must not get an ``__init__.py``. The namespace's
name has no underscore after ``activebench`` for a reason of this method: its native loaded-source guard
(``raum.native.loaded_source_origins``) classifies every module named ``activebench_*`` as a native estimator worker
module and refuses the flight when such a module is not under ``native``.
"""

# Program of the terminal checkpoint (activebench.terminal_persistence runs it with the method's interpreter after
# the acquisition processes are reaped): argv = episode directory, qualified native interpreter, frozen source root.
CHECKPOINT_PROGRAM = '''import json,sys
from pathlib import Path
if Path(sys.executable).absolute()!=Path(sys.argv[2]).absolute():
    raise RuntimeError("actual checkpoint interpreter differs from qualified native interpreter")
from raum.perception.checkpoint import checkpoint
if not Path(sys.modules[checkpoint.__module__].__file__).resolve().is_relative_to(Path(sys.argv[3])/"src/raum"):
    raise RuntimeError("checkpoint method import escaped frozen acquisition source")
result=checkpoint(sys.argv[1],remaining_owners={})
print(json.dumps({"complete":result["complete"],"receipt_path":result.get("receipt_path")}))
raise SystemExit(0 if result["complete"] else 1)
'''


def build(options):
    from raum.agent import build as build_method
    return build_method(options)


def withhold_reserved(options):
    """RAUM receives none of the benchmark-owned constructor inputs: it is provisioned by its recipe."""
    from activebench.plugins import FACTORY_RESERVED_KEYS
    return {key: value for key, value in options.items() if key not in FACTORY_RESERVED_KEYS}


def adapt(agent):
    from raum.integrations.activebench import adapt_agent
    return adapt_agent(agent)


def checkpoint_required(options):
    return options.get('persistence_policy') == 'end_of_run'


def authenticate_archive(episode):
    from raum.perception.checkpoint import _authenticate
    return _authenticate(episode)


def register(platform):
    platform.method('raum', build, default_env='active-recon', required_clock_mode='realtime_wall_v1',
                    realtime_factory_inputs=[], provision_options=withhold_reserved)
    platform.agent_record('raum.ports.api', 'MethodInfo', adapt)
    platform.source_package('raum')
    # RAUM's registry name before 2026-12-04, by its sha256: the evaluation package's frozen campaign documents
    # name the method by it (ActiveBench docs/REPRODUCE.md)
    platform.former_name('398c8650e1363e5b267345f6b0f5e4fddbe8bf87759bbf9db1de0f8c22db7ab1', 'raum')
    platform.capability('raum', 'terminal_checkpoint',
                        {'required': checkpoint_required, 'program': CHECKPOINT_PROGRAM})
    platform.capability('raum', 'terminal_archive_authenticator', authenticate_archive)
