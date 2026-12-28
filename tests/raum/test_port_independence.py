"""Real method construction with ActiveBench unavailable; no estimator or CUDA work."""
import os
from pathlib import Path
import subprocess
import sys

from test_init_watchdog import GOAL_ONLY_OPTIONS
from recipes import WORKING_RECIPE

ROOT = Path(__file__).resolve().parents[2]
BLOCKER = '''
import importlib.abc, sys
class BlockActiveBench(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'activebench' or fullname.startswith('activebench.'):
            raise ModuleNotFoundError('blocked platform namespace: ' + fullname, name=fullname)
sys.meta_path.insert(0, BlockActiveBench())
'''


def run_isolated(program, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-B', '-c', BLOCKER + program],
                            cwd=tmp_path, env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_blocker_refuses_platform_but_allows_local_worker_names(tmp_path):
    run_isolated('''
import importlib.util
try:
    import activebench.api
except ModuleNotFoundError as exc:
    assert exc.name == 'activebench'
else:
    raise AssertionError('blocker failed its positive control')
# Local native filenames share a prefix, not the platform namespace.
assert sys.meta_path[0].find_spec('native_worker') is None
assert sys.meta_path[0].find_spec('native_terminal_lifecycle') is None
''', tmp_path)


def test_neutral_observation_keeps_pixels_and_action_wire_values(tmp_path):
    run_isolated('''
import numpy as np
from raum.ports.api import AgentAction, Observation
rgb = np.zeros((2, 3, 3), dtype=np.uint8)
depth = np.ones((2, 3), dtype=np.float32)
observation = Observation(rgb=rgb, depth=depth, pose=None, time=1., intrinsics=None)
assert observation.rgb is rgb and observation.depth is depth
assert np.shares_memory(observation.rgb, rgb) and np.shares_memory(observation.depth, depth)
action = AgentAction.hover(.2)
assert AgentAction.from_dict(action.to_dict()).to_dict() == action.to_dict()
assert action.to_dict()['kind'] == 'hover'
''', tmp_path)


def test_optional_adapter_refuses_unavailable_platform(tmp_path):
    run_isolated('''
try:
    import raum.integrations.activebench
except ImportError as exc:
    assert isinstance(exc, ModuleNotFoundError) and exc.name == 'activebench'
else:
    raise AssertionError('optional adapter admitted missing required platform')
''', tmp_path)
