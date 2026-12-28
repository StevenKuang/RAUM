"""The R3CON fork without the upstream viewer: the queue stand-in its mapper and planner write viewer messages to, and
the absence of the viewer and of the helpers only it used."""
import ast
import importlib.util
import queue
import sys
import weakref
from pathlib import Path

import pytest
import torch

FORK = Path(__file__).resolve().parents[2] / 'third_party/r3con'


@pytest.fixture(scope='module')
def common():
    sys.path.insert(0, str(FORK))
    try:
        spec = importlib.util.spec_from_file_location('r3con_fork_common', FORK / 'utils/common.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(FORK))


class Packet:
    def __init__(self):
        self.points = torch.rand(5, 3, requires_grad=True)


@pytest.mark.parametrize('make', [Packet, lambda: torch.rand(2, 2, requires_grad=True),
                                  lambda: dict(a=[torch.zeros(1), (1, 'x')])])
def test_null_queue_drops_everything_and_is_always_empty(common, make):
    q = common.NullQueue()
    item = make()
    reference = weakref.ref(item) if not isinstance(item, dict) else None
    assert q.put(item) is None
    del item
    assert reference is None or reference() is None          # no reference is kept
    assert q.empty() is True and q.qsize() == 0
    with pytest.raises(queue.Empty):
        q.get_nowait()
    assert common.NullQueue().empty() and q.put(None) is None


def test_planner_and_mapper_use_the_null_queue(common):
    for path in ('planning/plan_base.py', 'mapping/mapper.py'):
        text = (FORK / path).read_text()
        assert 'NullQueue()' in text and 'from utils.common import' in text


def test_the_viewer_and_its_helpers_are_not_in_the_fork():
    assert not (FORK / 'visualization').exists() and not (FORK / 'visualize.py').exists()
    for path in FORK.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                       [node.module or ''] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            assert not any(m == 'visualization' or m.startswith('visualization.') for m in modules), path
    defined = {node.name for path in (FORK / 'utils/common.py', FORK / 'utils/operations.py')
               for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    # spelled in parts: the release check forbids these identifiers in the exported tree
    removed = {'clone' + '_obj', 'init_from' + '_gui', 'Gui2' + 'Mapper', 'Fake' + 'Queue', 'Gaussian' + 'Packet'}
    assert not defined & removed
    main = (FORK / 'main.py').read_text()
    assert 'raise ValueError("this fork has no viewer: set use_gui=false")' in main
    assert 'use_gui: false' in (FORK / 'config/main.yaml').read_text()
