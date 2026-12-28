"""RAUM registers itself with ActiveBench from outside (src/activebenchcontrib/raum.py).

The platform carried these statements itself until 2026-12-03: the registry entry ``raum``, the bridge from the
method's record type, the terminal checkpoint program and the archive audit. They are declared here now, and the
platform must end up with the same objects, values and program text. CPU only; nothing native is started.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

from activebench import method_packages, registry
from activebench.plugins import FACTORY_INPUT_POLICY, FACTORY_RESERVED_KEYS, adapt_agent
from activebench.terminal_persistence import required
from activebenchcontrib import raum

ROOT = Path(__file__).resolve().parents[2]
# sha256 of activebench.terminal_persistence.CHECKPOINT_CODE at the paper state (commit 1d3e860b), 664 characters,
# with the package path renamed on 2026-12-04 (the program then had sha256 a4b9b169d81765ed...; the development
# repository's release/rename_raum.py maps the one into the other)
CHECKPOINT_PROGRAM_SHA256 = 'f122fd6f1552209d8bcb1ad605ff5e22136624df1b92538c4952bff95f431884'


def test_the_registration_module_is_import_light_and_in_a_namespace_package():
    assert not (ROOT / 'src/activebenchcontrib/__init__.py').exists()
    program = ('import json, sys\nimport activebenchcontrib.raum\n'
               'print(json.dumps(sorted(name for name in sys.modules if name.split(".")[0] in '
               '("raum", "activebench", "torch", "numpy", "yaml"))))')
    environment = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-c', program], env=environment, cwd=str(ROOT), text=True,
                            capture_output=True, timeout=60, check=True)
    assert json.loads(result.stdout) == []


def test_the_registration_passes_the_native_loaded_source_guard():
    """The worker imports the registry, so the registration module is loaded when the native client asks the
    guard which sources are loaded (perception/direct_client). The guard classifies every module whose name starts
    with ``activebench_`` as a native estimator worker module and refuses one outside native: a registration
    namespace of that form (the first name, ``activebench_methods``) stops every flight at its start. A fresh
    process, because other tests of this suite load modules the guard classifies."""
    program = ('import json\n'
               'from activebench import method_packages, registry\n'
               'from raum.native import MONOREPO_VARIANTS, loaded_source_origins\n'
               'modules = method_packages.registration().modules\n'
               'reports = [loaded_source_origins(variant=variant) for variant in MONOREPO_VARIANTS]\n'
               'print(json.dumps({"registered": modules, "raum": "raum" in registry.available_agents(),\n'
               '                  "classified": [sorted(report["modules"]) for report in reports]}))')
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                       PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT / 'src'), os.environ.get('PYTHONPATH')])))
    result = subprocess.run([sys.executable, '-c', program], env=environment, cwd=str(ROOT), text=True,
                            capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout)
    assert report == {'registered': ['activebenchcontrib.raum'], 'raum': True, 'classified': [[], []]}
    assert not any(name.startswith('activebench_') for name in report['registered'])


def test_the_declared_entry_is_the_one_the_platform_carried():
    declared = method_packages.registration()
    assert declared.modules == ['activebenchcontrib.raum']
    assert set(declared.methods) == {'raum'}
    row = registry._REGISTRY['raum']
    assert row == {'factory': raum.build, 'default_env': 'active-recon', 'required_clock_mode': 'realtime_wall_v1'}
    assert registry.default_env('raum') == 'active-recon'
    assert registry.required_clock_mode('raum') == 'realtime_wall_v1'
    assert registry.native_reconstruction('raum') is None
    assert registry._REALTIME_FACTORY_INPUTS['raum'] == []
    options = dict({key: 'benchmark-owned' for key in FACTORY_RESERVED_KEYS}, seed=1, output_dir='/x')
    assert registry.provision_factory_options('raum', options) == {'seed': 1, 'output_dir': '/x'}
    assert declared.source_packages == ['raum'] and method_packages.source_packages() == ('raum',)


def test_the_factory_builds_through_the_methods_public_factory(monkeypatch):
    seen = []

    class Agent:
        def info(self):
            from activebench.api import MethodInfo
            return MethodInfo('fixture', pose_access='none')

    def build(options):
        seen.append(options)
        return Agent()
    module = ModuleType('raum.agent')
    module.build = build
    monkeypatch.setitem(sys.modules, 'raum.agent', module)
    options = {'seed': 4, 'scene_bbox': 'withheld', 'start_pose': 'withheld'}
    receipt = {}
    agent = registry.build_agent('raum', options, factory_input_policy=FACTORY_INPUT_POLICY,
                                 factory_input_receipt=receipt)
    assert isinstance(agent, Agent) and seen == [{'seed': 4}]
    assert receipt['delivered_keys'] == [] and receipt['withheld_keys'] == ['scene_bbox', 'start_pose']
    assert receipt['declaration_source'] == 'registry:raum'
    assert isinstance(registry.build_agent('raum', {'seed': 5}), Agent) and seen[-1] == {'seed': 5}


def test_the_bridge_is_the_methods_own_adapter():
    from raum.integrations.activebench import ActiveBenchAgent
    from raum.ports.api import MethodInfo as Info

    class Core:
        def info(self):
            return Info('fixture', pose_access='none', needs_imu=True)

    assert method_packages.agent_bridge(Info) is raum.adapt
    wrapped = adapt_agent(Core())
    assert type(wrapped) is ActiveBenchAgent and adapt_agent(wrapped) is wrapped


def test_the_checkpoint_program_and_its_condition_are_unchanged():
    checkpoint = method_packages.capability('raum', 'terminal_checkpoint')
    assert checkpoint == {'required': raum.checkpoint_required, 'program': raum.CHECKPOINT_PROGRAM}
    assert hashlib.sha256(checkpoint['program'].encode()).hexdigest() == CHECKPOINT_PROGRAM_SHA256

    def cell(agent, options):
        return {'identity_data': {'method': {'agent': agent, 'options': options}}}
    assert required(cell('raum', {'persistence_policy': 'end_of_run'})) is True
    assert required(cell('raum', {})) is False
    assert required(cell('raum', {'persistence_policy': 'per_publication'})) is False
    assert required(cell('r3con-pano', {'persistence_policy': 'end_of_run'})) is False
    assert required({}) is False


def test_the_archive_audit_is_the_methods_own(monkeypatch):
    from raum.perception import checkpoint
    seen = []
    monkeypatch.setattr(checkpoint, '_authenticate', lambda episode: seen.append(episode) or {'audit': True})
    authenticate = method_packages.capability('raum', 'terminal_archive_authenticator')
    assert authenticate is raum.authenticate_archive
    assert authenticate(Path('/episode')) == {'audit': True} and seen == [Path('/episode')]


def test_the_platforms_test_stand_in_declares_what_raum_declares():
    """ActiveBench's own tests use a stand-in of these declarations where RAUM is not installed
    (tests/activebench/method_stand_in). It must mirror the real ones: names, metadata, reviewed inputs, option
    provisioning, the source package and the condition of the terminal checkpoint."""
    import importlib.util
    import pytest
    relative = 'tests/activebench/method_stand_in/activebenchcontrib/reference_method.py'
    candidates = [ROOT / relative] + ([Path(os.environ['ACTIVEBENCH_ROOT']) / relative]
                                      if os.environ.get('ACTIVEBENCH_ROOT') else [])
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        pytest.skip('no ActiveBench checkout with its tests next to this one (export ACTIVEBENCH_ROOT)')
    spec = importlib.util.spec_from_file_location('reference_method_stand_in', path)
    stand_in = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stand_in)
    mirrored, real = method_packages.Registration(), method_packages.registration()
    stand_in.register(mirrored)

    def metadata(declared):
        return {name: {key: value for key, value in entry.items() if key != 'factory'}
                for name, entry in declared.methods.items()}
    assert metadata(mirrored) == metadata(real)
    assert mirrored.realtime_factory_inputs == real.realtime_factory_inputs
    assert mirrored.source_packages == real.source_packages
    options = dict({key: 1 for key in FACTORY_RESERVED_KEYS}, seed=2, custom='kept')
    assert set(mirrored.provision_options) == set(real.provision_options) == {'raum'}
    assert mirrored.provision_options['raum'](options) == real.provision_options['raum'](options)
    assert set(mirrored.capabilities) <= set(real.capabilities)
    key = ('raum', 'terminal_checkpoint')
    for probe in ({}, {'persistence_policy': 'end_of_run'}, {'persistence_policy': 'per_publication'}):
        assert mirrored.capabilities[key]['required'](probe) is real.capabilities[key]['required'](probe)
