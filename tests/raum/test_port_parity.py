"""CPU contract and normalized-AST parity against unchanged platform definitions."""
import ast
import copy
import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from raum.ports import api, camera, convention, feedback, motion, realtime_protocol as rt
from raum.ports import realtime_scan as scan, realtime_takeoff as takeoff, runtime
from recipes import WORKING_RECIPE

ROOT = Path(__file__).resolve().parents[2]
PORTS = ROOT / 'src/raum/ports'
MANIFEST = json.loads((PORTS / 'provenance.json').read_text())
# The platform's checkout: this one where it holds both, else the ActiveBench checkout that env.sh names.
PLATFORM_ROOT = ROOT if (ROOT / 'src/activebench').is_dir() else Path(os.environ.get('ACTIVEBENCH_ROOT', ROOT))


def key(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return tuple(ast.dump(t) for t in targets)
    return None


@pytest.mark.parametrize('entry', MANIFEST['entries'], ids=lambda e: e['target'])
def test_normalized_source_nodes_are_exact(entry):
    original = (PLATFORM_ROOT / entry['source']).read_text()
    for before, after in entry['replacements']:
        original = original.replace(before, after)
    reference = ast.parse(original)
    actual = ast.parse((PORTS / entry['target']).read_text())
    # All extracted definitions/constants are exact; only declared import/name/path
    # relocations are normalized. Repeated PROFILES assignments retain their order.
    expected = {}
    for node in reference.body:
        if key(node) is not None:
            expected.setdefault(key(node), []).append(ast.dump(node, include_attributes=False))
    seen = {}
    for node in actual.body:
        if key(node) is None:
            continue
        index = seen.get(key(node), 0)
        assert ast.dump(node, include_attributes=False) == expected[key(node)][index]
        seen[key(node)] = index + 1


def test_pose_motion_and_roll_projection_match_reference():
    from activebench.common.camera import CameraPose
    from activebench.convention import pose_to_c2w_cv, c2w_cv_to_pose
    from activebench.episode import AgentMotionModel, interpolate_pose
    values = [([1., 2., -3.], 3.1, -.4), ([-2., 1., 4.], -3.1, .7)]
    old = [CameraPose.from_xyz_yaw_pitch(x, yaw=y, pitch=p) for x, y, p in values]
    new = [camera.CameraPose.from_xyz_yaw_pitch(x, yaw=y, pitch=p) for x, y, p in values]
    assert motion.AgentMotionModel().travel_time(*new) == AgentMotionModel().travel_time(*old)
    for alpha in [0., .3, 1.]:
        assert motion.interpolate_pose(*new, alpha).as_list() == interpolate_pose(*old, alpha).as_list()
    matrix = pose_to_c2w_cv(old[0])
    # A roll-bearing full matrix stays intact until explicit controller projection.
    roll = .29
    rotation = np.array([[np.cos(roll), -np.sin(roll), 0.], [np.sin(roll), np.cos(roll), 0.], [0., 0., 1.]])
    matrix[:3, :3] = matrix[:3, :3] @ rotation
    preserved = matrix.copy()
    assert convention.c2w_cv_to_pose(matrix).as_list() == c2w_cv_to_pose(matrix).as_list()
    np.testing.assert_array_equal(matrix, preserved)
    np.testing.assert_array_equal(convention.pose_to_c2w_cv(new[0]), pose_to_c2w_cv(old[0]))


def test_action_roundtrips_and_invalid_lifetime_match():
    from activebench.api import AgentAction
    factories = [lambda cls: cls.hover(.2), lambda cls: cls.done(), lambda cls: cls.keep(),
                 lambda cls: cls.move_rel([1., 2., 3.], .1, -.2), lambda cls: cls.timed_takeoff()]
    for build in factories:
        assert build(api.AgentAction).to_dict() == build(AgentAction).to_dict()
        payload = build(api.AgentAction).to_dict()
        assert api.AgentAction.from_dict(payload).to_dict() == AgentAction.from_dict(payload).to_dict()
    for cls in [api.AgentAction, AgentAction]:
        with pytest.raises(ValueError):
            cls.hover(-1.)
    state = rt.StateRef(1, 2., 3., 4., '/immutable/map.json')
    action = rt.ActionEnvelope('r', 'c', 'a', 2., 4., 5., json.dumps(api.AgentAction.hover(.2).to_dict()), state)
    assert rt.ActionEnvelope.from_dict(action.to_dict()).to_dict() == action.to_dict()
    with pytest.raises(ValueError, match='lifetime'):
        rt.ActionEnvelope('r', 'c', 'a', 2., 5., 5., action.action_json)


def test_publication_roundtrip_chronology_and_nested_type_checks():
    from activebench import realtime_protocol as old
    payload = rt.StatePublication(rt.StateRef(1, 2., 3., 4., '/immutable/map.json'),
        rt.PlanningAnchor('a', 2., 0), 1, 'map_v1', 'a' * 64, True).to_dict()
    assert old.StatePublication.from_dict(payload).to_dict() == rt.StatePublication.from_dict(payload).to_dict()
    for module in [old, rt]:
        with pytest.raises(ValueError, match='chronology'):
            module.StateRef(1, 2., 4., 3., '/map')
        with pytest.raises(ValueError):
            module.PlanningAnchor('a', 2., True)
        broken = copy.deepcopy(payload)
        broken['consumed_sensor_sequence'] = True
        with pytest.raises(ValueError):
            module.StatePublication.from_dict(broken)
    with pytest.raises(ValueError, match='immutable reference'):
        rt.StatePublication(old.StateRef.from_dict(payload['state_ref']), rt.PlanningAnchor('a', 2., 0), 1, 'map', 'a'*64, True)


def test_observation_preserves_existing_array_ownership():
    from activebench.api import Observation
    rgb = np.ones((2, 3, 3), dtype=np.uint8)
    depth = np.ones((2, 3))
    imu = np.array([[.1, 0., 0., 0., 0., 0., 0.]])
    for cls in [Observation, api.Observation]:
        obj = cls(rgb=rgb, pose=None, time=.2, intrinsics=None, depth=depth, imu_samples=imu)
        assert obj.rgb is rgb and obj.depth is depth
        assert not np.shares_memory(obj.imu_samples, imu)
        assert not obj.imu_samples.flags.writeable


def test_profile_values_and_control_validation_match():
    from activebench import realtime_scan as old_scan, realtime_takeoff as old
    assert takeoff.ALL_PROFILE_IDS == old.ALL_PROFILE_IDS
    for name in takeoff.ALL_PROFILE_IDS:
        a, b = takeoff.get_profile(name), old.get_profile(name)
        assert vars(a) == vars(b)
        assert a.to_dict() == b.to_dict()
        for t in [0., .5, 2., 4., 6., 20., 21., 40., 50.]:
            assert a.state(t) == b.state(t)
        with pytest.raises(ValueError):
            a.state(float('nan'))
    for new_cls, old_cls in [(takeoff.TakeoffControlReply, old.TakeoffControlReply), (scan.ScanControlReply, old_scan.ScanControlReply)]:
        assert new_cls.start('id').to_dict() == old_cls.start('id').to_dict()
        for cls in [new_cls, old_cls]:
            with pytest.raises(ValueError):
                cls.renew('id', 0)


def test_feedback_allowlist_order_and_hidden_gt_rejection():
    from activebench.realtime_rpc import _validate_feedback
    valid = dict(feedback_id=0, event='command_started', request_id='r', command_id='c',
                 source_ref=dict(anchor_id='a', reference_time_s=0., state_ref=None), episode_time_s=0., reason=None)
    for check in [feedback.validate_feedback, _validate_feedback]:
        check(valid, -1)
        with pytest.raises(ValueError, match='continuous'):
            check(valid, 0)
        invalid = copy.deepcopy(valid)
        invalid['source_ref']['actual_pose'] = [0., 0., 0.]
        with pytest.raises(ValueError, match='execution GT'):
            check(invalid, -1)


def test_runtime_defaults_and_explicit_overrides_match(monkeypatch):
    from activebench import runtime as old
    for name in ['R3CON', 'raum-native']:
        for key in [name.upper() + '_REPO', name.upper().replace('-', '_') + '_REPO']:
            monkeypatch.delenv(key, raising=False)
        # Each default is the fork below its own checkout (third_party/...). In one checkout that is the same
        # path; where RAUM is its own repository the two checkouts differ and the forks are RAUM's.
        assert (Path(runtime.external_repo(name)).relative_to(ROOT)
                == Path(old.external_repo(name)).relative_to(PLATFORM_ROOT))
        if PLATFORM_ROOT == ROOT:
            assert runtime.external_repo(name) == old.external_repo(name)
        monkeypatch.setenv(name.upper().replace('-', '_') + '_REPO', '/tmp/declared-backend')
        assert runtime.external_repo(name) == old.external_repo(name)
    monkeypatch.setenv('ACTIVEBENCH_ENVS_DIR', '/tmp/qualified-envs')
    assert runtime.conda_python('active-recon') == old.conda_python('active-recon')


def _missing_port_globals(module):
    """Include nested bytecode and descriptor methods; ignore lexical locals."""
    import builtins
    import dis
    import inspect
    import types

    missing = {}

    def inspect_function(function):
        def visit(code):
            for instruction in dis.get_instructions(code):
                if (instruction.opname == 'LOAD_GLOBAL' and
                        instruction.argval not in function.__globals__ and
                        not hasattr(builtins, instruction.argval)):
                    missing.setdefault(function.__qualname__, set()).add(instruction.argval)
            for constant in code.co_consts:
                if isinstance(constant, types.CodeType):
                    visit(constant)
        visit(function.__code__)

    for value in vars(module).values():
        if inspect.isfunction(value) and value.__module__ == module.__name__:
            inspect_function(value)
        elif inspect.isclass(value) and value.__module__ == module.__name__:
            for descriptor in vars(value).values():
                if isinstance(descriptor, (staticmethod, classmethod)):
                    functions = [descriptor.__func__]
                elif isinstance(descriptor, property):
                    functions = [descriptor.fget, descriptor.fset, descriptor.fdel]
                else:
                    functions = [descriptor]
                for function in functions:
                    if inspect.isfunction(function):
                        inspect_function(function)
    return missing


def test_all_port_executable_global_dependencies_are_bound():
    import pkgutil
    from raum import ports
    modules = [importlib.import_module(ports.__name__ + '.' + entry.name)
               for entry in pkgutil.iter_modules(ports.__path__)]
    assert len(modules) == 11
    assert {m.__name__: missing for m in modules
            if (missing := _missing_port_globals(m))} == {}


def test_global_dependency_check_detects_original_mapping_omission(monkeypatch):
    monkeypatch.delattr(rt, 'Mapping')
    assert _missing_port_globals(rt) == {
        'validate_embodiment': {'Mapping'}, 'embodiment_limits': {'Mapping'}}
    with pytest.raises(NameError, match='Mapping'):
        rt.validate_embodiment(dict(schema=rt.EMBODIMENT_SCHEMA, max_speed_m_s=.5,
            max_yaw_rate_rad_s=1., max_pitch_rate_rad_s=1.))


def test_actual_begin_accepts_default_recipe_with_declared_embodiment(monkeypatch):
    import yaml
    from raum.perception import streaming
    recipe = yaml.safe_load((ROOT / WORKING_RECIPE).read_text())
    config = recipe['method_options']
    expected_imu = copy.deepcopy(config['initial_calibration'])
    expected_imu.pop('intrinsics_px')
    context = dict(protocol='realtime_wall_v1', epoch_monotonic_s=100., deadline_monotonic_s=220.,
        input_contract=dict(mode='minimal', rgb='simulator', intrinsics='simulator_calibration',
            pose='withheld', depth='withheld', imu='causal_executed_kinematic_sensor', oracle_services={}),
        calibrations={'camera': dict(camera_intrinsics=config['camera_intrinsics'], imu_calibration=expected_imu)},
        embodiment=rt.embodiment_limits(motion.AgentMotionModel(body_radius=.15)))
    monkeypatch.setattr(streaming.time, 'monotonic', lambda: 101.)
    checked = streaming._validate_begin(context, config)
    assert checked == context and checked is not context
    assert checked['embodiment']['body_radius_m'] == .15


@pytest.mark.parametrize('invalid', [None, [], True,
    dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=True, max_yaw_rate_rad_s=1., max_pitch_rate_rad_s=1.),
    dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=-.5, max_yaw_rate_rad_s=1., max_pitch_rate_rad_s=1.),
    dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=.5, max_yaw_rate_rad_s=1., max_pitch_rate_rad_s=1., body_radius_m=0.),
    dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=.5, max_yaw_rate_rad_s=1., max_pitch_rate_rad_s=1., gt_pose=[0., 0., 0.])])
def test_embodiment_rejection_matches_platform(invalid):
    from activebench.realtime_protocol import validate_embodiment
    failures = []
    for validator in (validate_embodiment, rt.validate_embodiment):
        with pytest.raises(ValueError) as error:
            validator(copy.deepcopy(invalid))
        failures.append((type(error.value), str(error.value)))
    assert failures[0] == failures[1]


def test_valid_embodiment_preserves_exact_platform_acceptance_and_reference():
    from activebench.realtime_protocol import validate_embodiment
    for body in (None, .15):
        value = rt.embodiment_limits(motion.AgentMotionModel(body_radius=body))
        assert validate_embodiment(value) is value
        assert rt.validate_embodiment(value) is value
