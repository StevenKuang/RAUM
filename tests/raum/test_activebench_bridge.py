"""Optional bridge parity and identity checks, without native or ROS startup."""
import builtins
import threading
import sys
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.api import AgentAction, MethodInfo, Observation
from activebench.plugins import adapt_agent as load_agent
from activebench.realtime_scan import ScanControlReply
from activebench.realtime_takeoff import TakeoffControlReply
from raum.integrations.activebench import adapt_agent, platform_reply
from raum.ports.api import AgentAction as Action, MethodInfo as Info
from raum.ports.camera import CameraPose
from raum.ports.errors import UnsupportedCapability
from raum.ports.realtime_scan import ScanControlReply as Scan
from raum.ports.realtime_takeoff import TakeoffControlReply as Takeoff


POSE = CameraPose.from_xyz_yaw_pitch([1, 2, 3], yaw=.3, pitch=-.2)
REPLIES = [Action.move_to(POSE), Action.move_rel([.1, .2, .3]),
           Action.trajectory([POSE, POSE], capture_mode='last', frame='camera', times=[1, 2]),
           Action.capture(), Action.hover(.2), Action.done(), Action.keep(),
           Action.timed_takeoff(), Scan.start('s'), Scan.renew('s', 1),
           Scan.cancel('s'), Scan.no_command(), Takeoff.start('t'),
           Takeoff.renew('t', 1), Takeoff.cancel('t'), Takeoff.no_command()]


@pytest.mark.parametrize('reply', REPLIES)
def test_all_actions_controls_and_existing_platform_passthrough(reply):
    converted = platform_reply(reply)
    assert isinstance(converted, (AgentAction, ScanControlReply, TakeoffControlReply))
    assert converted.to_dict() == reply.to_dict()
    assert platform_reply(converted) is converted
    if isinstance(reply, Action):
        if reply.target is not None:
            assert converted.target.position is reply.target.position
        for before, after in zip(reply.waypoints, converted.waypoints):
            assert after.position is before.position


def test_input_callbacks_publications_and_owners_pass_without_reconstruction():
    seen = {}
    info = Info('fixture', pose_access='none', needs_imu=True)
    class Core:
        def info(self): return info
        def act(self, observation):
            seen['act'] = observation
            return Action.hover(.2)
        def plan(self, observation, *, state_ref, request):
            seen['plan'] = (observation, state_ref, request)
            return Action.keep()
        def start_streaming(self, **callbacks):
            seen['callbacks'] = callbacks
        def enqueue_sensor(self, sensor): seen['sensor'] = sensor
        def begin_episode(self, context): seen['context'] = context
        def on_action_feedback(self, feedback): seen['feedback'] = feedback
    original = Core()
    owners = {thread.ident for thread in threading.enumerate()}
    wrapped = load_agent(original)
    assert adapt_agent(wrapped) is wrapped
    assert load_agent(wrapped) is wrapped
    converted_info = wrapped.info()
    assert isinstance(converted_info, MethodInfo)
    assert vars(converted_info) == vars(info)
    assert converted_info.required_priors is info.required_priors
    observation = Observation(rgb=np.zeros((2, 2, 3), dtype=np.uint8), pose=None,
        time=1., intrinsics=None, imu_samples=np.array([[.5, 0, 0, 0, 0, 0, 0]]))
    rgb, imu = observation.rgb, observation.imu_samples
    state, request, sensor, context, feedback = ({'marker': object()} for _ in range(5))
    wrapped.act(observation)
    wrapped.plan(observation, state_ref=state, request=request)
    callbacks = dict(emit_state=lambda value: value, emit_control=lambda value: value,
                     emit_error=lambda value: value)
    wrapped.start_streaming(**callbacks)
    publication = {'state_ref': state}
    assert seen['callbacks']['emit_state'] is callbacks['emit_state']
    assert seen['callbacks']['emit_state'](publication) is publication
    wrapped.enqueue_sensor(sensor)
    wrapped.begin_episode(context)
    wrapped.on_action_feedback(feedback)
    assert seen['act'] is observation and seen['plan'][0] is observation
    assert seen['plan'][1] is state and seen['plan'][2] is request
    assert observation.rgb is rgb and observation.imu_samples is imu
    assert seen['sensor'] is sensor and seen['context'] is context and seen['feedback'] is feedback
    assert wrapped.enqueue_sensor.__self__ is original
    assert {thread.ident for thread in threading.enumerate()} == owners


def test_baseline_loader_does_not_import_optional_bridge(monkeypatch):
    baseline = SimpleNamespace(info=lambda: MethodInfo('baseline'))
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith('raum'):
            raise AssertionError('baseline attempted optional method import')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert load_agent(baseline) is baseline


def test_method_failures_propagate_and_capability_error_translates_only_at_reply():
    error = ValueError('method failure')
    def fail(observation): raise error
    original = SimpleNamespace(info=lambda: Info('fixture'), act=fail)
    wrapped = adapt_agent(original)
    with pytest.raises(ValueError) as caught:
        wrapped.act(object())
    assert caught.value is error
    def unsupported(observation): raise UnsupportedCapability('unavailable')
    original.act = unsupported
    from activebench.realtime_rpc import UnsupportedCapability as PlatformUnsupported
    with pytest.raises(PlatformUnsupported, match='unavailable') as caught:
        wrapped.act(object())
    assert isinstance(caught.value.__cause__, UnsupportedCapability)


def test_invalid_metadata_and_unrecognized_reply_fail_closed():
    with pytest.raises(TypeError):
        load_agent(SimpleNamespace(info=lambda: object()))
    with pytest.raises(TypeError):
        platform_reply({'kind': 'hover', 'duration_s': 1})


@pytest.mark.parametrize('noncallable', [False, True])
def test_external_loader_rejects_missing_or_noncallable_act(monkeypatch, noncallable):
    from activebench.plugins import build_external
    core = SimpleNamespace(info=lambda: Info('missing-act'), reset=lambda **kwargs: None)
    if noncallable:
        core.act = None
    wrapped = adapt_agent(core)
    assert not callable(getattr(wrapped, 'act', None))
    module = ModuleType('bridge_missing_act_fixture')
    module.build = lambda options: core
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(TypeError, match=r'implement act\(\)'):
        build_external(module.__name__ + ':build', {})


@pytest.mark.parametrize('noncallable', [False, True])
def test_external_loader_and_worker_reject_missing_or_noncallable_plan(monkeypatch, noncallable):
    from activebench.plugins import build_external
    from activebench.realtime_rpc import _streaming_capabilities, UnsupportedCapability as PlatformUnsupported
    declaration = dict(execution='streaming', streaming_api='activebench_streaming_v1',
                       action_feedback=True, compute_control=True, plan_without_state=True)
    core = SimpleNamespace(info=lambda: Info('missing-plan'), reset=lambda **kwargs: None,
                           realtime_capabilities=lambda: declaration)
    for name in ('start_streaming', 'begin_episode', 'enqueue_sensor', 'on_action_feedback',
                 'set_compute_enabled', 'end_input', 'close_streaming'):
        setattr(core, name, lambda *args, **kwargs: None)
    if noncallable:
        core.plan = None
    wrapped = adapt_agent(core)
    assert not callable(getattr(wrapped, 'plan', None))
    with pytest.raises(PlatformUnsupported, match='plan'):
        _streaming_capabilities(declaration, wrapped)
    module = ModuleType('bridge_missing_plan_fixture')
    module.build = lambda options: core
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(TypeError, match=r'implement plan\(\)'):
        build_external(module.__name__ + ':build', {}, allow_streaming=True)
