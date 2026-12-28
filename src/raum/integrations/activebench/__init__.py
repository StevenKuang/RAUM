"""Small-value ActiveBench boundary; sensor/state/callback objects pass unchanged."""
from dataclasses import fields

try:
    from activebench.api import AgentAction, MethodInfo
    from activebench.common.camera import CameraPose
    from activebench.realtime_scan import ScanControlReply
    from activebench.realtime_takeoff import TakeoffControlReply
except ModuleNotFoundError as error:
    if error.name == 'activebench' or (error.name or '').startswith('activebench.'):
        raise ModuleNotFoundError(
            'This optional integration requires ActiveBench: install ActiveBench beside this repository (README, Install).',
            name=error.name) from error
    raise

from raum.ports.api import AgentAction as CoreAction, MethodInfo as CoreInfo
from raum.ports.errors import UnsupportedCapability as CoreUnsupportedCapability
from raum.ports.realtime_scan import ScanControlReply as CoreScanReply
from raum.ports.realtime_takeoff import TakeoffControlReply as CoreTakeoffReply


def platform_info(info):
    if isinstance(info, MethodInfo):
        return info
    if not isinstance(info, CoreInfo):
        raise TypeError('agent.info() must return a method or platform MethodInfo')
    return MethodInfo(**{field.name: getattr(info, field.name) for field in fields(MethodInfo)})


def _pose(pose):
    if pose is None or isinstance(pose, CameraPose):
        return pose
    return CameraPose(position=pose.position, yaw=pose.yaw, pitch=pose.pitch)


def platform_reply(reply):
    if isinstance(reply, (AgentAction, ScanControlReply, TakeoffControlReply)):
        return reply
    if isinstance(reply, CoreAction):
        values = {field.name: getattr(reply, field.name) for field in fields(AgentAction)}
        values['target'] = _pose(reply.target)
        values['waypoints'] = [_pose(pose) for pose in reply.waypoints]
        return AgentAction(**values)
    if isinstance(reply, CoreScanReply):
        return ScanControlReply(**vars(reply))
    if isinstance(reply, CoreTakeoffReply):
        return TakeoffControlReply(**vars(reply))
    raise TypeError('method reply must be an action or negotiated control reply')


class ActiveBenchAgent:
    """Delegate existing owners/hooks without copying observations or publications."""
    def __init__(self, agent):
        self._agent = agent
        # Bind existing lifecycle hooks once. High-rate sensor/feedback calls
        # then use the original bound method, without a wrapper dispatch.
        for name in ('reset', 'start_streaming', 'begin_episode', 'enqueue_sensor',
                     'on_action_feedback', 'set_compute_enabled', 'end_input',
                     'close_streaming'):
            callback = getattr(agent, name, None)
            if callable(callback):
                setattr(self, name, callback)
        for name in ('act', 'plan'):
            if callable(getattr(agent, name, None)):
                setattr(self, name, getattr(self, '_' + name))

    def __getattr__(self, name):
        return getattr(self._agent, name)

    def info(self):
        return platform_info(self._agent.info())

    def _reply(self, callback, *args, **kwargs):
        try:
            return platform_reply(callback(*args, **kwargs))
        except CoreUnsupportedCapability as error:
            # Only the transport boundary translates this method-owned error.
            from activebench.realtime_rpc import UnsupportedCapability
            raise UnsupportedCapability(str(error)) from error

    def _act(self, observation):
        return self._reply(self._agent.act, observation)

    def _plan(self, observation, *, state_ref, request):
        return self._reply(self._agent.plan, observation, state_ref=state_ref, request=request)


def adapt_agent(agent):
    if isinstance(agent, ActiveBenchAgent):
        return agent
    info = agent.info()
    if isinstance(info, MethodInfo):
        return agent
    platform_info(info)  # Validate metadata before exposing a worker lifecycle.
    return ActiveBenchAgent(agent)


def build(options):
    from raum.agent import build as build_core
    return adapt_agent(build_core(options))


build.activebench_factory_inputs = {'schema': 'activebench_factory_inputs_v1', 'requires': []}
