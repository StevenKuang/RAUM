"""Real method receiver boundary with CPU-only planner/map doubles."""
import builtins
import math
from types import SimpleNamespace

import pytest

from raum.policy.goal_actions import RaumGoalActionAgent
from raum.policy.unified import RaumUnifiedAgent
from raum.ports.realtime_protocol import embodiment_limits, validate_embodiment


def limits(**changes):
    return dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=.5,
                max_yaw_rate_rad_s=math.pi/3, max_pitch_rate_rad_s=math.pi/3,
                body_radius_m=.15, contact_margin_m=.005, **changes)


def owner():
    agent = object.__new__(RaumGoalActionAgent)
    agent.planner = SimpleNamespace(speed=1., yaw_rate=2., pitch_rate=3.)
    calls = []
    class Maps:
        _kwargs = {}
        def set_safety_margin(self, value):
            calls.append(value)
            self._kwargs['safety_margin_m'] = value
    agent.maps = Maps()
    agent._record = lambda row: None
    return agent, calls


def test_hook_installs_rates_and_separate_body_plus_margin_once():
    agent, calls = owner()
    declaration = limits()
    configured = agent.configure_embodiment(declaration)
    assert set(configured) == set(declaration) - {'schema'}
    assert calls == [pytest.approx(.155)]
    assert agent._declared_body_radius_m == .15
    assert agent._declared_contact_margin_m == .005
    assert agent.planner.motion.speed == .5
    assert agent.planner.motion.yaw_rate == agent.planner.motion.pitch_rate == math.pi/3
    assert agent._configured_embodiment == declaration and agent._configured_embodiment is not declaration
    with pytest.raises(RuntimeError, match='one handshake'):
        agent.configure_embodiment(declaration)


DYNAMICS = dict(motion_dynamics_model='jerk_limited_bspline_v2', max_acceleration_m_s2=5., max_jerk_m_s3=10.,
                control_delay_s=.1, max_yaw_acceleration_rad_s2=math.radians(30.),
                max_pitch_acceleration_rad_s2=math.radians(30.), corner_policy='bspline_c2_v1',
                corner_max_deviation_m=.03, corner_max_cut_distance_m=.5, corner_max_deflection_rad=math.radians(60.),
                corner_geometric_budget_fraction=.5)


@pytest.mark.parametrize('model', ['jerk_limited_bspline_v2', 'jerk_limited_bspline_v3'])
def test_declared_dynamics_are_acknowledged_but_never_claimed_as_configured(model):
    """Review fix 6/8: the hook installs no dynamics consumer, so the receipt keeps the group environment_only."""
    from activebench.embodiment_receivers import configure_receiver
    from raum.ports.realtime_protocol import DYNAMICS_FIELDS
    agent, calls = owner()
    plain = limits(min_pitch_rad=-1.5, max_pitch_rad=.4)
    declaration = dict(plain, **dict(DYNAMICS, motion_dynamics_model=model))
    assert set(DYNAMICS) == DYNAMICS_FIELDS and validate_embodiment(dict(declaration))
    result, receipt = configure_receiver(agent, 'raum', declaration, 'native_optional_v1')
    assert result is agent and calls == [pytest.approx(.155)]
    configured = {k for k, v in receipt['fields'].items() if v['status'] == 'configured'}
    assert configured == set(plain) - {'schema'}
    assert {(receipt['fields'][k]['status'], receipt['fields'][k]['consumer']) for k in DYNAMICS_FIELDS} == \
        {('environment_only', 'platform_execution')}
    assert agent._configured_embodiment == declaration      # begin_episode still compares the whole record


def test_real_begin_reuses_setup_and_rejects_changed_or_absent_limits(monkeypatch):
    reached = []
    monkeypatch.setattr(RaumUnifiedAgent, 'begin_episode', lambda self, context: reached.append(context))
    agent, calls = owner()
    declaration = limits()
    agent.configure_embodiment(declaration)
    motion = agent.planner.motion
    context = {'embodiment': dict(declaration)}
    agent.begin_episode(context)
    assert reached == [context] and calls == [pytest.approx(.155)]
    assert agent.planner.motion is motion
    with pytest.raises(ValueError, match='differs'):
        agent.begin_episode({'embodiment': dict(declaration, max_speed_m_s=.6)})
    with pytest.raises(ValueError, match='differs'):
        agent.begin_episode({})
    assert reached == [context]


def test_legacy_begin_only_and_missing_body_preserve_map_default(monkeypatch):
    monkeypatch.setattr(RaumUnifiedAgent, 'begin_episode', lambda self, context: None)
    agent, calls = owner()
    declaration = limits()
    declaration.pop('body_radius_m'); declaration.pop('contact_margin_m')
    agent.begin_episode({'embodiment': declaration})
    assert agent.planner.speed == .5 and not calls
    assert getattr(agent, '_configured_embodiment', None) is None
    other, calls = owner()
    assert set(other.configure_embodiment(declaration)) == set(declaration)-{'schema'}
    assert not calls


@pytest.mark.parametrize('key,value', [('max_speed_m_s',True),('body_radius_m',False),
    ('contact_margin_m',True),('max_yaw_rate_rad_s',0),('max_pitch_rate_rad_s',float('nan')),
    ('body_radius_m',-.1),('contact_margin_m',-.001),('max_speed_m_s',float('inf'))])
def test_invalid_values_fail_before_mutation(key, value):
    agent, calls = owner()
    declaration = dict(limits(), **{key:value})
    with pytest.raises(ValueError):
        agent.configure_embodiment(declaration)
    assert not calls and agent.planner.speed == 1.


def test_schema_unknown_fields_or_margin_without_body_fail():
    for declaration in [dict(limits(),schema='other'),dict(limits(),hidden_geometry=True),
                        {k:v for k,v in limits().items() if k!='body_radius_m'}]:
        with pytest.raises(ValueError):
            validate_embodiment(declaration)
    declaration = dict(limits(),contact_margin_m=0.)
    assert validate_embodiment(declaration) is declaration


def test_prepared_lifecycle_required_and_prepare_reapplies_deferred_begin(monkeypatch):
    agent, _ = owner(); agent.maps = None
    with pytest.raises(RuntimeError,match='prepared'):
        agent.configure_embodiment(limits())
    agent, _ = owner(); agent.begun = True
    with pytest.raises(RuntimeError,match='before episode'):
        agent.configure_embodiment(limits())
    agent, calls = owner()
    agent.embodiment = limits()
    agent._declared_body_radius_m=.15; agent._declared_contact_margin_m=.005
    def prepared(self):
        self.planner=SimpleNamespace(speed=9.,yaw_rate=9.,pitch_rate=9.)
        return 'prepared'
    monkeypatch.setattr(RaumUnifiedAgent,'prepare_planning',prepared)
    assert agent.prepare_planning() == 'prepared'
    assert agent.planner.speed == .5 and calls == [pytest.approx(.155)]


def test_collision_config_fills_body_and_rejects_mismatch_or_invalid_types():
    motion=SimpleNamespace(speed=.5,yaw_rate=1.,pitch_rate=1.,body_radius=None)
    config=dict(body_radius_m=.15,contact_margin_m=.005,proxy_path='metadata-only')
    result=embodiment_limits(motion,collision_config=config)
    assert result['body_radius_m']==.15 and result['contact_margin_m']==.005
    motion.body_radius=.2
    with pytest.raises(ValueError,match='differs'):
        embodiment_limits(motion,collision_config=config)
    motion.body_radius=None; motion.speed=True
    with pytest.raises(ValueError):
        embodiment_limits(motion)


def test_method_receiver_requires_no_platform_import(monkeypatch):
    original=builtins.__import__
    def forbid(name,*args,**kwargs):
        if name=='activebench' or name.startswith('activebench.'):
            raise AssertionError('platform import in method-owned receiver')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',forbid)
    agent, calls=owner()
    agent.configure_embodiment(limits())
    assert calls==[pytest.approx(.155)]
