"""Real frontend AST arguments and completed-proof JDSA policy, CPU only."""
import ast
import copy
import importlib.util
from pathlib import Path
import sys

import pytest
from test_terminal_conditioning import fixture, pm, ns

NEW='completed_no_jdsa_v1'


def config(policy=NEW):
    return {'Tracking':dict(post_metric_backend_policy='completed_full_v1',
        post_metric_mono_refinement_policy=policy,
        motion_filter={'post_metric_temporal_policy':'post_metric_completed_1s_v1'})}


@pytest.mark.parametrize('invalid',[True,False,None,1,'off',''])
def test_invalid_policy_and_missing_schedule_fail_closed(invalid):
    with pytest.raises(ValueError,match='mono refinement policy'):pm.validate_config(config(invalid))
    with pytest.raises(ValueError,match='requires completed'):
        pm.validate_config({'Tracking':{'post_metric_mono_refinement_policy':NEW}})


def test_default_settings_external_receipts_have_no_new_policy_fields():
    assert pm.validate_config({'Tracking':{}}) is None
    default=config();del default['Tracking']['post_metric_mono_refinement_policy']
    assert pm.validate_config(default).mono_refinement_policy=='legacy_v1'
    frontend,video,calls,events=fixture(policy='completed_full_v1')
    frontend._Frontend__update(False);report=pm.finish_track(video)
    assert [c['use_mono'] for c in calls]==[False,False,True,True,False,True]
    assert not any(k.startswith('mono_refinement') for k in report)
    assert all('requested_use_mono' not in r for r in report['regular_updates'])


@pytest.mark.parametrize('options,expected,suppressed',[
    ({},[False]*6,3),
    ({'cull':True},[False]*4,2),
    ({'policy':'completed_balanced_v1'},[False]*3,2),
    ({'active':False},[False,False,True,True,False,False],0),
    ({'previous_proof':False},[False,False,True,True,False,False],0),
    ({'active':False,'visual':True},[False,False,False,False,True,True,True,True,False,False],0),
])
def test_actual_frontend_suppresses_only_active_regular_requests_keeps_schedule(options,expected,suppressed):
    base=dict(policy='completed_full_v1',**options) if 'policy' not in options else options
    frontend,video,calls,events=fixture(mono_policy=NEW,**base)
    frontend._Frontend__update(False);report=pm.finish_track(video)
    assert [c['use_mono'] for c in calls]==expected
    assert report['mono_refinement_policy']==NEW
    assert report['mono_refinement_suppressed_calls']==suppressed
    assert report['regular_inertial_ba_steps_delta']==2*sum(c['inertial'] for c in calls)
    assert report['effective_phase_indices']==({'first':[0,2],'second':[0]} if base['policy']=='completed_balanced_v1' else {'first':[0,1,2,3],'second':[0,1]})
    for row in report['regular_updates']:
        assert row['mono_refinement_active']==report['active']
        if not report['active']:assert row['use_mono']==row['requested_use_mono']
    if report['active']:
        assert all(not c['use_mono'] for c in calls)
        assert report['previous_completed_proof']['finite_state_status'] is True


def test_native_call_modes_and_ba_deltas_unchanged_against_legacy(monkeypatch):
    monkeypatch.setattr(ns['time'],'monotonic',lambda:123.)
    outputs=[]
    for policy in ('legacy_v1',NEW):
        frontend,video,calls,events=fixture(policy='completed_full_v1',mono_policy=policy)
        frontend._Frontend__update(False);report=pm.finish_track(video)
        outputs.append((calls,report))
    assert len(outputs[0][0])==len(outputs[1][0])==6
    for old,new in zip(outputs[0][0],outputs[1][0]):
        assert {k:v for k,v in old.items() if k!='use_mono'}=={k:v for k,v in new.items() if k!='use_mono'}
    for key in ('effective_phase_indices','inertial_ba_steps_delta','regular_inertial_ba_steps_delta','frontend_deleted_penultimate','keyframe_seed','depth_step_regularization','initializer_paths'):
        assert outputs[0][1][key]==outputs[1][1][key]


def test_no_entry_preserves_requested_flags_and_rejects_nonboolean():
    from types import SimpleNamespace
    video=SimpleNamespace()
    assert pm.regular_use_mono(video,True) is True and pm.regular_use_mono(video,False) is False
    with pytest.raises(ValueError):pm.regular_use_mono(video,1)
