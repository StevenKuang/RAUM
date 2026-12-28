"""CPU-only real archive/order/RNG witnesses with an injected mapper owner."""
import copy
import random

import numpy as np
import pytest
import torch

from raum.diagnostics.mapper_transactions import Writer, capture_rng_state, restore_rng_state
from raum.diagnostics.replay_mapper import replay, validate_archive, SCHEMA


def state(iteration=0, count=0):
    return dict(map_generation=0, surface_revision=iteration, iteration_count=iteration,
                seeded_source_indices=[7] if iteration else [],
                pose_source_indices=[7] if iteration else [], gaussian_count=count,
                initialized=bool(iteration))


def archive(path, *, malformed=None, online_surface_only=True, gsmapping=False):
    writer = Writer(path)
    rng = capture_rng_state()
    def add(event, **fields):
        writer.append(dict(schema=SCHEMA, event=event, monotonic_s=float(writer.count), **fields), rng)
    add('initial', config=dict(Dynamics=dict(carve_policy='none'), Diagnostics=dict(record_mapper_transactions=True)),
        constructor=dict(image_size=[8,8], skip_render_eval=True, use_gui=False,
                         online_surface_only=online_surface_only, gsmapping=gsmapping), initial_state=state())
    add('begin', token=1 if malformed=='token' else 0, kind='packet', payload={'source':7}, state=state())
    if malformed != 'missing_end': add('end', token=0, kind='packet', state=state(1,1))
    if malformed != 'missing_cutoff': add('cutoff', final_state=state(1,1))
    writer.finish()
    return path


class Backend:
    def __init__(self, config, constructor):
        assert config['Diagnostics']['record_mapper_transactions'] is False
        assert type(constructor['online_surface_only']) is bool
        assert type(constructor['gsmapping']) is bool
        self.config, self.constructor, self.current = config, constructor, state()
        self.draws = None
    def mapper_recording_state(self): return copy.deepcopy(self.current)
    def process_track_data(self, payload):
        assert payload == {'source':7}
        self.draws = (random.random(), float(np.random.random()), float(torch.rand(())))
        self.current = state(1, 2 if self.config['Dynamics']['carve_policy'] != 'none' else 1)
    def rescale(self, scale): raise AssertionError('unexpected rescale')
    def remove_all_gaussians(self): raise AssertionError('unexpected reset')


def test_pair_uses_same_begin_rng_and_only_declared_policy_changes(tmp_path):
    path = archive(tmp_path/'recording')
    control, a = replay(path, 'none', Backend)
    random.seed(999); np.random.seed(999); torch.manual_seed(999)
    treatment, b = replay(path, 'contested_seen_through_v1', Backend)
    assert control.draws == treatment.draws
    assert a['operations'] == b['operations'] == {'packet':1}
    assert a['gaussian_count_differences'] == []
    assert b['gaussian_count_differences']
    assert a['scope'].startswith('Fixed consumed mapper inputs; not bitwise')


@pytest.mark.parametrize('malformed', ['token', 'missing_end', 'missing_cutoff'])
def test_invalid_complete_archive_refused_before_backend_construction(tmp_path, malformed):
    path = archive(tmp_path/'recording', malformed=malformed)
    with pytest.raises(ValueError):
        replay(path, 'none', lambda *a: pytest.fail('must not construct'))


def test_recording_failure_receipt_prevents_replay(tmp_path):
    path = archive(tmp_path/'recording'); (path/'failed.json').write_text('{}')
    with pytest.raises(ValueError, match='failure receipt'): validate_archive(path)


def test_control_count_difference_is_reported_not_hidden(tmp_path):
    class Different(Backend):
        def process_track_data(self, payload):
            super().process_track_data(payload); self.current['gaussian_count']=3
    _, result = replay(archive(tmp_path/'recording'), 'none', Different)
    assert result['gaussian_count_differences'][0]['replayed']==3


def test_native_inventory_mismatch_or_exception_is_never_bypassed(tmp_path):
    class BadInventory(Backend):
        def process_track_data(self, payload):
            super().process_track_data(payload); self.current['pose_source_indices']=[]
    path=archive(tmp_path/'recording')
    with pytest.raises(ValueError, match='pose_source_indices'): replay(path,'none',BadInventory)
    class NativeFailure(Backend):
        def process_track_data(self, payload): raise RuntimeError('native operation failed')
    with pytest.raises(RuntimeError, match='native operation failed'): replay(path,'none',NativeFailure)


def test_only_begin_rng_is_restored(tmp_path):
    calls=[]
    def restore(value): calls.append(value); restore_rng_state(value)
    replay(archive(tmp_path/'recording'),'none',Backend,rng_restore=restore)
    assert len(calls)==1


def test_rescale_and_reset_dispatch_in_recorded_order(tmp_path):
    path=tmp_path/'controls'; writer=Writer(path); rng=capture_rng_state()
    def add(event, **fields):
        writer.append(dict(schema=SCHEMA,event=event,monotonic_s=float(writer.count),**fields),rng)
    add('initial',config={},constructor=dict(image_size=[8,8],skip_render_eval=True,use_gui=False,online_surface_only=True,gsmapping=False),initial_state=state())
    first=state(); first['map_generation']=1
    final=state(); final['map_generation']=2
    add('begin',token=0,kind='rescale',payload={'scale':2.},state=state())
    add('end',token=0,kind='rescale',state=first)
    add('begin',token=1,kind='reset',payload={},state=first)
    add('end',token=1,kind='reset',state=final)
    add('cutoff',final_state=final);writer.finish()
    class Controls(Backend):
        def __init__(self,*args): super().__init__(*args);self.calls=[]
        def rescale(self,scale):self.calls.append(('rescale',scale));self.current['map_generation']+=1
        def remove_all_gaussians(self):self.calls.append(('reset',));self.current['map_generation']+=1
    backend,result=replay(path,'none',Controls)
    assert backend.calls==[('rescale',2.),('reset',)]
    assert result['operations']=={'rescale':1,'reset':1}


@pytest.mark.parametrize('owner,mapping', [(True, False), (False, True)])
def test_recorded_owner_flags_reach_factory_without_defaulting(tmp_path, owner, mapping):
    path=archive(tmp_path/'recording',online_surface_only=owner,gsmapping=mapping)
    backend,_=replay(path,'none',Backend)
    assert backend.constructor['online_surface_only'] is owner
    assert backend.constructor['gsmapping'] is mapping


def test_nonboolean_recorded_owner_flag_refused(tmp_path):
    path=archive(tmp_path/'recording',online_surface_only=1)
    with pytest.raises(ValueError,match='strict Booleans'):
        replay(path,'none',lambda *a:pytest.fail('must not construct'))


def test_renderer_export_preserves_raw_sh_and_wxyz():
    from types import SimpleNamespace
    from raum.diagnostics.replay_mapper import export_arrays
    dc=torch.tensor([[[-4.,2.,8.]]]); rest=torch.tensor([[[2.,-3.,5.]]])
    model=SimpleNamespace(get_xyz=torch.zeros(1,3),get_scaling=torch.ones(1,3),
        get_rotation=torch.tensor([[1.,0.,0.,0.]]),get_opacity=torch.tensor([[.7]]),
        _features_dc=dc,_features_rest=rest,active_sh_degree=1)
    arrays=export_arrays(model)
    assert np.array_equal(arrays['sh0'],dc.numpy())
    assert np.array_equal(arrays['sh_rest'],rest.numpy())
    assert np.array_equal(arrays['quats_wxyz'],[[1.,0.,0.,0.]])
    assert arrays['opacities'].shape==(1,)
    assert arrays['colors'].min()==0 and arrays['colors'].max()==1
    dc.fill_(0)
    assert arrays['sh0'][0,0,0]==-4.  # independent export copy
    model.get_xyz=torch.full((1,3),float('nan'))
    with pytest.raises(FloatingPointError):export_arrays(model)
