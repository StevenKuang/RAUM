"""Actual keyframe-cull Python ownership; no solver or CUDA equivalence claim."""
import ast
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[2]/'native/estimator/factor_graph.py'
TREE = ast.parse(SOURCE.read_text())
OWNER = next(n for n in TREE.body if isinstance(n,ast.ClassDef) and n.name=='FactorGraph')
METHOD = next(n for n in OWNER.body if isinstance(n,ast.FunctionDef) and n.name=='rm_keyframe')
METHOD.decorator_list = []
NS = {'torch':torch}
exec(compile(ast.Module(body=[METHOD],type_ignores=[]),str(SOURCE),'exec'),NS)
FIELDS = ('tstamp','images','poses','disps','disps_up','disps_prior','intrinsics','normals','nets','inps','fmaps')


class Video:
    def __init__(self):
        self.lock=threading.Lock()
        self.kf_source_indices=[101,202]
        self.dscales=torch.tensor([2.,7.],dtype=torch.float64)
        for index,name in enumerate(FIELDS):
            dtype=torch.uint8 if name=='images' else torch.float64
            setattr(self,name,torch.tensor([[index+1,index+2],[index+11,index+12]],dtype=dtype))
        self.dynamics=None
        self.calls=[]

    def get_lock(self): return self.lock

    def rm_and_reintegrate(self,index):
        # The IMU/source-bookkeeping boundary is isolated; no preintegration is claimed.
        assert self.lock.locked()
        self.calls.append(index)
        self.kf_source_indices[index]=self.kf_source_indices[index+1]
        self.kf_source_indices.pop(index+1)


def graph(policy):
    owner=SimpleNamespace(video=Video(),prior_state_policy=policy)
    for name in ('ii','jj','ii_inac','jj_inac'):
        setattr(owner,name,torch.empty(0,dtype=torch.long))
    owner.removed=[]
    owner.rm_factors=lambda mask,store: owner.removed.append((mask.clone(),store))
    owner.rm_keyframe=NS['rm_keyframe'].__get__(owner)
    return owner


@pytest.mark.parametrize('policy,expected',[('legacy_v1',2.),('source_owned_v1',7.)])
def test_penultimate_replacement_keeps_declared_source_scale_policy(policy,expected):
    owner=graph(policy);video=owner.video
    donors={name:getattr(video,name)[1].clone() for name in FIELDS}
    dtypes={name:getattr(video,name).dtype for name in FIELDS}
    owner.rm_keyframe(0)
    assert video.kf_source_indices==[202]
    assert video.dscales[0].item()==expected and video.dscales.dtype==torch.float64
    for name in FIELDS:
        assert torch.equal(getattr(video,name)[0],donors[name])
        assert getattr(video,name).dtype==dtypes[name]
    assert video.calls==[0] and owner.removed[0][0].numel()==0 and owner.removed[0][1] is False


def test_other_shifted_operands_are_identical_between_policies():
    legacy,owned=graph('legacy_v1'),graph('source_owned_v1')
    legacy.rm_keyframe(0);owned.rm_keyframe(0)
    for name in FIELDS:
        assert torch.equal(getattr(legacy.video,name),getattr(owned.video,name))
    assert legacy.video.kf_source_indices==owned.video.kf_source_indices


def test_consecutive_new_source_replacement_does_not_reuse_old_scale():
    owner=graph('source_owned_v1');owner.rm_keyframe(0)
    owner.video.kf_source_indices.append(303)
    owner.video.dscales[1]=11.
    for name in FIELDS:
        getattr(owner.video,name)[1].fill_(33)
    owner.rm_keyframe(0)
    assert owner.video.kf_source_indices==[303]
    assert owner.video.dscales.tolist()==[11.,11.]
    assert owner.video.calls==[0,0]
    assert all(torch.all(getattr(owner.video,name)[0]==33) for name in FIELDS)


def test_actual_constructor_prefix_rejects_unsupported_policy():
    constructor=next(n for n in OWNER.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    # Execute the real policy initialization/check, stopping before device/native allocation.
    prefix=constructor.body[:3]
    assert isinstance(prefix[-1],ast.If)
    function=ast.FunctionDef(name='policy_prefix',args=constructor.args,body=prefix,
                            decorator_list=[],returns=None,type_comment=None)
    tree=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    namespace={};exec(compile(tree,str(SOURCE),'exec'),namespace)
    video=SimpleNamespace(config={'Tracking':{'frontend':{'prior_state_policy':'unknown'}}})
    with pytest.raises(ValueError,match='prior_state_policy'):
        namespace['policy_prefix'](SimpleNamespace(),video,None)
