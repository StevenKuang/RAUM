"""CPU contracts executing native Python methods without importing CUDA modules."""
import ast
import copy
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / 'native/estimator'


@pytest.fixture(autouse=True)
def maintained_cpu_publication_helpers(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent))


def methods(file, cls, names, globals):
    tree = ast.parse((ROOT/file).read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    body = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(globals)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ROOT/file), 'exec'), namespace)
    return SimpleNamespace(**{n.name: namespace[n.name] for n in body})


def quatmul(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return torch.cat((aw*bv+bw*av+torch.cross(av, bv, dim=-1), aw*bw-(av*bv).sum(-1, keepdim=True)), -1)


class SO3:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return SO3(self.data[index])

    def __mul__(self, other):
        if isinstance(other, SO3):
            return SO3(quatmul(self.data, other.data))
        q = self.data[..., :3]
        uv = torch.cross(q, other, dim=-1)
        return other+2*(self.data[..., 3:]*uv+torch.cross(q, uv, dim=-1))


class SE3:
    def __init__(self, data):
        self.data = data

    def to(self, device):
        return SE3(self.data.to(device))

    def inv(self):
        q = self.data[..., 3:].clone()
        q[..., :3] *= -1
        return SE3(torch.cat((SO3(q)*(-self.data[..., :3]), q), -1))

    def __mul__(self, other):
        return SE3(torch.cat((self.data[..., :3]+SO3(self.data[..., 3:])*other.data[..., :3],
                              quatmul(self.data[..., 3:], other.data[..., 3:])), -1))

    def matrix(self):
        result = torch.eye(4).repeat(len(self.data), 1, 1)
        basis = torch.eye(3)
        for j in range(3):
            result[:, :3, j] = SO3(self.data[:, 3:])*basis[j].expand(len(self.data), -1)
        result[:, :3, 3] = self.data[:, :3]
        return result


helper_ns = {}
exec((ROOT/'util/gaussian_pose_updates.py').read_text(), helper_ns)


class KeyframeView:
    @staticmethod
    def from_estimate(*args, **kwargs):
        return SimpleNamespace(uid=args[4], depth=args[1].clone(), T=args[3][:3,3].clone(),
                               source_translation=args[3][:3,3].clone(), depth_gpu=None, static_weight=None,
                               image=args[0].clone(), normal=args[2].clone())


native = methods('gs_backend.py', 'GSBackEnd',
    {'_apply_pose_updates', '_reconcile_surface', '_process_shared_surface',
     'surface_snapshot', 'process_track_data', 'rescale', 'add_next_kf',
     '_record_mapper_operation', 'mapper_recording_state'},
    dict(torch=torch, np=np, copy=copy, time=time, SE3=SE3, SO3=SO3, KeyframeView=KeyframeView,
         gaussian_keyframe_indices=helper_ns['gaussian_keyframe_indices']))
dispatch = methods('estimator.py', 'Estimator', {'call_gs', '_online_surface_state'}, dict(torch=torch, np=np, time=time))
call = dispatch.call_gs


class Model:
    def __init__(self):
        self._xyz = torch.tensor([[1., 0., 1.], [0., 1., 2.]])
        self._scaling = torch.zeros(2, 3)
        self._rotation = torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1)
        self._features_dc = torch.zeros(2, 1, 3)
        self.unique_kfIDs = torch.tensor([10, 20])
        self.get_opacity = torch.full((2, 1), .5)

    get_xyz = property(lambda s: s._xyz)
    get_scaling = property(lambda s: s._scaling.exp())
    get_rotation = property(lambda s: torch.nn.functional.normalize(s._rotation, dim=-1))
    scaling_inverse_activation = staticmethod(torch.log)

    def prune_points(self, mask):
        for key in ('_xyz', '_scaling', '_rotation', '_features_dc', 'unique_kfIDs', 'get_opacity'):
            setattr(self, key, getattr(self, key)[~mask])

    def rescale(self, scale):
        self._xyz *= scale
        self._scaling += np.log(scale)


def poses(n=2):
    result = torch.zeros(n, 7)
    result[:, 6] = 1
    return result


def backend():
    owner = SimpleNamespace(gaussians=Model(), shared_surface=True, _map_generation=0,
        _surface_revision=0, _surface_metadata=None, _surface_seeded={10, 20},
        _surface_poses={10: poses()[0], 20: poses()[1]}, viewpoints={},
        initialized=True, iteration_count=0, online_iterations=2, max_views=4,
        projection_matrix=torch.eye(4), K=[1, 1, 0, 0, 2, 2],
        camera_cache=SimpleNamespace(clear=lambda: None), _gaussian_lock=threading.Lock())
    for key, func in vars(native).items():
        setattr(owner, key, func.__get__(owner))
    owner.training = []
    owner.map = lambda window, iters, **kw: owner.training.append((window, iters, kw))
    owner.add_next_kf = lambda *a, **kw: pytest.fail('Existing source must not be seeded twice')
    return owner


def packet(**kwargs):
    return dict(tstamp=torch.tensor([10., 20.]), poses=poses(), intrinsics=torch.ones(2,4), viz_idx=torch.arange(2),
        images=torch.zeros(2, 3, 2, 2), depths=torch.ones(2, 2, 2), normals=torch.zeros(2, 3, 2, 2),
        seed_source_indices=[], source_ids=['rgb-10', 'rgb-20'], source_times_s=[1., 2.],
        depth_valid_pixel_counts=[4,4], depth_unknown_pixel_counts=[0,0],
        native_context={'native_revision': 8}, frontend_dirty=False, **kwargs)


def test_accumulated_pose_rotation_applied_once_even_without_observations():
    owner = backend()
    data = packet()
    # Source 10 w2c turns 90 degrees and moves one unit in x.
    data['poses'][0] = torch.tensor([1., 0., 0., 0., 0., 2**-.5, 2**-.5])
    owner.process_track_data(data)
    assert torch.allclose(owner.gaussians.get_xyz[0], torch.tensor([0., 0., 1.]), atol=1e-6)
    assert torch.allclose(owner.gaussians.get_rotation[0], torch.tensor([2**-.5, 0., 0., -2**-.5]), atol=1e-6)
    first = owner.gaussians.get_xyz.clone()
    owner.process_track_data(data)
    assert torch.allclose(first, owner.gaussians.get_xyz, atol=1e-6)
    assert not owner.training and owner._surface_revision == 2


def test_removed_source_is_pruned_without_substituting_a_slot():
    owner = backend()
    assert owner._reconcile_surface(torch.tensor([20]), poses(1)) == 1
    assert owner.gaussians.unique_kfIDs.tolist() == [20]
    assert owner.gaussians.get_xyz.tolist() == [[0., 1., 2.]]
    assert owner._surface_seeded == {20} and list(owner._surface_poses) == [20]


def test_missing_last_applied_birth_pose_fails_closed():
    owner = backend(); owner._surface_poses.pop(10)
    with pytest.raises(ValueError, match='no last-applied pose'):
        owner._reconcile_surface(torch.tensor([10, 20]), poses())


def test_seed_only_new_eligible_sources_then_reuse_supervision():
    owner = backend(); owner._surface_seeded.remove(20)
    seeded = []
    def seed(source, view, **kw):
        seeded.append(source)
        return 3
    owner.add_next_kf = seed
    data = packet(); data['seed_source_indices'] = [20]
    owner.process_track_data(data)
    assert owner._surface_metadata['seed_count']==3 and owner._surface_metadata['empty_seed_sources']==[]
    owner.process_track_data(data)
    assert seeded == [20] and list(owner.viewpoints) == [10, 20]
    assert owner._surface_metadata['seed_count']==0


def test_empty_source_not_seeded_or_trained_and_can_retry_later():
    owner=backend(); owner._surface_seeded.remove(20)
    owner.gaussians.unique_kfIDs[:]=10  # Retained source20 has never created a Gaussian.
    counts=iter([0,2]); attempted=[]
    def seed(source,view,**kwargs):
        attempted.append(source)
        return next(counts)
    owner.add_next_kf=seed
    data=packet(); data.update(seed_source_indices=[20],frontend_dirty=True)
    owner.process_track_data(data)
    assert owner._surface_seeded=={10} and owner.current_window==[10]
    assert owner._surface_metadata['seed_count']==0
    assert owner._surface_metadata['empty_seed_sources']==[20]
    owner.process_track_data(data)
    assert owner._surface_seeded=={10,20} and owner.current_window==[10,20]
    assert owner._surface_metadata['seed_count']==2
    assert owner._surface_metadata['empty_seed_sources']==[]
    owner.process_track_data(data)
    assert attempted==[20,20]  # Successful seed is never repeated.


def test_completely_pruned_surface_reseeds_only_eligible_source_then_once():
    owner=backend(); model=owner.gaussians
    model.prune_points(torch.ones(len(model.get_xyz),dtype=torch.bool))
    assert owner._surface_seeded=={10,20} and not len(model.get_xyz)
    sequence=methods('gaussian/scene/gaussian_model.py','GaussianModel',{'extend_from_pcd_seq'},dict())
    model.create_pcd_from_image=lambda *a,**k:tuple(torch.ones(1,3) for _ in range(6))
    appended=[]
    def append(xyz,features,scales,rotations,opacities,source):
        appended.append(source)
        model._xyz=xyz.clone(); model._scaling=torch.zeros(1,3)
        model._rotation=torch.tensor([[1.,0.,0.,0.]])
        model._features_dc=torch.zeros(1,1,3); model.get_opacity=torch.full((1,1),.5)
        model.unique_kfIDs=torch.tensor([source])
    model.extend_from_pcd=append
    model.extend_from_pcd_seq=sequence.extend_from_pcd_seq.__get__(model)
    owner.config={}
    owner.add_next_kf=native.add_next_kf.__get__(owner)
    data=packet(); data['seed_source_indices']=[20]
    owner.process_track_data(data)
    assert appended==[20] and len(model.get_xyz)==1
    assert owner._surface_seeded=={20} and owner.current_window==[20]
    assert owner._surface_metadata['seed_count']==1
    owner.process_track_data(data)
    assert appended==[20] and owner._surface_metadata['seed_count']==0


def test_actual_map_stops_empty_surface_before_render_step_or_counter():
    def forbidden(*args,**kwargs): pytest.fail('Empty shared surface entered render or optimizer')
    mapping=methods('gs_backend.py','GSBackEnd',{'map'},dict(torch=torch,render=forbidden))
    owner=backend(); model=owner.gaussians
    model.prune_points(torch.ones(len(model.get_xyz),dtype=torch.bool))
    model.optimizer=SimpleNamespace(step=forbidden,zero_grad=forbidden)
    owner.iteration_count=17; owner.viewpoints={10:SimpleNamespace()}
    mapping.map(owner,[10],iters=2,include_global=False)
    assert owner.iteration_count==17 and not len(model.get_xyz)
    assert torch.isfinite(model._scaling).all()


def test_all_weight_filtered_seed_returns_zero_without_touching_existing_map():
    calls=[]
    model=Model(); before=model.get_xyz.clone()
    model.optimizer=SimpleNamespace(state={'unchanged':torch.tensor([7.])})
    original_optimizer=model.optimizer
    model.extend_from_pcd_seq=lambda *a,**kw:calls.append(kw) or 7
    owner=SimpleNamespace(gaussians=model,config={'Dynamics':{'seed_threshold':.5}})
    depth=np.array([[1.,2.],[3.,4.]],np.float32); original=depth.copy()
    view=SimpleNamespace(static_weight=torch.zeros(2,2))
    assert native.add_next_kf(owner,20,view,depth_map=depth)==0
    assert not calls and torch.equal(model.get_xyz,before) and model.optimizer is original_optimizer
    assert np.array_equal(depth,original)
    view.static_weight=torch.tensor([[.49,.5],[1.,0.]])
    assert native.add_next_kf(owner,20,view,depth_map=depth)==7
    assert np.array_equal(calls[0]['depthmap'],[[0.,2.],[3.,0.]])
    assert np.array_equal(depth,original)


@pytest.mark.parametrize('points_before_downsample',[0,1])
def test_actual_create_method_skips_cuda_when_open3d_output_is_empty(points_before_downsample):
    sampled=[]
    class Cloud:
        points=np.zeros((points_before_downsample,3)); colors=np.zeros((points_before_downsample,3))
        def random_down_sample(self,fraction):
            sampled.append(fraction)
            return SimpleNamespace(points=np.empty((0,3)),colors=np.empty((0,3)))
    o3d=SimpleNamespace(geometry=SimpleNamespace(
        RGBDImage=SimpleNamespace(create_from_color_and_depth=lambda *a,**k:object()),
        PointCloud=SimpleNamespace(create_from_rgbd_image=lambda *a,**k:Cloud())),
        camera=SimpleNamespace(PinholeCameraIntrinsic=lambda *a:object()))
    class ForbiddenCuda:
        def __getattr__(self,name): pytest.fail('Empty point cloud reached a tensor/CUDA operation: '+name)
    code=methods('gaussian/scene/gaussian_model.py','GaussianModel',{'create_pcd_from_image_and_depth'},
        dict(np=np,o3d=o3d,torch=ForbiddenCuda(),BasicPointCloud=SimpleNamespace,
             getWorld2View2=lambda *a:torch.eye(4)))
    owner=SimpleNamespace(config={'Dataset':{'pcd_downsample':32,'point_size':.05}},ply_input=None)
    camera=SimpleNamespace(R=None,T=None,image_width=32,image_height=32,fx=32.,fy=32.,cx=15.5,cy=15.5)
    assert code.create_pcd_from_image_and_depth(owner,camera,object(),object()) is None
    assert sampled==[1/32] and owner.ply_input.points.shape==(0,3)


@pytest.mark.parametrize('empty',[True,False])
def test_extend_sequence_zero_is_optimizer_noop_and_success_returns_added_count(empty):
    code=methods('gaussian/scene/gaussian_model.py','GaussianModel',{'extend_from_pcd_seq'},dict())
    model=Model(); original=model.get_xyz.clone()
    model.optimizer=SimpleNamespace(state={'momentum':torch.tensor([2.])})
    optimizer=model.optimizer; state=optimizer.state['momentum'].clone(); extended=[]
    values=tuple(torch.ones(3,3) for _ in range(6))
    model.create_pcd_from_image=lambda *a,**kw:None if empty else values
    model.extend_from_pcd=lambda *args:extended.append(args)
    assert code.extend_from_pcd_seq(model,object(),kf_id=20,depthmap=np.ones((2,2)))==(0 if empty else 3)
    assert model.optimizer is optimizer and torch.equal(optimizer.state['momentum'],state)
    assert torch.equal(model.get_xyz,original)
    if empty:
        assert not extended
    else:
        assert len(extended)==1 and all(a is b for a,b in zip(extended[0][:-1],values[:-1]))
        assert extended[0][-1]==20


def test_immature_newest_is_reconciled_but_excluded_from_training():
    owner = backend(); data = packet()
    data.update(tstamp=torch.tensor([10.,20.,30.]), poses=poses(3), intrinsics=torch.ones(3,4), viz_idx=torch.arange(3),
        images=torch.zeros(3,3,2,2), depths=torch.ones(3,2,2), normals=torch.zeros(3,3,2,2),
        source_ids=['rgb-10','rgb-20','rgb-30'], source_times_s=[1.,2.,3.],
        depth_valid_pixel_counts=[4,4,4], depth_unknown_pixel_counts=[0,0,0], frontend_dirty=True)
    owner.process_track_data(data)
    assert list(owner._surface_poses)==[10,20,30] and list(owner.viewpoints)==[10,20,30]
    assert owner.current_window==[10,20] and owner.training[0][0]==[10,20]
    assert owner._surface_metadata['training_source_indices']==[10,20]


def test_rescale_changes_pose_reference_without_applying_it_twice(monkeypatch):
    # Exercise the real rescale path with CPU tensors; observe its synchronization
    # boundary without initializing CUDA in this CPU-only contract fixture.
    synchronizations = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronizations.append(True))
    owner = backend()
    data = packet(); data['poses'][0, 0] = 1
    owner.process_track_data(data)
    owner.rescale(2.)
    assert synchronizations == [True]
    expected = owner.gaussians.get_xyz.clone()
    data['poses'][:, :3] *= 2
    owner.process_track_data(data)
    assert torch.allclose(owner.gaussians.get_xyz, expected)
    assert owner._map_generation == 1 and owner._surface_revision == 3


def test_budget_and_immutable_activated_snapshot():
    owner = backend()
    data = packet(); data['frontend_dirty'] = True
    owner.process_track_data(data)
    assert owner.training == [([10, 20], 2, {'include_global': False, 'max_viewpoints': 4})]
    snap = owner.surface_snapshot(native_context={'native_revision': 9})
    assert snap['metadata']['native_context'] == {'native_revision': 9}
    assert snap['metadata']['source_ids'] == ['rgb-10', 'rgb-20']
    assert snap['metadata']['surface_revision'] == 1
    assert snap['arrays']['scales'].tolist() == [[1., 1., 1.]]*2
    assert np.all(snap['arrays']['colors'] == .5)
    owner.gaussians._xyz.add_(10)
    data['native_context']['native_revision'] = 99
    assert snap['arrays']['centers'][0, 0] == 1.
    assert not snap['arrays']['centers'].flags.writeable
    assert snap['metadata']['native_context']['native_revision'] == 9


def test_stale_generation_rejected_and_empty_surface_not_exported():
    owner = backend()
    owner.process_track_data(packet(map_generation=1))
    assert owner._surface_revision == 0
    with pytest.raises(RuntimeError, match='No completed'):
        owner.surface_snapshot()


def tracker(shared=True, metric=True, inertial=1):
    received = []
    video = SimpleNamespace(IMU_initialized=metric, solver_stats={'visual_ba_steps': 3, 'inertial_ba_steps': inertial},
        counter=SimpleNamespace(value=2), poses=poses(), kf_source_indices={0:10, 1:20},
        tstamp=torch.tensor([10., 20.]), kf_stamps={0:1., 1:2.}, dynamics=None,
        images=torch.zeros(2, 3, 2, 2), normals=torch.zeros(2, 3, 2, 2),
        disps_up=torch.ones(2, 2, 2), intrinsics=torch.ones(2, 4))
    owner = SimpleNamespace(gsmapping=True, shared_surface=shared, video=video,
        _surface_ba_steps=None, surface_context={'native_revision': 3},
        surface_source_lookup={10:{'source_id':'rgb-10'},20:{'source_id':'rgb-20'}},
        gs=SimpleNamespace(live_preview=False, _map_generation=0, process_track_data=received.append),
        config={}, _gs_error=None, _gs_parallel=False, args=SimpleNamespace(imagedir='sensor'))
    owner._online_surface_state = dispatch._online_surface_state.__get__(owner)
    return owner, received


@pytest.mark.parametrize('metric,inertial', [(False,0), (True,0)])
def test_actual_inertial_ba_gate_sends_no_mapping_packet(metric,inertial):
    owner, received = tracker(metric=metric, inertial=inertial)
    call(owner, torch.tensor([], dtype=torch.long))
    assert not received


def test_empty_observation_transaction_carries_full_inventory_and_context():
    owner, received = tracker()
    call(owner, torch.tensor([], dtype=torch.long))
    assert received[0]['tstamp'].tolist() == [10, 20]
    assert received[0]['seed_source_indices'] == []
    assert received[0]['source_times_s'] == [1., 2.]
    assert received[0]['native_context'] == {'native_revision': 3}
    call(owner, torch.tensor([], dtype=torch.long))
    assert not received[1]['frontend_dirty']


def test_legacy_packet_remains_selected_observations_only():
    owner, received = tracker(shared=False, metric=False, inertial=0)
    call(owner, torch.tensor([1]))
    assert received[0]['tstamp'].tolist() == [20]
    assert 'seed_source_indices' not in received[0]
    # Legacy hard-coded 10/20 and native init budget are deliberately untouched.
    tree = ast.parse((ROOT/'gs_backend.py').read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GSBackEnd')
    legacy = ast.unparse(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_process_track_data_impl'))
    assert 'iters=20' in legacy and 'iters=10' in legacy and 'self.init_itr_num // len(self.current_window)' in legacy


def test_nonrigid_pgba_scale_fails_closed():
    owner, received = tracker()
    with pytest.raises(ValueError, match='non-rigid PGBA'):
        call(owner, torch.tensor([0]), dscale=torch.tensor([2.,1.]))
    assert not received


def test_real_packet_unknown_zero_excluded_from_native_depth_loss():
    owner, received = tracker()
    owner.video.disps_up[0] = torch.tensor([[0.,.5],[1.,0.]])
    call(owner,torch.tensor([0]))
    packet = received[0]
    assert packet['depths'][0].tolist()==[[0.,2.],[1.,0.]]
    assert packet['depth_valid_pixel_counts']==[2,4]
    assert packet['depth_unknown_pixel_counts']==[2,0]
    tree = ast.parse((ROOT/'util/mapping_loss.py').read_text())
    loss = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Assign))
            and getattr(n, 'name', None) in (None, 'rgbd_mapping_loss', '_view_targets')]
    namespace = dict(torch=torch,dynamic_mapping_weight=lambda view:None)
    exec(compile(ast.Module(body=loss,type_ignores=[]),'native_mapping_loss','exec'),namespace)
    render_depth = torch.tensor([[[99.,3.],[2.,88.]]],requires_grad=True)
    rgb = torch.zeros(3,2,2)
    view = SimpleNamespace(original_image_gpu=rgb,depth_gpu=packet['depths'][0][None])
    result = namespace['rgbd_mapping_loss'](
        {'Training':{'alpha':0.,'rgb_boundary_threshold':0.}},rgb,render_depth,view)
    result.backward()
    assert torch.isfinite(result) and result.item()>0
    assert render_depth.grad[0,0,0]==0 and render_depth.grad[0,1,1]==0
    assert render_depth.grad[0,0,1]!=0 and render_depth.grad[0,1,0]!=0


@pytest.mark.parametrize('invalid',[float('nan'),float('inf'),-.01])
def test_invalid_shared_disparity_rejected_before_mapping(invalid):
    owner, received = tracker(); owner.video.disps_up[0,0,0]=invalid
    with pytest.raises(FloatingPointError,match='native disparity'):
        call(owner,torch.tensor([0]))
    assert not received


def test_constructor_opt_in_and_budget_validation_without_cuda_initialization():
    tree = ast.parse((ROOT/'gs_backend.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='GSBackEnd')
    init = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=='__init__'))
    # Execute the actual configuration prefix; stop before native model allocation.
    stop = next(i for i,n in enumerate(init.body) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Attribute) and t.attr=='args' for t in n.targets))
    init.body = init.body[1:stop+1]  # mp.Process.__init__ is irrelevant to this contract.
    namespace = {}
    exec(compile(ast.Module(body=[init], type_ignores=[]), str(ROOT/'gs_backend.py'), 'exec'), namespace)
    validator = methods('gs_backend.py', 'GSBackEnd', {'validate_online_surface_owner'}, {}).validate_online_surface_owner
    owner = SimpleNamespace(validate_online_surface_owner=validator)
    namespace['__init__'](owner, {}, None, None)
    assert owner.shared_surface is False and (owner.online_iterations, owner.max_views)==(2,4)
    for settings in ({'shared_surface':1}, {'shared_surface':True,'online_iterations':0},
                     {'shared_surface':True,'max_views':False}):
        with pytest.raises(ValueError):
            namespace['__init__'](owner, {'Mapping':settings}, None, None)


def history_tracker(online=True, seeded=None):
    owner, received = tracker()
    ids = [10, 91, 20, 4, 65, 8, 47, 3, 99]
    n = len(ids)
    video = owner.video
    video.counter.value = n
    video.poses = poses(n)
    video.poses[:, 0] = 1 + torch.arange(n) / 10
    video.tstamp = torch.tensor(ids, dtype=torch.float)
    video.kf_source_indices = dict(enumerate(ids))
    video.kf_stamps = {k: k / 10 for k in range(n)}
    video.images = torch.arange(n, dtype=torch.float)[:, None, None, None].expand(n, 3, 2, 2).clone()
    video.normals = video.images + .5
    video.disps_up = torch.arange(1, n+1, dtype=torch.float)[:, None, None].expand(n, 2, 2).clone()
    video.intrinsics = torch.ones(n, 4)
    video.ht = video.wd = 2
    weights = torch.arange(n, dtype=torch.float)[:, None, None].expand(n, 2, 2).clone() / n
    calls = []
    def get_weights(indices, **kwargs):
        calls.append(indices.tolist())
        return weights[indices]
    video.dynamics = SimpleNamespace(weights=get_weights)
    owner.surface_source_lookup = {source: {'source_id': f'rgb-{source}'} for source in ids}
    owner.online_surface_only = online
    owner.gs._surface_seeded = set(ids[:6] if seeded is None else seeded)
    owner.gs.max_views = 4
    owner.weight_calls = calls
    return owner, received, ids


def apply_history_packet(data, online, seeded, counts=None, empty=False):
    owner = backend()
    owner.online_surface_only = online
    owner._surface_seeded = set(seeded)
    owner._surface_poses = {source: poses(1)[0] for source in data['tstamp'].long().tolist()}
    if empty:
        owner.gaussians.prune_points(torch.ones(len(owner.gaussians.get_xyz), dtype=torch.bool))
    owner.operands = []
    owner.admissions = []
    def admit(source, view, **kwargs):
        count = 1 if counts is None else counts.get(source, 0)
        owner.admissions.append((source, view.image.clone(), view.normal.clone(),
                                 view.depth.clone(), view.static_weight.clone(), kwargs['init']))
        if count and not len(owner.gaussians.get_xyz):
            model = Model()
            model.unique_kfIDs[:] = source
            owner.gaussians = model
        return count
    def mapping(window, iters, **kwargs):
        owner.training.append((list(window), iters, kwargs))
        owner.operands.append([(i, owner.viewpoints[i].image.clone(),
            owner.viewpoints[i].normal.clone(), owner.viewpoints[i].depth.clone(),
            owner.viewpoints[i].static_weight.clone(), owner.viewpoints[i].T.clone()) for i in window])
        owner.iteration_count += iters
    owner.add_next_kf = admit
    owner.map = mapping
    owner.process_track_data(data)
    return owner


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize('candidate_positions,counts,empty', [
    ([6], None, False),               # Fresh seed, full inventory correction outside P.
    ([6], {}, False),                 # Empty new seed falls back to all four old views.
    ([0, 1, 2, 3, 4, 5, 6], None, False),  # Never truncate more than four eligible candidates.
    ([0, 1, 2, 3, 4, 5, 6], None, True),   # Previously seeded candidates must recover all-pruned GS.
    ([], None, False),                # BA-only refresh with no candidate and ineligible newest.
])
def test_used_views_match_full_payload_operands_admission_and_full_reconciliation(candidate_positions, counts, empty, monkeypatch):
    selected, selected_packets, ids = history_tracker()
    full, full_packets, _ = history_tracker(online=False)
    call(selected, torch.tensor(candidate_positions, dtype=torch.long))
    call(full, torch.tensor(candidate_positions, dtype=torch.long))
    data, reference = selected_packets[0], full_packets[0]
    expected = sorted(set(candidate_positions) | {2, 3, 4, 5})
    assert data['supervision_source_positions'].tolist() == expected
    assert data['images'].shape[0] == len(expected)
    assert selected.weight_calls == [expected] and full.weight_calls == [list(range(9))]
    for key in ('tstamp', 'poses', 'intrinsics', 'source_ids', 'source_times_s',
                'depth_valid_pixel_counts', 'depth_unknown_pixel_counts', 'native_context'):
        assert_nested_equal(data[key], reference[key])
    for key in ('images', 'normals', 'depths', 'static_weights'):
        assert torch.equal(data[key], reference[key][expected])
    cameras = []
    original_camera = KeyframeView.from_estimate
    def make_camera(*args, **kwargs):
        cameras.append(args[4])
        return original_camera(*args, **kwargs)
    monkeypatch.setattr(KeyframeView, 'from_estimate', staticmethod(make_camera))
    actual = apply_history_packet(data, True, ids[:6], counts, empty)
    assert cameras == [ids[k] for k in expected]
    cameras.clear()
    baseline = apply_history_packet(reference, False, ids[:6], counts, empty)
    assert cameras == ids
    assert_nested_equal(actual.admissions, baseline.admissions)
    assert_nested_equal(actual.operands, baseline.operands)
    assert actual.training == baseline.training
    assert actual.current_window == baseline.current_window
    assert actual._surface_seeded == baseline._surface_seeded
    assert list(actual._surface_poses) == ids
    assert set(actual.viewpoints) == {ids[k] for k in expected}
    assert torch.equal(actual.gaussians.get_xyz, baseline.gaussians.get_xyz)
    assert actual._surface_metadata['inventory_view_count'] == 9
    assert actual._surface_metadata['supervision_view_count'] == len(expected)
    assert actual._surface_metadata['supervision_source_ids'] == [f'rgb-{ids[k]}' for k in expected]
    meta = actual._surface_metadata
    for phase in ('preparation', 'reconciliation', 'camera_seed', 'mapping'):
        assert meta[phase+'_completed_monotonic_s'] >= meta[phase+'_started_monotonic_s']
        assert meta[phase+'_elapsed_s'] >= 0
    assert meta['reconciliation_started_monotonic_s'] >= meta['preparation_completed_monotonic_s']
    # Source 10 is absent from P in the normal/BA-only case, but its Gaussian
    # retains the same full-inventory correction and source 99 cannot train.
    assert 99 not in actual.current_window
    if not empty:
        assert torch.allclose(actual.gaussians.get_xyz[0], torch.tensor([0., 0., 1.]))


def test_used_ba_refresh_and_cull_preserve_training_operands():
    tracking, packets, ids = history_tracker()
    call(tracking, torch.tensor([], dtype=torch.long))
    data = packets[-1]
    actual = apply_history_packet(data, True, ids[:6])
    # Cull the first source and correct all remaining poses, depths and weights.
    tracking.video.counter.value -= 1
    for key in ('poses', 'tstamp', 'images', 'normals', 'disps_up', 'intrinsics'):
        setattr(tracking.video, key, getattr(tracking.video, key)[1:].clone())
    tracking.video.poses[:, 1] += 2
    tracking.video.disps_up *= 2
    tracking.video.kf_source_indices = dict(enumerate(ids[1:]))
    tracking.video.kf_stamps = {k: (k+1)/10 for k in range(8)}
    tracking.video.solver_stats['inertial_ba_steps'] += 1
    tracking.gs._surface_seeded = actual._surface_seeded
    tracking.video.dynamics.weights = lambda positions, **kw: torch.full((len(positions), 2, 2), .75)
    call(tracking, torch.tensor([], dtype=torch.long))
    data = packets[-1]
    actual.process_track_data(data)
    assert 10 not in actual._surface_poses
    assert actual.gaussians.unique_kfIDs.tolist() == [20]
    assert actual._surface_metadata['pruned_removed_source_count'] == 1
    assert actual.current_window == ids[2:6]
    for row, position in enumerate(data['supervision_source_positions'].tolist()):
        view = actual.viewpoints[ids[1:][position]]
        assert torch.equal(view.depth, data['depths'][row])
        assert torch.equal(view.static_weight, data['static_weights'][row])
        assert view.T[1] == 2


@pytest.mark.parametrize('malformation', ['absent', 'duplicate', 'unordered', 'negative', 'outside', 'missing', 'extra',
    'dtype', 'rank', 'images', 'normals', 'depths', 'weights', 'poses', 'intrinsics', 'ids', 'times', 'counts'])
def test_malformed_used_payload_rejected_before_any_surface_mutation(malformation):
    tracking, packets, ids = history_tracker()
    call(tracking, torch.tensor([6]))
    data = packets[0]
    owner = backend(); owner.online_surface_only = True
    owner._surface_seeded = set(ids[:6])
    p = data['supervision_source_positions']
    if malformation == 'absent': del data['supervision_source_positions']
    elif malformation == 'duplicate': data['supervision_source_positions'] = torch.tensor([2,2,3,4,5,6])
    elif malformation == 'unordered': data['supervision_source_positions'] = p.flip(0)
    elif malformation == 'negative': data['supervision_source_positions'] = torch.tensor([-1,2,3,4,5,6])
    elif malformation == 'outside': data['supervision_source_positions'] = torch.tensor([2,3,4,5,6,9])
    elif malformation == 'missing': data['supervision_source_positions'] = p[:-1]
    elif malformation == 'extra': data['supervision_source_positions'] = torch.cat((p, torch.tensor([8])))
    elif malformation == 'dtype': data['supervision_source_positions'] = p.float()
    elif malformation == 'rank': data['supervision_source_positions'] = p[None]
    else:
        key = {'weights':'static_weights', 'ids':'source_ids', 'times':'source_times_s',
               'counts':'depth_valid_pixel_counts'}.get(malformation, malformation)
        data[key] = data[key][:-1]
    before = owner.gaussians.get_xyz.clone()
    seeded = owner._surface_seeded.copy()
    owner._reconcile_surface = lambda *a: pytest.fail('Malformed supervision reached map mutation')
    with pytest.raises(ValueError):
        owner.process_track_data(data)
    assert torch.equal(before, owner.gaussians.get_xyz)
    assert owner._surface_seeded == seeded and owner._surface_revision == 0 and not owner.viewpoints


def test_used_payload_stale_generation_is_ignored_before_validation():
    tracking, packets, ids = history_tracker()
    call(tracking, torch.tensor([6]))
    owner = backend(); owner.online_surface_only = True
    data = packets[0]
    data.update(map_generation=1, supervision_source_positions=torch.tensor([-1]))
    owner.process_track_data(data)
    assert owner._surface_revision == 0


def test_owner_final_packet_materializes_full_inventory_without_permitting_final_api():
    owner, received, ids = history_tracker()
    call(owner, torch.tensor([], dtype=torch.long), final=True)
    assert received[0]['supervision_source_positions'].tolist() == list(range(len(ids)))
    assert received[0]['images'].shape[0] == len(ids)
    assert owner.weight_calls == [list(range(len(ids)))]
    owner = SimpleNamespace(online_surface_only=True)
    guards = methods('gs_backend.py', 'GSBackEnd', {'finalize'}, dict(torch=torch))
    terminate = methods('estimator.py', 'Estimator', {'terminate'}, {}).terminate
    for function in (terminate, guards.finalize):
        with pytest.raises(RuntimeError, match='worker close'):
            function(owner)


def test_owner_config_is_explicit_strict_and_compatible():
    validate = methods('gs_backend.py', 'GSBackEnd', {'validate_online_surface_owner'}, {}).validate_online_surface_owner
    assert validate({}, None) is False
    config = dict(Mapping=dict(shared_surface=True, final_refinement=False),
                  Tracking=dict(pgba=dict(active=False), backend=dict(final_ba=False)),
                  Training=dict(parallel=False))
    args = SimpleNamespace(online_surface_only=True, gsmapping=True, skip_render_eval=True)
    assert validate(config, args) is True
    for key in ('shared_surface', 'final_refinement'):
        bad = copy.deepcopy(config); bad['Mapping'][key] = not bad['Mapping'][key]
        with pytest.raises(ValueError): validate(bad, args)
    for section, key in (('pgba','active'), ('backend','final_ba')):
        bad = copy.deepcopy(config); bad['Tracking'][section][key] = True
        with pytest.raises(ValueError): validate(bad, args)
    bad = copy.deepcopy(config); bad['Training']['parallel'] = True
    with pytest.raises(ValueError): validate(bad, args)
    for key in ('gsmapping', 'skip_render_eval'):
        bad = copy.copy(args); setattr(bad, key, False)
        with pytest.raises(ValueError): validate(config, bad)
    for value in (None, 0, 1, 'true'):
        with pytest.raises(ValueError): validate(config, SimpleNamespace(online_surface_only=value))


def test_standalone_final_apis_keep_existing_path_when_flag_absent_or_false():
    code = methods('gs_backend.py', 'GSBackEnd', {'finalize'},
        dict(torch=torch, np=np, to_se3_vec=lambda matrix: np.zeros(7)))
    for flag in (None, False):
        owner = SimpleNamespace(config={'Mapping': {'final_refinement':False}},
            viewpoints={10:SimpleNamespace(R=torch.eye(3), T=torch.zeros(3), tstamp=1.)},
            gaussians=object(), save_dir='', background=None, projection_matrix=None, K=None)
        if flag is not None: owner.online_surface_only = flag
        assert code.finalize(owner).shape == (1,8)


def test_rendering_evaluation_and_viewer_are_not_in_the_backend():
    # The upstream evaluation against ground-truth images and the desktop viewer are not part of this tree:
    # GSBackEnd has no eval_rendering, the estimator never calls one, and a viewer request fails at construction.
    tree = ast.parse((ROOT/'gs_backend.py').read_text())
    backend = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GSBackEnd')
    assert 'eval_rendering' not in {n.name for n in backend.body if isinstance(n, ast.FunctionDef)}
    assert 'eval_rendering' not in (ROOT/'estimator.py').read_text()
    assert not (ROOT/'gaussian/gui').exists() and not (ROOT/'gaussian/utils/eval_utils.py').exists()
    init = next(n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    assert "raise ValueError('The Gaussian map viewer is not part of this release" in ast.get_source_segment(
        (ROOT/'gs_backend.py').read_text(), init)


def test_unknown_disparity_outside_used_supervision_still_fails_closed():
    tracking, received, _ = history_tracker()
    tracking.video.disps_up[8, 0, 0] = float('nan')  # Newest is outside candidates and old window.
    with pytest.raises(FloatingPointError, match='native disparity'):
        call(tracking, torch.tensor([6]))
    assert not received


def test_native_worker_selects_owner_flag_only_for_shared_surface():
    tree = ast.parse((ROOT.parent/'native_worker.py').read_text())
    flags = [keyword.value for node in ast.walk(tree) if isinstance(node, ast.Call)
             for keyword in node.keywords if keyword.arg == 'online_surface_only']
    assert len(flags) == 1
    expression = compile(ast.Expression(body=flags[0]), 'worker_owner_flag', 'eval')
    for shared in (False, True):
        assert eval(expression, {'self':SimpleNamespace(shared_surface=shared)}) is shared


def test_zero_used_views_skip_weight_interpolation_projection_and_camera_cuda():
    tracking, received, ids = history_tracker(seeded=[])
    tracking.video.dynamics.weights = lambda *a, **k: pytest.fail('Empty supervision entered interpolation')
    call(tracking, torch.tensor([], dtype=torch.long))
    data = received[0]
    assert data['supervision_source_positions'].tolist() == []
    assert data['images'].shape == (0, 3, 2, 2) and 'static_weights' not in data
    owner = backend(); owner.online_surface_only = True
    owner._surface_seeded.clear()
    owner.gaussians.prune_points(torch.ones(len(owner.gaussians.get_xyz), dtype=torch.bool))
    del owner.projection_matrix
    del owner.K
    owner.process_track_data(data)
    assert not hasattr(owner, 'projection_matrix') and not owner.viewpoints and not owner.training
    assert list(owner._surface_poses) == ids
    assert owner._surface_metadata['supervision_view_count'] == 0
    assert owner._surface_metadata['inventory_view_count'] == len(ids)
    assert not owner.initialized and owner._surface_revision == 1


def online_transaction_owner():
    """Real native dispatcher/backend methods; only renderer/optimizer are CPU doubles."""
    owner, received, ids = history_tracker()
    owner.video.dynamics.updates = 0
    owner.video.dynamics_geometry_generation = 0
    owner.video.dynamics_geometry_revision = 0
    owner.gs = backend()
    owner.gs.online_surface_only = True
    owner.gs.live_preview = False
    owner.gs._surface_seeded = set(ids[:6])
    def process(data):
        received.append(data)
        native.process_track_data(owner.gs, data)
    owner.gs.process_track_data = process
    return owner, received, ids


def test_online_exact_noop_skips_preparation_preserving_completed_surface(monkeypatch):
    owner, received, _ = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    assert len(received) == 1 and owner._surface_noop_state is not None
    token = owner._surface_content_token
    assert type(token) is object  # It carries no tensor/optimizer references.
    metadata = owner.gs._surface_metadata
    previous = copy.deepcopy(metadata)
    revision, steps = owner.gs._surface_revision, owner.gs.iteration_count
    xyz = owner.gs.gaussians.get_xyz.clone()
    training = copy.deepcopy(owner.gs.training)
    def forbidden(*args, **kwargs): pytest.fail('No-op entered GS payload preparation')
    import native_joint_state
    monkeypatch.setattr(native_joint_state, 'disparity_depth', forbidden)
    owner.video.dynamics.weights = forbidden
    # New input/publication context is not a new geometric surface observation.
    owner.surface_context.update(native_revision=999, input_source_index=999, input_time_s=999.)
    call(owner, empty)
    assert len(received) == 1 and len(owner.weight_calls) == 1
    assert owner._surface_noop_skips == 1
    assert owner._surface_content_token is token
    assert owner.gs._surface_metadata is metadata and metadata == previous
    assert owner.gs._surface_revision == revision and owner.gs.iteration_count == steps
    assert torch.equal(owner.gs.gaussians.get_xyz, xyz) and owner.gs.training == training


def test_online_signature_reads_no_tensor_values_or_payload_copies():
    tree = ast.parse((ROOT/'estimator.py').read_text())
    cls = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name == 'Estimator')
    witness = next(node for node in cls.body if isinstance(node,ast.FunctionDef)
                   and node.name == '_online_surface_state')
    tensor_reads = {'cpu','cuda','to','item','tolist','numpy','sum','clone','copy','equal','allclose'}
    assert not [node for node in ast.walk(witness) if isinstance(node,ast.Call)
                and isinstance(node.func,ast.Attribute) and node.func.attr in tensor_reads]


@pytest.mark.parametrize('field', ['uncertainties','observed','theta'])
def test_online_uncertainty_tensor_change_invalidates_even_without_update_counter(field):
    owner, received, _ = online_transaction_owner()
    setattr(owner.video.dynamics,field,torch.ones(2))
    empty = torch.tensor([], dtype=torch.long)
    call(owner,empty)
    getattr(owner.video.dynamics,field).add_(.1)
    call(owner,empty)
    assert len(received) == 2 and owner.video.dynamics.updates == 0


def test_invalid_depth_after_success_still_fails_before_mapping_and_revokes_reuse():
    owner, received, _ = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner,empty)
    owner.video.disps_up[-1,0,0] = float('nan')
    with pytest.raises(FloatingPointError,match='native disparity'):
        call(owner,empty)
    assert len(received) == 1 and owner._surface_noop_state is None
    assert owner._surface_content_token is None


@pytest.mark.parametrize('change', ['replace_same_count', 'reorder_same_count', 'cull',
    'native_id_only', 'source_id_only', 'measurement_time_only'])
def test_online_noop_requires_exact_ordered_retained_source_identity(change):
    owner, received, ids = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    video = owner.video
    if change == 'replace_same_count':
        video.kf_source_indices[8] = 100
        video.tstamp[8] = 100
        owner.surface_source_lookup[100] = {'source_id':'rgb-100'}
    elif change == 'reorder_same_count':
        order = [1,0] + list(range(2,len(ids)))
        for key in ('poses','tstamp','images','normals','disps_up','intrinsics'):
            setattr(video, key, getattr(video,key)[order].clone())
        video.kf_source_indices = dict(enumerate(ids[i] for i in order))
        video.kf_stamps = {k:i/10 for k,i in enumerate(order)}
    elif change == 'cull': video.counter.value -= 1
    elif change == 'native_id_only': video.tstamp[-1] = 100
    elif change == 'source_id_only': owner.surface_source_lookup[ids[-1]]['source_id'] = 'replaced-rgb'
    elif change == 'measurement_time_only': video.kf_stamps[8] += .01
    call(owner, empty)
    assert len(received) == 2 and owner.gs._surface_revision == 2


@pytest.mark.parametrize('change', ['visual_ba', 'inertial_ba', 'uncertainty',
    'uncertainty_geometry_revision', 'gauge_generation', 'map_generation', 'surface_revision',
    'optimizer_steps', 'prune', 'map_reset', 'same_count_model_replacement',
    'same_count_tensor_replacement', 'inplace_map_correction', 'seeded_inventory',
    'last_applied_pose', 'retained_pose', 'retained_depth', 'online_budget'])
def test_online_noop_invalidates_on_solver_uncertainty_gauge_and_actual_gs_state(change):
    owner, received, _ = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    token = owner._surface_content_token
    video, gs = owner.video, owner.gs
    if change == 'visual_ba': video.solver_stats['visual_ba_steps'] += 1
    elif change == 'inertial_ba': video.solver_stats['inertial_ba_steps'] += 1
    elif change == 'uncertainty': video.dynamics.updates += 1
    elif change == 'uncertainty_geometry_revision': video.dynamics_geometry_revision += 1
    elif change == 'gauge_generation': video.dynamics_geometry_generation += 1
    elif change == 'map_generation': gs._map_generation += 1
    elif change == 'surface_revision': gs._surface_revision += 1
    elif change == 'optimizer_steps': gs.iteration_count += 1
    elif change == 'prune': gs.gaussians.prune_points(torch.tensor([True,False]))
    elif change == 'map_reset':
        gs.gaussians.prune_points(torch.tensor([True,True]))
        gs.initialized = False
    elif change == 'same_count_model_replacement': gs.gaussians = copy.deepcopy(gs.gaussians)
    elif change == 'same_count_tensor_replacement': gs.gaussians._xyz = gs.gaussians._xyz.clone()
    elif change == 'inplace_map_correction': gs.gaussians._xyz.add_(.01)
    elif change == 'seeded_inventory': gs._surface_seeded.remove(20)
    elif change == 'last_applied_pose': gs._surface_poses[10][0] += .01
    elif change == 'retained_pose': video.poses[0,0] += .01
    elif change == 'retained_depth': video.disps_up[0,0,0] *= 2
    elif change == 'online_budget': gs.online_iterations += 1
    call(owner, empty)
    assert len(received) == 2
    assert owner._surface_content_token is not token
    if change in ('visual_ba','inertial_ba'):
        assert received[-1]['frontend_dirty'] is True


@pytest.mark.parametrize('correction', ['candidate', 'pose', 'scale', 'update_idx'])
def test_online_noop_never_drops_seed_candidates_or_pending_corrections(correction):
    owner, received, _ = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    kwargs = dict(pose=dict(dposes=poses(9)), scale=dict(dscale=torch.ones(9,1)),
                  update_idx=dict(update_idx=empty)).get(correction,{})
    call(owner, torch.tensor([0]) if correction == 'candidate' else empty, **kwargs)
    assert len(received) == 2
    # A completed corrected/seed transaction can itself establish the next baseline.
    call(owner, empty)
    assert len(received) == 2


@pytest.mark.parametrize('failure', ['raises', 'no_commit', 'nonrigid_scale',
    'background_error', 'imu_gate', 'mapping_disabled'])
def test_failed_or_uncommitted_attempt_cannot_reuse_previous_success(failure):
    owner, received, _ = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    token = owner._surface_content_token
    process = owner.gs.process_track_data
    if failure in ('raises','no_commit'):
        def fail(data):
            if failure == 'raises': raise RuntimeError('injected unsuccessful transaction')
        owner.gs.process_track_data = fail
        if failure == 'raises':
            with pytest.raises(RuntimeError, match='injected'):
                call(owner, torch.tensor([0]))
        else: call(owner, torch.tensor([0]))
        owner.gs.process_track_data = process
    elif failure == 'nonrigid_scale':
        with pytest.raises(ValueError, match='non-rigid PGBA'):
            call(owner, empty, dscale=torch.full((9,1),2.))
    elif failure == 'background_error':
        owner._gs_error = RuntimeError('injected worker failure')
        with pytest.raises(RuntimeError, match='Background Gaussian'):
            call(owner, empty)
        owner._gs_error = None
    elif failure == 'imu_gate':
        owner.video.IMU_initialized = False
        call(owner, empty)
        owner.video.IMU_initialized = True
    else:
        owner.gsmapping = False
        call(owner, empty)
        owner.gsmapping = True
    assert owner._surface_noop_state is None
    assert owner._surface_content_token is None
    call(owner, empty)
    assert len(received) == 2 and owner.gs._surface_revision == 2
    assert type(owner._surface_content_token) is object and owner._surface_content_token is not token


def test_uncommitted_ba_attempt_does_not_advance_successful_ba_baseline():
    owner, received, _ = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    previous = owner._surface_ba_steps
    owner.video.solver_stats['inertial_ba_steps'] += 1
    process = owner.gs.process_track_data
    owner.gs.process_track_data = lambda data: None
    call(owner, empty)
    assert owner._surface_ba_steps == previous and owner._surface_noop_state is None
    owner.gs.process_track_data = process
    call(owner, empty)
    assert received[-1]['frontend_dirty'] is True


@pytest.mark.parametrize('counter', ['dynamics_geometry_generation', 'dynamics_geometry_revision', 'updates'])
def test_missing_update_witness_disables_reuse_without_breaking_mapping(counter):
    owner, received, _ = online_transaction_owner()
    if counter == 'updates': del owner.video.dynamics.updates
    else: delattr(owner.video,counter)
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    call(owner, empty)
    assert len(received) == 2 and owner._surface_noop_state is None
    assert owner._surface_content_token is None


def test_final_transaction_bypasses_and_invalidates_online_reuse():
    owner, received, ids = online_transaction_owner()
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    call(owner, empty, final=True)
    assert len(received) == 2 and received[-1]['final'] is True
    assert received[-1]['supervision_source_positions'].tolist() == list(range(len(ids)))
    assert owner._surface_noop_state is None
    assert owner._surface_content_token is None
    call(owner, empty)
    assert len(received) == 3
    call(owner, empty)
    assert len(received) == 3


@pytest.mark.parametrize('flag', ['absent', False])
def test_standalone_shared_dispatch_keeps_every_transaction(flag):
    owner, received, _ = online_transaction_owner()
    if flag == 'absent': del owner.online_surface_only
    else: owner.online_surface_only = flag
    owner.gs.online_surface_only = False
    empty = torch.tensor([], dtype=torch.long)
    call(owner, empty)
    call(owner, empty)
    assert len(received) == 2 and owner.gs._surface_revision == 2
    assert not hasattr(owner,'_surface_noop_state')
    assert not hasattr(owner,'_surface_content_token')
