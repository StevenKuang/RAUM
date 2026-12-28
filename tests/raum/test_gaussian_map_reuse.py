"""CPU contracts for production map-local camera geometry/rays (no raster CUDA)."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]/'native/estimator'


def functions(path, names, namespace):
    tree = ast.parse((ROOT/path).read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT/path), 'exec'), namespace)
    return namespace


N = functions('util/mapping_loss.py', {'dynamic_mapping_weight'}, dict(torch=torch))
N = functions('gaussian/utils/depth_normal.py', {'prepare_camera_rays', 'depths_to_points', 'depth_to_normal', 'get_loss_normal'}, dict(N, math=math))
G = functions('gaussian/renderer/__init__.py', {'prepare_camera_render_geometry'}, {})['prepare_camera_render_geometry']
W = functions('gaussian/utils/graphics_utils.py', {'getWorld2View2'}, dict(torch=torch))['getWorld2View2']


class View:
    def __init__(self, width=9, height=6, fovx=1.2, fovy=.8, trainable=False):
        self.image_width, self.image_height = width, height
        self.FoVx, self.FoVy = fovx, fovy
        self.R = torch.eye(3, requires_grad=trainable)
        self.T = torch.tensor([.1, -.3, .2], requires_grad=trainable)
        self.projection_matrix = torch.eye(4, requires_grad=trainable)
        self.rotation_delta = torch.nn.Parameter(torch.zeros(3))
        self.translation_delta = torch.nn.Parameter(torch.zeros(3))
        self.normal_gpu = torch.tensor([.2, .4, 1.]).view(3, 1, 1).expand(3, height, width)
        self.static_weight = torch.linspace(.1, 1., width*height).reshape(height, width)

    @property
    def world_view_transform(self):
        return W(self.R, self.T).transpose(0, 1)


@pytest.mark.parametrize('width,height,fovx,fovy', [(9, 6, 1.2, .8), (5, 11, .6, 1.5)])
def test_actual_rays_preserve_pixel_center_formula_and_depth_gradients(width, height, fovx, fovy):
    view = View(width, height, fovx, fovy)
    fx, fy = width/(2*math.tan(fovx/2)), height/(2*math.tan(fovy/2))
    K = torch.tensor([[fx, 0., width/2.], [0., fy, height/2.], [0., 0., 1.]]).float()
    x,y = torch.meshgrid(torch.arange(width).float()+.5, torch.arange(height).float()+.5, indexing='xy')
    expected = torch.stack([x,y,torch.ones_like(x)], -1).reshape(-1, 3) @ K.inverse().T
    rays = N['prepare_camera_rays'](view, 'cpu')
    assert torch.equal(rays, expected) and not rays.requires_grad
    for world in (False, True):
        first = torch.linspace(.7, 2.1, width*height).reshape(1,height,width).requires_grad_()
        second = first.detach().clone().requires_grad_()
        a = N['depth_to_normal'](view, first, world_frame=world)
        b = N['depth_to_normal'](view, second, world_frame=world, camera_rays=rays)
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        a[0].square().sum().add(a[1].square().mean()).backward()
        b[0].square().sum().add(b[1].square().mean()).backward()
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)
    first = torch.linspace(.7, 2.1, width*height).reshape(1,height,width).requires_grad_()
    second = first.detach().clone().requires_grad_()
    a=N['get_loss_normal'](first,view); b=N['get_loss_normal'](second,view,camera_rays=rays)
    assert torch.equal(a,b)
    a.backward();b.backward();torch.testing.assert_close(first.grad,second.grad,rtol=0,atol=0)


def test_actual_renderer_geometry_keeps_original_inverse_formulas_and_refreshes():
    view=View()
    actual=G(view)
    world=view.world_view_transform
    expected=(world,world.unsqueeze(0).bmm(view.projection_matrix.unsqueeze(0)).squeeze(0),world.inverse()[3,:3])
    assert all(torch.equal(a,b) for a,b in zip(actual,expected))
    view.T = view.T + torch.tensor([.3,.1,-.2])
    assert not torch.equal(actual[0],G(view)[0])
    replacement=View();replacement.R=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    assert not torch.equal(G(view)[0],G(replacement)[0])


def map_fixture(trainable=False):
    class DifferentiableView(View):
        @property
        def world_view_transform(self):
            # General trainable-camera contract; upstream getWorld2View2 has
            # its own in-place inverse autograd limitation unrelated to reuse.
            upper=torch.cat([self.R,self.T[:,None]],dim=1)
            return torch.cat([upper,upper.new_tensor([[0.,0.,0.,1.]])],dim=0).T
    view=DifferentiableView(trainable=True) if trainable else View()
    parameter=torch.nn.Parameter(torch.tensor(.8))
    counts=dict(geometry=0,rays=0)
    seen=[]
    def geometry(camera):
        counts['geometry']+=1
        return G(camera)
    def rays(camera,device):
        counts['rays']+=1
        return N['prepare_camera_rays'](camera,device)
    def render(camera,model,background,*,camera_geometry=None):
        # The fake native raster boundary leaves production map/control/autograd
        # intact. A fresh dynamic camera delta is consumed on every render.
        prepared=geometry(camera) if camera_geometry is None else camera_geometry
        seen.append((camera,prepared[0].detach().clone(),camera.translation_delta.detach().clone()))
        value=model.parameter + prepared[0].sum()*.001 + prepared[1].sum()*.001 + camera.translation_delta.sum()*.01 + camera.rotation_delta.sum()*.01
        depth=value.expand(1,camera.image_height,camera.image_width)
        return dict(render=depth,depth=depth,viewspace_points=value.expand(1,3),visibility_filter=torch.ones(1,dtype=torch.bool),radii=value.expand(1),n_touched=torch.ones(1))
    namespace=dict(torch=torch,render=render,prepare_camera_render_geometry=geometry,prepare_camera_rays=rays,get_loss_normal=N['get_loss_normal'],rgbd_mapping_loss=lambda cfg,image,depth,v:image.square().mean())
    tree=ast.parse((ROOT/'gs_backend.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GSBackEnd')
    mapping=('map','_render_for_mapping','_rays_for','_densify_and_step')
    nodes=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in mapping]
    assert len(nodes)==len(mapping)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/'gs_backend.py'),'exec'),namespace)
    class Model:
        get_xyz=torch.zeros(1,3)
        max_radii2D=torch.zeros(1)
        _scaling=torch.zeros(1,3)
        get_scaling=torch.ones(1,3)
        def add_densification_stats(self,*args):pass
        def scaling_inverse_activation(self,value):return value.log()
    model=Model();model.parameter=parameter
    parameters=[parameter,view.translation_delta,view.rotation_delta]
    if trainable:parameters.extend([view.R,view.T,view.projection_matrix])
    optimizer=torch.optim.SGD(parameters,lr=.01)
    model.optimizer=optimizer
    owner=SimpleNamespace(viewpoints={0:view},shared_surface=True,gaussians=model,iteration_count=0,background=torch.zeros(3),camera_cache=SimpleNamespace(acquire=lambda v:None),lambda_dnormal=.5,config={},gaussian_update_every=100,gaussian_update_offset=99,gaussian_reset=1000)
    owner._render_for_mapping=namespace['_render_for_mapping'].__get__(owner)
    owner._rays_for=namespace['_rays_for'].__func__
    owner._densify_and_step=namespace['_densify_and_step'].__get__(owner)
    return namespace['map'],owner,view,counts,seen


def test_actual_map_scopes_reuse_refreshes_pose_and_actual_camera_replacement():
    run,owner,view,counts,seen=map_fixture()
    run(owner,[0],3,include_global=False)
    assert counts==dict(geometry=1,rays=1)
    assert not torch.equal(seen[0][2],seen[-1][2]), 'delta parameters must remain dynamic'
    old=seen[-1][1]
    view.T=view.T+torch.tensor([.3,0.,0.])
    run(owner,[0],2,include_global=False)
    assert counts==dict(geometry=2,rays=2)
    assert not torch.equal(old,seen[-1][1])
    replacement=View();replacement.T=replacement.T+torch.tensor([0.,.5,0.]);owner.viewpoints[0]=replacement
    run(owner,[0],2,include_global=False)
    assert counts==dict(geometry=3,rays=3)
    assert seen[-1][0] is replacement


def test_actual_map_trainable_base_falls_back_each_render_without_graph_reuse():
    run,owner,view,counts,seen=map_fixture(trainable=True)
    run(owner,[0],3,include_global=False)
    assert counts==dict(geometry=3,rays=1)
    assert view.T.grad is None  # optimizer zero_grad after actual each-step backward
    assert not torch.equal(seen[0][1],seen[-1][1]), 'base-pose optimizer updates must be visible'
