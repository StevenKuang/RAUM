"""Stored multi-view depth agreement for post-scan seed selection."""
import numpy as np
import torch

class DepthConsistency:
    protocol=dict(neighbours=8,min_baseline=.02,max_view_angle_degrees=60,
                  relative_depth_error=.05,roundtrip_pixel_error=2.,required_support=2,
                  static_weight_min=.8)
    def __init__(self, viewpoints):
        self.views=dict(viewpoints)
        self.ids=sorted(viewpoints)
        centers=np.stack([(-v.R.T@v.T).detach().cpu().numpy() for v in [viewpoints[i] for i in self.ids]])
        directions=np.stack([v.R[2].detach().cpu().numpy() for v in [viewpoints[i] for i in self.ids]])
        self.neighbours={};self.depth={};self.static={}
        for n,i in enumerate(self.ids):
            distance=np.linalg.norm(centers-centers[n],axis=1)
            eligible=(distance>=self.protocol['min_baseline'])&(directions@directions[n]>=.5)
            order=np.argsort(np.where(eligible,distance,np.inf))
            self.neighbours[i]=[self.ids[k] for k in order if eligible[k]][:8]
            view=viewpoints[i]
            self.depth[i]=torch.as_tensor(view.depth,device=view.R.device,dtype=torch.float32).squeeze()
            weight=view.static_weight
            self.static[i]=None if weight is None else weight.to(device=view.R.device,dtype=torch.float32).squeeze()

    @torch.no_grad()
    def mask(self, view, depth, eligible):
        result=torch.zeros_like(eligible)
        y,x=torch.where(eligible)
        if not len(x):return result
        z=depth[y,x]
        source=torch.stack([(x-view.cx)/view.fx*z,(y-view.cy)/view.fy*z,z],1)
        world=(source-view.T)@view.R
        count=torch.zeros(len(x),device=z.device,dtype=torch.int16)
        for key in self.neighbours[int(view.uid)]:
            other=self.views[key];point=world@other.R.T+other.T
            u=other.fx*point[:,0]/point[:,2]+other.cx
            v=other.fy*point[:,1]/point[:,2]+other.cy
            h,w=self.depth[key].shape
            valid=(point[:,2]>.01)&torch.isfinite(u)&torch.isfinite(v)&(u>=2)&(u<w-2)&(v>=2)&(v<h-2)
            # Indices for invalid projections are clipped only to make gathering safe.
            xi=torch.nan_to_num(u,nan=0,posinf=0,neginf=0).round().long().clamp(0,w-1)
            yi=torch.nan_to_num(v,nan=0,posinf=0,neginf=0).round().long().clamp(0,h-1)
            observed=self.depth[key][yi,xi]
            valid &= torch.isfinite(observed)&(observed>.01)&(observed<100)
            valid &= (observed-point[:,2]).abs()<=.05*point[:,2]
            if self.static[key] is not None:valid &= self.static[key][yi,xi]>=.8
            target=point*(observed/point[:,2]).unsqueeze(1)
            back=((target-other.T)@other.R)@view.R.T+view.T
            back_u=view.fx*back[:,0]/back[:,2]+view.cx
            back_v=view.fy*back[:,1]/back[:,2]+view.cy
            valid &= (back[:,2]>.01)&((back_u-x).square()+(back_v-y).square()<=4)
            count+=valid.to(count.dtype)
        result[y,x]=count>=2
        return result
