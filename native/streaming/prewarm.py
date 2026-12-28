"""Load reusable models (DROID, MoGe prior, dynamics) before accepting a capture connection."""
from types import SimpleNamespace


def prepare_models(config, root):
    import torch
    from estimator import Estimator
    from motion_filter import MotionFilter
    from dynamics import DynamicUncertainty
    print('Prewarming models before accepting phone frames...', flush=True)
    holder=SimpleNamespace()
    Estimator.load_weights(holder, str(root/'pretrained_models/droid.pth'))
    filterx=MotionFilter(holder.net,None,config,config['Tracking']['disable_mono'])
    h,w=344,616
    with torch.no_grad():
        image=torch.zeros(1,1,3,h,w,device='cuda')
        filterx.feature_encoder(image)
        filterx.context_encoder(image)
        if filterx.moge_prior is not None:
            # Load the pinned MoGe checkpoint and run one warm call (raw RGB in [0, 1],
            # placeholder intrinsics); its call log restarts so keyframe calls are reported.
            filterx.prior_extractor(image[0], torch.tensor([500., 500., w / 2, h / 2]))
            filterx.moge_prior.calls.clear()
        dynamic_model=None
        if config.get('Dynamics',{}).get('enabled'):
            dyn=DynamicUncertainty(config['Dynamics'],1,(h,w))
            dyn._encode(torch.zeros(3,h,w,dtype=torch.uint8))
            dynamic_model=dyn.model
    torch.cuda.synchronize()
    print('Models ready; calibration and state will come from the phone.', flush=True)
    return dict(net=holder.net,dynamic_model=dynamic_model,moge_prior=filterx.moge_prior)
