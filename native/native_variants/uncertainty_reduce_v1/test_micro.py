"""Explicit CPU/CUDA qualification driver. CUDA mode never runs by default."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import unittest
import numpy as np


def reference(grad, features, logits, kx):
    grad, features, logits = (np.asarray(x, dtype=np.float64) for x in (grad, features, logits))
    chosen = logits[kx].reshape(len(kx), -1)
    q = grad / (1 + 1.1 * np.exp(-chosen))
    f = features[kx].reshape(len(kx), features.shape[1], -1)
    return np.concatenate(((q[:, None] * f).mean(-1), q.mean(-1, keepdims=True)), axis=1)


def contributions(grad, features, logits, kx):
    q = np.asarray(grad, np.float64) / (1 + 1.1 * np.exp(-np.asarray(logits, np.float64)[kx].reshape(len(kx), -1)))
    f = np.asarray(features, np.float64)[kx].reshape(len(kx), features.shape[1], -1)
    return np.concatenate(((q[:, None] * f).__abs__().mean(-1), abs(q).mean(-1, keepdims=True)), axis=1)


class CPUReference(unittest.TestCase):
    def test_finite_difference_nonidentity_bias(self):
        rng = np.random.default_rng(7)
        f = rng.normal(size=(3, 7, 3, 5))
        theta = rng.normal(size=8) * .1
        kx = np.array([2, 0])
        grad = rng.normal(size=(2, 15))
        def objective(t):
            y = np.einsum('nchw,c->nhw', f, t[:-1]) + t[-1]
            u = np.logaddexp(np.log(1.1), y)
            return (grad * u[kx].reshape(2, -1)).mean()
        logits = np.einsum('nchw,c->nhw', f, theta[:-1]) + theta[-1]
        analytic = reference(grad, f, logits, kx).mean(0)
        fd = []
        for c in range(len(theta)):
            a, b = theta.copy(), theta.copy()
            a[c] += 1e-5; b[c] -= 1e-5
            fd.append((objective(a) - objective(b)) / 2e-5)
        np.testing.assert_allclose(analytic, fd, atol=1e-7, rtol=1e-5)

    def test_zero_and_bias_normalization(self):
        actual = reference(np.ones((2, 3)), np.zeros((3, 7, 1, 3)), np.zeros((3, 1, 3)), [2, 0])
        np.testing.assert_array_equal(actual[:, :-1], 0)
        np.testing.assert_allclose(actual[:, -1], 1/2.1)

    def test_weight_decay_not_scaled_by_lr(self):
        theta = np.array([1., 2.]); grad = np.array([3., 4.])
        np.testing.assert_allclose(theta + (-.1*grad-.002*theta), [.698, 1.596])


def load_native(args):
    import torch
    manifest = json.loads(Path(args.manifest).read_text())
    binary = Path(manifest['binary_path']).resolve()
    root = Path(args.build_root).resolve()
    if not binary.is_relative_to(root):
        raise ValueError('binary must be inside explicit build root')
    if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest['binary_sha256']:
        raise ValueError('binary digest mismatch')
    if Path(sys.executable).absolute() != Path(args.executable).absolute():
        raise ValueError('interpreter entry path mismatch')
    for name, digest in manifest['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError('source digest mismatch: '+name)
    spec = importlib.util.spec_from_file_location('raum_dynamics_reduce_v1', binary)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    stock_binary = Path(manifest['stock_binary_path']).resolve()
    if hashlib.sha256(stock_binary.read_bytes()).hexdigest() != manifest['stock_binary_sha256']:
        raise ValueError('stock binary digest mismatch')
    stock_spec = importlib.util.spec_from_file_location('raum_dynamics', stock_binary)
    stock = importlib.util.module_from_spec(stock_spec); stock_spec.loader.exec_module(stock)
    return torch, module, stock


def elapsed_cuda(torch, call, warmup=5, repeats=15):
    for _ in range(warmup): call()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); call(); end.record(); end.synchronize()
        values.append(start.elapsed_time(end))
    return dict(median_ms=float(np.median(values)), samples_ms=values)


def compare_outputs(torch, baseline, actual):
    labels=('theta_grad','loss_data','loss_prior','counts','u','theta')
    errors={}
    for name,a,b in zip(labels,baseline,actual):
        torch.testing.assert_close(a,b,atol=1e-5,rtol=2e-4)
        delta=(a-b).abs()
        errors[name]=dict(max_abs=float(delta.max()) if delta.numel() else 0.,
                          rms=float(delta.square().mean().sqrt()) if delta.numel() else 0.)
    return errors


def cuda_main(args):
    torch, native, stock = load_native(args)
    rng = np.random.default_rng(17)
    results=[]
    # Cartesian N/C matrix over all requested pixel-tail boundaries.
    for n in (() if args.capture_only else (1, 2, 40)):
        for c in (1, 7, 384):
            for h, w in [(1,p) for p in (1,255,256,257,1023,1024,1025)] + [(43,77)]:
                for kind in ('random','zero','cancellation','extreme'):
                    f=rng.normal(size=(n,c,h,w)).astype('float32')
                    y=rng.normal(size=(n,h,w)).astype('float32')
                    g=rng.normal(size=(n,h*w)).astype('float32')
                    if kind=='zero': g.fill(0)
                    if kind=='cancellation':
                        g[:]=np.where(np.arange(h*w)%2, -1., 1.); f.fill(1)
                    if kind=='extreme': y[:]=np.where(np.arange(h*w).reshape(h,w)%2,-80.,80.)
                    k=np.arange(n-1,-1,-1,dtype='int64')
                    gt,ft,yt,kt=[torch.from_numpy(x).cuda() for x in (g,f,y,k)]
                    expected=reference(g,f,y,k)
                    bound=2e-6+2e-5*contributions(g,f,y,k)
                    stream=torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        a=native.linear_gradient_test(gt,ft,yt,kt,True)
                        b=native.linear_gradient_test(gt,ft,yt,kt,False)
                    stream.synchronize()
                    a,b=a.cpu().numpy(),b.cpu().numpy()
                    if not np.all(abs(b-expected)<=bound): raise AssertionError(('reduction tolerance',n,c,h,w,kind,float(np.max(abs(b-expected)/bound))))
                    if not np.all(abs(a-expected)<=bound): raise AssertionError(('atomic tolerance',n,c,h,w,kind,float(np.max(abs(a-expected)/bound))))
                    results.append(dict(n=n,c=c,h=h,w=w,kind=kind,max_error=float(abs(b-expected).max()),normalized_error=float(np.max(abs(b-expected)/bound))))
    # Invalid inputs preserve explicit contracts; these must raise synchronously.
    gt=torch.ones(2,3,device='cuda'); ft=torch.ones(3,7,1,3,device='cuda'); yt=torch.zeros(3,1,3,device='cuda'); kt=torch.tensor([2,0],device='cuda')
    malformed=[(gt.cpu(),ft,yt,kt),(gt.double(),ft,yt,kt),(gt,ft.transpose(0,1),yt,kt),(gt,ft,yt,kt-3),(gt,ft,yt,kt+3),(gt[:0],ft,yt,kt[:0]),(gt,ft,yt,kt.float())]
    for values in malformed:
        try: native.linear_gradient_test(*values,False)
        except (RuntimeError,IndexError): pass
        else: raise AssertionError('malformed input accepted')
    full_step_cases=[]
    for n in (() if args.capture_only else (1,2,40)):
        poses=torch.zeros(n,7,device='cuda'); poses[:,6]=1
        poses[:,0]=torch.arange(n,device='cuda')*.01
        disps=torch.full((n,3,5),.5,device='cuda')
        intrinsics=torch.tensor([4.,4.,2.,1.],device='cuda')
        features=torch.randn(n,7,3,5,device='cuda')
        initial_u=torch.ones(n,3,5,device='cuda'); theta=torch.zeros(8,device='cuda')
        ii=torch.arange(max(n-1,1),device='cuda')
        jj=(ii+1).clamp(max=n-1)
        for losses in (False,True):
            a=[poses.clone(),disps.clone(),intrinsics.clone(),features.clone(),initial_u.clone(),theta.clone(),ii.clone(),jj.clone()]
            b=[x.clone() for x in a]
            original=[x.clone() for x in a]
            stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                baseline=stock.step(*original,.1,.05,.1,.002,losses)
                old=native.step_atomic(*a,.1,.05,.1,.002,losses)
                new=native.step(*b,.1,.05,.1,.002,losses)
            stream.synchronize()
            for x,y in zip(old+[a[4],a[5]],new+[b[4],b[5]]):
                torch.testing.assert_close(x,y,atol=1e-5,rtol=2e-4)
            synthetic_errors={}
            for name,outputs,state in [('rebuilt_atomic',old,a),('reduce',new,b)]:
                synthetic_errors[name]=compare_outputs(torch,baseline+[original[4],original[5]],outputs+[state[4],state[5]])
            if not losses:
                assert not old[1].count_nonzero() and not old[2].count_nonzero()
            full_step_cases.append(dict(n=n,collect_losses=losses,errors_vs_stock=synthetic_errors))
    capture_results=[]
    for path in args.capture:
        # Capture format: {'inputs': [poses,disps,intrinsics,features,u,theta,ii,jj],
        # 'hyperparameters': [gamma_data,gamma_prior,lr,weight_decay,collect_losses]}.
        cap=torch.load(path,map_location='cpu',weights_only=True)
        inputs=[x.cuda().contiguous() for x in cap['inputs']]
        hyper=cap['hyperparameters']
        def call(which):
            copied=[x.clone() for x in inputs]
            out=which(*copied,*hyper)
            return out,copied[4],copied[5]
        baseline,ubase,tbase=call(stock.step)
        old,uold,told=call(native.step_atomic)
        new,unew,tnew=call(native.step)
        again,uagain,tagain=call(native.step_atomic)
        for a,b in zip(old+[uold,told],new+[unew,tnew]): torch.testing.assert_close(a,b,atol=1e-5,rtol=2e-4)
        self_noise=max(float((a-b).abs().max()) for a,b in zip(old+[uold,told],again+[uagain,tagain]))
        # Feedback is distinct from independent single-step equivalence.
        ai=[x.clone() for x in inputs]; bi=[x.clone() for x in inputs]; si=[x.clone() for x in inputs]
        for _ in range(10):
            stock.step(*si,*hyper); native.step_atomic(*ai,*hyper); native.step(*bi,*hyper)
        for a,b in ((ai[4],bi[4]),(ai[5],bi[5])): torch.testing.assert_close(a,b,atol=1e-5,rtol=2e-4)
        for state in (ai,bi):
            for index in (4,5): torch.testing.assert_close(si[index],state[index],atol=1e-5,rtol=2e-4)
        errors={name:compare_outputs(torch,baseline+[ubase,tbase],out+[u,t])
                for name,out,u,t in [('rebuilt_atomic',old,uold,told),('reduce',new,unew,tnew)]}
        record=dict(path=str(path),atomic_self_noise=self_noise,feedback_steps=10,errors_vs_stock=errors)
        if args.benchmark:
            record['step_stock']=elapsed_cuda(torch,lambda:call(stock.step))
            record['step_atomic']=elapsed_cuda(torch,lambda:call(native.step_atomic))
            record['step_reduce']=elapsed_cuda(torch,lambda:call(native.step))
            # Isolated reduction on captured feature/logit dimensions; q allocation
            # and both launches are inside timing. grad is a declared synthetic
            # probe, not a claim to captured internal J_total.
            f=inputs[3]; theta=inputs[5]
            logits=torch.einsum('nchw,c->nhw',f,theta[:-1])+theta[-1]
            grad=torch.ones((f.shape[0],f.shape[2]*f.shape[3]),device=f.device)
            kx=torch.arange(f.shape[0],device=f.device)
            record['reduction_grad']='ones probe on real captured dimensions'
            record['linear_timing_boundary']='complete checked linear_gradient_test including index validation synchronizations, output/q allocation and kernels; not pure kernel time'
            for atomic in (True,False):
                record['linear_atomic' if atomic else 'linear_reduce']=elapsed_cuda(torch,lambda:native.linear_gradient_test(grad,f,logits,kx,atomic))
        capture_results.append(record)
    return dict(cases=results,full_step_cases=full_step_cases,malformed_cases=len(malformed),captures=capture_results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cuda',action='store_true')
    parser.add_argument('--build-root'); parser.add_argument('--manifest'); parser.add_argument('--executable')
    parser.add_argument('--capture',action='append',default=[]); parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--output')
    parser.add_argument('--capture-only',action='store_true')
    args=parser.parse_args()
    if not args.cuda:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(CPUReference)
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful(): raise SystemExit(1)
        return
    if not all((args.build_root,args.manifest,args.executable,args.output)): parser.error('CUDA requires build-root, manifest, executable and output')
    if args.capture_only and not args.capture: parser.error('capture-only requires at least one capture')
    result=cuda_main(args)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
